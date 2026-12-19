"""Direct autodiff and branch checks for the homogeneous property Jacobians."""

from __future__ import annotations

from unittest.mock import Mock

import torch

from torch_flash import (
    ChemicalState,
    component_set,
    peng_robinson_1978,
    phase_properties,
    poling_ideal_gas,
    state_derivatives,
)
from torch_flash.properties.state import StateModel

DTYPE = torch.float64


def test_composition_jacobians_match_direct_autodiff():
    names = ("methane", "ethane", "n_butane")
    model = peng_robinson_1978(component_set(names), trainable=True)
    standard = poling_ideal_gas(names)
    amounts = torch.tensor([6.0, 3.0, 1.0], dtype=DTYPE, requires_grad=True)
    temperature = torch.tensor(320.0, dtype=DTYPE, requires_grad=True)
    pressure = torch.tensor(2.0e6, dtype=DTYPE, requires_grad=True)
    state = ChemicalState(temperature, pressure, amounts)
    derivatives = state_derivatives(model, state, "vapor", standard_state=standard)

    def values(composition):
        properties = phase_properties(
            model,
            ChemicalState(temperature, pressure, composition),
            "vapor",
            caloric=False,
            standard_state=standard,
        )
        return {
            "fugacity_coefficient": properties.fugacity_coefficients,
            "log_fugacity_coefficient": properties.log_fugacity_coefficients,
            "fugacity": properties.fugacities,
            "log_fugacity": properties.log_fugacities,
            "chemical_potential": properties.chemical_potentials,
            "reduced_chemical_potential": properties.reduced_chemical_potentials,
            "molar_volume": properties.molar_volume,
        }

    def independent_values(fractions):
        return values(torch.cat((fractions, (1.0 - fractions.sum()).reshape(1))))

    # Differentiate each coordinate map directly, independently of the projection.
    logits = torch.func.jacrev(lambda u: values(torch.softmax(u, dim=0)))(state.composition.log())
    independent = torch.func.jacrev(independent_values)(state.composition[:-1])
    for coordinate, jacobian in (("logits", logits), ("independent_composition", independent)):
        for quantity, expected in jacobian.items():
            actual = getattr(derivatives, f"d{quantity}_d{coordinate}")
            torch.testing.assert_close(actual, expected, rtol=2e-11, atol=1e-16)

    # Differentiate a Jacobian entry through the logit map, exponential and fitted kij.
    inputs = (amounts, temperature, pressure, model.mixing.raw_kij)
    actual_gradient = torch.autograd.grad(
        derivatives.dfugacity_dlogits[0, 1], inputs, retain_graph=True
    )
    expected_gradient = torch.autograd.grad(logits["fugacity"][0, 1], inputs)
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=2e-11, atol=1e-16)


def test_trace_last_component_keeps_ideal_mixing_derivative(binary_model):
    state = ChemicalState(
        torch.tensor(320.0, dtype=DTYPE),
        torch.tensor(2.0e6, dtype=DTYPE),
        torch.tensor([1.0, 1.0e-20], dtype=DTYPE),
    )
    derivatives = state_derivatives(binary_model, state, "vapor")
    # 1 - x[0] rounds to zero. The supplied x[1] still fixes d ln(x[1])/dx[0].
    ideal = (
        derivatives.dlog_fugacity_dindependent_composition
        - derivatives.dlog_fugacity_coefficient_dindependent_composition
    )
    torch.testing.assert_close(ideal[1, 0], -1 / state.composition[1], rtol=1e-14, atol=0.0)


def test_derivatives_on_distinct_cubic_roots(binary_model, num_regression):
    state = ChemicalState(
        torch.tensor(270.0, dtype=DTYPE),
        torch.tensor(1.5e6, dtype=DTYPE),
        torch.tensor([0.5, 0.5], dtype=DTYPE),
    )
    rows = [state_derivatives(binary_model, state, phase) for phase in ("liquid", "vapor")]
    assert 0 < rows[0].dgibbs_dpressure < rows[1].dgibbs_dpressure
    num_regression.check(
        {
            name: torch.stack([getattr(row, name) for row in rows]).numpy().ravel()
            for name in (
                "dgibbs_dtemperature",
                "dgibbs_dpressure",
                "dmolar_volume_dtemperature",
                "dmolar_volume_dpressure",
            )
        },
        basename="pr78_liquid_vapor",
        default_tolerance={"rtol": 1.0e-9, "atol": 0.0},
    )


def test_generic_state_model_evaluates_each_property_once():
    pure = peng_robinson_1978(component_set(("methane",)))
    model = Mock(spec_set=StateModel, wraps=pure)
    state = ChemicalState(
        torch.tensor(320.0, dtype=DTYPE),
        torch.tensor(2.0e6, dtype=DTYPE),
        torch.ones(1, dtype=DTYPE),
    )
    derivatives = state_derivatives(model, state)
    model.log_fugacity_coefficients.assert_called_once()
    model.molar_volume.assert_called_once()
    assert derivatives.dmolar_volume_dindependent_composition.shape == (0,)
    assert derivatives.dfugacity_dindependent_composition.shape == (1, 0)
    torch.testing.assert_close(
        derivatives.dgibbs_dpressure,
        pure.molar_volume(state.temperature, state.pressure, state.composition),
        rtol=2e-12,
        atol=0.0,
    )


def test_single_density_solve_for_native_helmholtz_models(monkeypatch):
    from torch_flash.eos import cpa_folas_2005, gerg2008

    for model, temperature, pressure, phase in (
        (gerg2008(("hydrogen", "methane")), 310.0, 4.0e6, "vapor"),
        (cpa_folas_2005(("water", "methanol")), 330.0, 2.0e6, "liquid"),
    ):
        state = ChemicalState(
            torch.tensor(temperature, dtype=DTYPE),
            torch.tensor(pressure, dtype=DTYPE),
            torch.tensor([0.4, 0.6], dtype=DTYPE),
        )
        solve = Mock(wraps=model.molar_volume)
        monkeypatch.setattr(model, "molar_volume", solve)
        properties = phase_properties(model, state, phase, caloric=False)
        solve.assert_called_once()
        solve.reset_mock()
        derivatives = state_derivatives(model, state, phase)
        solve.assert_called_once()
        args = (state.temperature, state.pressure, state.composition, phase)
        torch.testing.assert_close(properties.compressibility_factor, model.select_z(*args))
        torch.testing.assert_close(properties.molar_volume, model.molar_volume(*args))
        torch.testing.assert_close(
            properties.log_fugacity_coefficients, model.log_fugacity_coefficients(*args)
        )
        torch.testing.assert_close(
            derivatives.dgibbs_dpressure, properties.molar_volume, rtol=1e-9, atol=0
        )


def test_gerg_forward_reverse_and_caloric_responses():
    from torch_flash import log_fugacities_tv, thermal_properties
    from torch_flash.eos import gerg2008

    names = ("hydrogen", "methane")
    model = gerg2008(names)
    standard = poling_ideal_gas(names)
    temperature = torch.tensor(310.0, dtype=DTYPE)
    pressure = temperature.new_tensor(4.0e6)
    composition = temperature.new_tensor([0.4, 0.6])
    state = ChemicalState(temperature, pressure, composition)

    def volume(t):
        return model.molar_volume(t, pressure.expand_as(t), composition, "vapor")

    def enthalpy(t):
        current = ChemicalState(t, pressure, composition)
        departure = phase_properties(model, current, "vapor").residual_enthalpy
        return composition @ standard.enthalpy(t) + departure

    # T and P enter the implicit density root. A detached initializer has
    # neither the correct forward tangent nor the correct local curvature.
    step = 0.003
    dv_dt = torch.func.jacrev(volume)(temperature)
    for t in (temperature, temperature.repeat(2)):
        _, tangent = torch.func.jvp(volume, (t,), (torch.ones_like(t),))
        torch.testing.assert_close(tangent, dv_dt.expand_as(t), rtol=1e-11, atol=0)
        centered = (volume(t + step) - volume(t - step)) / (2 * step)
        torch.testing.assert_close(tangent, centered, rtol=1e-8, atol=0)

    thermal = thermal_properties(model, state, standard, "vapor")
    cp = (enthalpy(temperature + step) - enthalpy(temperature - step)) / (2 * step)
    torch.testing.assert_close(thermal.isobaric_heat_capacity, cp, rtol=1e-8, atol=0)
    # dh/dP at fixed T equals v - T dv/dT. The model and its ideal-gas
    # reference must use the same R for this identity and the TP/TV check.
    expected = volume(temperature) - temperature * dv_dt
    actual = -thermal.isobaric_heat_capacity * thermal.joule_thomson_coefficient
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=0)
    values = phase_properties(model, state, "vapor", caloric=False)
    torch.testing.assert_close(
        log_fugacities_tv(model, temperature, values.molar_volume, composition),
        values.log_fugacities,
        rtol=0,
        atol=1e-10,
    )


def test_broadcast_composition_gives_separate_chemical_potentials(binary_components):
    from torch_flash.activity import Wilson
    from torch_flash.eos import PR78, gerg2008
    from torch_flash.mixing import HuronVidalMixing

    temperature = torch.tensor(310.0, dtype=DTYPE)
    pressures = torch.tensor([4e6, 4.4e6], dtype=DTYPE)
    x = torch.tensor([0.4, 0.6], dtype=DTYPE, requires_grad=True)
    activity = Wilson(x.new_tensor([[0.0, 500.0], [-200.0, 0.0]]), x.new_tensor([8e-5, 1e-4]))
    mixing = HuronVidalMixing(activity, delta1=PR78.delta1, delta2=PR78.delta2)
    for model in (
        gerg2008(("hydrogen", "methane")),
        peng_robinson_1978(binary_components, mixing=mixing),
    ):
        state = ChemicalState(temperature, pressures, x)
        properties = phase_properties(model, state, "vapor")
        assert properties.residual_enthalpy is None
        assert properties.residual_entropy is None
        actual = properties.log_fugacity_coefficients
        expected = torch.stack(
            [model.log_fugacity_coefficients(temperature, p, x, "vapor") for p in pressures]
        )
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), x)[0],
            torch.autograd.grad(expected.sum(), x)[0],
            rtol=1e-10,
            atol=1e-12,
        )
