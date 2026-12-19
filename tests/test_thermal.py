"""Caloric properties, thermal responses and enthalpy of mixing."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch

from torch_flash import (
    ChemicalState,
    component_set,
    enhanced_predictive_peng_robinson_1978,
    molar_enthalpy_of_mixing,
    peng_robinson_1978,
    phase_properties,
    poling_ideal_gas,
    soave_redlich_kwong,
    state_derivatives,
    thermal_properties,
)
from torch_flash.constants import R
from torch_flash.eos import cpa_folas_2005, gerg2008
from torch_flash.exceptions import InvalidStateError
from torch_flash.standard_state import IdealGasPolynomial

DTYPE = torch.float64


@pytest.fixture
def ideal_model_with_mass(ideal_gas_model):
    ideal_gas_model.molar_mass = torch.tensor([0.028], dtype=torch.float64)
    return ideal_gas_model


def test_poling_standard_state_and_ideal_gas_thermal_identities(ideal_model_with_mass):
    standard = IdealGasPolynomial(
        torch.tensor([[3.5 * R]], dtype=torch.float64),
        torch.zeros(1, dtype=torch.float64),
        torch.zeros(1, dtype=torch.float64),
        reference_temperature=273.15,
    )
    state = ChemicalState(
        torch.tensor(350.0, dtype=torch.float64),
        torch.tensor(2.0e5, dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
    )
    result = thermal_properties(ideal_model_with_mass, state, standard)
    expected_h = 3.5 * R * (350.0 - 273.15)
    assert float(result.molar_enthalpy) == pytest.approx(expected_h)
    assert float(result.isobaric_heat_capacity) == pytest.approx(3.5 * R)
    assert float(result.isochoric_heat_capacity) == pytest.approx(2.5 * R)
    assert float(result.joule_thomson_coefficient) == pytest.approx(0.0, abs=1.0e-16)
    assert result.speed_of_sound is not None
    expected_sound = (3.5 / 2.5 * R * 350.0 / 0.028) ** 0.5
    assert float(result.speed_of_sound) == pytest.approx(expected_sound)
    torch.testing.assert_close(result.residual_enthalpy, torch.tensor(0.0, dtype=torch.float64))
    torch.testing.assert_close(result.residual_entropy, torch.tensor(0.0, dtype=torch.float64))
    direct = phase_properties(
        ideal_model_with_mass,
        state,
        standard_state=standard,
    )
    torch.testing.assert_close(
        result.molar_gibbs_energy,
        result.molar_enthalpy - state.temperature * result.molar_entropy,
    )
    torch.testing.assert_close(
        result.molar_helmholtz_energy,
        result.molar_gibbs_energy - state.pressure * direct.molar_volume,
    )
    torch.testing.assert_close(
        result.reduced_gibbs_energy,
        result.molar_gibbs_energy / (R * state.temperature),
    )
    torch.testing.assert_close(
        result.reduced_helmholtz_energy,
        result.molar_helmholtz_energy / (R * state.temperature),
    )
    torch.testing.assert_close(
        result.reduced_residual_gibbs_energy,
        torch.tensor(0.0, dtype=torch.float64),
    )
    torch.testing.assert_close(
        result.reduced_residual_helmholtz_energy,
        torch.tensor(0.0, dtype=torch.float64),
    )
    torch.testing.assert_close(result.molar_gibbs_energy, direct.molar_gibbs_energy)
    torch.testing.assert_close(
        result.molar_helmholtz_energy,
        direct.molar_helmholtz_energy,
    )
    torch.testing.assert_close(
        result.reduced_gibbs_energy,
        direct.reduced_gibbs_energy,
    )
    torch.testing.assert_close(
        result.reduced_helmholtz_energy,
        direct.reduced_helmholtz_energy,
    )

    del ideal_model_with_mass.molar_mass
    no_sound = thermal_properties(ideal_model_with_mass, state, standard)
    assert no_sound.speed_of_sound is None

    poling = poling_ideal_gas(["co2"])
    assert float(
        poling.heat_capacity(torch.tensor(300.0, dtype=torch.float64))[0]
    ) == pytest.approx(
        37.10,
        rel=5.0e-4,
    )
    with pytest.raises(KeyError, match="no frozen Poling"):
        poling_ideal_gas(["methanol"])


@pytest.mark.parametrize(
    ("temperature_c", "pressure_bar", "reference_c_per_bar"),
    [
        (49.85, 74.0, 0.8587),
        (49.85, 101.3, 0.5273),
        (99.85, 141.9, 0.4097),
        (149.85, 202.7, 0.2522),
    ],
)
def test_co2_joule_thomson_against_pedersen_table_8_1(
    temperature_c,
    pressure_bar,
    reference_c_per_bar,
):
    components = component_set(("co2",))
    model = peng_robinson_1978(components)
    state = ChemicalState(
        torch.tensor(temperature_c + 273.15, dtype=torch.float64),
        torch.tensor(pressure_bar * 1.0e5, dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
    )
    result = thermal_properties(model, state, poling_ideal_gas(["co2"]))
    predicted_c_per_bar = 1.0e5 * float(result.joule_thomson_coefficient)
    assert predicted_c_per_bar == pytest.approx(reference_c_per_bar, rel=1.2e-2)


def test_propane_vapor_response_functions_remain_finite_in_three_root_region():
    """Guard the second derivatives used for Pedersen Table 8.2.

    At this state PR78 has three real volume roots.  Inactive Cardano branches
    must not contaminate the vapor-root second derivatives with NaNs.
    """
    components = component_set(("propane",))
    model = peng_robinson_1978(components)
    state = ChemicalState(
        torch.tensor(294.25, dtype=torch.float64),
        torch.tensor(1.72e5, dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
    )
    result = thermal_properties(model, state, poling_ideal_gas(["propane"]), "vapor")

    assert result.speed_of_sound is not None
    responses = torch.stack(
        (
            result.isobaric_heat_capacity,
            result.isochoric_heat_capacity,
            result.joule_thomson_coefficient,
            result.speed_of_sound,
        )
    )
    assert torch.isfinite(responses).all()
    assert 1.0e5 * float(result.joule_thomson_coefficient) == pytest.approx(
        1.5966,
        rel=2.0e-4,
    )


def test_volume_translation_enthalpy_correction():
    components = component_set(("methane",))
    state = ChemicalState(
        torch.tensor(300.0, dtype=torch.float64),
        torch.tensor(5.0e6, dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
    )
    standard = poling_ideal_gas(["methane"])
    base = thermal_properties(peng_robinson_1978(components), state, standard, "vapor")
    shift = torch.tensor([-1.0e-6], dtype=torch.float64)
    translated = thermal_properties(
        peng_robinson_1978(components, volume_translation=shift),
        state,
        standard,
        "vapor",
    )
    torch.testing.assert_close(
        translated.molar_enthalpy - base.molar_enthalpy,
        state.pressure * shift[0],
    )
    torch.testing.assert_close(translated.molar_internal_energy, base.molar_internal_energy)
    torch.testing.assert_close(translated.molar_entropy, base.molar_entropy)


def test_molar_enthalpy_of_mixing_matches_epr78_figure2_scale_and_autodiff(ideal_model_with_mass):
    model = enhanced_predictive_peng_robinson_1978(
        component_set(("nitrogen", "methane"), dtype=torch.float64)
    )
    temperature = torch.tensor(91.5, dtype=torch.float64, requires_grad=True)
    pressure = torch.tensor(8.22e5, dtype=torch.float64)
    composition = torch.tensor([0.5, 0.5], dtype=torch.float64)

    value = molar_enthalpy_of_mixing(
        model,
        temperature,
        pressure,
        composition,
    )
    derivative = torch.autograd.grad(value, temperature)[0]

    assert float(value.detach()) == pytest.approx(142.85, abs=0.15)
    assert torch.isfinite(derivative)
    torch.testing.assert_close(
        molar_enthalpy_of_mixing(
            model,
            temperature.detach(),
            pressure,
            torch.tensor([1.0, 0.0], dtype=torch.float64),
        ),
        torch.tensor(0.0, dtype=torch.float64),
        atol=1.0e-10,
        rtol=0.0,
    )

    ideal = molar_enthalpy_of_mixing(
        ideal_model_with_mass,
        torch.tensor(300.0, dtype=torch.float64),
        torch.tensor(1.0e5, dtype=torch.float64),
        torch.tensor([0.25, 0.75], dtype=torch.float64),
    )
    torch.testing.assert_close(ideal, torch.tensor(0.0, dtype=torch.float64))


def test_molar_enthalpy_of_mixing_batches_compositions_with_scalar_parity():
    model = enhanced_predictive_peng_robinson_1978(
        component_set(("nitrogen", "methane"), dtype=torch.float64)
    )
    temperature = torch.tensor(195.15, dtype=torch.float64)
    pressure = torch.tensor(50.66e5, dtype=torch.float64)
    fractions = torch.linspace(0.05, 0.95, 7, dtype=torch.float64)
    compositions = torch.stack((fractions, 1.0 - fractions), dim=-1)

    batched = molar_enthalpy_of_mixing(
        model,
        temperature,
        pressure,
        compositions,
    )
    scalar = torch.stack(
        tuple(
            molar_enthalpy_of_mixing(
                model,
                temperature,
                pressure,
                composition,
            )
            for composition in compositions
        )
    )

    assert batched.shape == (7,)
    torch.testing.assert_close(batched, scalar, rtol=2.0e-13, atol=2.0e-11)


@pytest.mark.parametrize(
    ("temperature", "pressure", "composition", "phase", "match"),
    [
        (
            torch.tensor(-1.0),
            torch.tensor(1.0e5),
            torch.tensor([0.5, 0.5]),
            "stable",
            "temperature",
        ),
        (
            torch.tensor(300.0),
            torch.tensor([1.0e5]),
            torch.tensor([0.5, 0.5]),
            "stable",
            "pressure",
        ),
        (
            torch.tensor(300.0),
            torch.tensor(1.0e5),
            torch.tensor([1, 1]),
            "stable",
            "floating tensor",
        ),
        (
            torch.tensor(300.0),
            torch.tensor(1.0e5),
            torch.tensor([0.5, -0.5]),
            "stable",
            "nonnegative",
        ),
        (
            torch.tensor(300.0),
            torch.tensor(1.0e5),
            torch.tensor([1.0]),
            "stable",
            "at least two",
        ),
        (
            torch.tensor(300.0),
            torch.tensor(1.0e5),
            torch.tensor([0.5, 0.5]),
            "solid",
            "phase",
        ),
    ],
)
def test_molar_enthalpy_of_mixing_validation(
    temperature, pressure, composition, phase, match, ideal_model_with_mass
):
    with pytest.raises(ValueError, match=match):
        molar_enthalpy_of_mixing(
            ideal_model_with_mass,
            temperature,
            pressure,
            composition,
            phase,
        )


def test_thermal_property_validation(ideal_model_with_mass):
    standard = IdealGasPolynomial(
        torch.tensor([[3.5 * R]], dtype=torch.float64),
        torch.zeros(1, dtype=torch.float64),
        torch.zeros(1, dtype=torch.float64),
    )
    model = ideal_model_with_mass
    with pytest.raises(ValueError, match="scalar T-P"):
        thermal_properties(
            model,
            ChemicalState(torch.tensor([300.0]), torch.tensor([1.0e5]), torch.tensor([1.0])),
            standard,
        )
    with pytest.raises(ValueError, match="composition vector"):
        thermal_properties(
            model,
            ChemicalState(torch.tensor(300.0), torch.tensor(1.0e5), torch.tensor([[1.0]])),
            standard,
        )
    state = ChemicalState(torch.tensor(300.0), torch.tensor(1.0e5), torch.tensor([1.0]))
    with pytest.raises(ValueError, match="reference_pressure"):
        thermal_properties(model, state, standard, reference_pressure=0.0)
    two_component_standard = IdealGasPolynomial(
        torch.ones((2, 1)),
        torch.zeros(2),
        torch.zeros(2),
    )
    with pytest.raises(ValueError, match="component count"):
        thermal_properties(model, state, two_component_standard)
    with pytest.raises(ValueError, match="scalar or have one"):
        thermal_properties(model, state, standard, molar_mass=torch.ones(2))
    with pytest.raises(ValueError, match="finite and positive"):
        thermal_properties(model, state, standard, molar_mass=torch.tensor(0.0))

    def expanding_volume(temperature, pressure, composition, phase="stable"):
        return R * temperature * pressure

    model.molar_volume = expanding_volume
    with pytest.raises(InvalidStateError, match="response functions"):
        thermal_properties(model, state, standard)


def _check_native_density_solve(model, state, phase, solve):
    solve.reset_mock()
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


def test_shared_caloric_root_and_response_bank(monkeypatch, num_regression):
    # A constant ideal-gas heat capacity isolates the EOS contribution to Cp.
    x = torch.tensor([0.4, 0.6], dtype=torch.float64)
    standard = IdealGasPolynomial(x.new_tensor([[35.0], [45.0]]), x.new_zeros(2), x.new_zeros(2))
    cubic = soave_redlich_kwong(component_set(("methane", "n_butane")))
    bank = []
    for model, t, p, phase in (
        (cubic, 270.0, 1.5e6, "liquid"),
        (gerg2008(("hydrogen", "methane")), 310.0, 4e6, "vapor"),
        (cpa_folas_2005(("water", "methanol")), 330.0, 2e6, "liquid"),
    ):
        state = ChemicalState(x.new_tensor(t), x.new_tensor(p), x)
        method = "_root_and_log_phi" if model is cubic else "molar_volume"
        solve = Mock(wraps=getattr(model, method))
        monkeypatch.setattr(model, method, solve)
        properties = phase_properties(model, state, phase)
        solve.assert_called_once()
        solve.reset_mock()
        thermal = thermal_properties(model, state, standard, phase)
        solve.assert_called_once()
        for name in ("residual_enthalpy", "residual_entropy", "reduced_residual_gibbs_energy"):
            torch.testing.assert_close(
                getattr(thermal, name), getattr(properties, name), rtol=1e-12, atol=1e-12
            )
        assert thermal.isobaric_heat_capacity > thermal.isochoric_heat_capacity > 0
        bank.append(thermal)
        if model is not cubic:
            _check_native_density_solve(model, state, phase, solve)

    num_regression.check(
        {
            name: torch.stack([getattr(row, name) for row in bank]).numpy()
            for name in (
                "residual_enthalpy",
                "residual_entropy",
                "isobaric_heat_capacity",
                "isochoric_heat_capacity",
                "joule_thomson_coefficient",
            )
        },
        default_tolerance={"rtol": 1e-8, "atol": 0.0},
    )


def test_thermal_response_derivatives_with_fitted_interactions():
    names = ("methane", "n_butane")
    standard = poling_ideal_gas(names)
    components = component_set(names)
    point = torch.tensor([1.1, 2.0, 0.7, 0.0133], dtype=torch.float64)
    pair = point.new_tensor([[0.0, 1.0], [1.0, 0.0]])

    def responses(current, *, fitted=None):
        temperature, pressure, fraction, kij = current.unbind()
        model = peng_robinson_1978(components, kij=kij * pair) if fitted is None else fitted
        state = ChemicalState(
            300 * temperature, 1e6 * pressure, torch.stack((fraction, 1 - fraction))
        )
        result = thermal_properties(model, state, standard, "vapor")
        return torch.stack(
            (
                result.isobaric_heat_capacity,
                result.isochoric_heat_capacity,
                1e6 * result.joule_thomson_coefficient,
                result.speed_of_sound,
            )
        )

    jacobian = torch.func.jacrev(responses)(point)
    torch.testing.assert_close(
        torch.func.jacfwd(responses)(point), jacobian, rtol=1e-10, atol=1e-10
    )
    step = 1e-5
    centered = torch.stack(
        [
            (responses(point + delta) - responses(point - delta)) / (2 * step)
            for delta in step * torch.eye(4, dtype=point.dtype)
        ],
        dim=1,
    )
    torch.testing.assert_close(jacobian, centered, rtol=1e-7, atol=1e-8)
    fitted = peng_robinson_1978(components, kij=point[3] * pair, trainable=True)
    gradient = torch.autograd.grad(responses(point, fitted=fitted).sum(), fitted.mixing.raw_kij)[0]
    torch.testing.assert_close(gradient, pair * jacobian[:, 3].sum() / 2, rtol=1e-11, atol=1e-11)


def test_mixing_enthalpy_batches_pure_and_mixed_compositions(monkeypatch):
    model = peng_robinson_1978(component_set(("methane", "n_butane")), trainable=True)
    fractions = torch.tensor([[1.0, 0.5, 0.0], [0.1, 0.4, 0.7]], dtype=torch.float64)
    x = torch.stack((fractions, 1 - fractions), dim=-1).transpose(0, 1)
    t, p = x.new_tensor(360.0, requires_grad=True), x.new_tensor(1.5e6)
    solve = Mock(wraps=model.log_fugacity_coefficients)
    monkeypatch.setattr(model, "log_fugacity_coefficients", solve)
    actual = molar_enthalpy_of_mixing(model, t, p, x, "vapor")
    solve.assert_called_once()

    def departure(composition):
        return phase_properties(model, ChemicalState(t, p, composition), "vapor").residual_enthalpy

    pure = torch.stack([departure(row) for row in torch.eye(2, dtype=x.dtype)])
    mixed = torch.stack([departure(row) for row in x.flatten(0, 1)]).reshape(x.shape[:-1])
    expected = mixed - x @ pure
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-10)
    inputs = t, model.mixing.raw_kij
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), inputs),
        torch.autograd.grad(expected.sum(), inputs),
        rtol=1e-11,
        atol=1e-10,
    )


def test_mixed_precision_preserves_temperature_tangent_dtype():
    names = ("methane", "n_butane")
    model = peng_robinson_1978(component_set(names))
    x = torch.tensor([0.4, 0.6], dtype=torch.float64)
    t, p = torch.tensor(270.0, dtype=torch.float32), torch.tensor(1.5e6, dtype=torch.float32)
    thermal = thermal_properties(model, ChemicalState(t, p, x), poling_ideal_gas(names), "liquid")

    def reduced_gibbs(current):
        return (x * model.log_fugacity_coefficients(current, p, x, "liquid")).sum()

    _, tangent = torch.func.jvp(reduced_gibbs, (t,), (torch.ones_like(t),))
    torch.testing.assert_close(thermal.residual_enthalpy, -R * t.square() * tangent, rtol=0, atol=0)


def test_cpa_mixing_enthalpy_shares_pure_references(monkeypatch, num_regression):
    model = cpa_folas_2005(("water", "methanol"))
    t = torch.tensor(350.0, dtype=torch.float64)
    p = t.new_tensor(1e5)
    amounts = t.new_tensor([[[1, 0], [1, 1]], [[1, 3], [0, 1]]]).transpose(0, 1)
    solve = Mock(wraps=model.molar_volume)
    monkeypatch.setattr(model, "molar_volume", solve)
    result = molar_enthalpy_of_mixing(model, t, p, amounts, "vapor")
    assert solve.call_count == result.numel() + model.ncomponents
    assert result.shape == amounts.shape[:-1]
    torch.testing.assert_close(result.diagonal(), t.new_zeros(2), rtol=0, atol=1e-10)
    scalar = molar_enthalpy_of_mixing(model, t, p, amounts[0, 1], "vapor")
    torch.testing.assert_close(result[0, 1], scalar, rtol=0, atol=0)

    def departure(x):
        return phase_properties(model, ChemicalState(t, p, x), "vapor").residual_enthalpy

    # Independent evaluation on a unit-mole basis at x_water = 1/4.
    pure = torch.stack([departure(row) for row in torch.eye(2, dtype=t.dtype)])
    fractions = amounts / amounts.sum(-1, keepdim=True)
    x = fractions[0, 1]
    torch.testing.assert_close(scalar, departure(x) - x @ pure, rtol=1e-12, atol=1e-10)
    num_regression.check(
        {
            "water_fraction": fractions[..., 0].flatten().numpy(),
            "mixing_enthalpy_J_mol": result.flatten().numpy(),
        },
        default_tolerance={"rtol": 1e-10, "atol": 1e-10},
    )


def test_cpa_mixing_enthalpy_matches_temperature_tangent_and_fitted_derivatives(monkeypatch):
    model = cpa_folas_2005(("water", "methanol"), trainable=True)
    t = torch.tensor(350.0, dtype=torch.float64, requires_grad=True)
    p = t.new_tensor(1e5, requires_grad=True)
    amounts = t.new_tensor([1.0, 1.0], requires_grad=True)
    actual = molar_enthalpy_of_mixing(model, t, p, amounts, "vapor")

    # An instance override must use the public fugacity method and its
    # forward-mode temperature tangent for each of the three states.
    coefficients = Mock(wraps=model.log_fugacity_coefficients)
    monkeypatch.setattr(model, "log_fugacity_coefficients", coefficients)
    expected = molar_enthalpy_of_mixing(model, t, p, amounts, "vapor")
    assert coefficients.call_count == 3
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-10)
    inputs = t, p, amounts, model.mixing.raw_kij
    gradients = torch.autograd.grad(actual, inputs, create_graph=True)
    reference = torch.autograd.grad(expected, inputs, create_graph=True)
    torch.testing.assert_close(gradients, reference, rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(
        torch.autograd.grad(gradients[0], inputs),
        torch.autograd.grad(reference[0], inputs),
        rtol=1e-11,
        atol=1e-12,
    )


def test_multiparameter_mixing_enthalpy_preserves_state_and_fit_derivatives(monkeypatch):
    model = gerg2008(("methane", "nitrogen"), trainable=True)
    t = torch.tensor(320.0, dtype=torch.float64, requires_grad=True)
    p = t.new_tensor(2e6, requires_grad=True)
    amounts = t.new_tensor([[[8, 2], [1, 3]], [[1, 1], [1, 9]]], requires_grad=True)
    solve = Mock(wraps=model.molar_volume)
    monkeypatch.setattr(model, "molar_volume", solve)
    result = molar_enthalpy_of_mixing(model, t, p, amounts, "vapor")
    solve.assert_called_once()
    assert solve.call_args.args[2].shape == (6, 2)
    expected = torch.stack(
        [molar_enthalpy_of_mixing(model, t, p, row, "vapor") for row in amounts.flatten(0, 1)]
    ).reshape(2, 2)
    torch.testing.assert_close(result, expected, rtol=1e-11, atol=1e-10)
    inputs = t, p, amounts, model.pure_n
    torch.testing.assert_close(
        torch.autograd.grad(result.sum(), inputs),
        torch.autograd.grad(expected.sum(), inputs),
        rtol=1e-11,
        atol=1e-10,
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
