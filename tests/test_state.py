"""Homogeneous state properties, free energies and composition derivatives."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch

from torch_flash import (
    ChemicalState,
    component_set,
    eoscg2021,
    gerg2008,
    peng_robinson_1978,
    phase_properties,
    poling_ideal_gas,
    state_derivatives,
)
from torch_flash.constants import STANDARD_PRESSURE, R
from torch_flash.properties.state import StateModel
from torch_flash.standard_state import IdealGasPolynomial

DTYPE = torch.float64


def _assert_component_jacobians(derivatives, properties, rt):
    """Check shapes and chain rules in every supported binary-state coordinate."""
    shapes = {
        "logits": (2,),
        "independent_composition": (1,),
        "moles": (2,),
        "temperature": (),
        "pressure": (),
    }
    for coordinate, shape in shapes.items():
        volume = getattr(derivatives, f"dmolar_volume_d{coordinate}")
        assert volume.shape == shape, coordinate
        for quantity, values in (
            ("fugacity", properties.fugacities),
            ("fugacity_coefficient", properties.fugacity_coefficients),
        ):
            # df = f d(ln f), with one row for each component.
            derivative = getattr(derivatives, f"d{quantity}_d{coordinate}")
            log_derivative = getattr(derivatives, f"dlog_{quantity}_d{coordinate}")
            assert derivative.shape == log_derivative.shape == (2, *shape), (quantity, coordinate)
            scale = values[:, None] if shape else values
            torch.testing.assert_close(derivative, scale * log_derivative)

        potential = getattr(derivatives, f"dchemical_potential_d{coordinate}")
        reduced = getattr(derivatives, f"dreduced_chemical_potential_d{coordinate}")
        assert potential.shape == reduced.shape == (2, *shape), coordinate
        # At fixed T, d(mu) = RT d(ln f). The temperature derivative
        # needs the additional derivative of RT and is checked separately.
        if coordinate != "temperature":
            log_fugacity = getattr(derivatives, f"dlog_fugacity_d{coordinate}")
            torch.testing.assert_close(potential, rt * log_fugacity)
            torch.testing.assert_close(reduced, potential / rt)


@pytest.fixture
def binary_vapor_state():
    return ChemicalState(
        torch.tensor(320.0, dtype=torch.float64),
        torch.tensor(2.0e6, dtype=torch.float64),
        torch.tensor([0.7, 0.3], dtype=torch.float64),
    )


def test_direct_properties_and_derivatives(binary_model, binary_vapor_state):
    state = binary_vapor_state
    properties = phase_properties(binary_model, state, "vapor")
    assert properties.compressibility_factor > 0.0
    assert properties.molar_volume > 0.0
    assert properties.residual_enthalpy is not None
    assert properties.residual_entropy is not None
    expected_fugacity = state.composition * properties.fugacity_coefficients * state.pressure
    torch.testing.assert_close(properties.fugacities, expected_fugacity)
    torch.testing.assert_close(
        properties.log_fugacities,
        torch.log(properties.fugacities / STANDARD_PRESSURE),
    )
    torch.testing.assert_close(
        properties.chemical_potentials,
        R * state.temperature * properties.log_fugacities,
    )
    torch.testing.assert_close(
        properties.reduced_chemical_potentials,
        properties.chemical_potentials / (R * state.temperature),
    )
    torch.testing.assert_close(
        properties.molar_gibbs_energy,
        torch.dot(state.composition, properties.chemical_potentials),
    )
    pressure_volume = state.pressure * properties.molar_volume
    rt = R * state.temperature
    torch.testing.assert_close(
        properties.molar_helmholtz_energy,
        properties.molar_gibbs_energy - pressure_volume,
    )
    torch.testing.assert_close(
        properties.reduced_gibbs_energy,
        properties.molar_gibbs_energy / rt,
    )
    torch.testing.assert_close(
        properties.reduced_helmholtz_energy,
        properties.molar_helmholtz_energy / rt,
    )
    torch.testing.assert_close(
        properties.reduced_residual_gibbs_energy,
        torch.dot(state.composition, properties.log_fugacity_coefficients),
    )
    torch.testing.assert_close(
        properties.reduced_residual_helmholtz_energy,
        properties.reduced_residual_gibbs_energy
        - pressure_volume / rt
        + 1.0
        + torch.log(pressure_volume / rt),
    )
    torch.testing.assert_close(
        properties.reduced_residual_helmholtz_energy,
        binary_model.residual_helmholtz_rt(
            state.temperature,
            properties.molar_volume,
            state.composition,
        ),
        rtol=2.0e-14,
        atol=2.0e-14,
    )
    no_caloric = phase_properties(binary_model, state, "vapor", caloric=False)
    assert no_caloric.residual_enthalpy is None
    assert no_caloric.residual_entropy is None

    standard = IdealGasPolynomial(
        torch.zeros((2, 4), dtype=torch.float64),
        torch.tensor([100.0, 200.0], dtype=torch.float64),
        torch.zeros(2, dtype=torch.float64),
    )
    referenced = phase_properties(
        binary_model,
        state,
        "vapor",
        standard_state=standard,
    )
    torch.testing.assert_close(
        referenced.chemical_potentials - properties.chemical_potentials,
        torch.tensor([100.0, 200.0], dtype=torch.float64),
    )
    torch.testing.assert_close(
        referenced.reduced_residual_gibbs_energy,
        properties.reduced_residual_gibbs_energy,
    )
    torch.testing.assert_close(
        referenced.reduced_residual_helmholtz_energy,
        properties.reduced_residual_helmholtz_energy,
    )
    derivatives = state_derivatives(
        binary_model,
        state,
        "vapor",
        standard_state=standard,
    )
    _assert_component_jacobians(derivatives, properties, rt)

    dlogx_dmoles = torch.diag(1.0 / state.composition) - torch.ones((2, 2), dtype=torch.float64)
    torch.testing.assert_close(
        derivatives.dlog_fugacity_dmoles,
        derivatives.dlog_fugacity_coefficient_dmoles + dlogx_dmoles,
    )
    torch.testing.assert_close(
        state.composition @ derivatives.dlog_fugacity_coefficient_dmoles,
        torch.zeros(2, dtype=torch.float64),
        atol=3.0e-14,
        rtol=0.0,
    )
    torch.testing.assert_close(
        state.composition @ derivatives.dmolar_volume_dmoles,
        torch.zeros((), dtype=torch.float64),
        atol=2.0e-18,
        rtol=0.0,
    )
    torch.testing.assert_close(
        torch.matmul(
            state.composition,
            derivatives.dchemical_potential_dindependent_composition,
        ),
        torch.zeros(1, dtype=torch.float64),
        atol=2.0e-10,
        rtol=0.0,
    )
    torch.testing.assert_close(
        torch.dot(state.composition, derivatives.dchemical_potential_dpressure),
        referenced.molar_volume,
        rtol=2.0e-10,
        atol=1.0e-12,
    )
    torch.testing.assert_close(
        derivatives.dreduced_chemical_potential_dtemperature,
        derivatives.dchemical_potential_dtemperature / (R * state.temperature)
        - referenced.chemical_potentials / (R * state.temperature.square()),
    )
    torch.testing.assert_close(
        derivatives.dgibbs_dpressure,
        referenced.molar_volume,
        rtol=2.0e-10,
        atol=1.0e-12,
    )


@pytest.mark.parametrize("constructor", (gerg2008, eoscg2021))
def test_multifluid_residual_enthalpy_third_derivative(constructor):
    model = constructor(("carbon_dioxide", "hydrogen"))
    center = torch.tensor([260.0, 4e6, 0.94, 0.06], dtype=DTYPE)
    # Vary T, P and composition on the same dense branch at fixed total moles.
    direction = center.new_tensor([1.0, 1e4, 1e-3, -1e-3])

    def derivative(offset, order):
        step = center.new_tensor(offset, requires_grad=True)
        point = center + step * direction
        state = ChemicalState(point[0], point[1], point[2:])
        properties = phase_properties(model, state, "liquid")
        value = properties.residual_enthalpy
        # Gibbs-Helmholtz at fixed P and x checks the enthalpy itself.
        (dg_dt,) = torch.autograd.grad(
            properties.reduced_residual_gibbs_energy, state.temperature, retain_graph=True
        )
        expected = -model.gas_constant * state.temperature.square() * dg_dt
        torch.testing.assert_close(value, expected, rtol=1e-12, atol=0.0)
        for i in range(order):
            (value,) = torch.autograd.grad(value, step, create_graph=i < order - 1)
        return value

    # Center the second derivative to check the third without differentiating
    # through a separate implicit root a fourth time.
    h = 5e-4
    centered = (derivative(h, 2) - derivative(-h, 2)) / (2 * h)
    torch.testing.assert_close(derivative(0.0, 3), centered, rtol=2e-7, atol=1e-10)


def test_fugacity_and_chemical_potential_derivatives_match_finite_differences(
    binary_model, binary_vapor_state
):
    state = binary_vapor_state
    derivatives = state_derivatives(binary_model, state, "vapor")
    # Evaluate both signs for T, P and x1 in a single batch. Perturbing x1
    # at fixed total requires x2 = 1 - x1 for each of the six states.
    center = torch.stack((state.temperature, state.pressure, state.composition[0]))
    steps = center.new_tensor([1.0e-3, 10.0, 1.0e-5])
    offsets = torch.diag(steps)
    temperature, pressure, x1 = torch.cat((center + offsets, center - offsets)).unbind(-1)
    compositions = torch.stack((x1, 1 - x1), dim=-1)
    states = ChemicalState(temperature, pressure, compositions)
    properties = phase_properties(binary_model, states, "vapor", caloric=False)

    for quantity, values in (
        ("fugacity", properties.fugacities),
        ("log_fugacity", properties.log_fugacities),
        ("chemical_potential", properties.chemical_potentials),
        ("reduced_chemical_potential", properties.reduced_chemical_potentials),
    ):
        upper, lower = values.chunk(2)
        finite_difference = (upper - lower) / (2.0 * steps[:, None])
        analytic = torch.stack(
            (
                getattr(derivatives, f"d{quantity}_dtemperature"),
                getattr(derivatives, f"d{quantity}_dpressure"),
                getattr(derivatives, f"d{quantity}_dindependent_composition")[:, 0],
            )
        )
        torch.testing.assert_close(
            finite_difference,
            analytic,
            rtol=2.0e-7,
            atol=2.0e-8,
            msg=lambda detail, quantity=quantity: f"{quantity}: {detail}",
        )


def test_direct_free_energies_support_batched_states(binary_model):
    pressure = torch.tensor(
        [1.0e6, 3.0e6],
        dtype=torch.float64,
        requires_grad=True,
    )
    state = ChemicalState(
        torch.tensor([300.0, 340.0], dtype=torch.float64),
        pressure,
        torch.tensor([[0.8, 0.2], [0.4, 0.6]], dtype=torch.float64),
    )
    batched = phase_properties(binary_model, state, "vapor", caloric=False)
    assert batched.molar_gibbs_energy.shape == (2,)
    assert batched.molar_helmholtz_energy.shape == (2,)
    assert batched.reduced_gibbs_energy.shape == (2,)
    assert batched.reduced_helmholtz_energy.shape == (2,)
    assert batched.fugacities.shape == (2, 2)
    assert batched.log_fugacities.shape == (2, 2)
    assert batched.reduced_chemical_potentials.shape == (2, 2)

    for index in range(2):
        scalar = phase_properties(
            binary_model,
            ChemicalState(
                state.temperature[index],
                state.pressure[index],
                state.composition[index],
            ),
            "vapor",
            caloric=False,
        )
        for quantity in (
            "molar_gibbs_energy",
            "molar_helmholtz_energy",
            "reduced_gibbs_energy",
            "reduced_helmholtz_energy",
            "fugacities",
            "log_fugacities",
            "reduced_chemical_potentials",
        ):
            torch.testing.assert_close(getattr(batched, quantity)[index], getattr(scalar, quantity))
    batched.molar_helmholtz_energy.sum().backward()
    assert pressure.grad is not None
    assert torch.isfinite(pressure.grad).all()


def test_state_derivative_shape_errors(binary_model):
    with pytest.raises(ValueError, match="scalar T-P"):
        state_derivatives(
            binary_model,
            ChemicalState(
                torch.tensor([300.0]),
                torch.tensor([1.0e5]),
                torch.tensor([0.5, 0.5]),
            ),
        )
    with pytest.raises(ValueError, match="composition vector"):
        state_derivatives(
            binary_model,
            ChemicalState(
                torch.tensor(300.0),
                torch.tensor(1.0e5),
                torch.tensor([[0.5, 0.5]]),
            ),
        )
    with pytest.raises(ValueError, match="strictly positive"):
        state_derivatives(
            binary_model,
            ChemicalState(
                torch.tensor(300.0),
                torch.tensor(1.0e5),
                torch.tensor([1.0, 0.0]),
            ),
        )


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


def test_broadcast_composition_gives_separate_chemical_potentials(binary_components):
    from torch_flash.activity import Wilson
    from torch_flash.eos import PR78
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


def test_external_model_keeps_public_methods_and_one_fugacity_evaluation():
    native = peng_robinson_1978(component_set(("methane", "n_butane")))
    external = Mock(spec_set=StateModel, wraps=native)
    amounts = torch.tensor([0.4, 0.6], dtype=torch.float64, requires_grad=True)
    state = ChemicalState(amounts.new_tensor(270.0), amounts.new_tensor(1.5e6), amounts)
    actual = phase_properties(external, state, "liquid")
    external.select_z.assert_called_once()
    external.molar_volume.assert_called_once()
    external.log_fugacity_coefficients.assert_called_once()
    expected = phase_properties(native, state, "liquid")
    torch.testing.assert_close(actual.log_fugacities, expected.log_fugacities)
    torch.testing.assert_close(
        torch.autograd.grad(actual.residual_enthalpy, amounts, retain_graph=True),
        torch.autograd.grad(expected.residual_enthalpy, amounts),
        rtol=1e-12,
        atol=1e-12,
    )
