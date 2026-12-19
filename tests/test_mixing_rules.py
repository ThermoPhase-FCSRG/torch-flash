"""Quadratic and Huron-Vidal mixing rules and their use in cubic equations of state."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from torch_flash import (
    ChemicalState,
    activity_model,
    binary_vle_point,
    component_set,
    peng_robinson_1978,
    soave_redlich_kwong,
    two_phase_flash,
)
from torch_flash.activity import HuronVidalNRTL, Wilson
from torch_flash.components import ComponentSet
from torch_flash.constants import R
from torch_flash.eos.cubic import SRK, CubicEOS, peng_robinson_1976
from torch_flash.mixing import (
    HuronVidalMixing,
    QuadraticMixing,
    TemperatureDependentQuadraticMixing,
)

DATA = Path(__file__).parent / "data"


def test_quadratic_mixing_and_trainable_symmetry():
    kij = torch.tensor([[0.0, 0.1], [0.1, 0.0]], dtype=torch.float64)
    rule = QuadraticMixing(kij, trainable=True)
    with torch.no_grad():
        rule.raw_kij[0, 1] = 0.2
    torch.testing.assert_close(
        rule.kij,
        kij.new_tensor([[0.0, 0.15], [0.15, 0.0]]),
    )
    a = torch.tensor([1.0, 4.0], dtype=torch.float64)
    b = torch.tensor([0.1, 0.2], dtype=torch.float64)
    x = torch.tensor([0.25, 0.75], dtype=torch.float64)
    am, bm = rule(torch.tensor(300.0), x, a, b)
    torch.testing.assert_close(bm, torch.tensor(0.175, dtype=torch.float64))
    torch.testing.assert_close(am, torch.einsum("i,ij,j", x, rule.cross_a(a), x))
    with pytest.raises(ValueError, match="square"):
        QuadraticMixing(torch.zeros(2))
    with pytest.raises(ValueError, match="symmetric"):
        QuadraticMixing(torch.tensor([[0.0, 1.0], [0.0, 0.0]]))


def test_temperature_dependent_quadratic_mixing_validation_and_cross_parameters():
    matrix = torch.tensor([[0.0, 0.1], [0.1, 0.0]], dtype=torch.float64)
    slope = torch.tensor([[0.0, 30.0], [30.0, 0.0]], dtype=torch.float64)
    rule = TemperatureDependentQuadraticMixing(matrix, slope)
    temperature = torch.tensor(300.0, dtype=torch.float64)
    pure_a = torch.tensor([1.0, 4.0], dtype=torch.float64)
    torch.testing.assert_close(
        rule.cross_a(temperature, pure_a),
        torch.sqrt(pure_a[:, None] * pure_a[None, :]) * (1.0 - rule.kij(temperature)),
    )

    with pytest.raises(ValueError, match="square"):
        TemperatureDependentQuadraticMixing(torch.zeros(2), torch.zeros(2))
    with pytest.raises(ValueError, match="equal shapes"):
        TemperatureDependentQuadraticMixing(matrix, torch.zeros((3, 3)))
    with pytest.raises(ValueError, match="symmetric"):
        TemperatureDependentQuadraticMixing(
            torch.tensor([[0.0, 1.0], [0.0, 0.0]]),
            torch.zeros((2, 2)),
        )


def test_huron_vidal_reduces_to_pure_weighted_alpha():
    activity = Wilson(
        torch.zeros((2, 2), dtype=torch.float64),
        torch.ones(2, dtype=torch.float64),
    )
    rule = HuronVidalMixing(
        activity,
        delta1=1.0 + 2.0**0.5,
        delta2=1.0 - 2.0**0.5,
    )
    temperature = torch.tensor(300.0, dtype=torch.float64)
    x = torch.tensor([0.3, 0.7], dtype=torch.float64)
    a = torch.tensor([1.0, 2.0], dtype=torch.float64)
    b = torch.tensor([0.1, 0.2], dtype=torch.float64)
    am, bm = rule(temperature, x, a, b)
    expected = bm * R * temperature * torch.sum(x * a / (b * R * temperature))
    torch.testing.assert_close(am, expected)
    with pytest.raises(ValueError, match="distinct"):
        HuronVidalMixing(activity, delta1=1.0, delta2=1.0)


def test_huron_vidal_cubic_integration_and_factory_validation(binary_components):
    activity = Wilson(
        torch.zeros((2, 2), dtype=torch.float64),
        torch.ones(2, dtype=torch.float64),
        trainable=True,
    )
    rule = HuronVidalMixing(
        activity,
        delta1=1.0 + 2.0**0.5,
        delta2=1.0 - 2.0**0.5,
    )
    model = peng_robinson_1978(
        binary_components,
        mixing=rule,
        volume_translation=torch.tensor([1.0e-7, 2.0e-7], dtype=torch.float64),
    )
    temperature = torch.tensor(300.0, dtype=torch.float64)
    pressure = torch.tensor(1.0e6, dtype=torch.float64)
    composition = torch.tensor([0.4, 0.6], dtype=torch.float64)
    assert torch.isfinite(model.log_fugacity_coefficients(temperature, pressure, composition)).all()
    model.log_fugacity_coefficients(temperature, pressure, composition).sum().backward()
    assert activity.interaction.grad is not None
    with pytest.raises(ValueError, match="mutually exclusive"):
        peng_robinson_1978(
            binary_components,
            kij=torch.zeros((2, 2), dtype=torch.float64),
            mixing=rule,
        )


def test_huron_vidal_batched_fugacity_matches_scalar_evaluation():
    matrix = torch.zeros((2, 2), dtype=torch.float64)
    activity = HuronVidalNRTL(
        matrix,
        torch.tensor([[0.0, -0.4], [0.7, 0.0]], dtype=torch.float64),
        torch.tensor([[0.0, 0.3], [0.3, 0.0]], dtype=torch.float64),
        torch.tensor([7.0e-5, 3.0e-5], dtype=torch.float64),
        trainable=True,
    )
    rule = HuronVidalMixing(
        activity,
        delta1=SRK.delta1,
        delta2=SRK.delta2,
    )
    model = soave_redlich_kwong(
        component_set(("water", "propane")),
        mixing=rule,
    )
    temperatures = torch.tensor([340.0, 390.0], dtype=torch.float64)
    pressures = torch.tensor([2.0e6, 5.0e6], dtype=torch.float64)
    compositions = torch.tensor(
        [[0.98, 0.02], [0.85, 0.15]],
        dtype=torch.float64,
    )

    batched = model.log_fugacity_coefficients(
        temperatures,
        pressures,
        compositions,
        "liquid",
    )
    scalar = torch.stack(
        [
            model.log_fugacity_coefficients(
                temperatures[index],
                pressures[index],
                compositions[index],
                "liquid",
            )
            for index in range(len(temperatures))
        ]
    )

    torch.testing.assert_close(batched, scalar)
    batched.sum().backward()
    assert activity.temperature_coefficient.grad is not None


@pytest.fixture(scope="module")
def jaubert_n_butane_water_hv():
    system = ("n_butane", "water")
    components = component_set(system)
    activity = activity_model(
        "activity.hv-nrtl-jaubert-2020-n-butane-water",
        system,
    )
    return soave_redlich_kwong(
        components,
        mixing=HuronVidalMixing(
            activity,
            delta1=SRK.delta1,
            delta2=SRK.delta2,
        ),
    )


def test_huron_vidal_homogeneous_states_match_thermopack_2_2_3(jaubert_n_butane_water_hv):
    """Verify both cubic roots across the complete frozen 24-state grid."""
    model = jaubert_n_butane_water_hv
    path = Path(__file__).parent / "data" / "thermopack_2_2_3_srk_hv_n_butane_water_states.csv"
    with path.open(newline="") as stream:
        rows = tuple(csv.DictReader(stream))
    assert len(rows) == 24
    for phase in ("liquid", "vapor"):
        selected = tuple(row for row in rows if row["phase"] == phase)
        temperature = torch.tensor(
            [float(row["temperature_K"]) for row in selected],
            dtype=torch.float64,
        )
        pressure = torch.tensor(
            [float(row["pressure_Pa"]) for row in selected],
            dtype=torch.float64,
        )
        first = torch.tensor(
            [float(row["x1"]) for row in selected],
            dtype=torch.float64,
        )
        composition = torch.stack((first, 1.0 - first), dim=-1)
        reference_volume = torch.tensor(
            [float(row["molar_volume_m3_mol"]) for row in selected],
            dtype=torch.float64,
        )
        reference_log_phi = torch.tensor(
            [[float(row["lnphi_1"]), float(row["lnphi_2"])] for row in selected],
            dtype=torch.float64,
        )

        torch.testing.assert_close(
            model.molar_volume(temperature, pressure, composition, phase),
            reference_volume,
            rtol=5.0e-8,
            atol=1.0e-12,
        )
        torch.testing.assert_close(
            model.log_fugacity_coefficients(
                temperature,
                pressure,
                composition,
                phase,
            ),
            reference_log_phi,
            rtol=1.0e-6,
            atol=5.0e-8,
        )


def test_huron_vidal_fixed_tp_branches_match_all_thermopack_states(jaubert_n_butane_water_hv):
    """Verify all 70 positive Jaubert states, including both held-out isotherms."""
    model = jaubert_n_butane_water_hv
    path = Path(__file__).parent / "data" / "thermopack_2_2_3_srk_hv_n_butane_water_flash.csv"
    with path.open(newline="") as stream:
        rows = tuple(csv.DictReader(stream))
    assert len(rows) == 70
    liquid_errors = []
    vapor_errors = []
    for row in rows:
        reference_liquid = float(row["liquid_x1"])
        reference_vapor = float(row["vapor_y1"])
        point = binary_vle_point(
            model,
            torch.tensor(float(row["temperature_K"]), dtype=torch.float64),
            torch.tensor(float(row["pressure_Pa"]), dtype=torch.float64),
            torch.tensor(
                [reference_liquid, 1.0 - reference_liquid],
                dtype=torch.float64,
            ),
            torch.tensor(
                [reference_vapor, 1.0 - reference_vapor],
                dtype=torch.float64,
            ),
        )
        assert point.converged
        liquid_errors.append(abs(float(point.liquid_composition[0]) - reference_liquid))
        vapor_errors.append(abs(float(point.vapor_composition[0]) - reference_vapor))

    assert max(liquid_errors) < 2.0e-8
    assert max(vapor_errors) < 4.0e-8


@pytest.mark.serial
def test_huron_vidal_full_pedersen_table_against_reference_data(
    not_cleared_data: Path,
    pedersen_propane_water_hv,
):
    """Validate all 14 Pedersen states, not selected single-point examples."""
    model = pedersen_propane_water_hv
    path = not_cleared_data / "pedersen_2024_hv_propane_water.csv"
    with path.open(newline="") as stream:
        rows = tuple(csv.DictReader(stream))
    assert len(rows) == 14
    predicted: list[Tensor] = []
    reference: list[Tensor] = []
    experimental: list[Tensor] = []
    for row in rows:
        temperature = torch.tensor(float(row["temperature_K"]), dtype=torch.float64)
        pressure = torch.tensor(float(row["pressure_bar"]) * 1.0e5, dtype=torch.float64)
        x_propane = float(row["x_propane_water_experimental"])
        y_water = float(row["x_water_propane_experimental"])
        initial_k = torch.tensor(
            [
                y_water / (1.0 - x_propane),
                (1.0 - y_water) / x_propane,
            ],
            dtype=torch.float64,
        )
        result = two_phase_flash(
            model,
            ChemicalState(
                temperature,
                pressure,
                torch.tensor([0.5, 0.5], dtype=torch.float64),
            ),
            initial_k_values=initial_k,
            check_stability=False,
            raise_on_failure=True,
        )
        assert result.converged
        predicted.append(
            torch.stack(
                (
                    result.phases[0].composition[1],
                    result.phases[1].composition[0],
                )
            )
        )
        reference.append(
            torch.tensor(
                [
                    float(row["x_propane_water_thermopack"]),
                    float(row["x_water_propane_thermopack"]),
                ],
                dtype=torch.float64,
            )
        )
        experimental.append(
            torch.tensor(
                [x_propane, y_water],
                dtype=torch.float64,
            )
        )
    # The small residual difference comes from independently stored pure-fluid
    # constants; the complete composition trends agree within 0.4%.
    predicted_tensor = torch.stack(predicted)
    torch.testing.assert_close(
        predicted_tensor,
        torch.stack(reference),
        rtol=4.0e-3,
        atol=2.0e-10,
    )
    # These deliberately loose experimental limits document, rather than hide,
    # the known weakness of this classic-alpha parameterization for the dilute
    # propane-in-water branch.
    experimental_aard = 100.0 * (
        (predicted_tensor - torch.stack(experimental)) / torch.stack(experimental)
    ).abs().mean(dim=0)
    assert experimental_aard[0] < 50.0
    assert experimental_aard[1] < 8.5


def test_factorized_mixing_matches_dense_higher_derivatives():
    names = ("methane", "ethane", "n_butane", "n_pentane")
    composition = torch.tensor(
        [[[0.4, 0.1, 0.2, 0.3]], [[0.3, 0.4, 0.1, 0.2]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    temperature = composition.new_tensor([270.0, 320.0, 380.0], requires_grad=True)
    interactions = torch.arange(16, dtype=temperature.dtype).reshape(4, 4) / 500
    model = peng_robinson_1978(
        component_set(names), kij=interactions + interactions.T, trainable=True
    )
    attraction, _ = model.mixture_parameters(temperature, composition)
    pure, _ = model.pure_parameters(temperature)
    cross = model.mixing.cross_a(pure)
    x = composition / composition.sum(-1, keepdim=True)
    dense = torch.einsum("...i,...ij,...j->...", x, cross, x)
    assert attraction.shape == (2, 3)
    torch.testing.assert_close(attraction, dense, rtol=2e-15, atol=0)
    inputs = (temperature, composition, model.mixing.raw_kij)
    direct = torch.autograd.grad(dense.sum(), inputs, create_graph=True)
    factored = torch.autograd.grad(attraction.sum(), inputs, create_graph=True)
    torch.testing.assert_close(factored, direct, rtol=1e-13, atol=1e-15)
    torch.testing.assert_close(
        torch.autograd.grad(factored[0].sum(), inputs),
        torch.autograd.grad(direct[0].sum(), inputs),
        rtol=1e-13,
        atol=1e-16,
    )


def test_quadratic_mixing_accepts_lower_precision_interactions(binary_components, two_phase_state):
    kij = torch.tensor([[0.0, 0.03], [0.03, 0.0]], dtype=torch.float32)
    model = peng_robinson_1978(binary_components, kij=kij)
    temperature = two_phase_state.temperature
    composition = two_phase_state.composition
    attraction, _ = model.mixture_parameters(temperature, composition)
    pure_a, _ = model.pure_parameters(temperature)
    dense = composition @ model.mixing.cross_a(pure_a) @ composition
    torch.testing.assert_close(attraction, dense, rtol=1e-15, atol=0)


def test_temperature_dependent_mixing_binary_terms_and_slope():
    temperature = torch.tensor([270.0, 331.0], dtype=torch.float64, requires_grad=True)
    off_diagonal = temperature.new_tensor([[0.0, 1.0], [1.0, 0.0]])
    mixing = TemperatureDependentQuadraticMixing(
        0.015 * off_diagonal, 4.0 * off_diagonal, lij=0.02 * off_diagonal
    )
    amounts = temperature.new_tensor([[1.0, 3.0], [3.0, 2.0]])
    pure_a = temperature.new_tensor([1.0, 4.0])
    pure_b = temperature.new_tensor([1.0e-5, 3.0e-5])
    attraction, covolume = mixing(temperature, amounts, pure_a, pure_b)

    # Binary expansion with fixed pure parameters isolates dk12/dT.
    x1 = temperature.new_tensor([0.25, 0.6])
    x2 = 1.0 - x1
    k12 = 0.015 + 4.0 / temperature
    expected_a = x1**2 + 4.0 * x2**2 + 4.0 * x1 * x2 * (1 - k12)
    expected_b = 1e-5 * (x1**2 + 3.0 * x2**2 + 4.0 * x1 * x2 * 0.98)
    torch.testing.assert_close(attraction, expected_a, rtol=1e-15, atol=0)
    torch.testing.assert_close(covolume, expected_b, rtol=1e-15, atol=0)
    (slope,) = torch.autograd.grad(attraction.sum(), temperature)
    torch.testing.assert_close(slope, 16.0 * x1 * x2 / temperature**2, rtol=1e-15, atol=0)


def test_quadratic_mixing_honors_custom_cross_term(binary_components, two_phase_state):
    class CustomMixing(QuadraticMixing):
        def cross_a(self, pure_a):
            return 1.2 * super().cross_a(pure_a)

    model = peng_robinson_1978(
        binary_components, mixing=CustomMixing(torch.zeros((2, 2), dtype=torch.float64))
    )
    temperature = two_phase_state.temperature
    composition = two_phase_state.composition
    base = peng_robinson_1978(binary_components)
    attraction, covolume = base.mixture_parameters(temperature, composition)
    custom, _ = model.mixture_parameters(temperature, composition)
    torch.testing.assert_close(custom, 1.2 * attraction, rtol=1e-15, atol=0)
    volume = temperature.new_tensor(0.001)
    difference = base.pressure(temperature, volume, composition) - model.pressure(
        temperature, volume, composition
    )
    expected = 0.2 * attraction / (volume**2 + 2 * covolume * volume - covolume**2)
    torch.testing.assert_close(difference, expected, rtol=1e-14, atol=0)


def _thermopack_components(row: dict[str, str]) -> ComponentSet:
    return ComponentSet(
        ("methane", "n_decane"),
        torch.tensor(
            [
                float(row["critical_temperature_1_K"]),
                float(row["critical_temperature_2_K"]),
            ],
            dtype=torch.float64,
        ),
        torch.tensor(
            [
                float(row["critical_pressure_1_Pa"]),
                float(row["critical_pressure_2_Pa"]),
            ],
            dtype=torch.float64,
        ),
        torch.tensor(
            [float(row["acentric_factor_1"]), float(row["acentric_factor_2"])],
            dtype=torch.float64,
        ),
        torch.tensor(
            [
                float(row["molar_mass_1_kg_mol"]),
                float(row["molar_mass_2_kg_mol"]),
            ],
            dtype=torch.float64,
        ),
    )


def test_covolume_matrix_mixing_and_zero_interaction_limit():
    kij = torch.tensor([[0.0, 0.04], [0.04, 0.0]], dtype=torch.float64)
    lij = torch.tensor([[0.0, 0.10], [0.10, 0.0]], dtype=torch.float64)
    pure_a = torch.tensor([1.0, 4.0], dtype=torch.float64)
    pure_b = torch.tensor([0.1, 0.3], dtype=torch.float64)
    composition = torch.tensor([0.25, 0.75], dtype=torch.float64)
    rule = QuadraticMixing(kij, lij)
    expected_bij = torch.tensor([[0.1, 0.18], [0.18, 0.3]], dtype=torch.float64)
    torch.testing.assert_close(rule.cross_b(pure_b), expected_bij)
    _, bm = rule(torch.tensor(300.0), composition, pure_a, pure_b)
    torch.testing.assert_close(
        bm,
        torch.einsum("i,ij,j", composition, expected_bij, composition),
    )

    linear_rule = QuadraticMixing(kij)
    _, linear_bm = linear_rule(torch.tensor(300.0), composition, pure_a, pure_b)
    torch.testing.assert_close(linear_bm, torch.dot(composition, pure_b))


def test_partial_molar_covolume_matches_extensive_autodiff():
    rule = QuadraticMixing(
        torch.zeros((3, 3), dtype=torch.float64),
        torch.tensor(
            [[0.0, 0.10, -0.03], [0.10, 0.0, 0.04], [-0.03, 0.04, 0.0]],
            dtype=torch.float64,
        ),
    )
    pure_a = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    pure_b = torch.tensor([0.08, 0.12, 0.25], dtype=torch.float64)
    moles = torch.tensor([0.2, 0.7, 0.4], dtype=torch.float64)

    def extensive_b(current_moles: Tensor) -> Tensor:
        total = current_moles.sum()
        _, bm = rule(
            torch.tensor(320.0),
            current_moles / total,
            pure_a,
            pure_b,
        )
        return total * bm

    torch.testing.assert_close(
        rule.partial_b(moles / moles.sum(), pure_b),
        torch.func.grad(extensive_b)(moles),
        rtol=2.0e-15,
        atol=2.0e-15,
    )


def test_covolume_closed_form_fugacity_matches_helmholtz_autodiff(binary_components):
    kij = torch.tensor([[0.0, 0.05], [0.05, 0.0]], dtype=torch.float64)
    lij = torch.tensor([[0.0, 0.08], [0.08, 0.0]], dtype=torch.float64)
    model = peng_robinson_1978(binary_components, kij=kij, lij=lij)
    temperature = torch.tensor(310.0, dtype=torch.float64)
    pressure = torch.tensor(8.0e6, dtype=torch.float64)
    composition = torch.tensor([0.65, 0.35], dtype=torch.float64)
    volume = model.molar_volume(temperature, pressure, composition, "liquid")
    z_factor = pressure * volume / (R * temperature)

    residual_mu_rt = torch.func.grad(
        lambda moles: model.residual_helmholtz_rt(
            temperature,
            volume,
            moles,
        )
    )(composition)
    autodiff_log_phi = residual_mu_rt - torch.log(z_factor)
    closed_form = model.log_fugacity_coefficients(
        temperature,
        pressure,
        composition,
        "liquid",
    )
    torch.testing.assert_close(closed_form, autodiff_log_phi, rtol=2.0e-13, atol=2.0e-13)


def test_covolume_interaction_is_independently_trainable(binary_components):
    zeros = torch.zeros((2, 2), dtype=torch.float64)
    model = peng_robinson_1978(
        binary_components,
        kij=zeros,
        trainable_lij=True,
    )
    assert isinstance(model.mixing.raw_kij, Tensor)
    assert not isinstance(model.mixing.raw_kij, nn.Parameter)
    assert isinstance(model.mixing.raw_lij, nn.Parameter)
    loss = model.select_z(
        torch.tensor(300.0, dtype=torch.float64),
        torch.tensor(8.0e6, dtype=torch.float64),
        torch.tensor([0.6, 0.4], dtype=torch.float64),
        "liquid",
    )
    loss.backward()
    assert model.mixing.raw_lij.grad is not None
    assert torch.isfinite(model.mixing.raw_lij.grad).all()
    assert model.mixing.raw_lij.grad[0, 1] != 0.0


def test_covolume_validation_and_temperature_dependent_rule():
    zeros = torch.zeros((2, 2), dtype=torch.float64)
    asymmetric = torch.tensor([[0.0, 0.1], [0.0, 0.0]], dtype=torch.float64)
    with pytest.raises(ValueError, match="same square shape"):
        QuadraticMixing(zeros, torch.zeros((3, 3)))
    with pytest.raises(ValueError, match="finite"):
        QuadraticMixing(torch.tensor([[0.0, torch.inf], [torch.inf, 0.0]]))
    with pytest.raises(ValueError, match="finite"):
        QuadraticMixing(zeros, torch.tensor([[0.0, torch.inf], [torch.inf, 0.0]]))
    with pytest.raises(ValueError, match="symmetric"):
        QuadraticMixing(zeros, asymmetric)
    with pytest.raises(ValueError, match="same square shape"):
        TemperatureDependentQuadraticMixing(zeros, zeros, torch.zeros((3, 3)))
    with pytest.raises(ValueError, match="must be finite"):
        TemperatureDependentQuadraticMixing(
            zeros,
            torch.tensor([[0.0, torch.inf], [torch.inf, 0.0]]),
        )
    with pytest.raises(ValueError, match="finite"):
        TemperatureDependentQuadraticMixing(
            zeros,
            zeros,
            torch.tensor([[0.0, torch.inf], [torch.inf, 0.0]]),
        )
    with pytest.raises(ValueError, match="symmetric"):
        TemperatureDependentQuadraticMixing(zeros, zeros, asymmetric)

    rule = TemperatureDependentQuadraticMixing(
        zeros,
        zeros,
        torch.tensor([[0.0, 0.08], [0.08, 0.0]], dtype=torch.float64),
    )
    pure_b = torch.tensor([0.1, 0.2], dtype=torch.float64)
    torch.testing.assert_close(
        rule.cross_b(pure_b),
        torch.tensor([[0.1, 0.138], [0.138, 0.2]], dtype=torch.float64),
    )


def test_covolume_supported_by_all_cubic_factories(binary_components, subtests):
    lij = torch.tensor([[0.0, 0.07], [0.07, 0.0]], dtype=torch.float64)
    temperature = lij.new_tensor(320.0)
    composition = lij.new_tensor([0.4, 0.6])
    for factory in (soave_redlich_kwong, peng_robinson_1976, peng_robinson_1978):
        with subtests.test(model=factory.__name__):
            model = factory(binary_components, lij=lij)
            _, pure_b = model.pure_parameters(temperature)
            _, mixed_b = model.mixture_parameters(temperature, composition)
            assert mixed_b < torch.dot(composition, pure_b)


def test_pr78_covolume_matches_frozen_thermopack_223_baseline(num_regression):
    maximum_volume_error = 0.0
    maximum_logphi_error = 0.0
    calculated_volumes = []
    calculated_logphi_1 = []
    calculated_logphi_2 = []
    with (DATA / "thermopack_pr78_covolume.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        kij = torch.tensor(
            [[0.0, float(row["k12"])], [float(row["k12"]), 0.0]],
            dtype=torch.float64,
        )
        lij = torch.tensor(
            [[0.0, float(row["l12"])], [float(row["l12"]), 0.0]],
            dtype=torch.float64,
        )
        model = peng_robinson_1978(_thermopack_components(row), kij=kij, lij=lij)
        temperature = torch.tensor(float(row["temperature_K"]), dtype=torch.float64)
        pressure = torch.tensor(float(row["pressure_Pa"]), dtype=torch.float64)
        composition = torch.tensor(
            [float(row["x1"]), 1.0 - float(row["x1"])],
            dtype=torch.float64,
        )
        phase = row["phase"]
        volume = model.molar_volume(temperature, pressure, composition, phase)
        log_phi = model.log_fugacity_coefficients(
            temperature,
            pressure,
            composition,
            phase,
        )
        calculated_volumes.append(float(volume))
        calculated_logphi_1.append(float(log_phi[0]))
        calculated_logphi_2.append(float(log_phi[1]))
        maximum_volume_error = max(
            maximum_volume_error,
            abs(float(volume) - float(row["molar_volume_m3_mol"])),
        )
        maximum_logphi_error = max(
            maximum_logphi_error,
            abs(float(log_phi[0]) - float(row["lnphi_1"])),
            abs(float(log_phi[1]) - float(row["lnphi_2"])),
        )
    assert maximum_volume_error < 3.0e-19
    assert maximum_logphi_error < 3.0e-14
    num_regression.check(
        {
            "molar_volume_m3_mol": np.asarray(calculated_volumes),
            "lnphi_1": np.asarray(calculated_logphi_1),
            "lnphi_2": np.asarray(calculated_logphi_2),
        },
        basename="thermopack_pr78_covolume_outputs",
        default_tolerance={"rtol": 1.0e-8, "atol": 0.0},
    )


def test_fitted_covolume_improves_unseen_methane_decane_density_states(
    not_cleared_data: Path,
):
    with (not_cleared_data / "segovia_2017_methane_n_decane_density.csv").open() as stream:
        rows = [
            row
            for row in csv.DictReader(stream)
            if row["series"] == "323_K_isotherm" and float(row["x_methane"]) > 0.0
        ]
    components = ComponentSet(
        ("methane", "n_decane"),
        torch.tensor([190.56, 617.70], dtype=torch.float64),
        torch.tensor([4.599e6, 2.110e6], dtype=torch.float64),
        torch.tensor([0.0115, 0.4923], dtype=torch.float64),
        torch.tensor([16.04246e-3, 142.28168e-3], dtype=torch.float64),
    )
    kij = torch.tensor([[0.0, 0.0409], [0.0409, 0.0]], dtype=torch.float64)
    fitted_l12 = 0.047567430964013162
    lij = torch.tensor([[0.0, fitted_l12], [fitted_l12, 0.0]], dtype=torch.float64)
    conventional = peng_robinson_1978(components, kij=kij)
    fitted = peng_robinson_1978(components, kij=kij, lij=lij)
    temperature = torch.tensor([float(row["T_K"]) for row in rows], dtype=torch.float64)
    pressure = torch.tensor(
        [float(row["P_MPa"]) * 1.0e6 for row in rows],
        dtype=torch.float64,
    )
    x1 = torch.tensor([float(row["x_methane"]) for row in rows], dtype=torch.float64)
    composition = torch.stack((x1, 1.0 - x1), dim=-1)
    observed = torch.tensor(
        [float(row["density_g_cm3"]) for row in rows],
        dtype=torch.float64,
    )
    molar_mass = torch.sum(composition * components.molar_mass, dim=-1)

    def mean_absolute_relative_error(model: CubicEOS) -> Tensor:
        volume = model.molar_volume(temperature, pressure, composition, "liquid")
        density = molar_mass / volume / 1000.0
        return torch.mean(torch.abs(density / observed - 1.0)) * 100.0

    conventional_error = mean_absolute_relative_error(conventional)
    fitted_error = mean_absolute_relative_error(fitted)
    assert len(rows) == 33
    assert conventional_error > 4.0
    assert fitted_error < 3.2
    assert conventional_error - fitted_error > 1.0
