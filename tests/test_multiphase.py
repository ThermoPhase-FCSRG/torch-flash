"""Multiphase flash, initialization and material-balance diagnostics."""

from __future__ import annotations

import warnings

import pytest
import torch

import torch_flash.flash.multiphase as multiphase_module
from torch_flash import (
    ChemicalState,
    component_set,
    multiphase_flash,
    multiphase_trust_region_flash,
    peng_robinson_1978,
    predictive_peng_robinson_1978,
)
from torch_flash.components import ComponentSet
from torch_flash.exceptions import ConvergenceWarning, ExperimentalModelWarning
from torch_flash.flash.multiphase import _default_multiphase_k, solve_generalized_rachford_rice


@pytest.fixture
def fixed_k_state():
    return ChemicalState(
        torch.tensor(300.0, dtype=torch.float64),
        torch.tensor(1.0e5, dtype=torch.float64),
        torch.tensor([0.4, 0.6], dtype=torch.float64),
    )


def test_multiphase_flash_fixed_phase_count_and_warnings(fixed_k_model, fixed_k_state):
    model, state = fixed_k_model, fixed_k_state
    with pytest.warns(ExperimentalModelWarning):
        result = multiphase_flash(
            model,
            state,
            initial_k_values=torch.tensor([[2.0, 0.5]], dtype=torch.float64),
        )
    assert result.converged
    assert result.nphases == 2

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        failed = multiphase_flash(
            model,
            state,
            initial_k_values=torch.tensor([[1.1, 0.9]], dtype=torch.float64),
            max_iterations=1,
        )
    assert not failed.converged
    assert any(item.category is ExperimentalModelWarning for item in caught)
    assert any(item.category is ConvergenceWarning for item in caught)
    with pytest.raises(ValueError, match="composition vector"):
        multiphase_flash(
            model,
            ChemicalState(
                torch.tensor(300.0),
                torch.tensor(1.0e5),
                torch.tensor([[0.5, 0.5]]),
            ),
        )


def test_default_multiphase_initialization_water_branch():
    model = peng_robinson_1978(component_set(("methane", "water")))
    state = ChemicalState(
        torch.tensor(350.0, dtype=torch.float64),
        torch.tensor(1.0e6, dtype=torch.float64),
        torch.tensor([0.8, 0.2], dtype=torch.float64),
    )
    values = _default_multiphase_k(model, state)
    assert values.shape == (2, 2)
    assert values[1, 1] == 1.0e5
    hydrocarbon = peng_robinson_1978(component_set(("methane", "n_butane")))
    reciprocal = _default_multiphase_k(
        hydrocarbon,
        ChemicalState(
            torch.tensor(300.0, dtype=torch.float64),
            torch.tensor(1.0e6, dtype=torch.float64),
            torch.tensor([0.8, 0.2], dtype=torch.float64),
        ),
    )
    torch.testing.assert_close(reciprocal[1], reciprocal[0].reciprocal())


def test_multiphase_late_iteration_damping(fixed_k_model, fixed_k_state):
    model, state = fixed_k_model, fixed_k_state
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = multiphase_flash(
            model,
            state,
            initial_k_values=torch.tensor([[3.0, 0.4]], dtype=torch.float64),
            tolerance=0.0,
            max_iterations=21,
        )
    assert result.iterations == 21


@pytest.mark.parametrize("solver", [multiphase_flash, multiphase_trust_region_flash])
def test_multiphase_fixed_tp_reuse(binary_components, monkeypatch, solver, num_regression):
    model = predictive_peng_robinson_1978(binary_components, trainable=True)
    temperature = torch.tensor(270.0, dtype=torch.float64, requires_grad=True)
    pressure = temperature.new_tensor(3.0e6, requires_grad=True)
    feed = temperature.new_tensor([0.5, 0.5], requires_grad=True)
    initial_k = temperature.new_tensor([[4.0, 0.07]])
    cross_a = model.mixing.cross_a
    calls = 0

    def counted(*args):
        nonlocal calls
        calls += 1
        return cross_a(*args)

    def solve():
        state = ChemicalState(temperature, pressure, feed)
        with pytest.warns(ExperimentalModelWarning):
            result = solver(model, state, initial_k_values=initial_k)
        assert result.converged and result.iterations > 1 and result.residual_norm <= 1e-8
        compositions = torch.stack([phase.composition for phase in result.phases])
        fractions = result.phase_fractions
        assert bool((fractions > 0).all()) and not torch.allclose(*compositions)
        torch.testing.assert_close(fractions @ compositions, feed, rtol=0, atol=2e-12)
        inputs = (temperature, pressure, feed, *model.parameters())
        first = torch.autograd.grad(fractions[1], inputs, create_graph=True)
        second = torch.autograd.grad(first[0], inputs)
        return (fractions, compositions, result.residual_norm), first, second

    monkeypatch.setattr(model.mixing, "cross_a", counted)
    actual = solve()
    # One pair matrix for the solve and at most two per final phase
    # report (fugacity and the volume-to-covolume ratio).
    fractions, compositions, _ = actual[0]
    assert 1 <= calls <= 1 + 2 * len(fractions)
    monkeypatch.setattr(model, "log_fugacity_coefficients", model.log_fugacity_coefficients)
    separate = solve()
    torch.testing.assert_close(actual[0], separate[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[1:], separate[1:], rtol=1e-11, atol=2e-13)
    num_regression.check(
        {
            "phase_fraction": fractions.detach().numpy(),
            "methane": compositions[:, 0].detach().numpy(),
            "n_butane": compositions[:, 1].detach().numpy(),
        },
        default_tolerance={"rtol": 1e-10, "atol": 0.0},
    )


@pytest.mark.serial
def test_multiphase_trust_region_recovers_binary_three_phase_invariant(
    srk_methane_co2, srk_invariant_180_k
):
    model = srk_methane_co2
    invariant = srk_invariant_180_k
    expected_fractions = torch.tensor([0.3, 0.3, 0.4], dtype=torch.float64)
    phase_order = torch.tensor([0, 2, 1])
    expected_compositions = invariant.phase_compositions[phase_order]
    composition = torch.einsum(
        "p,pi->i",
        expected_fractions,
        expected_compositions,
    )
    initial_compositions = torch.tensor(
        [[0.20, 0.80], [0.95, 0.05], [0.78, 0.22]],
        dtype=torch.float64,
    )
    initial_k_values = initial_compositions[1:] / initial_compositions[0]

    with pytest.warns(ExperimentalModelWarning):
        result = multiphase_trust_region_flash(
            model,
            ChemicalState(invariant.temperature, invariant.pressure, composition),
            initial_k_values=initial_k_values,
        )

    assert result.converged
    assert result.nphases == 3
    assert result.residual_norm <= 1.0e-8
    assert result.diagnostics["material_balance_residual"] <= 2.0e-15
    for actual, expected in zip(
        result.phases,
        expected_compositions,
        strict=True,
    ):
        torch.testing.assert_close(
            actual.composition,
            expected,
            rtol=2.0e-8,
            atol=2.0e-10,
        )

    scalar_state = ChemicalState(
        invariant.temperature,
        invariant.pressure,
        composition,
    )
    with pytest.raises(ValueError, match="composition vector"):
        multiphase_trust_region_flash(
            model,
            ChemicalState(
                invariant.temperature,
                invariant.pressure,
                composition[None],
            ),
            initial_k_values=initial_k_values,
        )
    with pytest.raises(ValueError, match="controls"):
        multiphase_trust_region_flash(
            model,
            scalar_state,
            initial_k_values=initial_k_values,
            tolerance=0.0,
        )
    with pytest.raises(ValueError, match="K values"):
        multiphase_trust_region_flash(
            model,
            scalar_state,
            initial_k_values=initial_k_values[:, :1],
        )
    with pytest.raises(ValueError, match="roots"):
        multiphase_trust_region_flash(
            model,
            scalar_state,
            initial_k_values=initial_k_values,
            phase_roots=("liquid", "vapor"),
        )
    with pytest.raises(RuntimeError, match="did not produce"):
        multiphase_trust_region_flash(
            model,
            scalar_state,
            initial_k_values=initial_k_values,
            max_iterations=1,
            raise_on_failure=True,
        )


def test_multiphase_trust_region_validates_balance_and_warns(monkeypatch, srk_methane_co2):
    model = srk_methane_co2
    state = ChemicalState(
        torch.tensor(180.0, dtype=torch.float64),
        torch.tensor(2.73e6, dtype=torch.float64),
        torch.tensor([0.5, 0.5], dtype=torch.float64),
    )
    initial_k_values = torch.tensor(
        [[0.95 / 0.20, 0.05 / 0.80], [0.78 / 0.20, 0.22 / 0.80]],
        dtype=torch.float64,
    )
    with (
        pytest.warns(ExperimentalModelWarning),
        pytest.raises(
            ValueError,
            match="strictly positive",
        ),
    ):
        multiphase_trust_region_flash(
            model,
            ChemicalState(
                state.temperature,
                state.pressure,
                torch.tensor([1.0, 0.0], dtype=torch.float64),
            ),
            initial_k_values=initial_k_values,
        )

    monkeypatch.setattr(
        multiphase_module,
        "solve_generalized_rachford_rice",
        lambda z, k: (
            z.new_tensor([0.3, 0.3, 0.4]),
            z.new_tensor([[0.5, 0.5], [0.2, 0.8], [0.8, 0.2]]),
            100,
            False,
        ),
    )
    with (
        pytest.warns(ExperimentalModelWarning),
        pytest.raises(
            ValueError,
            match="material-balance",
        ),
    ):
        multiphase_trust_region_flash(
            model,
            state,
            initial_k_values=initial_k_values,
        )

    monkeypatch.undo()
    with pytest.warns((ExperimentalModelWarning, ConvergenceWarning)):
        result = multiphase_trust_region_flash(
            model,
            state,
            initial_k_values=initial_k_values,
            max_iterations=1,
        )
    assert not result.converged


def test_generalized_rachford_rice_recovers_three_phase_balance():
    x0 = torch.tensor([0.3, 0.3, 0.4], dtype=torch.float64)
    phases = torch.tensor(
        [[0.6, 0.2, 0.2], [0.1, 0.4, 0.5]],
        dtype=torch.float64,
    )
    k_values = phases / x0
    expected_fractions = torch.tensor([0.5, 0.2, 0.3], dtype=torch.float64)
    overall = expected_fractions[0] * x0 + torch.einsum(
        "p,pi->i",
        expected_fractions[1:],
        phases,
    )
    overall.requires_grad_()
    fractions, compositions, _, converged = solve_generalized_rachford_rice(
        overall,
        k_values,
    )
    assert converged
    torch.testing.assert_close(fractions, expected_fractions)
    torch.testing.assert_close(compositions, torch.cat((x0[None], phases)))
    torch.testing.assert_close(
        torch.einsum("p,pi->i", fractions, compositions),
        overall,
    )

    # Transferring feed from phase 0 to phase 1 at fixed K has a linear inverse.
    direction = phases[0] - x0
    slope = torch.autograd.grad(fractions[1], overall, create_graph=True)[0] @ direction
    curvature = torch.autograd.grad(slope, overall)[0] @ direction
    torch.testing.assert_close(slope, torch.ones_like(slope), rtol=0, atol=1e-11)
    torch.testing.assert_close(curvature, torch.zeros_like(curvature), rtol=0, atol=1e-11)


def test_generalized_rachford_rice_validation(subtests):
    feed = torch.ones(2)
    with subtests.test(feed="matrix"), pytest.raises(ValueError, match="composition vector"):
        solve_generalized_rachford_rice(feed[None], torch.ones((2, 2)))
    with (
        subtests.test(k_values="wrong size"),
        pytest.raises(ValueError, match="component dimension"),
    ):
        solve_generalized_rachford_rice(feed, torch.ones((2, 3)))
    with subtests.test(k_values="zero"), pytest.raises(ValueError, match="positive"):
        solve_generalized_rachford_rice(feed, torch.tensor([[1.0, 0.0]]))


def test_generalized_rachford_rice_linear_solve_fallback(monkeypatch):
    monkeypatch.setattr(
        torch.linalg,
        "solve",
        lambda *args, **kwargs: (_ for _ in ()).throw(torch.linalg.LinAlgError("singular")),
    )
    fractions, _, iterations, converged = solve_generalized_rachford_rice(
        torch.tensor([0.4, 0.6], dtype=torch.float64),
        torch.tensor([[2.0, 0.5]], dtype=torch.float64),
        max_iterations=2,
    )
    assert iterations == 2
    assert not converged
    assert torch.isfinite(fractions).all()


def test_pedersen_tables_6_5_and_6_6_three_phase_flash():
    names = (
        "nitrogen",
        "carbon_dioxide",
        "methane",
        "ethane",
        "propane",
        "isobutane",
        "n_butane",
        "isopentane",
        "n_pentane",
        "n_hexane",
        "n_heptane",
        "n_octane",
        "n_decane",
    )
    components = ComponentSet(
        names,
        torch.tensor(
            [
                -147.0,
                31.1,
                -82.6,
                32.3,
                96.7,
                135.0,
                152.1,
                187.3,
                196.5,
                234.3,
                280.4,
                352.5,
                473.1,
            ],
            dtype=torch.float64,
        )
        + 273.15,
        torch.tensor(
            [
                33.94,
                73.76,
                46.00,
                48.84,
                42.46,
                36.48,
                38.00,
                33.84,
                33.74,
                29.69,
                26.72,
                21.29,
                16.67,
            ],
            dtype=torch.float64,
        )
        * 1.0e5,
        torch.tensor(
            [
                0.040,
                0.225,
                0.008,
                0.098,
                0.152,
                0.176,
                0.193,
                0.227,
                0.251,
                0.296,
                0.373,
                0.518,
                0.803,
            ],
            dtype=torch.float64,
        ),
        torch.ones(13, dtype=torch.float64),
    )
    feed = torch.tensor(
        [0.08, 2.01, 82.51, 5.81, 2.88, 0.56, 1.24, 0.52, 0.60, 0.72, 1.66, 0.91, 0.49],
        dtype=torch.float64,
    )
    gas = torch.tensor(
        [0.18, 1.08, 96.45, 1.86, 0.33, 0.03, 0.05, 0.01, 0.01, 1.0e-4, 1.0e-4, 1.0e-4, 1.0e-4],
        dtype=torch.float64,
    )
    liquid_1 = torch.tensor(
        [0.08, 1.88, 87.95, 5.28, 2.17, 0.38, 0.76, 0.28, 0.29, 0.29, 0.48, 0.14, 0.01],
        dtype=torch.float64,
    )
    liquid_2 = torch.tensor(
        [0.05, 2.36, 75.66, 7.28, 4.00, 0.81, 1.83, 0.79, 0.93, 1.14, 2.73, 1.54, 0.87],
        dtype=torch.float64,
    )
    initial_k = torch.stack(
        (
            gas / gas.sum() / (liquid_1 / liquid_1.sum()),
            liquid_2 / liquid_2.sum() / (liquid_1 / liquid_1.sum()),
        )
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalModelWarning)
        result = multiphase_flash(
            peng_robinson_1978(components),
            ChemicalState(
                torch.tensor(201.15, dtype=torch.float64),
                torch.tensor(5.2e6, dtype=torch.float64),
                feed,
            ),
            initial_k_values=initial_k,
            tolerance=1.0e-10,
            max_iterations=30,
        )
    assert result.converged
    assert result.diagnostics["autodiff_newton_steps"] >= 1
    expected_fractions = torch.tensor([0.2615, 0.1751, 0.5633], dtype=torch.float64)
    torch.testing.assert_close(result.phase_fractions, expected_fractions, atol=1.7e-2, rtol=0.0)
    # The hydrocarbon partitions are reproducible from the rounded Table 6.5
    # constants; N2/CO2 are more sensitive to the unreported BIP convention.
    expected_hydrocarbons = torch.stack(
        (
            liquid_1[2:] / liquid_1.sum(),
            gas[2:] / gas.sum(),
            liquid_2[2:] / liquid_2.sum(),
        )
    )
    actual_hydrocarbons = torch.stack(tuple(phase.composition[2:] for phase in result.phases))
    torch.testing.assert_close(
        actual_hydrocarbons,
        expected_hydrocarbons,
        atol=5.5e-3,
        rtol=0.0,
    )
