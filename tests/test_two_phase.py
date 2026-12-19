"""Two-phase equilibrium, reference splits and solver failure paths."""

from __future__ import annotations

import csv
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

import torch_flash.flash.stability as stability
import torch_flash.flash.two_phase as two_phase
from torch_flash import (
    ChemicalState,
    peng_robinson_1978,
    predictive_peng_robinson_1978,
    tangent_plane_stability,
    two_phase_flash,
    two_phase_trust_region_flash,
)
from torch_flash.components import ComponentSet
from torch_flash.exceptions import ConvergenceWarning

DATA = Path(__file__).parent / "data"
PSIA_TO_PA = 6894.757293168


def _assert_reference_split(result, baseline_name):
    liquid, vapor = result.phases
    with (DATA / baseline_name).open() as stream:
        baseline = next(csv.DictReader(stream))
    assert float(result.phase_fractions[1]) == pytest.approx(
        float(baseline["beta_vapor"]),
        rel=0.03,
    ), baseline_name
    assert float(liquid.composition[0]) == pytest.approx(
        float(baseline["x_methane"]),
        abs=0.02,
    ), baseline_name
    assert float(vapor.composition[0]) == pytest.approx(
        float(baseline["y_methane"]),
        abs=0.01,
    ), baseline_name


def test_two_phase_flash_stable_and_failure_paths(binary_model, two_phase_state):
    stable_state = ChemicalState(
        torch.tensor(450.0, dtype=torch.float64),
        torch.tensor(1.0e5, dtype=torch.float64),
        torch.tensor([0.5, 0.5], dtype=torch.float64),
    )
    stable = two_phase_flash(binary_model, stable_state)
    assert stable.nphases == 1
    assert stable.stable

    state = two_phase_state
    with pytest.warns(ConvergenceWarning):
        failed = two_phase_flash(
            binary_model,
            state,
            check_stability=False,
            max_iterations=1,
        )
    assert not failed.converged
    with pytest.raises(RuntimeError, match="did not converge"):
        two_phase_flash(
            binary_model,
            state,
            check_stability=False,
            max_iterations=1,
            raise_on_failure=True,
        )
    with pytest.raises(ValueError, match="material-balance split"):
        two_phase_flash(
            binary_model,
            state,
            initial_k_values=torch.tensor([2.0, 3.0], dtype=torch.float64),
            check_stability=False,
            max_iterations=1,
        )
    with pytest.raises(ValueError, match="composition vector"):
        two_phase_flash(
            binary_model,
            ChemicalState(
                torch.tensor(300.0),
                torch.tensor(1.0e5),
                torch.tensor([[0.5, 0.5]]),
            ),
        )


def test_two_phase_flash_newton_fallbacks(binary_model, two_phase_state, monkeypatch):
    monkeypatch.setattr(
        torch.linalg,
        "solve",
        lambda *args, **kwargs: (_ for _ in ()).throw(torch.linalg.LinAlgError("singular")),
    )
    with pytest.warns(ConvergenceWarning):
        result = two_phase_flash(
            binary_model,
            two_phase_state,
            check_stability=False,
            max_iterations=14,
        )
    assert not result.converged

    monkeypatch.setattr(
        torch.linalg,
        "solve",
        lambda matrix, value: torch.zeros_like(value),
    )
    with pytest.warns(ConvergenceWarning):
        result = two_phase_flash(
            binary_model,
            two_phase_state,
            check_stability=False,
            max_iterations=13,
        )
    assert not result.converged


def test_two_phase_flash_matches_external_regressions_and_trust_region(
    binary_model,
    two_phase_state,
):
    reference = two_phase_flash(
        binary_model,
        two_phase_state,
        check_stability=False,
    )
    assert reference.converged and reference.nphases == 2
    torch.testing.assert_close(
        reference.phase_fractions.sum(), reference.phase_fractions.new_tensor(1.0)
    )
    liquid, vapor = reference.phases
    torch.testing.assert_close(
        liquid.composition * torch.exp(liquid.log_fugacity_coefficients),
        vapor.composition * torch.exp(vapor.log_fugacity_coefficients),
        rtol=2.0e-8,
        atol=1.0e-10,
    )
    _assert_reference_split(reference, "thermopack_pr_flash.csv")
    _assert_reference_split(reference, "neqsim_pr_flash.csv")

    result = two_phase_trust_region_flash(
        binary_model,
        two_phase_state,
        check_stability=False,
        max_iterations=100,
    )

    assert result.converged
    assert result.residual_norm <= 1.0e-8
    torch.testing.assert_close(
        result.phase_fractions,
        reference.phase_fractions,
        rtol=2.0e-6,
        atol=2.0e-8,
    )
    for actual, expected in zip(result.phases, reference.phases, strict=True):
        torch.testing.assert_close(
            actual.composition,
            expected.composition,
            rtol=2.0e-6,
            atol=2.0e-8,
        )


def test_two_phase_trust_region_flash_validates_and_reports_failure(
    binary_model,
    two_phase_state,
):
    with pytest.raises(ValueError, match="composition vector"):
        two_phase_trust_region_flash(
            binary_model,
            ChemicalState(
                two_phase_state.temperature,
                two_phase_state.pressure,
                two_phase_state.composition[None],
            ),
        )
    with pytest.raises(ValueError, match="phase_roots"):
        two_phase_trust_region_flash(
            binary_model,
            two_phase_state,
            phase_roots=("liquid", "invalid"),
        )
    with pytest.raises(ValueError, match="controls"):
        two_phase_trust_region_flash(
            binary_model,
            two_phase_state,
            tolerance=0.0,
        )
    with pytest.raises(ValueError, match="strictly positive"):
        two_phase_trust_region_flash(
            binary_model,
            ChemicalState(
                two_phase_state.temperature,
                two_phase_state.pressure,
                torch.tensor([1.0, 0.0], dtype=torch.float64),
            ),
        )
    with pytest.raises(ValueError, match="initial K values"):
        two_phase_trust_region_flash(
            binary_model,
            two_phase_state,
            initial_k_values=torch.tensor([1.0], dtype=torch.float64),
        )

    stable_state = ChemicalState(
        torch.tensor(450.0, dtype=torch.float64),
        torch.tensor(1.0e5, dtype=torch.float64),
        torch.tensor([0.5, 0.5], dtype=torch.float64),
    )
    stable = two_phase_trust_region_flash(binary_model, stable_state)
    assert stable.converged
    assert stable.nphases == 1
    assert stable.diagnostics["trust_region_stability"]

    with pytest.raises(RuntimeError, match="did not produce"):
        two_phase_trust_region_flash(
            binary_model,
            two_phase_state,
            check_stability=False,
            max_iterations=1,
            raise_on_failure=True,
        )
    with pytest.warns(ConvergenceWarning):
        failed = two_phase_trust_region_flash(
            binary_model,
            two_phase_state,
            check_stability=False,
            max_iterations=1,
        )
    assert not failed.converged


def test_stability_and_split_bank(binary_model, two_phase_state, num_regression, monkeypatch):
    def unexpected_minimization(*args, **kwargs):
        pytest.fail("A negative dimensionless TPD already certifies instability")

    # Compute the reference minima independently, but require the flash to
    # recognize both unstable feeds without repeating the minimization.
    monkeypatch.setattr(two_phase, "tangent_plane_stability", unexpected_minimization)
    pressures = two_phase_state.pressure.new_tensor([3.0e6, 8.1e6])
    results = []
    for pressure in pressures:
        state = ChemicalState(two_phase_state.temperature, pressure, two_phase_state.composition)
        minimum = tangent_plane_stability(binary_model, state)
        assert minimum.converged and not minimum.stable
        assert stability._trial_proves_instability(binary_model, state)
        split = two_phase_flash(binary_model, state, raise_on_failure=True)
        assert split.converged and split.nphases == 2
        liquid, vapor = split.phases
        beta = split.phase_fractions[1]
        assert 0.0 < beta < 1.0
        assert vapor.composition[0] - liquid.composition[0] > 0.4
        torch.testing.assert_close(
            (1.0 - beta) * liquid.composition + beta * vapor.composition,
            state.composition,
            rtol=0.0,
            atol=2.0e-13,
        )
        torch.testing.assert_close(
            liquid.log_fugacities, vapor.log_fugacities, rtol=0.0, atol=1.0e-8
        )
        results.append(
            torch.stack(
                (
                    minimum.minimum_tpd,
                    minimum.trial_composition[0],
                    beta,
                    liquid.composition[0],
                    vapor.composition[0],
                )
            )
        )

    names = ("minimum_tpd", "trial_methane", "beta_vapor", "x_methane", "y_methane")
    num_regression.check(
        dict(zip(names, torch.stack(results).mT.numpy(), strict=True)),
        default_tolerance={"rtol": 1.0e-8, "atol": 0.0},
    )


def test_inconclusive_trials_still_find_a_small_vapor_phase(binary_model, two_phase_state):
    state = ChemicalState(
        two_phase_state.temperature,
        two_phase_state.pressure.new_tensor(8.168e6),
        two_phase_state.composition,
    )
    assert not stability._trial_proves_instability(binary_model, state)
    result = two_phase_flash(binary_model, state, raise_on_failure=True)
    assert result.nphases == 2 and result.converged
    assert 0.0 < result.phase_fractions[1] < 0.001
    liquid, vapor = result.phases
    torch.testing.assert_close(liquid.log_fugacities, vapor.log_fugacities, rtol=0, atol=1e-8)


def test_failed_flash_residual_matches_returned_phases(binary_model, two_phase_state):
    with pytest.warns(ConvergenceWarning):
        result = two_phase_flash(binary_model, two_phase_state, max_iterations=1)
    assert not result.converged
    liquid, vapor = result.phases
    expected = (vapor.log_fugacities - liquid.log_fugacities).abs().max()
    torch.testing.assert_close(result.residual_norm, expected, rtol=0.0, atol=2e-13)


def test_fixed_interactions_preserve_overrides_and_gradients(
    binary_components, two_phase_state, subtests
):
    model = predictive_peng_robinson_1978(binary_components, trainable=True)
    temperature = two_phase_state.temperature.clone().requires_grad_()
    state = ChemicalState(temperature, two_phase_state.pressure, two_phase_state.composition)

    def solve(operation):
        if operation == "stability":
            result = tangent_plane_stability(
                model, state, initial_compositions=(temperature.new_tensor([0.95, 0.05]),)
            )
            value = result.minimum_tpd
        else:
            flash = two_phase_flash if operation == "flash" else two_phase_trust_region_flash
            result = flash(
                model,
                state,
                initial_k_values=temperature.new_tensor([3.0, 0.15]),
                check_stability=False,
                raise_on_failure=True,
            )
            value = result.phase_fractions[1]
        assert result.converged
        derivatives = torch.autograd.grad(value, (temperature, *model.parameters()))
        return value, derivatives

    original = model.log_fugacity_coefficients
    phases = []

    def overridden(t, p, x, phase):
        phases.append(phase)
        return original(t, p, x, phase)

    for operation in ("stability", "flash", "trust-region"):
        with subtests.test(operation=operation):
            actual, derivatives = solve(operation)
            phases.clear()
            with patch.object(model, "log_fugacity_coefficients", overridden):
                expected, reference = solve(operation)
            assert len(phases) > 2
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            torch.testing.assert_close(derivatives, reference, atol=2e-13, rtol=1e-11)


@pytest.mark.parametrize(
    ("pressure_psia", "expected_beta", "expected_x", "expected_y"),
    [
        (
            500.0,
            0.853401,
            [0.08588, 0.46349, 0.45064],
            [0.57114, 0.41253, 0.01633],
        ),
        (
            1500.0,
            0.566844,
            [0.330082, 0.513307, 0.156611],
            [0.629843, 0.348699, 0.021457],
        ),
    ],
)
def test_whitson_appendix_b_problem_18_pr_flash(
    pressure_psia,
    expected_beta,
    expected_x,
    expected_y,
):
    components = ComponentSet(
        ("methane", "n_butane", "n_decane"),
        torch.tensor([343.0, 765.3, 1111.8], dtype=torch.float64) / 1.8,
        torch.tensor([667.8, 550.7, 304.0], dtype=torch.float64) * PSIA_TO_PA,
        torch.tensor([0.0115, 0.1928, 0.4902], dtype=torch.float64),
        torch.tensor([16.04, 58.12, 142.29], dtype=torch.float64) / 1000.0,
    )
    result = two_phase_flash(
        peng_robinson_1978(components),
        ChemicalState(
            torch.tensor(740.0 / 1.8, dtype=torch.float64),
            torch.tensor(pressure_psia * PSIA_TO_PA, dtype=torch.float64),
            torch.tensor([0.50, 0.42, 0.08], dtype=torch.float64),
        ),
        check_stability=False,
    )
    assert result.converged
    assert float(result.phase_fractions[1]) == pytest.approx(expected_beta, abs=1.2e-3)
    torch.testing.assert_close(
        result.phases[0].composition,
        torch.tensor(expected_x, dtype=torch.float64),
        atol=8.0e-4,
        rtol=0.0,
    )
    torch.testing.assert_close(
        result.phases[1].composition,
        torch.tensor(expected_y, dtype=torch.float64),
        atol=8.0e-4,
        rtol=0.0,
    )
