"""Check phase discovery, higher derivatives and residuals of the returned iterates."""

from __future__ import annotations

import pytest
import torch

import torch_flash.flash.stability as stability
import torch_flash.flash.two_phase as two_phase
from torch_flash import (
    ChemicalState,
    batched_tangent_plane_stability,
    batched_two_phase_flash,
    tangent_plane_stability,
    two_phase_flash,
)
from torch_flash.exceptions import ConvergenceWarning
from torch_flash.material_balance import rachford_rice


def test_stability_and_split_bank(binary_model, two_phase_state, num_regression):
    # The first feed has a negative Wilson trial. At 8.1 MPa all starting
    # distances are nonnegative although the feed lies inside the envelope.
    pressures = two_phase_state.pressure.new_tensor([3.0e6, 8.1e6])
    results = []
    for pressure in pressures:
        state = ChemicalState(two_phase_state.temperature, pressure, two_phase_state.composition)
        minimum = tangent_plane_stability(binary_model, state)
        assert minimum.converged and not minimum.stable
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


def test_trial_shortcut_skips_only_the_unnecessary_minimization(
    binary_model, two_phase_state, monkeypatch
):
    def unexpected_minimization(*args, **kwargs):
        pytest.fail("A negative dimensionless TPD already certifies instability")

    monkeypatch.setattr(two_phase, "tangent_plane_stability", unexpected_minimization)
    assert two_phase_flash(binary_model, two_phase_state).nphases == 2
    near_bubble = ChemicalState(
        two_phase_state.temperature,
        two_phase_state.pressure.new_tensor(8.1e6),
        two_phase_state.composition,
    )
    assert stability._trial_proves_instability(binary_model, near_bubble)
    assert two_phase_flash(binary_model, near_bubble).nphases == 2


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


def test_invalid_or_marginal_trials_cannot_establish_instability(
    binary_model, two_phase_state, monkeypatch
):
    feed = two_phase_state.composition
    absent = ChemicalState(
        two_phase_state.temperature,
        two_phase_state.pressure,
        feed.new_tensor([1.0, 0.0]),
    )
    assert not stability._trial_proves_instability(binary_model, absent)
    monkeypatch.setattr(
        stability,
        "_default_trials",
        lambda *args: (feed, absent.composition, feed, feed, feed),
    )
    values = iter([-torch.inf, torch.nan, -1.0e-8])
    monkeypatch.setattr(stability, "_trial_tpd", lambda *args: feed.new_tensor(next(values)))
    assert not stability._trial_proves_instability(binary_model, two_phase_state)


def test_nonfinite_initial_distance_skips_substitution(binary_model, two_phase_state, monkeypatch):
    feed = two_phase_state.composition
    potentials = iter((torch.zeros_like(feed), torch.full_like(feed, -torch.inf)))
    monkeypatch.setattr(stability, "_default_trials", lambda *args: (feed, feed.flip(0)))
    monkeypatch.setattr(stability, "_reduced_potentials", lambda *args: next(potentials))
    assert not stability._trial_proves_instability(binary_model, two_phase_state)


def test_stability_hessian_and_parameter_gradient():
    # A coupled positive-definite quadratic has its exact minimum at center.
    center = torch.tensor([0.25, -0.4], dtype=torch.float64, requires_grad=True)
    curvature = center.new_tensor([[3.0, 0.75], [0.75, 1.0]])

    def objective(point):
        displacement = point - center
        return 0.5 * displacement @ curvature @ displacement

    point, _, steps, converged = stability._newton_minimize(
        objective, torch.zeros_like(center), tolerance=1.0e-12, max_iterations=4
    )
    assert converged and steps <= 3
    torch.testing.assert_close(point, center, atol=1e-14, rtol=0.0)
    gradient = torch.autograd.grad(point.square().sum(), center, create_graph=True)[0]
    torch.testing.assert_close(gradient, 2.0 * center, atol=1e-14, rtol=0.0)
    curvature_sum = torch.autograd.grad(gradient.sum(), center)[0]
    torch.testing.assert_close(curvature_sum, torch.full_like(center, 2.0), atol=1e-14, rtol=0.0)


def test_batched_stability_uses_final_evaluation_once(binary_model, two_phase_state, monkeypatch):
    state = ChemicalState(
        two_phase_state.temperature[None],
        two_phase_state.pressure[None],
        two_phase_state.composition,
    )
    original = binary_model.log_fugacity_coefficients
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(binary_model, "log_fugacity_coefficients", counted)
    result = batched_tangent_plane_stability(binary_model, state, max_iterations=80)
    assert bool(result.converged.all())
    assert result.iterations < 80
    assert calls == 1 + result.iterations  # one feed evaluation and one per trial batch


def test_batched_newton_counts_each_pass_once(binary_model, two_phase_state, monkeypatch):
    state = ChemicalState(
        two_phase_state.temperature[None],
        two_phase_state.pressure[None],
        two_phase_state.composition,
    )
    original = torch.linalg.solve
    updates = 0

    def counted(*args, **kwargs):
        nonlocal updates
        updates += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(torch.linalg, "solve", counted)
    result = batched_two_phase_flash(binary_model, state, substitution_iterations=0)
    assert bool(result.converged.all())
    assert updates > 1
    assert result.iterations == updates + 1  # final convergence check


def test_failed_flash_residual_matches_returned_phases(binary_model, two_phase_state):
    with pytest.warns(ConvergenceWarning):
        result = two_phase_flash(binary_model, two_phase_state, max_iterations=1)
    assert not result.converged
    liquid, vapor = result.phases
    expected = (vapor.log_fugacities - liquid.log_fugacities).abs().max()
    torch.testing.assert_close(result.residual_norm, expected, rtol=0.0, atol=2e-13)


def test_rachford_rice_reports_the_last_evaluated_fraction():
    composition = torch.tensor([[0.4, 0.6, 0.0], [0.3, 0.5, 0.2]], dtype=torch.float64)
    ratios = composition.new_tensor([[2.0, 0.5, 1.0], [3.0, 0.1, 0.8]])
    with pytest.raises(ValueError, match="max_iterations"):
        rachford_rice(composition, ratios, max_iterations=0)
    result = rachford_rice(composition, ratios, max_iterations=1)
    assert result.iterations == 1
    assert result.converged.tolist() == [True, False]
    residual = (result.vapor_composition - result.liquid_composition).sum(dim=-1)
    torch.testing.assert_close(result.residual, residual, atol=2e-16, rtol=0.0)


def test_binary_rachford_rice_fractions_and_permutation():
    # Two equilibrium compositions are x = (1/3, 2/3), y = (2/3, 1/3).
    # The outer feeds require mathematically valid negative flashes.
    composition = torch.tensor([[0.2, 0.8], [0.4, 0.6], [0.8, 0.2]], dtype=torch.float64)
    ratios = composition.new_tensor([2.0, 0.5]).expand_as(composition)
    for feed, k_values in ((composition, ratios), (composition.flip(-1), ratios.flip(-1))):
        result = rachford_rice(feed, k_values)
        assert result.iterations == 1
        assert bool(result.converged.all())
        expected = feed.new_tensor([-0.4, 0.2, 1.4])
        torch.testing.assert_close(result.vapor_fraction, expected, atol=5e-16, rtol=0.0)
        balance = (
            result.liquid_fraction[:, None] * result.liquid_composition
            + result.vapor_fraction[:, None] * result.vapor_composition
        )
        torch.testing.assert_close(balance, feed, atol=3e-16, rtol=0.0)


def test_binary_rachford_rice_midpoint_preserves_feed_sensitivity():
    # The midpoint is the exact root at an equimolar feed. Its composition
    # derivative still follows the lever rule, dV/dz1 = 1 / (y1 - x1).
    composition = torch.tensor([0.5, 0.5], dtype=torch.float64, requires_grad=True)
    ratios = torch.tensor([2.0, 0.5], dtype=torch.float64, requires_grad=True)

    def vapor_fraction(feed, k_values):
        return rachford_rice(feed, k_values).vapor_fraction

    gradient = torch.autograd.grad(vapor_fraction(composition, ratios), composition)[0]
    torch.testing.assert_close(gradient[0] - gradient[1], composition.new_tensor(3.0))
    assert torch.autograd.gradcheck(vapor_fraction, (composition, ratios))
    assert torch.autograd.gradgradcheck(vapor_fraction, (composition, ratios))


def test_binary_rachford_rice_trace_feed_starts_away_from_pole():
    # The closed-form estimate rounds to the lower denominator pole.
    composition = torch.tensor([1e-25, 1.0], dtype=torch.float64)
    ratios = composition.new_tensor([2.0, 0.5])
    result = rachford_rice(composition, ratios, max_iterations=1)
    assert not bool(result.converged)
    assert -1.0 < result.vapor_fraction < 2.0
    assert torch.isfinite(result.residual)
