"""Scalar tangent-plane minimization and phase-stability certificates."""

from __future__ import annotations

import pytest
import torch

import torch_flash.flash.stability as stability
from torch_flash import (
    ChemicalState,
    tangent_plane_stability,
)
from torch_flash.flash.stability import _newton_minimize


@pytest.mark.serial
def test_tangent_plane_stability_stable_and_unstable(binary_model, two_phase_state):
    unstable = tangent_plane_stability(binary_model, two_phase_state)
    assert not unstable.stable
    assert unstable.converged
    assert unstable.minimum_tpd < 0.0
    stable_state = ChemicalState(
        torch.tensor(450.0, dtype=torch.float64),
        torch.tensor(1.0e5, dtype=torch.float64),
        torch.tensor([0.5, 0.5], dtype=torch.float64),
    )
    stable = tangent_plane_stability(
        binary_model,
        stable_state,
        initial_compositions=(stable_state.composition,),
    )
    assert stable.stable
    trust_region = tangent_plane_stability(
        binary_model,
        two_phase_state,
        minimizer="trust-region",
        max_iterations=80,
    )
    assert not trust_region.stable
    assert trust_region.converged
    assert trust_region.minimum_tpd < 0.0
    with pytest.raises(ValueError, match="local minimizer"):
        tangent_plane_stability(
            binary_model,
            stable_state,
            minimizer="unknown",
        )
    with pytest.raises(ValueError, match="composition vector"):
        tangent_plane_stability(
            binary_model,
            ChemicalState(
                torch.tensor(300.0),
                torch.tensor(1.0e5),
                torch.tensor([[0.5, 0.5]]),
            ),
        )


def test_stability_newton_uses_gradient_fallback_after_rejected_line_search():
    initial = torch.tensor([1.0], dtype=torch.float64)

    def objective(coordinates):
        return torch.where(
            coordinates[0] == initial[0],
            coordinates[0],
            coordinates.new_tensor(torch.nan),
        )

    coordinates, value, iterations, converged = _newton_minimize(
        objective,
        initial,
        tolerance=1.0e-12,
        max_iterations=1,
    )
    assert iterations == 1
    assert not converged
    assert coordinates[0] < initial[0]
    assert torch.isnan(value)


def test_stability_newton_fallback_and_model_without_constants(monkeypatch, ideal_gas_model):
    monkeypatch.setattr(
        torch.linalg,
        "solve",
        lambda *args, **kwargs: (_ for _ in ()).throw(torch.linalg.LinAlgError("singular")),
    )
    coordinates, _, _, converged = _newton_minimize(
        lambda value: (value - 1.0).square().sum(),
        torch.tensor([0.0], dtype=torch.float64),
        tolerance=1.0e-10,
        max_iterations=20,
    )
    assert converged
    torch.testing.assert_close(coordinates, torch.tensor([1.0], dtype=torch.float64))

    model = ideal_gas_model
    state = ChemicalState(
        torch.tensor(300.0, dtype=torch.float64),
        torch.tensor(1.0e5, dtype=torch.float64),
        torch.tensor([0.4, 0.6], dtype=torch.float64),
    )
    result = tangent_plane_stability(model, state, max_iterations=3)
    assert result.stable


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
