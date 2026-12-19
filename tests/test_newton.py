"""Damped Newton solutions, constraints and failure diagnostics."""

from __future__ import annotations

import pytest
import torch

from torch_flash.solvers import (
    batched_damped_newton,
    damped_newton,
)


def test_damped_newton_solution_bounds_and_failure_paths(monkeypatch):
    result = damped_newton(
        lambda value: value.square() - 4.0,
        torch.tensor([3.0], dtype=torch.float64),
    )
    assert result.converged
    torch.testing.assert_close(result.solution, torch.tensor([2.0], dtype=torch.float64))

    broyden = damped_newton(
        lambda value: value.square() - 4.0,
        torch.tensor([3.0], dtype=torch.float64),
        jacobian_refresh_interval=4,
    )
    assert broyden.converged
    torch.testing.assert_close(
        broyden.solution,
        torch.tensor([2.0], dtype=torch.float64),
    )

    # Supplying the exact derivative keeps Broyden's refresh schedule and
    # differentiability through the accepted iterates.
    target = torch.tensor([4.0], dtype=torch.float64, requires_grad=True)
    evaluations = []

    def derivative(value):
        evaluations.append(value)
        return torch.diag(2.0 * value)

    explicit = damped_newton(
        lambda value: value.square() - target,
        target.new_tensor([3.0]),
        tolerance=1e-14,
        jacobian_refresh_interval=4,
        jacobian_function=derivative,
    )
    reference = damped_newton(
        lambda value: value.square() - target,
        target.new_tensor([3.0]),
        tolerance=1e-14,
        jacobian_refresh_interval=4,
    )
    assert explicit.converged and explicit.iterations == reference.iterations
    assert len(evaluations) == (explicit.iterations - 1 + 3) // 4
    torch.testing.assert_close(explicit.solution, reference.solution, atol=0.0, rtol=0.0)
    slope = torch.autograd.grad(explicit.solution, target, create_graph=True)[0]
    curvature = torch.autograd.grad(slope, target)[0]
    torch.testing.assert_close(slope, target.new_tensor([0.25]), rtol=1e-10, atol=0)
    torch.testing.assert_close(curvature, target.new_tensor([-1.0 / 32.0]), rtol=1e-9, atol=0)

    original_dot = torch.dot
    monkeypatch.setattr(
        torch,
        "dot",
        lambda left, right: torch.zeros_like(original_dot(left, right)),
    )
    zero_length_broyden_update = damped_newton(
        lambda value: value.square() - 4.0,
        torch.tensor([3.0], dtype=torch.float64),
        jacobian_refresh_interval=4,
    )
    monkeypatch.setattr(torch, "dot", original_dot)
    assert zero_length_broyden_update.converged
    torch.testing.assert_close(
        zero_length_broyden_update.solution,
        torch.tensor([2.0], dtype=torch.float64),
    )

    with pytest.raises(ValueError, match="refresh interval"):
        damped_newton(
            lambda value: value,
            torch.tensor([1.0], dtype=torch.float64),
            jacobian_refresh_interval=0,
        )

    # The full Newton step for log(x) enters x < 0 and x = 0 in the
    # two coordinates, respectively. Reject NaN and -inf, then halve.
    start = torch.tensor([4.0, torch.e], dtype=torch.float64)
    trial = damped_newton(torch.log, start, max_iterations=1)
    assert not trial.converged
    torch.testing.assert_close(trial.solution, start * (1 - start.log() / 2), rtol=1e-14, atol=0)
    torch.testing.assert_close(
        trial.residual_norm, trial.solution.log().abs().max(), rtol=0, atol=0
    )

    final_iteration = damped_newton(
        lambda value: value - 2.0,
        torch.tensor([0.0], dtype=torch.float64),
        max_iterations=1,
    )
    assert final_iteration.converged
    torch.testing.assert_close(
        final_iteration.residual,
        final_iteration.solution - 2.0,
    )

    bounded = damped_newton(
        lambda value: value - 5.0,
        torch.tensor([0.0], dtype=torch.float64),
        lower_bound=torch.tensor([-1.0], dtype=torch.float64),
        upper_bound=torch.tensor([2.0], dtype=torch.float64),
        max_iterations=3,
    )
    assert not bounded.converged
    torch.testing.assert_close(bounded.solution, torch.tensor([2.0], dtype=torch.float64))

    original_solve = torch.linalg.solve
    monkeypatch.setattr(
        torch.linalg,
        "solve",
        lambda *args, **kwargs: (_ for _ in ()).throw(torch.linalg.LinAlgError("singular")),
    )
    fallback = damped_newton(
        lambda value: 2.0 * value - 2.0,
        torch.tensor([0.0], dtype=torch.float64),
    )
    monkeypatch.setattr(torch.linalg, "solve", original_solve)
    assert fallback.converged

    monkeypatch.setattr(
        torch.linalg,
        "solve",
        lambda jacobian, value: torch.full_like(value, float("nan")),
    )
    nonfinite = damped_newton(
        lambda value: value - 1.0,
        torch.tensor([0.0], dtype=torch.float64),
        max_iterations=2,
    )
    assert torch.isfinite(nonfinite.solution).all()


def test_batched_damped_newton_preserves_solution_gradients_and_diagnostics():
    targets = torch.tensor([2.0, 3.0], dtype=torch.float64, requires_grad=True)
    result = batched_damped_newton(
        lambda values, parameters: values.square() - parameters[:, None],
        torch.ones((2, 1), dtype=torch.float64),
        targets,
        tolerance=1.0e-12,
    )

    assert result.converged.tolist() == [True, True]
    assert result.iterations.tolist() == [5, 5]
    torch.testing.assert_close(result.solution[:, 0], torch.sqrt(targets))
    gradient = torch.autograd.grad(result.solution.sum(), targets)[0]
    torch.testing.assert_close(gradient, 0.5 / torch.sqrt(targets))

    with pytest.raises(ValueError, match="shape"):
        batched_damped_newton(lambda values: values, torch.ones(2))
    with pytest.raises(ValueError, match="controls"):
        batched_damped_newton(
            lambda values: values,
            torch.ones((2, 1)),
            max_iterations=0,
        )
    with pytest.raises(ValueError, match="leading batch"):
        batched_damped_newton(
            lambda values, parameters: values,
            torch.ones((2, 1)),
            torch.ones(3),
        )
    with pytest.raises(ValueError, match="not broadcastable"):
        batched_damped_newton(
            lambda values: values,
            torch.ones((2, 1)),
            lower_bound=torch.ones(3),
        )
    with pytest.raises(ValueError, match="residuals"):
        batched_damped_newton(
            lambda values: values[:, 0],
            torch.ones((2, 1)),
        )

    # A residual that drops an equation after initialization has an invalid
    # Jacobian even if the initial residual passed the shape check.
    calls = 0

    def changing_shape(values):
        nonlocal calls
        calls += 1
        return values if calls == 1 else values[:, :1]

    with pytest.raises(ValueError, match="Jacobian shape"):
        batched_damped_newton(changing_shape, torch.ones(3, 2))


def test_batched_newton_linearizes_all_equations_together():
    """Distinct nonsymmetric blocks expose both axis swaps and cross-row coupling."""
    parameter = torch.tensor([1.0, 2.0, 4.0], dtype=torch.float64, requires_grad=True)
    calls = 0

    def equations(values, p):
        nonlocal calls
        calls += 1
        x, y = values.unbind(-1)
        return torch.stack((p * x + y - 1, y - p.square()), dim=-1)

    result = batched_damped_newton(
        equations, parameter.new_zeros((3, 2)), parameter, max_iterations=1, tolerance=1e-13
    )
    assert result.converged.all()
    # Initial residual, one Jacobian and one accepted trial for every equation.
    assert calls == 3
    expected = torch.stack((parameter.reciprocal() - parameter, parameter.square()), dim=-1)
    torch.testing.assert_close(result.solution, expected, atol=1e-14, rtol=0)
    slope = torch.autograd.grad(result.solution[:, 0].sum(), parameter, create_graph=True)[0]
    curvature = torch.autograd.grad(slope.sum(), parameter)[0]
    torch.testing.assert_close(slope, -parameter.pow(-2) - 1, atol=1e-14, rtol=0)
    torch.testing.assert_close(curvature, 2 * parameter.pow(-3), atol=1e-14, rtol=0)

    # The second row needs a shorter first step. A residual from a single
    # common damping factor would misreport at least one accepted solution.
    initial = parameter.new_tensor([[2.0], [0.25]])
    mixed = batched_damped_newton(lambda x: x.square() - 1, initial, max_iterations=1)
    torch.testing.assert_close(mixed.solution, initial.new_tensor([[1.25], [1.1875]]))
    torch.testing.assert_close(mixed.residual, mixed.solution.square() - 1, rtol=0, atol=0)
