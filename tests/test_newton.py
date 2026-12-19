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
