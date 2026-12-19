"""Dense trust-region minimization and subproblem solutions."""

from __future__ import annotations

import pytest
import torch

import torch_flash.solvers.trust_region as trust_region_module
from torch_flash.solvers import (
    minimize_batched_dense_trust_region,
    minimize_dense_trust_region,
)


def test_dense_trust_region_handles_nonconvex_curvature_and_validation():
    result = minimize_dense_trust_region(
        lambda values: (values[0].square() - 1.0).square() + values[1].square(),
        torch.zeros(2, dtype=torch.float64),
        initial_radius=0.2,
        maximum_radius=2.0,
        gradient_tolerance=1.0e-10,
        max_iterations=100,
    )

    assert result.converged
    assert result.objective < 1.0e-16
    assert torch.abs(torch.abs(result.solution[0]) - 1.0) < 1.0e-8
    assert torch.abs(result.solution[1]) < 1.0e-10
    assert result.gradient_norm < 1.0e-9
    assert result.minimum_hessian_eigenvalue > 0.0
    assert result.accepted_steps > 0

    roundoff_limited = minimize_dense_trust_region(
        lambda values: values.new_tensor(1.0e16) + (values - 1.0).square().sum(),
        torch.zeros(1, dtype=torch.float64),
        gradient_tolerance=1.0e-12,
    )
    assert roundoff_limited.converged
    torch.testing.assert_close(
        roundoff_limited.solution,
        torch.ones(1, dtype=torch.float64),
    )

    with pytest.raises(ValueError, match="one finite vector"):
        minimize_dense_trust_region(lambda values: values.sum(), torch.ones(2, 2))
    with pytest.raises(ValueError, match="feasible"):
        minimize_dense_trust_region(
            lambda values: values.square().sum(),
            torch.ones(2),
            is_feasible=lambda values: bool((values < 0.0).all()),
        )
    with pytest.raises(ValueError, match="controls"):
        minimize_dense_trust_region(
            lambda values: values.square().sum(),
            torch.ones(2),
            acceptance_threshold=0.25,
        )
    with pytest.raises(ValueError, match="radii"):
        minimize_dense_trust_region(
            lambda values: values.square().sum(),
            torch.ones(2),
            initial_radius=-1.0,
        )
    with pytest.raises(ValueError, match="finite scalar"):
        minimize_dense_trust_region(lambda values: values, torch.ones(2))


def test_batched_dense_trust_region_vectorizes_independent_objectives():
    targets = torch.tensor(
        [[1.0, -2.0], [-0.5, 3.0], [2.0, 0.25]],
        dtype=torch.float64,
    )
    initial = torch.zeros_like(targets)
    result = minimize_batched_dense_trust_region(
        lambda values, centers: 0.5 * (values - centers).square().sum(dim=-1),
        initial,
        targets,
        gradient_tolerance=1.0e-11,
    )

    assert result.converged.tolist() == [True, True, True]
    torch.testing.assert_close(result.solution, targets, atol=2.0e-12, rtol=0.0)
    assert result.objective.max() <= 1.0e-22
    assert result.accepted_steps.min() > 0

    with pytest.raises(ValueError, match="shape"):
        minimize_batched_dense_trust_region(
            lambda values: values.square().sum(dim=-1),
            torch.ones(2),
        )
    with pytest.raises(ValueError, match="leading batch"):
        minimize_batched_dense_trust_region(
            lambda values, _: values.square().sum(dim=-1),
            torch.ones((2, 2)),
            torch.ones(3),
        )
    with pytest.raises(ValueError, match="return shape"):
        minimize_batched_dense_trust_region(
            lambda values: values.sum(),
            torch.ones((2, 2)),
        )
    with pytest.raises(ValueError, match="controls"):
        minimize_batched_dense_trust_region(
            lambda values: values.square().sum(dim=-1),
            torch.ones((2, 2)),
            max_iterations=0,
        )
    with pytest.raises(ValueError, match="not broadcastable"):
        minimize_batched_dense_trust_region(
            lambda values: values.square().sum(dim=-1),
            torch.ones((2, 2)),
            initial_radius=torch.ones(3),
        )
    with pytest.raises(ValueError, match="radii"):
        minimize_batched_dense_trust_region(
            lambda values: values.square().sum(dim=-1),
            torch.ones((2, 2)),
            initial_radius=-1.0,
        )
    with pytest.raises(ValueError, match="finite"):
        minimize_batched_dense_trust_region(
            lambda values: values.new_full((values.shape[0],), torch.nan),
            torch.ones((2, 2)),
        )
    with pytest.raises(ValueError, match="one Boolean"):
        minimize_batched_dense_trust_region(
            lambda values: values.square().sum(dim=-1),
            torch.ones((2, 2)),
            is_feasible=lambda values: torch.ones(
                values.shape[0],
                dtype=values.dtype,
            ),
        )
    with pytest.raises(ValueError, match="initial values must be feasible"):
        minimize_batched_dense_trust_region(
            lambda values: values.square().sum(dim=-1),
            torch.ones((2, 2)),
            is_feasible=lambda values: (values < 0.5).all(dim=-1),
        )

    bounded = minimize_batched_dense_trust_region(
        lambda values, centers: 0.5 * (values - centers).square().sum(dim=-1),
        torch.full((2, 1), 0.5, dtype=torch.float64),
        torch.tensor([[2.0], [0.75]], dtype=torch.float64),
        is_feasible=lambda values: ((values > 0.0) & (values < 1.0)).all(dim=-1),
        max_iterations=8,
    )
    assert ((bounded.solution > 0.0) & (bounded.solution < 1.0)).all()
    assert bounded.rejected_steps[0] > 0
    torch.testing.assert_close(
        bounded.solution[1],
        torch.tensor([0.75], dtype=torch.float64),
    )

    roundoff_limited = minimize_batched_dense_trust_region(
        lambda values: (
            values.new_full((values.shape[0],), 1.0e16) + (values - 1.0).square().sum(dim=-1)
        ),
        torch.zeros((2, 1), dtype=torch.float64),
        gradient_tolerance=1.0e-12,
    )
    assert roundoff_limited.converged.tolist() == [True, True]
    torch.testing.assert_close(
        roundoff_limited.solution,
        torch.ones((2, 1), dtype=torch.float64),
    )


def test_trust_region_quadratic_model_reuse_and_derivatives(subtests):
    calls = 0

    def objective(x):
        nonlocal calls
        calls += 1
        return (0.25 * x.pow(4) + 0.5 * x.square()).sum(dim=-1)

    # The bound rejects every step. Shrinking the radius leaves the
    # expansion point fixed, so only the value and one gradient are needed.
    initial = torch.tensor([0.75], dtype=torch.float64)
    rejected = minimize_dense_trust_region(
        objective, initial, is_feasible=lambda x: bool((x >= initial).all()), max_iterations=4
    )
    assert rejected.rejected_steps == 4 and not rejected.converged
    assert calls <= 2
    torch.testing.assert_close(rejected.solution, initial, rtol=0, atol=0)

    # Inside this radius the first step is exactly Newton's. Check the
    # diagnostics at the accepted point even when the iteration budget ends.
    for solver, data in (
        (minimize_dense_trust_region, [0.75]),
        (minimize_batched_dense_trust_region, [[0.75], [1.25]]),
    ):
        with subtests.test(solver=solver.__name__):
            x = torch.tensor(data, dtype=torch.float64, requires_grad=True)
            result = solver(objective, x, initial_radius=2.0, max_iterations=1)
            expected = 2 * x.pow(3) / (3 * x.square() + 1)
            y = expected.squeeze(-1)
            torch.testing.assert_close(result.objective, objective(expected), rtol=1e-13, atol=0)
            torch.testing.assert_close(result.gradient_norm, y.pow(3) + y, rtol=1e-13, atol=0)
            torch.testing.assert_close(
                result.minimum_hessian_eigenvalue, 3 * y.square() + 1, rtol=1e-13, atol=0
            )
            actual = result.solution
            torch.testing.assert_close(actual, expected, rtol=1e-13, atol=0)
            for _ in range(3):
                actual = torch.autograd.grad(actual.sum(), x, create_graph=True)[0]
                expected = torch.autograd.grad(expected.sum(), x, create_graph=True)[0]
                torch.testing.assert_close(actual, expected, rtol=1e-13, atol=2e-14)


def test_dense_trust_region_subproblem_covers_hard_and_shifted_cases():
    radius = torch.tensor(1.0, dtype=torch.float64)
    zero_gradient = torch.zeros(2, dtype=torch.float64)
    negative_identity = -torch.eye(2, dtype=torch.float64)
    hard_step = trust_region_module._dense_trust_region_step(
        zero_gradient,
        negative_identity,
        radius,
        subproblem_tolerance=1.0e-10,
        max_subproblem_iterations=80,
    )
    torch.testing.assert_close(torch.linalg.vector_norm(hard_step), radius)

    shifted_step = trust_region_module._dense_trust_region_step(
        torch.tensor([0.0, 2.0], dtype=torch.float64),
        torch.diag(torch.tensor([-1.0, 0.0], dtype=torch.float64)),
        torch.tensor(0.25, dtype=torch.float64),
        subproblem_tolerance=1.0e-10,
        max_subproblem_iterations=80,
    )
    assert torch.linalg.vector_norm(shifted_step) <= 0.25000001

    # A single expansion doubles the upper shift from 1 to 2. One
    # bisection then gives 1.5, hence a feasible step of -2.25 / 2.5.
    gradient = radius.new_tensor([2.25, 0.0])
    capped = trust_region_module._dense_trust_region_step(
        gradient,
        torch.eye(2, dtype=radius.dtype),
        radius,
        subproblem_tolerance=1.0e-12,
        max_subproblem_iterations=1,
    )
    torch.testing.assert_close(capped, radius.new_tensor([-0.9, 0.0]), rtol=0, atol=1e-14)
    assert torch.linalg.vector_norm(capped) < radius and gradient @ capped < 0


def test_trust_region_retains_minimum_norm_solution_along_a_flat_direction():
    # The quadratic depends only on s1+s2. Its minimum is attained along
    # s1+s2=0.5, and the unique minimum-norm step is (0.25, 0.25).
    gradient = torch.full((2,), -0.5, dtype=torch.float64)
    curvature = torch.ones((2, 2), dtype=torch.float64)
    for radius in (1.0, 3.0):
        step = trust_region_module._dense_trust_region_step(
            gradient,
            curvature,
            gradient.new_tensor(radius),
            subproblem_tolerance=1.0e-12,
            max_subproblem_iterations=80,
        )
        torch.testing.assert_close(step, torch.full_like(step, 0.25), rtol=1e-15, atol=0.0)
        torch.testing.assert_close(curvature @ step, -gradient, rtol=1e-15, atol=0.0)
