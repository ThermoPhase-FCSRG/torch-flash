from __future__ import annotations

import numpy as np
import pytest
import torch

import torch_flash.solvers.trust_region as trust_region_module
from torch_flash.flash.multiphase import solve_generalized_rachford_rice
from torch_flash.material_balance.rachford_rice import (
    rachford_rice,
    rachford_rice_numpy,
)
from torch_flash.solvers import (
    batched_damped_newton,
    damped_newton,
    minimize_batched_dense_trust_region,
    minimize_dense_trust_region,
)


def test_rachford_rice_known_solution_and_gradient():
    composition = torch.tensor([0.4, 0.6], dtype=torch.float64)
    k_values = torch.tensor([2.0, 0.5], dtype=torch.float64, requires_grad=True)
    result = rachford_rice(composition, k_values)
    torch.testing.assert_close(result.vapor_fraction, torch.tensor(0.2, dtype=torch.float64))
    torch.testing.assert_close(result.liquid_fraction, torch.tensor(0.8, dtype=torch.float64))
    torch.testing.assert_close(
        result.liquid_composition.sum(),
        composition.new_tensor(1.0),
    )
    torch.testing.assert_close(
        result.vapor_composition.sum(),
        composition.new_tensor(1.0),
    )
    result.vapor_fraction.backward()
    assert k_values.grad is not None
    assert torch.isfinite(k_values.grad).all()
    assert bool(result.converged)


def test_rachford_rice_batch_and_bisection_path():
    composition = torch.tensor([[0.4, 0.6], [0.6, 0.4]], dtype=torch.float64)
    k_values = torch.tensor([[2.0, 0.5], [4.0, 0.25]], dtype=torch.float64)
    result = rachford_rice(composition, k_values, max_iterations=100)
    assert result.vapor_fraction.shape == (2,)
    assert bool(result.converged.all())
    assert result.iterations > 0
    with pytest.raises(ValueError, match="strictly positive"):
        rachford_rice(
            torch.tensor([0.4, 0.6]),
            torch.tensor([2, 0]),
        )


@pytest.mark.parametrize(
    ("composition", "k_values", "message"),
    [
        ([0.5, 0.5], [2.0], "same shape"),
        ([0.5, 0.5], [2.0, 0.0], "strictly positive"),
        ([0.5, 0.5], [2.0, float("nan")], "finite"),
        ([0.5, 0.5], [2.0, 3.0], "Kmin"),
        ([0.5, 0.5], [0.2, 0.3], "Kmin"),
    ],
)
def test_rachford_rice_validation(composition, k_values, message):
    with pytest.raises(ValueError, match=message):
        rachford_rice(torch.tensor(composition), torch.tensor(k_values))


def test_numpy_contest_wrapper_signature_and_errors():
    iterations, vapor, liquid, beta_v, beta_l = rachford_rice_numpy(
        np.array([0.4, 0.6]),
        np.array([2.0, 0.5]),
    )
    assert iterations == 1
    np.testing.assert_allclose(vapor.sum(), 1.0, rtol=0.0, atol=1.0e-15)
    np.testing.assert_allclose(liquid.sum(), 1.0, rtol=0.0, atol=1.0e-15)
    np.testing.assert_allclose(beta_v + beta_l, 1.0)
    with pytest.raises(ValueError, match="one-dimensional"):
        rachford_rice_numpy(np.ones((1, 2)), np.ones(2))
    with pytest.raises(ValueError, match="finite root"):
        rachford_rice_numpy(np.array([0.5, 0.5]), np.array([2.0, 3.0]))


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


@pytest.mark.parametrize(
    ("composition", "k_values", "message"),
    [
        (torch.ones((1, 2)), torch.ones((2, 2)), "composition vector"),
        (torch.ones(2), torch.ones((2, 3)), "component dimension"),
        (torch.ones(2), torch.tensor([[1.0, 0.0]]), "positive"),
    ],
)
def test_generalized_rachford_rice_validation(composition, k_values, message):
    with pytest.raises(ValueError, match=message):
        solve_generalized_rachford_rice(composition, k_values)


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
