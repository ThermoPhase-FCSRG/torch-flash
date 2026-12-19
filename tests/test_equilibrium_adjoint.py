"""Check derivatives of the returned equilibrium rather than its initialization."""

from functools import partial

import pytest
import torch

import torch_flash as tf
from torch_flash.flash._implicit import _attach_roots

DTYPE = torch.float64


def _observable(point, model, operation, n):
    t, p, q = point
    feed = (
        torch.stack((q, 1 - q))
        if n == 2
        else torch.stack((0.8 * q, 0.8 * (1 - q), q.new_tensor(0.2)))
    )
    state = tf.ChemicalState(t[None], p[None] * 1e6, feed)
    if operation == "stability":
        result = tf.batched_tangent_plane_stability(model, state, tolerance=1e-12)
        assert bool(result.converged.all() & ~result.stable.any())
        return result.minimum_tpd[0]
    result = tf.batched_two_phase_flash(model, state, substitution_iterations=0, tolerance=1e-12)
    assert bool(result.converged.all()) and result.iterations > 1
    return result.vapor_fraction[0]


def test_batched_equilibrium_derivatives(num_regression):
    point = torch.tensor([270.0, 3.0, 0.5], dtype=DTYPE, requires_grad=True)
    rows = []
    for n in (2, 3):
        model = tf.peng_robinson_1978(tf.component_set(("methane", "n_butane", "ethane")[:n]))
        for operation in ("newton", "stability"):
            evaluate = partial(_observable, model=model, operation=operation, n=n)
            jacobian = torch.func.jacrev(evaluate)(point)
            torch.testing.assert_close(
                torch.func.jacfwd(evaluate)(point), jacobian, atol=1e-13, rtol=1e-11
            )
            assert jacobian[0].abs() > 1e-4
            hessian = torch.func.hessian(evaluate)(point)
            torch.testing.assert_close(hessian.T, hessian, atol=1e-12, rtol=1e-10)
            # Central differences for value and gradient on the same branch.
            step = 1e-5
            for i, direction in enumerate(torch.eye(3, dtype=DTYPE)):
                lower, upper = (point + sign * step * direction for sign in (-1, 1))
                low, high = evaluate(lower), evaluate(upper)
                fd = (high - low) / (2 * step)
                torch.testing.assert_close(fd, jacobian[i], rtol=1e-7, atol=2e-10)
                change = torch.autograd.grad((high - low) / (2 * step), point)[0]
                torch.testing.assert_close(change, hessian[i], rtol=1e-7, atol=2e-9)
            rows.append(torch.cat((evaluate(point)[None], jacobian, hessian.diag())).detach())
    fields = ("value", "dT", "dP_MPa", "dq", "dTT", "dPP", "dqq")
    num_regression.check(
        dict(zip(fields, torch.stack(rows).T.numpy(), strict=True)),
        default_tolerance={"rtol": 1e-10, "atol": 5e-14},
    )


def test_mixed_simple_singular_and_truncated_roots():
    parameter = torch.tensor([[4.0], [0.0], [2.0]], dtype=DTYPE, requires_grad=True)
    estimate = parameter / 2
    result = _attach_roots(
        lambda q: q.square() - parameter, estimate, torch.tensor([True, True, False])
    )
    assert torch.equal(result, estimate)
    actual = torch.autograd.grad(result.sum(), parameter)[0]
    torch.testing.assert_close(actual[:, 0], parameter.new_tensor([0.25, 0.5, 0.5]), atol=0, rtol=0)


@pytest.mark.parametrize("operation", ["stability", "flash"])
def test_seeds_do_not_change_regular_equilibrium(binary_model, two_phase_state, operation):
    t, p, z = two_phase_state.temperature, two_phase_state.pressure, two_phase_state.composition
    state = tf.ChemicalState(t[None], p[None], z)
    if operation == "stability":
        trial = z.new_tensor([[0.98, 0.02], [0.02, 0.98]], requires_grad=True)
        result = tf.batched_tangent_plane_stability(
            binary_model, state, initial_compositions=trial, tolerance=1e-11
        )
        value = result.minimum_tpd
    else:
        trial = z.new_tensor([[3.0, 0.15]], requires_grad=True)
        result = tf.batched_two_phase_flash(
            binary_model, state, initial_k_values=trial, tolerance=1e-11
        )
        value = result.vapor_fraction
    assert bool(result.converged.all())
    assert torch.equal(torch.autograd.grad(value.sum(), trial)[0], torch.zeros_like(trial))


@pytest.mark.parametrize("kind", ["flash", "line-search-newton", "trust-region"])
def test_general_branch_matches_implicit_pr78(binary_model, two_phase_state, kind):
    """Explicit starts force the model-independent paths even on CPU."""
    t = two_phase_state.temperature.clone().requires_grad_()
    state = tf.ChemicalState(t, two_phase_state.pressure, two_phase_state.composition)
    if kind == "flash":
        actual = tf.two_phase_flash(
            binary_model,
            state,
            initial_k_values=t.new_tensor([3.0, 0.15]),
            check_stability=False,
            tolerance=1e-12,
            raise_on_failure=True,
        )
        expected = tf.two_phase_flash(binary_model, state)
        value, reference = (result.phase_fractions[1] for result in (actual, expected))
    else:
        actual = tf.tangent_plane_stability(
            binary_model,
            state,
            initial_compositions=(t.new_tensor([0.95, 0.05]), t.new_tensor([0.05, 0.95])),
            minimizer=kind,
            tolerance=1e-10,
        )
        expected = tf.tangent_plane_stability(binary_model, state)
        assert actual.converged and not actual.stable
        value, reference = actual.minimum_tpd, expected.minimum_tpd
        if kind == "trust-region":
            reference = -torch.expm1(-reference)
    for _ in range(3):
        torch.testing.assert_close(value, reference, rtol=1e-8, atol=2e-11)
        value, reference = (
            torch.autograd.grad(a, t, create_graph=True)[0] for a in (value, reference)
        )


def test_unfinished_stability_differentiates_executed_step(binary_model, two_phase_state):
    def partial_search(t):
        state = tf.ChemicalState(
            t[None], two_phase_state.pressure[None], two_phase_state.composition
        )
        result = tf.batched_tangent_plane_stability(
            binary_model,
            state,
            initial_compositions=t.new_tensor([[0.8, 0.2]]),
            max_iterations=1,
            tolerance=1e-14,
        )
        assert not bool(result.converged.any())
        return result.trial_composition[0, 0]

    t = two_phase_state.temperature.clone().requires_grad_()
    assert torch.autograd.gradcheck(partial_search, (t,), eps=1e-4, rtol=1e-7, atol=1e-10)
