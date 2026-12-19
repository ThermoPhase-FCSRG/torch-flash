"""Implicit equilibrium derivatives, initial guesses and unfinished solves."""

from functools import partial

import pytest
import torch

import torch_flash as tf
from torch_flash.flash._implicit import _attach_roots

DTYPE = torch.float64


def _observable(point, model, operation, n):
    t, p, q = point.unbind(-1)
    feed = (
        torch.stack((q, 1 - q), dim=-1)
        if n == 2
        else torch.stack((0.8 * q, 0.8 * (1 - q), torch.full_like(q, 0.2)), dim=-1)
    )
    state = tf.ChemicalState(t.reshape(-1), p.reshape(-1) * 1e6, feed)
    if operation == "stability":
        result = tf.batched_tangent_plane_stability(model, state, tolerance=1e-12)
        assert bool(result.converged.all() & ~result.stable.any())
        return result.minimum_tpd.reshape(t.shape)
    result = tf.batched_two_phase_flash(model, state, substitution_iterations=0, tolerance=1e-12)
    assert bool(result.converged.all()) and result.iterations > 1
    return result.vapor_fraction.reshape(t.shape)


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
            # Evaluate both sides of all three differences together. Differentiate
            # each difference separately so a wrong Hessian row cannot cancel out.
            step = 1e-5
            directions = torch.eye(3, dtype=DTYPE)
            offsets = step * directions
            low, high = evaluate(torch.cat((point - offsets, point + offsets))).chunk(2)
            fd = (high - low) / (2 * step)
            torch.testing.assert_close(fd, jacobian, rtol=1e-7, atol=2e-10)
            change = torch.autograd.grad(fd, point, directions, is_grads_batched=True)[0]
            torch.testing.assert_close(change, hessian, rtol=1e-7, atol=2e-9)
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


def _check_temperature_derivatives(value, reference, temperature):
    """Compare through curvature and require a finite third derivative on each path."""
    for _ in range(3):
        torch.testing.assert_close(value, reference, rtol=1e-8, atol=2e-11)
        value, reference = (
            torch.autograd.grad(result, temperature, create_graph=True)[0]
            for result in (value, reference)
        )
    assert torch.isfinite(value) and torch.isfinite(reference)


@pytest.fixture
def tracked_state(two_phase_state):
    """Give each derivative comparison an independent temperature leaf."""
    temperature = two_phase_state.temperature.clone().requires_grad_()
    return temperature, tf.ChemicalState(
        temperature, two_phase_state.pressure, two_phase_state.composition
    )


def test_general_flash_matches_implicit_pr78(binary_model, tracked_state):
    """An explicit start forces the model-independent flash even on CPU."""
    temperature, state = tracked_state
    actual = tf.two_phase_flash(
        binary_model,
        state,
        initial_k_values=temperature.new_tensor([3.0, 0.15]),
        check_stability=False,
        tolerance=1e-12,
        raise_on_failure=True,
    )
    expected = tf.two_phase_flash(binary_model, state)
    assert actual.converged and expected.converged
    _check_temperature_derivatives(
        actual.phase_fractions[1], expected.phase_fractions[1], temperature
    )


def test_general_minimizers_match_implicit_pr78(binary_model, tracked_state, subtests):
    temperature, state = tracked_state
    trials = (temperature.new_tensor([0.95, 0.05]), temperature.new_tensor([0.05, 0.95]))
    expected = tf.tangent_plane_stability(binary_model, state)
    assert expected.converged and not expected.stable
    # Both minimizers share the same stationary point, expressed in different objectives.
    for minimizer in ("line-search-newton", "trust-region"):
        with subtests.test(minimizer=minimizer):
            actual = tf.tangent_plane_stability(
                binary_model,
                state,
                initial_compositions=trials,
                minimizer=minimizer,
                tolerance=1e-10,
            )
            assert actual.converged and not actual.stable
            reference = expected.minimum_tpd
            if minimizer == "trust-region":
                reference = -torch.expm1(-reference)
            _check_temperature_derivatives(actual.minimum_tpd, reference, temperature)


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
