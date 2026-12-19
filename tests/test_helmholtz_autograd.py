"""Eager pullbacks for scalar Helmholtz kernels, including repeated reverse passes."""

from copy import deepcopy

import pytest
import torch

from torch_flash.eos import eoscg2021, gerg2008
from torch_flash.eos.multiparameter import MultiparameterEOS

_METHODS = ("alpha_residual", "alpha_residual_delta", "pressure", "residual_helmholtz_rt")
_CASES = (
    (gerg2008, ("methane", "ethane", "nitrogen"), 303.0, 4200.0, [2.5, 0.7, 0.4]),
    (eoscg2021, ("carbon_dioxide", "water", "ammonia"), 483.0, 3200.0, [1.8, 0.4, 0.2]),
)


class _TensorEOS(MultiparameterEOS):
    """Evaluate the tensor equations independently of any native pullback."""


def _setup(case, method, *, absent=False):
    factory, names, temperature, density, amounts = case
    model = factory(names, device="cpu", dtype=torch.float64)
    reference = deepcopy(model)
    reference.__class__ = _TensorEOS
    n = torch.tensor(amounts, dtype=torch.float64)
    if absent:
        n[1] = 0.0
    # Pressure takes molar volume, extensive energy takes total volume.
    # Keep this coordinate independent of n when differentiating.
    coordinate = density
    if method == "pressure":
        coordinate = 1 / density
    elif method == "residual_helmholtz_rt":
        coordinate = float(n.sum()) / density
    inputs = n.new_tensor(temperature), n.new_tensor(coordinate), n
    return getattr(model, method), getattr(reference, method), inputs


@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("active", [(2, 0), (1,), (0, 1, 2)])
def test_reused_graph_respects_hooks_and_requested_inputs(case, method, active):
    evaluate, reference, inputs = _setup(case, method, absent=True)
    variables = tuple(inputs[i].requires_grad_() for i in active)
    expected = torch.autograd.grad(reference(*inputs), variables)
    value = evaluate(*inputs)
    # A hook on the scalar output changes the cotangent seen by the kernel.
    handle = value.register_hook(lambda seed: -0.375 * seed)
    seed = value.new_tensor(1.625)
    hooked = torch.autograd.grad(value, variables, seed, retain_graph=True)
    handle.remove()
    for result, derivative in zip(hooked, expected, strict=True):
        torch.testing.assert_close(result, -0.375 * seed * derivative, rtol=2e-12, atol=1e-14)

    # Reuse the graph with a different seed and request only one input.
    (single,) = torch.autograd.grad(value, variables[-1], -seed)
    torch.testing.assert_close(single, -seed * expected[-1], rtol=2e-12, atol=1e-14)
    assert all(v.grad is None for v in variables)


@pytest.mark.parametrize("method", _METHODS)
def test_batched_cotangents_of_one_scalar_output(method):
    evaluate, reference, inputs = _setup(_CASES[0], method)
    inputs = tuple(x.requires_grad_() for x in inputs)
    gradients = torch.autograd.grad(reference(*inputs), inputs)
    seeds = inputs[0].new_tensor([1.0, -1.0, 0.0, 0.34])
    actual = torch.autograd.grad(evaluate(*inputs), inputs, seeds, is_grads_batched=True)
    for derivative, result in zip(gradients, actual, strict=True):
        expected = seeds[:, None] * derivative if derivative.ndim else seeds * derivative
        torch.testing.assert_close(result, expected, rtol=2e-12, atol=1e-14)


def _along(gradients, direction):
    return sum((g * d).sum() for g, d in zip(gradients, direction, strict=True))


@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("method", _METHODS)
def test_retained_reverse_graph_through_third_order(case, method):
    evaluate, reference, inputs = _setup(case, method)
    t, coordinate, n = inputs
    direction = (t.new_tensor(-17.0), 0.13 * coordinate, n.new_tensor([0.3, -0.15, 0.07]))

    def path(step):
        return reference(*(x + step * d for x, d in zip(inputs, direction, strict=True)))

    # Forward-mode differentiation of the tensor reference along an
    # affine path gives independent first, second and third derivatives.
    origin = t.new_zeros(())
    derivative = torch.func.jacfwd(path)
    curvature = torch.func.jacfwd(derivative)
    third = torch.func.jacfwd(curvature)
    target = torch.stack((derivative(origin), curvature(origin), third(origin)))
    _, tangent = torch.func.jvp(evaluate, inputs, direction)
    torch.testing.assert_close(tangent, target[0], rtol=2e-12, atol=1e-14)

    inputs = tuple(x.requires_grad_() for x in inputs)
    value = evaluate(*inputs)
    seed = t.new_tensor(-0.73, requires_grad=True)
    fast = torch.autograd.grad(value, inputs, seed, retain_graph=True)
    first = _along(torch.autograd.grad(value, inputs, seed, create_graph=True), direction)
    (seed_derivative,) = torch.autograd.grad(first, seed, retain_graph=True)
    second = _along(torch.autograd.grad(first, inputs, create_graph=True), direction)
    highest = _along(torch.autograd.grad(second, inputs), direction)
    torch.testing.assert_close(seed_derivative, target[0], rtol=2e-12, atol=1e-14)
    torch.testing.assert_close(_along(fast, direction), first, rtol=2e-12, atol=1e-14)
    torch.testing.assert_close(
        torch.stack((first, second, highest)), seed * target, rtol=5e-12, atol=1e-13
    )


def test_helmholtz_autograd_regression(num_regression):
    rows = []
    for case in _CASES:
        for method in _METHODS:
            evaluate, _, inputs = _setup(case, method)
            inputs = tuple(x.requires_grad_() for x in inputs)
            value = evaluate(*inputs)
            dt, dy, dn = torch.autograd.grad(value, inputs)
            rows.append(torch.stack((value.detach(), dt, dy, *dn)))
    columns = ("value", "dT", "d_coordinate", "dn1", "dn2", "dn3")
    num_regression.check(
        dict(zip(columns, torch.stack(rows).T.numpy(), strict=True)),
        default_tolerance={"rtol": 1e-10, "atol": 1e-14},
    )


@pytest.mark.parametrize("method", _METHODS)
def test_higher_derivatives_with_dependent_arguments(method):
    """The local partial must not differentiate a second time through its siblings."""
    evaluate, reference, (t, y, x) = _setup(_CASES[1], method)

    def derivatives(function):
        temperature = t.clone().requires_grad_()
        coordinate = y * (temperature / t).square()
        value = function(temperature, coordinate, x)
        (slope,) = torch.autograd.grad(value, temperature, create_graph=True)
        (curvature,) = torch.autograd.grad(slope, temperature)
        return slope, curvature

    torch.testing.assert_close(
        derivatives(evaluate), derivatives(reference), rtol=2e-12, atol=1e-14
    )


def test_batched_seeds_keep_a_second_derivative():
    evaluate, reference, (t, rho, x) = _setup(_CASES[0], "alpha_residual")
    rho.requires_grad_()
    seeds = rho.new_tensor([1.0, -1.0, 0.0, 0.37])
    (gradients,) = torch.autograd.grad(
        evaluate(t, rho, x), rho, seeds, is_grads_batched=True, create_graph=True
    )
    (second,) = torch.autograd.grad(gradients, rho, seeds)
    (first,) = torch.autograd.grad(reference(t, rho, x), rho, create_graph=True)
    (target,) = torch.autograd.grad(first, rho)
    torch.testing.assert_close(gradients, first * seeds, rtol=2e-12, atol=1e-14)
    torch.testing.assert_close(second, target * seeds.square().sum(), rtol=2e-12, atol=1e-16)


@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("method", _METHODS)
def test_scalar_gradcheck_and_gradgradcheck(case, method):
    """Check finite differences and propagation of undefined incoming gradients."""
    evaluate, _, (t, y, x) = _setup(case, method)
    # Perturb dimensionless inputs so that a common step resolves both
    # molar volumes and temperatures. Scale pressure to units of 10 MPa.
    scale = 1e7 if method == "pressure" else 1.0

    def response(temperature, coordinate, amounts):
        return evaluate(t * temperature, y * coordinate, x * amounts) / scale

    inputs = tuple(torch.ones_like(v, requires_grad=True) for v in (t, y, x))
    assert torch.autograd.gradcheck(response, inputs, atol=3e-9, rtol=2e-7)
    seed = t.new_tensor(0.83, requires_grad=True)
    assert torch.autograd.gradgradcheck(response, inputs, grad_outputs=seed, atol=8e-9, rtol=3e-7)


def test_scalar_backward_validates_mutation_and_graph_lifetime():
    evaluate, _, (t, rho, x) = _setup(_CASES[0], "pressure")
    t.requires_grad_()
    value = evaluate(t, rho, x)
    with torch.no_grad():
        t.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(value, t)
    value = evaluate(t, rho, x)
    torch.autograd.grad(value, t)
    with pytest.raises(RuntimeError, match="backward through the graph a second time"):
        torch.autograd.grad(value, t)
