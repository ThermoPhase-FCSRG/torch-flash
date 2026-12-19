"""Second and higher state derivatives of the scalar Helmholtz kernels."""

from copy import deepcopy
from functools import partial

import pytest
import torch

from torch_flash.eos import eoscg2021, gerg2008
from torch_flash.eos.multiparameter import MultiparameterEOS

_METHODS = ("alpha_residual", "alpha_residual_delta", "pressure", "residual_helmholtz_rt")
_CASES = (
    (
        gerg2008,
        ("methane", "nitrogen", "ethane", "carbon_dioxide"),
        325.0,
        6400.0,
        [1.7, 0.3, 0.2, 0.4],
    ),
    (eoscg2021, ("ammonia", "water", "carbon_dioxide"), 500.0, 3500.0, [0.25, 0.45, 1.55]),
)


class _TensorEOS(MultiparameterEOS):
    """Use only the tensor equations for the independent forward-over-reverse oracle."""


def _functions(case, method, *, absent=False, coupled=False):
    factory, names, temperature, density, amounts = case
    model = factory(names, dtype=torch.float64, device="cpu")
    reference = deepcopy(model)
    reference.__class__ = _TensorEOS
    point = torch.tensor([1.0, 1.0, *amounts], dtype=torch.float64)
    if absent:
        # At two simultaneously absent species the pair term has no
        # unique limiting Hessian. Compare the tensor masking convention.
        point[3:-1] = 0
    total = point[2:].sum()
    coordinate = density
    if method == "pressure":
        coordinate = 1 / density
    elif method == "residual_helmholtz_rt":
        coordinate = total / density

    def response(eos, q):
        # The first two variables scale T and the method's density or volume.
        # The remaining coordinates are independent mole amounts.
        t, y, n = temperature * q[0], coordinate * q[1], q[2:]
        if coupled:
            # Connect the arguments through two nonlinear paths. The outer
            # graph must account for T -> n -> y as well as T -> y.
            n = n * torch.exp((t / temperature - 1) * n)
            y = y * (n.sum() / total) * (temperature / t).square()
        value = getattr(eos, method)(t, y, n)
        return value / 1e7 if method == "pressure" else value

    return partial(response, model), partial(response, reference), point


def _hessian(evaluate, point):
    q = point.clone().requires_grad_()
    (gradient,) = torch.autograd.grad(evaluate(q), q, create_graph=True)
    # First apply a single cotangent, then reuse the derivative graph
    # with one independent seed per component of the first gradient.
    direction = torch.linspace(-0.45, 0.75, q.numel(), dtype=q.dtype)
    (product,) = torch.autograd.grad(gradient, q, direction, retain_graph=True)
    basis = torch.eye(q.numel(), dtype=q.dtype)
    (hessian,) = torch.autograd.grad(gradient, q, basis, is_grads_batched=True)
    torch.testing.assert_close(product, direction @ hessian, rtol=5e-12, atol=2e-12)
    return gradient.detach(), hessian


@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("absent", [False, True])
def test_batched_second_cotangents_and_scaling(case, method, absent):
    evaluate, reference, point = _functions(case, method, absent=absent)
    gradient, hessian = _hessian(evaluate, point)
    expected = torch.func.hessian(reference)(point)
    torch.testing.assert_close(hessian, expected, rtol=5e-12, atol=2e-12)
    torch.testing.assert_close(hessian, hessian.T, rtol=5e-12, atol=2e-12)

    # Intensive properties are invariant to rescaling n. The extensive
    # energy scales linearly when V and n are rescaled together. Differentiate
    # those identities to obtain the Hessian action on the scaling direction.
    direction = point.clone()
    target = torch.zeros_like(point)
    if method == "residual_helmholtz_rt":
        direction[0] = 0
        target[0] = gradient[0]
    else:
        direction[:2] = 0
        target[2:] = -gradient[2:]
    torch.testing.assert_close(hessian @ direction, target, rtol=5e-12, atol=2e-12)


def _tangent(function, direction, point):
    return torch.func.jvp(function, (point,), (direction,))[1]


@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("method", _METHODS)
def test_mixed_higher_derivatives_with_nonlinear_cotangent(case, method):
    evaluate, reference, point = _functions(case, method, coupled=True)
    q = point.clone().requires_grad_()
    value = evaluate(q)
    # Use the exact derivative of the outer loss as a nonconstant seed.
    seed = value.sin() + value.square()
    (actual,) = torch.autograd.grad(value, q, seed, create_graph=True)

    def loss(current):
        v = reference(current)
        return -v.cos() + v.pow(3) / 3

    expected = torch.func.grad(loss)
    direction = torch.linspace(-0.13, 0.21, point.numel(), dtype=point.dtype)
    order = 4 if method == "alpha_residual" and case[0] is gerg2008 else 3
    for degree in range(2, order + 1):
        mixed = direction.roll(degree)
        (actual,) = torch.autograd.grad(actual, q, mixed, create_graph=degree < order)
        expected = partial(_tangent, expected, mixed)
    torch.testing.assert_close(actual, expected(point), rtol=5e-12, atol=2e-12)


def test_helmholtz_hessian_regression(num_regression):
    rows = []
    for case in _CASES:
        for method in _METHODS:
            evaluate, _, point = _functions(case, method)
            _, hessian = _hessian(evaluate, point)
            rows.append(hessian[[0, 0, 0, 1, 1, 2, 2], [0, 1, 2, 1, 2, 2, 3]])
    fields = ("TT", "Ty", "Tn1", "yy", "yn1", "n1n1", "n1n2")
    num_regression.check(
        dict(zip(fields, torch.stack(rows).T.numpy(), strict=True)),
        default_tolerance={"rtol": 1e-10, "atol": 1e-13},
    )


def test_legacy_scalar_extension_defers_matrix_tasks(monkeypatch):
    from torch_flash.eos import _helmholtz_cpu

    model = gerg2008(("methane", "nitrogen"), dtype=torch.float64, device="cpu")
    t = torch.tensor(325.0, dtype=torch.float64)
    rho, x = t.new_tensor(900.0), t.new_tensor([0.75, 0.25])
    expected = model.alpha_residual_hessian(t, rho, x)
    monkeypatch.setattr(_helmholtz_cpu, "Kernel", object)
    torch.testing.assert_close(
        model.alpha_residual_hessian(t, rho, x), expected, rtol=2e-12, atol=1e-18
    )


def test_native_temperature_curvature_near_cancellation():
    """Study 41 case 74. Independent 85-digit result from verify_helmholtz_curvature.py."""
    from torch_flash.eos import _helmholtz_cpu

    kernel = _helmholtz_cpu.Kernel
    if not getattr(kernel, "supports_hessians", False):
        pytest.skip("Requires native Hessian kernels")
    model = eoscg2021(("carbon_dioxide", "hydrogen", "water"), dtype=torch.float64, device="cpu")
    t = torch.tensor(390.0, dtype=torch.float64)
    rho = t.new_tensor(14000.0)
    balance = (1 - 0.98) / 2
    x = t.new_tensor([0.98, balance, balance])
    expected = t.new_tensor(-0.04461396556690570313158910120528)
    hessian = model.pressure_hessian(t, rho, x)
    torch.testing.assert_close(hessian[0, 0], expected, rtol=2e-12, atol=5e-14)
    if hasattr(kernel, "tracked"):
        t.requires_grad_()
        p = model.pressure(t, rho.reciprocal(), x)
        (pt,) = torch.autograd.grad(p, t, create_graph=True)
        (ptt,) = torch.autograd.grad(pt, t)
        torch.testing.assert_close(ptt, expected, rtol=2e-12, atol=5e-14)


def test_portable_derivative_graph_contract(monkeypatch):
    """Exercise the graph callbacks even when the native extension is absent."""
    from unittest.mock import Mock

    from torch_flash.eos import _helmholtz_cpu

    model = gerg2008(("methane", "nitrogen"), dtype=torch.float64, device="cpu")
    t = torch.tensor(320.0, dtype=torch.float64, requires_grad=True)
    rho = t.new_tensor(1000.0, requires_grad=True)
    x = t.new_tensor([0.72, 0.28])
    expected = model.alpha_residual_hessian(t, rho, x)
    torch.testing.assert_close(expected, expected.T, rtol=2e-12, atol=1e-18)
    kernel = Mock()
    kernel.current.return_value = True
    kernel.hessian.return_value = expected.detach()
    callback = _helmholtz_cpu._DerivativeGraph(model, kernel, "alpha")
    torch.testing.assert_close(callback.hessian(t, rho, x), expected)
    kernel.hessian.assert_called_once_with("alpha", t, rho, x)
    direction = t.new_tensor(-0.7)
    dt, drho, dx = callback(t, rho, x, None, (direction, None, None))
    assert dx is None
    torch.testing.assert_close(
        torch.stack((dt, drho)), expected[0] * direction, rtol=2e-12, atol=1e-18
    )
    torch.testing.assert_close(
        torch.autograd.grad(drho, t),
        torch.autograd.grad(expected[0, 1] * direction, t),
        rtol=2e-12,
        atol=1e-20,
    )
    # A modification between building the first graph and requesting a
    # differentiable Hessian must be rejected before any recomputation.
    kernel.current.return_value = False
    with pytest.raises(RuntimeError, match="Helmholtz coefficients changed"):
        callback(t, rho, x, None, (None, direction, None))

    # Verify the order of the matrix axes at the independent wheel boundary.
    kernel.current.return_value = True
    kernel.evaluate.return_value = expected.detach().flatten().tolist()
    monkeypatch.setattr(_helmholtz_cpu, "Kernel", Mock(return_value=kernel, supports_hessians=True))
    t, rho = t.detach(), rho.detach()
    torch.testing.assert_close(model.alpha_residual_hessian(t, rho, x), expected)
    kernel.evaluate.assert_called_once_with(
        "alpha_hessian", t.item(), rho.item(), x.tolist(), False
    )
