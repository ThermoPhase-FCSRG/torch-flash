"""Transform cotangents after building an eager Helmholtz gradient graph."""

import pytest
import torch
from torch.autograd import forward_ad

from torch_flash.eos import _helmholtz_cpu, gerg2008


def _state():
    model = gerg2008(("methane", "ethane"), dtype=torch.float64, device="cpu")
    temperature = torch.tensor(315.0, dtype=torch.float64)
    return model, temperature, temperature.new_tensor(1.0), temperature.new_tensor([800.0, 200.0])


@pytest.fixture
def amount_product():
    model, temperature, volume, amounts = _state()

    def energy(n):
        return model.residual_helmholtz_rt(temperature, volume, n)

    # Forward-over-reverse uses the tensor equations independently of the
    # eager graph. Its Hessian maps both the primal and the tangent direction.
    hessian = torch.func.hessian(energy)(amounts)
    directions = amounts.new_tensor([[-0.3, 0.0], [0.55, 0.4]])
    amounts.requires_grad_()
    (gradient,) = torch.autograd.grad(energy(amounts), amounts, create_graph=True)

    def product(direction):
        return torch.autograd.grad(gradient, amounts, direction, retain_graph=True)[0]

    return product, directions, directions @ hessian.T


def test_vmap_of_retained_product(amount_product):
    product, directions, expected = amount_product
    torch.testing.assert_close(torch.vmap(product)(directions), expected, rtol=2e-12, atol=1e-16)


def test_jvp_of_retained_product(amount_product):
    product, (primal, tangent), expected = amount_product
    result = torch.func.jvp(product, (primal,), (tangent,))
    torch.testing.assert_close(torch.stack(result), expected, rtol=2e-12, atol=1e-16)


def test_dual_cotangent_of_retained_product(amount_product):
    product, (primal, tangent), expected = amount_product
    with forward_ad.dual_level():
        result = forward_ad.unpack_dual(product(forward_ad.make_dual(primal, tangent)))
        assert result.tangent is not None
        torch.testing.assert_close(torch.stack(result), expected, rtol=2e-12, atol=1e-16)


@pytest.mark.skipif(
    not hasattr(_helmholtz_cpu.Kernel, "tracked"),
    reason="Sparse cotangents require the native LibTorch pullback",
)
def test_sparse_cotangent_of_retained_product(amount_product):
    product, directions, expected = amount_product
    actual = product(directions[0].to_sparse())
    torch.testing.assert_close(actual, expected[0], rtol=2e-12, atol=1e-16)


@pytest.mark.parametrize("order", [1, 2])
def test_fixed_composition_dual_scalar_seed(order):
    model, temperature, volume, amounts = _state()

    def energy(t):
        return model.residual_helmholtz_rt(t, volume, amounts)

    derivative = torch.func.grad(energy) if order == 1 else torch.func.hessian(energy)
    expected = derivative(temperature)
    temperature.requires_grad_()
    output = energy(temperature)
    if order == 2:
        (output,) = torch.autograd.grad(output, temperature, create_graph=True)
    # The primal is one, but treating the seed as a constant loses its tangent.
    weights = temperature.new_tensor([1.0, -0.45])
    with forward_ad.dual_level():
        seed = forward_ad.make_dual(*weights)
        (actual,) = torch.autograd.grad(output, temperature, seed)
        result = forward_ad.unpack_dual(actual)
        assert result.tangent is not None
        torch.testing.assert_close(torch.stack(result), weights * expected, rtol=2e-12, atol=1e-16)


def test_freezing_amounts_preserves_temperature_curvature():
    model, temperature, volume, amounts = _state()

    def energy(t):
        return model.residual_helmholtz_rt(t, volume, amounts)

    expected = torch.func.hessian(energy)(temperature)
    temperature.requires_grad_()
    amounts.requires_grad_()
    (slope,) = torch.autograd.grad(energy(temperature), temperature, create_graph=True)
    amounts.requires_grad_(False)
    (curvature,) = torch.autograd.grad(slope, temperature)
    torch.testing.assert_close(curvature, expected, rtol=2e-12, atol=1e-16)
