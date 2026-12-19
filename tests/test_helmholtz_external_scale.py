"""External scaling of the extensive residual energy in scalar reverse mode."""

from functools import partial

import pytest
import torch

from torch_flash.eos import eoscg2021, gerg2008

_CASES = [
    (gerg2008, ("methane", "nitrogen", "ethane", "carbon_dioxide")),
    (eoscg2021, ("carbon_dioxide", "hydrogen", "water")),
]
_LIMITS = {"rtol": 2e-12, "atol": 5e-14}


def _tensor_energy(model, temperature, volume, amounts):
    # A^r = RT N alpha^r. The molar API normalizes amounts internally.
    # torch.func forces the tensor equations, independently of both scalar nodes.
    total = amounts.sum(-1)
    alpha = model.alpha_residual(temperature, total / volume, amounts)
    return model.gas_constant * temperature * total * alpha


def _directional(function, direction, point):
    return torch.func.jvp(function, (point,), (direction,))[1]


def test_external_rt_binary_products(num_regression):
    # Match the ten GERG-2008 states and implicit first seed of benchmark_helmholtz_hvp.
    model = gerg2008(("methane", "nitrogen"), dtype=torch.float64, device="cpu")
    temperature = model.gas_constant.new_tensor([260, 300, 320, 380, 420] * 2)
    volume = temperature.new_tensor(1.0)
    density = temperature.new_tensor([100, 1000, 3000, 6000, 8000] * 2)
    methane = temperature.new_tensor([0.90] * 5 + [0.65] * 5)
    amounts = volume * density[:, None] * torch.stack((methane, 1 - methane), dim=-1)
    direction = temperature.new_tensor([1.0, -2.0]) / 5**0.5
    rows = []
    for t, n in zip(temperature, amounts, strict=True):
        rt = float(model.gas_constant) * t
        n.requires_grad_()
        reduced = model.residual_helmholtz_rt(t, volume, n)
        energy = rt * reduced
        (mu,) = torch.autograd.grad(energy, n, create_graph=True)
        (product,) = torch.autograd.grad(mu, n, direction, retain_graph=True)
        (tracked,) = torch.autograd.grad(mu, n, direction, create_graph=True)
        torch.testing.assert_close(product, tracked, **_LIMITS)
        # Scale the two additional perturbations by the reference amount so
        # that the contraction of the fourth derivative remains resolvable.
        total = n.detach().sum()
        (third,) = torch.autograd.grad(tracked, n, total * direction.flip(0), create_graph=True)
        (fourth,) = torch.autograd.grad(third, n, total * direction)
        rows.append((energy.detach(), mu.detach(), product, third.detach(), fourth))
    values, *derivatives = (torch.stack(column) for column in zip(*rows, strict=True))

    def physical(n):
        return _tensor_energy(model, temperature, volume, n)

    torch.testing.assert_close(values, physical(amounts), **_LIMITS)
    expected = torch.func.grad(lambda n: physical(n).sum())
    torch.testing.assert_close(derivatives[0], expected(amounts), **_LIMITS)
    # Differentiate the tensor gradient in forward mode along the same three
    # perturbations. No high-order derivative tensor needs to be materialized.
    step = amounts.sum(-1, keepdim=True) * direction
    directions = (direction.expand_as(amounts), step.flip(-1), step)
    for actual, tangent in zip(derivatives[1:], directions, strict=True):
        expected = partial(_directional, expected, tangent)
        torch.testing.assert_close(actual, expected(amounts), **_LIMITS)

    fields = {"temperature_K": temperature, "density_mol_m3": density, "x_methane": methane}
    fields["energy_J"] = values
    for label, vector in zip(("mu", "hvp", "third", "fourth"), derivatives, strict=True):
        for name, column in zip(model.names, vector.T, strict=True):
            fields[f"{label}_{name}"] = column
    num_regression.check(
        {key: value.numpy() for key, value in fields.items()}, default_tolerance=_LIMITS
    )


@pytest.mark.parametrize(("factory", "names"), _CASES)
def test_external_rt_mixed_derivatives(factory, names):
    """Temperature contributes through both the external RT and the reduced energy."""
    model = factory(names, dtype=torch.float64, device="cpu")
    weights = torch.arange(1, len(names) + 1, dtype=torch.float64, device="cpu")
    # Dimensionless temperature and volume coordinates keep mixed derivatives
    # of comparable scale. The last entries are independent mole amounts.
    point = torch.cat((weights.new_ones(2), weights / weights.sum()))

    def coordinates(q):
        return 440 * q[0], 0.00125 * q[1], q[2:]

    def reference(q):
        return _tensor_energy(model, *coordinates(q))

    q = point.clone().requires_grad_()
    t, volume, n = coordinates(q)
    value = (model.gas_constant * t) * model.residual_helmholtz_rt(t, volume, n)
    (actual,) = torch.autograd.grad(value, q, create_graph=True)
    expected = torch.func.grad(reference)
    torch.testing.assert_close(actual, expected(point), **_LIMITS)
    direction = torch.linspace(-0.21, 0.13, point.numel(), dtype=q.dtype, device=q.device)
    for order in range(2, 5):
        tangent = direction.roll(order)
        if order == 2:
            (product,) = torch.autograd.grad(actual, q, tangent, retain_graph=True)
            torch.testing.assert_close(product, _directional(expected, tangent, point), **_LIMITS)
        (actual,) = torch.autograd.grad(actual, q, tangent, create_graph=order < 4)
        expected = partial(_directional, expected, tangent)
        torch.testing.assert_close(actual, expected(point), **_LIMITS)


@pytest.mark.parametrize(("factory", "names"), _CASES)
def test_trainable_multiplier_and_seed(factory, names):
    """The multiplier and the upstream scalar gradient have separate edges."""
    model = factory(names, dtype=torch.float64, device="cpu")
    t = model.gas_constant.new_tensor(425.0)
    volume = t.new_tensor(0.0025)
    n = torch.linspace(0.25, 0.75, len(names), dtype=t.dtype, device=t.device)
    scale = (model.gas_constant * t).requires_grad_()
    seed = t.new_tensor(-0.625, requires_grad=True)
    step = n.roll(1) - n
    reference = torch.func.grad(lambda q: _tensor_energy(model, t, volume, q))
    mu, product = torch.func.jvp(reference, (n,), (step,))

    n.requires_grad_()
    value = scale * model.residual_helmholtz_rt(t, volume, n)
    (gradient,) = torch.autograd.grad(value, n, seed, create_graph=True)
    dn, ds, dw = torch.autograd.grad(gradient, (n, scale, seed), step)
    projection = mu @ step
    expected = (seed * product, seed * projection / scale, projection)
    torch.testing.assert_close((dn, ds, dw), expected, **_LIMITS)


def test_shared_reduced_energy_and_multiplier_version():
    """Using a reduced energy twice must preserve its value, hooks and incoming gradient."""
    model = gerg2008(("methane", "nitrogen"), dtype=torch.float64, device="cpu")
    t = model.gas_constant.new_tensor(320.0)
    rt = float(model.gas_constant) * t
    volume = t.new_tensor(1.0)
    n = t.new_tensor([1950.0, 1050.0])
    step = n.new_tensor([0.25, -0.7])
    reference = torch.func.grad(lambda q: _tensor_energy(model, t, volume, q))
    mu, product = torch.func.jvp(reference, (n,), (step,))

    n.requires_grad_()
    reduced = model.residual_helmholtz_rt(t, volume, n)
    original = reduced.detach().clone()
    scaled = rt * reduced
    torch.testing.assert_close(reduced, original, rtol=0, atol=0)
    (incoming,) = torch.autograd.grad(scaled, reduced, retain_graph=True)
    torch.testing.assert_close(incoming, rt, rtol=0, atol=0)
    # The hook acts on the sum of both incoming gradients at the original node.
    reduced.register_hook(lambda weight: 0.5 * weight)
    objective = scaled + reduced * (rt / 2)
    (first,) = torch.autograd.grad(objective, n, create_graph=True)
    (second,) = torch.autograd.grad(first, n, step)
    torch.testing.assert_close((first, second), (0.75 * mu, 0.75 * product), **_LIMITS)

    stale = rt * model.residual_helmholtz_rt(t, volume, n)
    rt.add_(1.0)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(stale, n)


def test_external_rt_reused_directions_and_lazy_zero():
    """Changing the direction layout must preserve the saved scalar factor."""
    model = gerg2008(("methane", "nitrogen"), dtype=torch.float64, device="cpu")
    t = model.gas_constant.new_tensor(330.0)
    volume = t.new_tensor(1.0)
    n = t.new_tensor([1210.0, 790.0], requires_grad=True)
    value = model.gas_constant * t * model.residual_helmholtz_rt(t, volume, n)
    (first,) = torch.autograd.grad(value, n, create_graph=True)
    direction = t.new_tensor([0.75, 0.0, -2.0, 0.0])[::2]
    reference = torch.func.grad(lambda q: _tensor_energy(model, t, volume, q))
    expected = _directional(reference, direction, n.detach())
    for seed in (direction.contiguous(), direction, (-direction)._neg_view()):
        (actual,) = torch.autograd.grad(first, n, seed, retain_graph=True)
        torch.testing.assert_close(actual, expected, **_LIMITS)

    # A zero cotangent can have a logical shape without a readable pointer.
    zero = getattr(torch, "_efficientzerotensor", torch.zeros)
    for output in (first, value):
        seed = zero(output.shape, dtype=output.dtype, device=output.device)
        (actual,) = torch.autograd.grad(output, n, seed, retain_graph=True)
        torch.testing.assert_close(actual, torch.zeros_like(n), rtol=0, atol=0)


def test_external_rt_unaligned_input_and_direction():
    """A contiguous tensor backed by a byte buffer need not be double-aligned."""
    model = gerg2008(("methane", "nitrogen"), dtype=torch.float64, device="cpu")
    data = model.gas_constant.new_tensor([320.0, 1.0, 1950.0, 1050.0, 1.0, -2.0])
    storage = bytearray(data.numel() * data.element_size() + 1)
    unaligned = torch.frombuffer(storage, dtype=data.dtype, offset=1).copy_(data)
    assert unaligned.is_contiguous() and unaligned.data_ptr() % data.element_size()

    def evaluate(values):
        t, volume = values[:2].unbind()
        amounts = values[2:4].requires_grad_()
        value = model.gas_constant * t * model.residual_helmholtz_rt(t, volume, amounts)
        (mu,) = torch.autograd.grad(value, amounts, create_graph=True)
        (product,) = torch.autograd.grad(mu, amounts, values[4:])
        return value, mu, product

    torch.testing.assert_close(evaluate(unaligned), evaluate(data), rtol=0, atol=0)
