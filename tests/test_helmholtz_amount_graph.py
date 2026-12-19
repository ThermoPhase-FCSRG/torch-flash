"""Generic reverse differentiation in amounts at fixed scalar state coordinates."""

import pytest
import torch

from torch_flash.eos import GERG2008_COMPONENTS, _helmholtz_cpu, eoscg2021, gerg2008


@pytest.fixture
def model():
    return gerg2008(("methane", "nitrogen"), dtype=torch.float64, device="cpu")


def _tensor_energy(model, temperature, concentrations):
    # The public molar method normalizes amounts along the component axis.
    # Batching or torch.func forces the tensor equations for the oracle.
    density = concentrations.sum(-1)
    alpha = model.alpha_residual(temperature, density, concentrations)
    return model.gas_constant * temperature * density * alpha


# Hook registration requires an autograd context outside torch.func transforms.
# Isolate this measurement from transforms in other xdist worker tests.
@pytest.mark.serial
@pytest.mark.parametrize(
    ("factory", "names"),
    [
        (gerg2008, ("methane",)),
        (eoscg2021, ("carbon_dioxide",)),
        (gerg2008, ("methane", "nitrogen", "ethane")),
        (eoscg2021, ("carbon_dioxide", "hydrogen", "water")),
        (gerg2008, GERG2008_COMPONENTS[:7]),
        (eoscg2021, ("carbon_dioxide", "water", "hydrogen", "ammonia", "methane")),
        (gerg2008, None),
        (eoscg2021, None),
    ],
    ids=("gerg1", "eoscg1", "gerg3", "eoscg3", "gerg7", "eoscg5", "gerg21", "eoscg16"),
)
@pytest.mark.parametrize(
    "method",
    [
        "alpha_residual",
        "alpha_residual_delta",
        "pressure",
        "residual_helmholtz_rt",
        "residual_helmholtz_density",
    ],
)
def test_amount_graph_radial_tangential_and_mixed_products(factory, names, method):
    eos = factory(names, dtype=torch.float64, device="cpu")
    t = eos.gas_constant.new_tensor(450.0)
    density, volume = t.new_tensor(100.0), t.new_tensor(0.0125)
    count = len(eos.names)
    weights = torch.arange(1, count + 1, dtype=t.dtype, device=t.device)
    fractions = weights / weights.sum()
    # Vary amount at fixed composition, redistribute at fixed total, or
    # perturb both. For one species the tangent space contains only zero.
    tangent = (weights - weights.mean()) / count
    directions = torch.stack((fractions, tangent, 2 * fractions + tangent))
    point = fractions.clone()
    if method == "residual_helmholtz_density":
        point *= density
    elif method == "residual_helmholtz_rt":
        point *= density * volume

    def scalar(q):
        if method == "residual_helmholtz_density":
            return eos.residual_helmholtz_density(t, q)
        coordinate = {"pressure": density.reciprocal(), "residual_helmholtz_rt": volume}
        return getattr(eos, method)(t, coordinate.get(method, density), q)

    # A forward derivative of the pure tensor gradient tests both the
    # single direction and the batch of cotangents on the same scalar graph.
    reference = torch.func.grad(scalar)
    gradients, products = zip(
        *(torch.func.jvp(reference, (point,), (d,)) for d in directions), strict=True
    )
    expected = torch.stack(products)
    if method == "residual_helmholtz_density":
        direct = eos.residual_helmholtz_density_hvp(t, point, directions[-1])
        torch.testing.assert_close(direct, expected[-1], rtol=2e-12, atol=5e-14)

    retained = []

    def pack(tensor):
        retained.append(tensor.numel())
        return tensor.detach()

    active = point.requires_grad_()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda v: v):
        (gradient,) = torch.autograd.grad(scalar(active), active, create_graph=True)
    torch.testing.assert_close(gradient, gradients[0], rtol=2e-12, atol=5e-14)
    if hasattr(_helmholtz_cpu.Kernel, "tracked"):
        # Only the amounts and two state scalars need saving. These hooks
        # measure PyTorch tensors, not the separate C++ slope workspace.
        assert count <= sum(retained) <= count + 2
    (one,) = torch.autograd.grad(gradient, active, directions[-1], retain_graph=True)
    (block,) = torch.autograd.grad(gradient, active, directions, is_grads_batched=True)
    torch.testing.assert_close(one, expected[-1], rtol=2e-12, atol=5e-14)
    torch.testing.assert_close(block, expected, rtol=2e-12, atol=5e-14)
    if count == 1 and method in ("alpha_residual", "alpha_residual_delta", "pressure"):
        # An intensive property is independent of the sole amount.
        torch.testing.assert_close(block, torch.zeros_like(block), rtol=0, atol=0)


def test_binary_density_graph_through_fourth_order(model, num_regression):
    # Same ten homogeneous states and unit direction as the performance study.
    temperature = model.gas_constant.new_tensor([260, 300, 320, 380, 420] * 2)
    density = temperature.new_tensor([100, 1000, 3000, 6000, 8000] * 2)
    methane = temperature.new_tensor([0.90] * 5 + [0.65] * 5)
    concentrations = density[:, None] * torch.stack((methane, 1 - methane), dim=-1)
    direction = temperature.new_tensor([1.0, -2.0]) / 5**0.5
    # Keep the next two directions constant during differentiation. Scaling
    # by the reference density keeps small fourth derivatives resolvable.
    second_direction = density[:, None] * direction.flip(0)
    third_direction = density[:, None] * direction

    def energy(c):
        return _tensor_energy(model, temperature, c)

    gradient = torch.func.grad(lambda c: energy(c).sum())

    def curvature(c):
        return torch.func.jvp(gradient, (c,), (direction.expand_as(c),))[1]

    def third(c):
        return torch.func.jvp(curvature, (c,), (second_direction,))[1]

    # Consecutive forward derivatives of the batched gradient test the
    # separate scalar reverse graphs without forming high-order tensors.
    first, second = torch.func.jvp(
        gradient, (concentrations,), (direction.expand_as(concentrations),)
    )
    mixed, fourth = torch.func.jvp(third, (concentrations,), (third_direction,))
    expected = (energy(concentrations), first, second, mixed, fourth)

    rows = []
    for t, c, u, v in zip(
        temperature, concentrations, second_direction, third_direction, strict=True
    ):
        c.requires_grad_()
        value = model.residual_helmholtz_density(t, c)
        (mu,) = torch.autograd.grad(value, c, create_graph=True)
        (product,) = torch.autograd.grad(mu, c, direction, retain_graph=True)
        (tracked,) = torch.autograd.grad(mu, c, direction, create_graph=True)
        torch.testing.assert_close(product, tracked, rtol=2e-12, atol=5e-14)
        (order3,) = torch.autograd.grad(tracked, c, u, create_graph=True)
        (order4,) = torch.autograd.grad(order3, c, v)
        rows.append((value.detach(), mu.detach(), product, order3.detach(), order4))

    actual = tuple(torch.stack(column) for column in zip(*rows, strict=True))
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=5e-14)
    # All columns are project-generated. Keep the benchmark tolerances.
    fields = {"temperature_K": temperature, "density_mol_m3": density, "x_methane": methane}
    fields["energy_J_m3"] = actual[0]
    for label, values in zip(("mu", "hvp", "third", "fourth"), actual[1:], strict=True):
        for name, column in zip(model.names, values.T, strict=True):
            fields[f"{label}_{name}"] = column
    num_regression.check(
        {key: value.numpy() for key, value in fields.items()},
        default_tolerance={"rtol": 2e-12, "atol": 5e-14},
    )


def test_binary_density_gradgradcheck_with_active_seed(model):
    temperature = model.gas_constant.new_tensor(320.0)
    concentrations = temperature.new_tensor([1950.0, 1050.0])

    def objective(scale):
        value = model.residual_helmholtz_density(temperature, concentrations * scale)
        return value / (model.gas_constant * temperature * concentrations.sum())

    # Match the dimensionless finite-difference checks for the scalar API.
    point = (torch.ones_like(concentrations, requires_grad=True),)
    seed = temperature.new_tensor(-0.27, requires_grad=True)
    assert torch.autograd.gradcheck(objective, point, atol=3e-9, rtol=2e-7)
    assert torch.autograd.gradgradcheck(objective, point, grad_outputs=seed, atol=8e-9, rtol=3e-7)


@pytest.mark.parametrize("other", ["water", "hydrogen"])
@pytest.mark.parametrize("co2", [0.0, 0.98, 1.0 - 1e-12, 1.0])
def test_binary_density_and_amount_curvature_at_fixed_volume(other, co2):
    eos = eoscg2021(("carbon_dioxide", other), dtype=torch.float64, device="cpu")
    t = eos.gas_constant.new_tensor(450.0)
    volume = t.new_tensor(0.0125)
    fractions = t.new_tensor([co2, 1 - co2])
    concentrations = 100.0 * fractions
    amounts = concentrations * volume
    # Vary total density at fixed composition, then composition at fixed
    # density. The residual term alone has finite pure-component limits.
    directions = torch.stack((fractions, fractions.new_tensor([1.0, -1.0])))
    matrix = torch.func.hessian(lambda c: _tensor_energy(eos, t, c))(concentrations)
    expected = directions @ matrix.T

    def products(value, variable):
        (gradient,) = torch.autograd.grad(value, variable, create_graph=True)
        return torch.autograd.grad(gradient, variable, directions, is_grads_batched=True)[0]

    concentrations.requires_grad_()
    amounts.requires_grad_()
    density = eos.residual_helmholtz_density(t, concentrations)
    reduced = eos.residual_helmholtz_rt(t, volume, amounts)
    # For n = V c, two derivatives of Psi^r = (RT/V) A^r/(RT) give
    # H_c(Psi^r) = RT V H_n(A^r/(RT)).
    scaled = (eos.gas_constant * t * volume) * products(reduced, amounts)
    torch.testing.assert_close(scaled, expected, rtol=2e-12, atol=5e-14)
    torch.testing.assert_close(products(density, concentrations), expected, rtol=2e-12, atol=5e-14)


def test_binary_cached_scalar_rechecks_overrides_and_fitted_tables(model, monkeypatch):
    """Exercise dispatch guards even on a system without native modules."""
    t = model.gas_constant.new_tensor(300.0)
    c = t.new_tensor([900.0, 100.0], requires_grad=True)
    value = _tensor_energy(model, t, c[None])[0]

    class Cached:
        supports_density_energy = True

        def current(self, buffers, with_ideal):
            return not buffers["departure_n"].requires_grad

        def cached_scalar(self, task, temperature, coordinate, amounts, replay, buffers):
            assert task == replay.task == "psir"
            assert replay.model is model and replay.kernel is self
            assert temperature is t and amounts is c and buffers is model._buffers
            return value if self.current(buffers, False) else None

    monkeypatch.setattr(_helmholtz_cpu, "Kernel", Cached)
    monkeypatch.setitem(_helmholtz_cpu._kernels, model, Cached())
    assert model.residual_helmholtz_density(t, c) is value
    with monkeypatch.context() as override:
        original = model.alpha_residual
        # Restore the class lookup after removing this instance override.
        override.setitem(vars(model), "alpha_residual", lambda *args: 2 * original(*args))
        scaled = model.residual_helmholtz_density(t, c)
        torch.testing.assert_close(scaled, 2 * value, rtol=2e-12, atol=5e-14)

    model.departure_n.requires_grad_()
    active = model.residual_helmholtz_density(t, c)
    (actual,) = torch.autograd.grad(active, model.departure_n)
    with monkeypatch.context() as tensor_only:
        tensor_only.setattr(_helmholtz_cpu, "Kernel", None)
        (reference,) = torch.autograd.grad(_tensor_energy(model, t, c), model.departure_n)
    torch.testing.assert_close(actual, reference, rtol=2e-12, atol=5e-14)


@pytest.mark.parametrize("change", ["temperature", "concentrations", "departure"])
@pytest.mark.parametrize("order", [1, 2])
def test_binary_density_graph_detects_in_place_updates(model, change, order):
    t = model.gas_constant.new_tensor(320.0)
    c = t.new_tensor([1950.0, 1050.0], requires_grad=True)
    direction = c.new_tensor([0.5, -1.0])
    value = model.residual_helmholtz_density(t, c)
    stale = value
    if order == 2:
        (stale,) = torch.autograd.grad(value, c, create_graph=True)
    with torch.no_grad():
        if change == "temperature":
            t.add_(5)
        elif change == "concentrations":
            c.add_(direction)
        else:
            model.departure_n.mul_(0.95)

    # A new forward call can refresh the kernel tables. The old graph
    # must still detect the change, even for a fixed temperature.
    current = model.residual_helmholtz_density(t, c)
    assert current != value
    with pytest.raises(
        RuntimeError, match=r"modified by an inplace operation|coefficients changed"
    ):
        torch.autograd.grad(stale, c, None if order == 1 else direction, create_graph=order == 1)
    (mu,) = torch.autograd.grad(current, c, create_graph=True)
    (product,) = torch.autograd.grad(mu, c, direction)
    reference = torch.func.grad(lambda amounts: _tensor_energy(model, t, amounts))
    expected = torch.func.jvp(reference, (c.detach(),), (direction,))
    torch.testing.assert_close((mu, product), expected, rtol=2e-12, atol=5e-14)


def test_binary_density_table_replacement_between_reverse_passes(model):
    t = model.gas_constant.new_tensor(320.0)
    c = t.new_tensor([1950.0, 1050.0], requires_grad=True)
    direction = c.new_tensor([0.5, -1.0])

    def gradient():
        value = model.residual_helmholtz_density(t, c)
        return torch.autograd.grad(value, c, create_graph=True)[0]

    stale = gradient()
    (before,) = torch.autograd.grad(stale, c, direction, retain_graph=True)
    model.departure_n = 0.95 * model.departure_n
    (current,) = torch.autograd.grad(gradient(), c, direction)
    assert not torch.equal(current, before)
    expected = torch.func.hessian(lambda q: _tensor_energy(model, t, q))(c.detach()) @ direction
    torch.testing.assert_close(current, expected, rtol=2e-12, atol=5e-14)
    if getattr(_helmholtz_cpu.Kernel, "supports_density_energy", False):
        with pytest.raises(RuntimeError, match="coefficients changed"):
            torch.autograd.grad(stale, c, direction)
    else:
        # The tensor graph still owns the original, unmodified tensor.
        (original,) = torch.autograd.grad(stale, c, direction)
        torch.testing.assert_close(original, before, rtol=0, atol=0)


def test_amount_graph_fixed_scalar_storage(model):
    """A fixed scalar can carry a lazy sign or lack a dense data pointer."""
    t = model.gas_constant.new_tensor(320.0)
    c = t.new_tensor([1950.0, 1050.0], requires_grad=True)
    direction = t.new_tensor([1.0, -2.0])

    def evaluate(temperature):
        value = model.residual_helmholtz_density(temperature, c)
        (mu,) = torch.autograd.grad(value, c, create_graph=True)
        (product,) = torch.autograd.grad(mu, c, direction)
        return value, mu, product

    reference = evaluate(t)
    torch.testing.assert_close(evaluate((-t)._neg_view()), reference, rtol=2e-12, atol=5e-14)
    if getattr(_helmholtz_cpu.Kernel, "supports_density_energy", False):
        torch.testing.assert_close(evaluate(t.to_sparse()), reference, rtol=2e-12, atol=5e-14)


def test_portable_amount_product_dispatch(model, monkeypatch):
    """Only fixed state axes may be omitted from the portable pullback."""
    t = model.gas_constant.new_tensor(320.0)
    c = t.new_tensor([1950.0, 1050.0], requires_grad=True)
    direction = t.new_tensor([1.0, -2.0])
    gradient = torch.func.grad(lambda q: _tensor_energy(model, t, q))
    mu, product = torch.func.jvp(gradient, (c.detach(),), (direction,))
    energy = _tensor_energy(model, t, c.detach()[None])[0]

    class Portable:
        supports_density_energy = True
        supports_amount_product = True
        calls = 0

        def current(self, buffers, ideal):
            return buffers is model._buffers and not ideal

        def evaluate(self, task, temperature, coordinate, amounts, track):
            assert task == "psir" and track and amounts == c.tolist()
            return energy.item(), 0.0, 0.0, mu.tolist()

        def curvature_action(self, task, temperature, coordinate, amounts, seed, amounts_only):
            assert task == "psir" and amounts_only and temperature == t.item()
            assert seed == [0.0, 0.0, *direction.tolist()]
            self.calls += 1
            return [0.0, 0.0, *product.tolist()]

    kernel = Portable()
    monkeypatch.setattr(_helmholtz_cpu, "Kernel", Portable)
    monkeypatch.setitem(_helmholtz_cpu._kernels, model, kernel)
    value = model.residual_helmholtz_density(t, c)
    (first,) = torch.autograd.grad(value, c, create_graph=True)
    (actual,) = torch.autograd.grad(first, c, direction)
    assert kernel.calls == 1
    torch.testing.assert_close((first, actual), (mu, product), rtol=2e-12, atol=5e-14)
