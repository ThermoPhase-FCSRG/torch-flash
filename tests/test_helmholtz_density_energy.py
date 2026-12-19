"""Residual energy per volume and its eager and transformed derivatives."""

import pytest
import torch

from torch_flash.eos import _helmholtz_cpu, eoscg2021, gerg2008


def _state(special=False, *, trainable=False):
    if special:
        factory, names = eoscg2021, ("water", "carbon_dioxide", "ammonia")
        point = [475.0, 180.0, 1300.0, 50.0]
    else:
        factory, names = gerg2008, ("methane", "nitrogen", "ethane")
        point = [315.0, 780.0, 130.0, 90.0]
    model = factory(names, device="cpu", dtype=torch.float64, trainable=trainable)
    return model, torch.tensor(point, dtype=torch.float64)


def _reference(model, state):
    # Convert concentrations into amounts in a 2.5 m³ vessel, then divide
    # the extensive residual energy by the volume. torch.func forces the
    # original tensor equations for the derivative oracle.
    temperature, concentrations = state[0], state[1:]
    volume = state.new_tensor(2.5)
    reduced = model.residual_helmholtz_rt(temperature, volume, volume * concentrations)
    return model.gas_constant * temperature * reduced / volume


def _energy(model, state):
    return model.residual_helmholtz_density(state[0], state[1:])


@pytest.mark.parametrize("special", [False, True])
@pytest.mark.parametrize("absent", [False, True])
def test_mixed_density_hessian_and_hook_scaling(special, absent):
    model, point = _state(special)
    if absent:
        point[2] = 0
    expected, value = torch.func.grad_and_value(lambda q: _reference(model, q))(point)
    matrix = torch.func.hessian(lambda q: _reference(model, q))(point)
    state = point.clone().requires_grad_()
    energy = _energy(model, state)
    torch.testing.assert_close(energy, value, rtol=2e-12, atol=5e-14)
    # The scalar graph is shared by two gradients with different seeds.
    handle = energy.register_hook(lambda seed: -1.25 * seed)
    (first,) = torch.autograd.grad(energy, state, create_graph=True, retain_graph=True)
    handle.remove()
    (second,) = torch.autograd.grad(energy, state, create_graph=True)
    torch.testing.assert_close(first, -1.25 * expected, rtol=2e-12, atol=5e-14)
    torch.testing.assert_close(second, expected, rtol=2e-12, atol=5e-14)
    basis = torch.eye(point.numel(), dtype=point.dtype)
    for gradient, scale in ((first, -1.25), (second, 1.0)):
        (actual,) = torch.autograd.grad(
            gradient, state, basis, is_grads_batched=True, retain_graph=gradient is first
        )
        torch.testing.assert_close(actual, scale * matrix, rtol=2e-12, atol=5e-14)
    with pytest.raises(RuntimeError, match="backward through the graph a second time"):
        torch.autograd.grad(second, state, point)
    fixed = model.residual_helmholtz_density_hessian(point[0], point[1:])
    torch.testing.assert_close(fixed, matrix[1:, 1:], rtol=2e-12, atol=5e-14)


@pytest.mark.skipif(
    not getattr(_helmholtz_cpu.Kernel, "supports_density_energy", False),
    reason="Checks the lifetime of the optimized derivative nodes",
)
def test_density_gradient_outlives_native_scalar_node_and_checks_coefficients():
    model, point = _state()
    t, c = point[0], point[1:].requires_grad_()
    expected = torch.func.hessian(lambda q: _reference(model, q))(point)[1:, 1:] @ c
    energy = model.residual_helmholtz_density(t, c)
    (first,) = torch.autograd.grad(energy, c, create_graph=True)
    (second,) = torch.autograd.grad(energy, c, create_graph=True, retain_graph=False)
    with pytest.raises(RuntimeError, match="backward through the graph a second time"):
        torch.autograd.grad(energy, c)
    (product,) = torch.autograd.grad(first, c, c)
    torch.testing.assert_close(product, expected, rtol=2e-12, atol=5e-14)
    (reused,) = torch.autograd.grad(second, c, c, retain_graph=True)
    torch.testing.assert_close(reused, product, rtol=0, atol=0)
    model.gamma_temperature.add_(0.01)
    with pytest.raises(RuntimeError, match="coefficients changed"):
        torch.autograd.grad(second, c, c)


def test_density_energy_temperature_curvature_with_fixed_concentrations():
    model, point = _state(True)
    expected = torch.func.hessian(lambda q: _reference(model, q))(point)[0, 0]
    t, c = point[0].requires_grad_(), point[1:]
    (slope,) = torch.autograd.grad(model.residual_helmholtz_density(t, c), t, create_graph=True)
    (actual,) = torch.autograd.grad(slope, t)
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=5e-14)


@pytest.mark.parametrize("trainable", [False, True])
def test_density_energy_mixed_third_derivatives_and_seed(trainable):
    model, point = _state(True, trainable=trainable)
    state = point.requires_grad_()
    direction = point.new_tensor([7.0, -3.5, 2.0, 0.35], requires_grad=True)
    seed = point.new_tensor(-0.7, requires_grad=True)
    variables = (state, direction, seed)
    if trainable:
        variables += (model.gamma_temperature,)

    def third(gradient):
        (product,) = torch.autograd.grad(gradient, state, direction, create_graph=True)
        return torch.autograd.grad(product[2], variables)

    (first,) = torch.autograd.grad(_energy(model, state), state, seed, create_graph=True)
    target = seed * torch.func.grad(lambda q: _reference(model, q))(state)
    torch.testing.assert_close(third(first), third(target), rtol=4e-12, atol=5e-14)


def test_density_energy_broadcast_and_transforms():
    model, point = _state()
    method = model.residual_helmholtz_density
    t = point[0] + point.new_tensor([[0.0], [12.0]])
    c = torch.stack((point[1:], point[1:].flip(0), 1.5 * point[1:]))
    expected = torch.stack([torch.stack([method(ti, ci) for ci in c]) for ti in t[:, 0]])
    mapped = torch.vmap(torch.vmap(method, (None, 0)), (0, None))
    compiled = torch.compile(method, backend="eager", fullgraph=True)
    for result in (method(t, c), mapped(t[:, 0], c), compiled(t, c)):
        torch.testing.assert_close(result, expected, rtol=2e-12, atol=5e-14)
    curvature = torch.func.hessian(lambda q: _energy(model, q))(point)
    reference = torch.func.hessian(lambda q: _reference(model, q))(point)
    torch.testing.assert_close(curvature, reference, rtol=2e-12, atol=5e-14)


@pytest.mark.parametrize("derivative", [torch.func.jacrev, torch.func.jacfwd, torch.func.hessian])
def test_density_energy_vmap_of_state_derivative(derivative):
    model, point = _state()
    states = torch.stack((point, point * point.new_tensor([1.05, 0.81, 1.3, 0.64])))
    # Under the outer map, an inner differentiation transform can wrap the
    # batch axis. Evaluating a scalar truth test on that axis is invalid.
    actual = torch.vmap(derivative(lambda q: _energy(model, q)))(states)
    reference = derivative(lambda q: _reference(model, q))
    expected = torch.stack([reference(q) for q in states])
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=5e-14)


def test_mapped_direction_jacobian_recovers_density_hessian():
    model, point = _state()
    t, c = point[0], point[1:]
    states = torch.stack((c, c.roll(1)))
    directions = torch.stack((c.flip(0), -c))
    # The derivative of H(c) d with respect to d is H(c), even when a
    # forward-mode product is nested inside reverse mode and a state map.
    jacobian = torch.func.jacrev(model.residual_helmholtz_density_hvp, argnums=2)
    actual = torch.vmap(jacobian, (None, 0, 0))(t, states, directions)
    expected = torch.func.hessian(model.residual_helmholtz_density, argnums=1)
    torch.testing.assert_close(
        actual, torch.stack([expected(t, state) for state in states]), rtol=2e-12, atol=5e-14
    )


@pytest.mark.parametrize("name", ["alpha_residual", "residual_helmholtz_rt"])
def test_density_energy_respects_overrides(monkeypatch, name):
    model, point = _state()
    expected = torch.func.grad_and_value(lambda q: _reference(model, q))(point)
    original = getattr(model, name)
    monkeypatch.setattr(model, name, lambda *args: 2.0 * original(*args))
    state = point.requires_grad_()
    energy = _energy(model, state)
    (gradient,) = torch.autograd.grad(energy, state)
    torch.testing.assert_close(
        (gradient, energy), tuple(2 * v for v in expected), rtol=2e-12, atol=5e-14
    )


@pytest.mark.parametrize("special", [False, True])
def test_density_gradient_and_curvature_recover_pressure_and_slope(special):
    model, point = _state(special)
    t, c = point[0], point[1:]
    density = c.sum()
    x = c / density
    pressure, _, slope = model.pressure_and_derivatives(t, density, x)
    c.requires_grad_()
    energy = model.residual_helmholtz_density(t, c)
    (mu,) = torch.autograd.grad(energy, c, create_graph=True)
    (action,) = torch.autograd.grad(mu, c, x)
    # Differentiate A^r = V Psi^r(T, n/V) at fixed n, then vary density
    # at fixed mole fractions. Add the ideal pressure and slope separately.
    rt = model.gas_constant * t
    torch.testing.assert_close(c @ mu - energy + rt * density, pressure, rtol=2e-12, atol=0)
    torch.testing.assert_close(c @ action + rt, slope, rtol=2e-12, atol=0)


def test_density_energy_rejects_invalid_concentrations():
    model, point = _state()
    t, c = point[0], point[1:]
    for invalid in (t, c[:-1], -c, 0 * c, c * torch.nan, c * torch.inf, torch.stack((c, -c))):
        with pytest.raises(ValueError, match=r"component|densities"):
            model.residual_helmholtz_density(t, invalid)


# Keep hook registration outside torch.func contexts in xdist workers.
@pytest.mark.serial
def test_density_energy_saved_inputs_and_versions():
    model, point = _state()
    t = point[0].clone().requires_grad_()
    c = point[1:].clone().requires_grad_()
    saved = []

    def pack(value):
        saved.append(value.shape)
        return value.detach().clone()

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda v: v):
        energy = model.residual_helmholtz_density(t, c)
        (first,) = torch.autograd.grad(energy, c, create_graph=True)
    assert saved
    (actual,) = torch.autograd.grad(first, c, c)
    expected = model.residual_helmholtz_density_hvp(t.detach(), c.detach(), c.detach())
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=5e-14)
    (first,) = torch.autograd.grad(model.residual_helmholtz_density(t, c), c, create_graph=True)
    with torch.no_grad():
        c.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(first, c, c)


def test_density_energy_wrapped_cotangents():
    model, point = _state()
    t, c = point[0], point[1:].requires_grad_()
    matrix = torch.func.hessian(lambda q: _reference(model, q))(point)[1:, 1:]
    (first,) = torch.autograd.grad(model.residual_helmholtz_density(t, c), c, create_graph=True)

    def action(direction):
        return torch.autograd.grad(first, c, direction, retain_graph=True)[0]

    directions = c.new_tensor([[1.0, 0.3, -0.2], [-0.4, 1.2, 0.7]])
    primal, tangent = directions
    expected = directions @ matrix.T
    for actual in (
        torch.stack(torch.func.jvp(action, (primal,), (tangent,))),
        torch.vmap(action)(directions),
    ):
        torch.testing.assert_close(actual, expected, rtol=2e-12, atol=5e-14)


@pytest.mark.parametrize("create_graph", [False, True])
def test_density_energy_forward_tangent_of_scalar_output_seed(create_graph):
    model, point = _state()
    t, c = point[0], point[1:].requires_grad_()
    energy = model.residual_helmholtz_density(t, c)
    target = torch.func.grad(lambda q: _reference(model, q))(point)[1:]

    def pullback(seed):
        return torch.autograd.grad(energy, c, seed, retain_graph=True, create_graph=create_graph)[0]

    seeds = point.new_tensor([-0.4, 0.51])
    actual = torch.func.jvp(pullback, (seeds[0],), (seeds[1],))
    torch.testing.assert_close(torch.stack(actual), seeds[:, None] * target, rtol=2e-12, atol=5e-14)


def test_portable_density_energy_abi(monkeypatch):
    model, point = _state()
    slopes, value = torch.func.grad_and_value(lambda q: _reference(model, q))(point)
    matrix = torch.func.hessian(lambda q: _reference(model, q))(point)
    t, c = point[0].requires_grad_(), point[1:].requires_grad_()

    class Portable:
        supports_density_energy = True
        valid = True
        calls = 0

        def current(self, buffers, ideal):
            return self.valid

        def evaluate(self, task, temperature, coordinate, amounts, track):
            assert task == "psir" and track
            assert (temperature, coordinate, amounts) == (
                t.item(),
                model.gas_constant.item(),
                c.tolist(),
            )
            return value.item(), slopes[0].item(), 0.0, slopes[1:].tolist()

        def curvature_action(self, task, temperature, coordinate, amounts, seed):
            self.calls += 1
            assert task == "psir" and seed[1] == 0
            product = matrix @ point.new_tensor([seed[0], *seed[2:]])
            return [product[0].item(), 0.0, *product[1:].tolist()]

    kernel = Portable()
    monkeypatch.setattr(_helmholtz_cpu, "Kernel", Portable)
    monkeypatch.setitem(_helmholtz_cpu._kernels, model, kernel)
    monkeypatch.setattr(Portable, "supports_density_energy", False)
    legacy = model.residual_helmholtz_density(t, c)
    torch.testing.assert_close(legacy, value, rtol=2e-12, atol=5e-14)
    monkeypatch.setattr(Portable, "supports_density_energy", True)
    value_actual = model.residual_helmholtz_density(t, c)
    dt, dc = torch.autograd.grad(value_actual, (t, c), create_graph=True)
    for output, seed, expected in (
        (dt, t.new_tensor(1.0), matrix[:, 0]),
        (dc, c, matrix[:, 1:] @ c),
    ):
        a, b = torch.autograd.grad(output, (t, c), seed, retain_graph=True)
        torch.testing.assert_close(torch.cat((a[None], b)), expected, rtol=2e-12, atol=5e-14)
    assert kernel.calls == 2
    (mixed,) = torch.autograd.grad(dt, c, create_graph=True, retain_graph=True)
    torch.testing.assert_close(mixed, matrix[0, 1:], rtol=2e-12, atol=5e-14)
    assert kernel.calls == 2
    basis = torch.eye(c.numel(), dtype=c.dtype)
    (block,) = torch.autograd.grad(dc, c, basis, is_grads_batched=True, retain_graph=True)
    torch.testing.assert_close(block, matrix[1:, 1:], rtol=2e-12, atol=5e-14)
    sparse = c.new_tensor([1.0, 0.0, 0.0]).to_sparse()
    (column,) = torch.autograd.grad(dc, c, sparse, retain_graph=True)
    torch.testing.assert_close(column, matrix[1:, 1], rtol=2e-12, atol=5e-14)
    kernel.valid = False
    with pytest.raises(RuntimeError, match="coefficients changed"):
        torch.autograd.grad(dc, c, c)


def test_density_energy_regression(num_regression):
    rows = []
    for special in (False, True):
        model, point = _state(special)
        state = point.requires_grad_()
        value = _energy(model, state)
        (first,) = torch.autograd.grad(value, state, create_graph=True)
        (mixed,) = torch.autograd.grad(first[0], state)
        rows.append(torch.stack((value, *first, *mixed)).detach())
    keys = ("energy", "T", "c1", "c2", "c3", "TT", "Tc1", "Tc2", "Tc3")
    num_regression.check(
        dict(zip(keys, torch.stack(rows).T.numpy(), strict=True)),
        default_tolerance={"rtol": 2e-12, "atol": 5e-14},
    )
