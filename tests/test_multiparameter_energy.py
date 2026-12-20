"""Multiparameter residual energy and derivatives in scalar and batched states."""

import json
from functools import partial
from pathlib import Path

import pytest
import torch

from torch_flash.eos import _helmholtz_cpu, eoscg2021, gerg2008

_LIMITS = {"rtol": 2e-12, "atol": 5e-14}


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


def _reference_derivatives(model, point):
    """Recover energy, gradient and Hessian in one forward-over-reverse sweep."""

    def gradient(q):
        slopes, energy = torch.func.grad_and_value(lambda x: _reference(model, x))(q)
        return slopes, (slopes, energy)

    matrix, (slopes, energy) = torch.func.jacfwd(gradient, has_aux=True)(point)
    return energy, slopes, matrix


def _energy(model, state):
    return model.residual_helmholtz_density(state[0], state[1:])


@pytest.mark.parametrize("special", [False, True])
@pytest.mark.parametrize("absent", [False, True])
def test_mixed_density_hessian_and_hook_scaling(special, absent):
    model, point = _state(special)
    if absent:
        point[2] = 0
    value, expected, matrix = _reference_derivatives(model, point)
    state = point.clone().requires_grad_()
    energy = _energy(model, state)
    torch.testing.assert_close(energy, value, **_LIMITS)
    # The scalar graph is shared by two gradients with different seeds.
    handle = energy.register_hook(lambda seed: -1.25 * seed)
    (first,) = torch.autograd.grad(energy, state, create_graph=True, retain_graph=True)
    handle.remove()
    (second,) = torch.autograd.grad(energy, state, create_graph=True)
    torch.testing.assert_close(first, -1.25 * expected, **_LIMITS)
    torch.testing.assert_close(second, expected, **_LIMITS)
    basis = torch.eye(point.numel(), dtype=point.dtype)
    for gradient, scale in ((first, -1.25), (second, 1.0)):
        (actual,) = torch.autograd.grad(
            gradient, state, basis, is_grads_batched=True, retain_graph=gradient is first
        )
        torch.testing.assert_close(actual, scale * matrix, **_LIMITS)
    with pytest.raises(RuntimeError, match="backward through the graph a second time"):
        torch.autograd.grad(second, state, point)
    fixed = model.residual_helmholtz_density_hessian(point[0], point[1:])
    torch.testing.assert_close(fixed, matrix[1:, 1:], **_LIMITS)
    # Only T participates in this graph. Compare the other diagonal block.
    t, c = point[0].requires_grad_(), point[1:]
    (slope,) = torch.autograd.grad(model.residual_helmholtz_density(t, c), t, create_graph=True)
    (curvature,) = torch.autograd.grad(slope, t)
    torch.testing.assert_close(curvature, matrix[0, 0], **_LIMITS)
    if not absent:
        _check_isothermal_response(model, point, expected[1:], matrix[1:, 1:])


@pytest.fixture
def gerg_state():
    return _state()


@pytest.mark.skipif(
    not getattr(_helmholtz_cpu.Kernel, "supports_density_energy", False),
    reason="Checks the lifetime of the optimized derivative nodes",
)
def test_density_gradient_outlives_native_scalar_node_and_checks_coefficients(gerg_state):
    model, point = gerg_state
    t, c = point[0], point[1:].requires_grad_()
    expected = torch.func.hessian(lambda q: _reference(model, q))(point)[1:, 1:] @ c
    energy = model.residual_helmholtz_density(t, c)
    (first,) = torch.autograd.grad(energy, c, create_graph=True)
    (second,) = torch.autograd.grad(energy, c, create_graph=True, retain_graph=False)
    with pytest.raises(RuntimeError, match="backward through the graph a second time"):
        torch.autograd.grad(energy, c)
    (product,) = torch.autograd.grad(first, c, c)
    torch.testing.assert_close(product, expected, **_LIMITS)
    (reused,) = torch.autograd.grad(second, c, c, retain_graph=True)
    torch.testing.assert_close(reused, product, rtol=0, atol=0)
    model.gamma_temperature.add_(0.01)
    with pytest.raises(RuntimeError, match="coefficients changed"):
        torch.autograd.grad(second, c, c)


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


def test_density_energy_broadcast_and_transforms(gerg_state):
    model, point = gerg_state
    method = model.residual_helmholtz_density
    t = point[0] + point.new_tensor([[0.0], [12.0]])
    c = torch.stack((point[1:], point[1:].flip(0), 1.5 * point[1:]))
    expected = torch.stack([torch.stack([method(ti, ci) for ci in c]) for ti in t[:, 0]])
    mapped = torch.vmap(torch.vmap(method, (None, 0)), (0, None))
    compiled = torch.compile(method, backend="eager", fullgraph=True)
    for result in (method(t, c), mapped(t[:, 0], c), compiled(t, c)):
        torch.testing.assert_close(result, expected, **_LIMITS)
    curvature = torch.func.hessian(lambda q: _energy(model, q))(point)
    reference = torch.func.hessian(lambda q: _reference(model, q))(point)
    torch.testing.assert_close(curvature, reference, **_LIMITS)

    # Transform the retained scalar graph's cotangent and check both
    # products against the concentration block of the same reference.
    t, c = point[0], point[1:].requires_grad_()
    (first,) = torch.autograd.grad(model.residual_helmholtz_density(t, c), c, create_graph=True)

    def action(direction):
        return torch.autograd.grad(first, c, direction, retain_graph=True)[0]

    directions = c.new_tensor([[1.0, 0.3, -0.2], [-0.4, 1.2, 0.7]])
    primal, tangent = directions
    expected = directions @ reference[1:, 1:].T
    for actual in (
        torch.stack(torch.func.jvp(action, (primal,), (tangent,))),
        torch.vmap(action)(directions),
    ):
        torch.testing.assert_close(actual, expected, **_LIMITS)


@pytest.mark.parametrize("derivative", [torch.func.jacrev, torch.func.jacfwd, torch.func.hessian])
def test_density_energy_vmap_of_state_derivative(gerg_state, derivative):
    model, point = gerg_state
    states = torch.stack((point, point * point.new_tensor([1.05, 0.81, 1.3, 0.64])))
    # Under the outer map, an inner differentiation transform can wrap the
    # batch axis. Evaluating a scalar truth test on that axis is invalid.
    actual = torch.vmap(derivative(lambda q: _energy(model, q)))(states)
    reference = derivative(lambda q: _reference(model, q))
    expected = torch.stack([reference(q) for q in states])
    torch.testing.assert_close(actual, expected, **_LIMITS)


def test_mapped_direction_jacobian_recovers_density_hessian(gerg_state):
    model, point = gerg_state
    t, c = point[0], point[1:]
    states = torch.stack((c, c.roll(1)))
    directions = torch.stack((c.flip(0), -c))
    # The derivative of H(c) d with respect to d is H(c), even when a
    # forward-mode product is nested inside reverse mode and a state map.
    jacobian = torch.func.jacrev(model.residual_helmholtz_density_hvp, argnums=2)
    actual = torch.vmap(jacobian, (None, 0, 0))(t, states, directions)
    expected = torch.func.hessian(model.residual_helmholtz_density, argnums=1)
    torch.testing.assert_close(
        actual, torch.stack([expected(t, state) for state in states]), **_LIMITS
    )


@pytest.mark.parametrize("name", ["alpha_residual", "residual_helmholtz_rt"])
def test_density_energy_respects_overrides(gerg_state, monkeypatch, name):
    model, point = gerg_state
    expected = torch.func.grad_and_value(lambda q: _reference(model, q))(point)
    original = getattr(model, name)
    monkeypatch.setattr(model, name, lambda *args: 2.0 * original(*args))
    state = point.requires_grad_()
    energy = _energy(model, state)
    (gradient,) = torch.autograd.grad(energy, state)
    torch.testing.assert_close((gradient, energy), tuple(2 * v for v in expected), **_LIMITS)


def _check_isothermal_response(model, point, gradient, hessian):
    t, c = point[0], point[1:]
    density = c.sum()
    x = c / density
    pressure, _, slope = model.pressure_and_derivatives(t, density, x)
    c.requires_grad_()
    energy = model.residual_helmholtz_density(t, c)
    (mu,) = torch.autograd.grad(energy, c, create_graph=True)
    (action,) = torch.autograd.grad(mu, c, x)
    torch.testing.assert_close(mu, gradient, **_LIMITS)
    torch.testing.assert_close(action, hessian @ x, **_LIMITS)
    # Differentiate A^r = V Psi^r(T, n/V) at fixed n, then vary density
    # at fixed mole fractions. Add the ideal pressure and slope separately.
    rt = model.gas_constant * t
    torch.testing.assert_close(c @ mu - energy + rt * density, pressure, rtol=2e-12, atol=0)
    torch.testing.assert_close(c @ action + rt, slope, rtol=2e-12, atol=0)


def test_density_energy_rejects_invalid_concentrations(gerg_state):
    model, point = gerg_state
    t, c = point[0], point[1:]
    for invalid in (t, c[:-1], -c, 0 * c, c * torch.nan, c * torch.inf, torch.stack((c, -c))):
        with pytest.raises(ValueError, match=r"component|densities"):
            model.residual_helmholtz_density(t, invalid)


# Keep hook registration outside torch.func contexts in xdist workers.
@pytest.mark.serial
def test_density_energy_saved_inputs_and_versions(gerg_state):
    model, point = gerg_state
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
    torch.testing.assert_close(actual, expected, **_LIMITS)
    (first,) = torch.autograd.grad(model.residual_helmholtz_density(t, c), c, create_graph=True)
    with torch.no_grad():
        c.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(first, c, c)


def test_density_energy_forward_tangent_of_scalar_output_seed(gerg_state):
    model, point = gerg_state
    t, c = point[0], point[1:].requires_grad_()
    energy = model.residual_helmholtz_density(t, c)
    target = torch.func.grad(lambda q: _reference(model, q))(point)[1:]

    def pullback(seed, *, create_graph):
        return torch.autograd.grad(energy, c, seed, retain_graph=True, create_graph=create_graph)[0]

    seeds = point.new_tensor([-0.4, 0.51])
    expected = seeds[:, None] * target
    for tracked in (False, True):
        gradient = partial(pullback, create_graph=tracked)
        actual = torch.func.jvp(gradient, (seeds[0],), (seeds[1],))
        torch.testing.assert_close(torch.stack(actual), expected, **_LIMITS)


def test_portable_density_energy_abi(gerg_state, monkeypatch):
    model, point = gerg_state
    value, slopes, matrix = _reference_derivatives(model, point)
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
    torch.testing.assert_close(legacy, value, **_LIMITS)
    monkeypatch.setattr(Portable, "supports_density_energy", True)
    value_actual = model.residual_helmholtz_density(t, c)
    dt, dc = torch.autograd.grad(value_actual, (t, c), create_graph=True)
    for output, seed, expected in (
        (dt, t.new_tensor(1.0), matrix[:, 0]),
        (dc, c, matrix[:, 1:] @ c),
    ):
        a, b = torch.autograd.grad(output, (t, c), seed, retain_graph=True)
        torch.testing.assert_close(torch.cat((a[None], b)), expected, **_LIMITS)
    assert kernel.calls == 2
    (mixed,) = torch.autograd.grad(dt, c, create_graph=True, retain_graph=True)
    torch.testing.assert_close(mixed, matrix[0, 1:], **_LIMITS)
    assert kernel.calls == 2
    basis = torch.eye(c.numel(), dtype=c.dtype)
    (block,) = torch.autograd.grad(dc, c, basis, is_grads_batched=True, retain_graph=True)
    torch.testing.assert_close(block, matrix[1:, 1:], **_LIMITS)
    sparse = c.new_tensor([1.0, 0.0, 0.0]).to_sparse()
    (column,) = torch.autograd.grad(dc, c, sparse, retain_graph=True)
    torch.testing.assert_close(column, matrix[1:, 1], **_LIMITS)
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
        default_tolerance=_LIMITS,
    )


_GERG = (gerg2008, ("methane", "nitrogen"), [0.9, 0.1], [300.0, 375.0])
_EOSCG = (eoscg2021, ("water", "carbon_dioxide", "ammonia"), [0.15, 0.8, 0.05], [450.0, 485.0])


def _batch_states(case=_GERG):
    factory, names, fractions, temperatures = case
    model = factory(names, device="cpu", dtype=torch.float64)
    t = model.gas_constant.new_tensor(temperatures)[:, None]
    volume = t.new_tensor([0.001, 0.0025, 0.0015])
    density = t.new_tensor([[130, 410, 1220], [350, 740, 1500]])
    x = t.new_tensor(fractions)
    # Vary both total concentration and composition. Temperatures broadcast
    # over columns and total volumes over rows of the same batch.
    c = density[..., None] * torch.stack((x, x.roll(1), 0.8 * x + 0.2 * x.roll(1)))
    return model, t, volume, c


def _batch_energy(model, t, volume, point):
    if volume is None:
        return model.residual_helmholtz_density(t, point)
    rt = model.gas_constant * t
    return rt * model.residual_helmholtz_rt(t, volume, point)


def _batch_reference(model, t, volume, point):
    # At fixed V, A^r = RT N alpha^r(T, N/V, n). At unit volume
    # the same formula gives Psi^r using the concentrations directly.
    total = point.sum(-1)
    rho = total if volume is None else total / volume
    return model.gas_constant * t * total * model.alpha_residual(t, rho, point)


def _batch_derivatives(objective, point, direction, step):
    """Keep lower derivatives as auxiliary values in the fourth-order oracle."""
    gradient = torch.func.grad(objective)

    def curvature(q):
        first, second = torch.func.jvp(gradient, (q,), (direction,))
        return second, first

    def mixed(q):
        second, third, first = torch.func.jvp(curvature, (q,), (point.flip(-1),), has_aux=True)
        return third, (first, second)

    third, fourth, (first, second) = torch.func.jvp(mixed, (point,), (step,), has_aux=True)
    return first, second, third, fourth


@pytest.fixture(scope="module")
def high_precision_cases():
    """Read the frozen mixed differences once. Consumers only look up values."""
    bank = Path(__file__).with_suffix("") / "high_precision.json"
    return json.loads(bank.read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize("case", [_GERG, _EOSCG], ids=["gerg", "eoscg"])
@pytest.mark.parametrize("external", [False, True], ids=["psir", "external_rt"])
def test_batch_generic_fourth_order(case, external, high_precision_cases):
    model, t, v, c = _batch_states(case)
    volume = v if external else None
    point = c * v[:, None] if external else c
    weights = t.new_tensor([[1.0, -0.3], [0.0, 1.1], [0.5, -0.7]]).T
    assert not weights.is_contiguous()

    def objective(q):
        # Differentiate A^r = V Psi^r(T, n/V) in concentration coordinates.
        # This also checks the change of variables in the extensive kernel.
        concentration = q if volume is None else q / volume[..., None]
        energy_density = _batch_reference(model, t, None, concentration)
        energy = energy_density if volume is None else volume * energy_density
        return (energy * weights).sum()

    # Use directions with units of the active coordinate and comparable
    # magnitude at every state. All directions are independent of point.
    step = point.roll(1, -1) - 0.4 * point
    direction = torch.stack((step, point), dim=-1)[..., 0]
    assert not direction.is_contiguous()
    active = point.clone().requires_grad_()
    energy = _batch_energy(model, t, volume, active)
    torch.testing.assert_close(energy, _batch_reference(model, t, volume, point), **_LIMITS)
    (first,) = torch.autograd.grad(energy, active, weights, create_graph=True)
    expected = _batch_derivatives(objective, point, direction, step)
    torch.testing.assert_close(first, expected[0], **_LIMITS)
    # Check the terminal second backward separately from the branch that
    # must keep building a graph through the fourth derivative.
    (product,) = torch.autograd.grad(first, active, direction, retain_graph=True)
    # Independently refined mixed differences use the published reducing
    # functions directly, without the normalized-composition rearrangement.
    tag = case[1][0] + ("_external" if external else "_psir")
    exact = high_precision_cases[tag]
    result = first
    for order, tangent in enumerate((direction, point.flip(-1), step), start=2):
        (result,) = torch.autograd.grad(result, active, tangent, create_graph=order < 4)
        target = expected[order - 1]
        torch.testing.assert_close(result, target, **_LIMITS)
        if order == 2:
            torch.testing.assert_close(product, target, **_LIMITS)
        else:
            reference = point.new_tensor(exact["third" if order == 3 else "fourth"])
            torch.testing.assert_close(result, reference, **_LIMITS)
            torch.testing.assert_close(target, reference, **_LIMITS)


@pytest.fixture
def gerg_batch():
    return _batch_states()


def test_batch_potentials_and_products(gerg_batch, num_regression):
    model, t, v, c = gerg_batch
    n = (v[:, None] * c).requires_grad_()
    concentration_step = 0.1 * c.flip(-1)
    data = {"temperature_K": t.expand(2, 3), "volume_m3": v.expand(2, 3)}
    for label, volume, point, direction in (
        ("concentration", None, c.requires_grad_(), concentration_step),
        ("amount", v, n, v[:, None] * concentration_step),
    ):
        energy = _batch_energy(model, t, volume, point)
        (mu,) = torch.autograd.grad(energy.sum(), point, create_graph=True)
        (product,) = torch.autograd.grad(mu, point, direction)
        _check_transformed_seeds(model, t, volume, point.detach())
        data[f"{label}_energy"] = energy
        for i, name in enumerate(model.names):
            data[f"{label}_mu_{name}"] = mu[..., i]
            data[f"{label}_response_{name}"] = product[..., i]
    # Perturbing n by V dc induces exactly dc in the concentration API.
    for name in model.names:
        for field in ("mu", "response"):
            torch.testing.assert_close(
                data[f"amount_{field}_{name}"], data[f"concentration_{field}_{name}"], **_LIMITS
            )
    num_regression.check(
        {key: value.detach().flatten().numpy() for key, value in data.items()},
        default_tolerance=_LIMITS,
    )


def _check_transformed_seeds(model, t, volume, point):
    # The terminal product consumed the original graph. Exercise retained
    # and batched seeds on a fresh graph for exactly the same batch.
    inputs = point.clone().requires_grad_()
    energy = _batch_energy(model, t, volume, inputs)
    (mu,) = torch.autograd.grad(energy.sum(), inputs, create_graph=True)

    def action(seed):
        return torch.autograd.grad(mu, inputs, seed, retain_graph=True)[0]

    directions = torch.stack((point.flip(-1), -0.25 * point))
    reference = torch.func.grad(lambda q: _batch_reference(model, t, volume, q).sum())

    def directional(d):
        return torch.func.jvp(reference, (point,), (d,))[1]

    target = torch.vmap(directional)(directions)
    primal, tangent = directions
    for result in (
        torch.stack(torch.func.jvp(action, (primal,), (tangent,))),
        torch.vmap(action)(directions),
        torch.autograd.grad(mu, inputs, directions, is_grads_batched=True)[0],
    ):
        torch.testing.assert_close(result, target, **_LIMITS)
    with pytest.raises(RuntimeError, match="backward through the graph a second time"):
        action(primal)


@pytest.mark.parametrize("shared", [False, True])
def test_trainable_external_multiplier_and_seed(gerg_batch, shared):
    model, t, v, c = gerg_batch
    # When a row of amounts is shared by both temperatures, the gradient
    # must sum over that broadcast axis and preserve the scale edge.
    n = (v[:, None] * (c[0] if shared else c)).requires_grad_()
    scale = (model.gas_constant * t).requires_grad_()
    seed = t.new_tensor([[0.3, 1.2, -0.5], [-0.8, -0.2, 0.4]], requires_grad=True)
    args = (n, scale, seed)

    def objective(q, factor, weight):
        total = q.sum(-1)
        return (weight * factor * total * model.alpha_residual(t, total / v, q)).sum()

    expected, vjp = torch.func.vjp(torch.func.grad(objective), *args)
    value = scale * model.residual_helmholtz_rt(t, v, n)
    (actual,) = torch.autograd.grad(value, n, seed, create_graph=True)
    torch.testing.assert_close(actual, expected, **_LIMITS)
    step = n.detach().flip(-1)
    torch.testing.assert_close(torch.autograd.grad(actual, args, step), vjp(step), **_LIMITS)


@pytest.mark.parametrize("after_first", [False, True])
def test_batch_saved_input_versions(gerg_batch, after_first):
    model, t, _, c = gerg_batch
    c.requires_grad_()
    value = model.residual_helmholtz_density(t, c)
    if after_first:
        (value,) = torch.autograd.grad(value.sum(), c, create_graph=True)
    with torch.no_grad():
        c[1, 0, 0].add_(0.01)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(value.sum(), c)


def test_invalid_state_in_batch(gerg_batch):
    model, t, _, c = gerg_batch
    for invalid in (torch.nan, -0.25, torch.inf):
        point = c.clone()
        point[1, 1, 0] = invalid
        with pytest.raises(ValueError, match=r"nonnegative|finite|densities"):
            model.residual_helmholtz_density(t, point.requires_grad_())


@pytest.mark.skipif(
    not hasattr(_helmholtz_cpu.Kernel, "batch_energy"), reason="Requires linked batch autograd"
)
@pytest.mark.parametrize("external", [False, True])
def test_saved_batch_survives_forward_release_and_checks_tables(gerg_batch, external):
    model, t, v, c = gerg_batch
    volume = v if external else None
    point = c * v[:, None] if external else c
    direction = point.flip(-1)
    oracle = torch.func.grad(lambda q: _batch_reference(model, t, volume, q).sum())
    expected = torch.func.jvp(oracle, (point,), (direction,))[1]
    point.requires_grad_()
    energy = _batch_energy(model, t, volume, point)
    (mu,) = torch.autograd.grad(energy.sum(), point, create_graph=True, retain_graph=False)
    (product,) = torch.autograd.grad(mu, point, direction, retain_graph=True)
    torch.testing.assert_close(product, expected, **_LIMITS)
    model.gamma_temperature.add_(0.01)
    with pytest.raises(RuntimeError, match="coefficients changed"):
        torch.autograd.grad(mu, point, direction)


@pytest.mark.parametrize("external", [False, True])
def test_batch_replay_and_dispatch_without_a_linked_build(gerg_batch, monkeypatch, external):
    """Exercise the replay contract even in tensor-only wheels."""
    model, t, v, c = gerg_batch
    volume = v if external else None
    point = (c * v[:, None] if external else c).requires_grad_()
    step = point.detach().flip(-1)
    calls = []

    class Bridge:
        def __init__(self, *args):
            pass

        def current(self, buffers, with_ideal):
            return not buffers["gamma_temperature"].requires_grad

        def batch_energy(self, task, t, y, x, graph):
            calls.append((graph, y))
            return None

    monkeypatch.setattr(_helmholtz_cpu, "Kernel", Bridge)
    energy = _batch_energy(model, t, volume, point)
    ((graph, coordinate),) = calls
    weights = t.new_tensor([0.7, 0.0, -0.3])
    (mu,) = torch.autograd.grad((energy * weights).sum(), point, create_graph=True)
    (target,) = torch.autograd.grad(mu, point, step)
    scale = model.gas_constant * t * weights if external else weights

    def replay(d):
        return graph.batch_product(t, coordinate, point, d, scale)

    with torch.no_grad():
        actual = replay(step.to_sparse())
    torch.testing.assert_close(actual, target, **_LIMITS)
    torch.testing.assert_close(
        torch.vmap(replay)(torch.stack((step, -step))), torch.stack((target, -target)), **_LIMITS
    )
    # Activating T, V or a previously frozen coefficient must fall back
    # before dispatch. The same model may have a cached native kernel.
    active = v if external else t
    active.requires_grad_()
    (slope,) = torch.autograd.grad(_batch_energy(model, t, volume, point).sum(), active)
    assert slope.isfinite().all() and slope.abs().sum() > 0
    active.requires_grad_(False)
    table = model.gamma_temperature.requires_grad_()
    (response,) = torch.autograd.grad(_batch_energy(model, t, volume, point).sum(), table)
    assert response.isfinite().all() and response.abs().sum() > 0
    assert len(calls) == 1
