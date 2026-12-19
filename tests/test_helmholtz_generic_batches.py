"""Generic reverse passes for batches of Helmholtz states at fixed T and V."""

import json
from functools import partial
from pathlib import Path

import pytest
import torch

from torch_flash.eos import _helmholtz_cpu, eoscg2021, gerg2008

_LIMITS = {"rtol": 2e-12, "atol": 5e-14}
_GERG = (gerg2008, ("methane", "nitrogen"), [0.9, 0.1], [300.0, 375.0])
_EOSCG = (eoscg2021, ("water", "carbon_dioxide", "ammonia"), [0.15, 0.8, 0.05], [450.0, 485.0])


def _states(case=_GERG):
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


def _energy(model, t, volume, point):
    if volume is None:
        return model.residual_helmholtz_density(t, point)
    rt = model.gas_constant * t
    return rt * model.residual_helmholtz_rt(t, volume, point)


def _reference(model, t, volume, point):
    # At fixed V, A^r = RT N alpha^r(T, N/V, n). At unit volume
    # the same formula gives Psi^r using the concentrations directly.
    total = point.sum(-1)
    rho = total if volume is None else total / volume
    return model.gas_constant * t * total * model.alpha_residual(t, rho, point)


def _directional(function, direction, point):
    return torch.func.jvp(function, (point,), (direction,))[1]


@pytest.mark.parametrize("case", [_GERG, _EOSCG], ids=["gerg", "eoscg"])
@pytest.mark.parametrize("external", [False, True], ids=["psir", "external_rt"])
def test_batch_generic_fourth_order(case, external):
    model, t, v, c = _states(case)
    volume = v if external else None
    point = c * v[:, None] if external else c
    weights = t.new_tensor([[1.0, -0.3], [0.0, 1.1], [0.5, -0.7]]).T
    assert not weights.is_contiguous()

    def objective(q):
        return (_reference(model, t, volume, q) * weights).sum()

    # Use directions with units of the active coordinate and comparable
    # magnitude at every state. All directions are independent of point.
    step = point.roll(1, -1) - 0.4 * point
    direction = torch.stack((step, point), dim=-1)[..., 0]
    assert not direction.is_contiguous()
    active = point.clone().requires_grad_()
    energy = _energy(model, t, volume, active)
    torch.testing.assert_close(energy, _reference(model, t, volume, point), **_LIMITS)
    (first,) = torch.autograd.grad(energy, active, weights, create_graph=True)
    oracle = torch.func.grad(objective)
    torch.testing.assert_close(first, oracle(point), **_LIMITS)
    # Check the terminal second backward separately from the branch that
    # must keep building a graph through the fourth derivative.
    (product,) = torch.autograd.grad(first, active, direction, retain_graph=True)
    torch.testing.assert_close(product, _directional(oracle, direction, point), **_LIMITS)
    # Independently refined mixed differences use the published reducing
    # functions directly, without the normalized-composition rearrangement.
    bank = Path(__file__).with_suffix("") / "high_precision.json"
    tag = case[1][0] + ("_external" if external else "_psir")
    exact = json.loads(bank.read_text(encoding="utf-8"))["cases"][tag]
    result = first
    for order, tangent in enumerate((direction, point.flip(-1), step), start=2):
        (result,) = torch.autograd.grad(result, active, tangent, create_graph=order < 4)
        oracle = partial(_directional, oracle, tangent)
        torch.testing.assert_close(result, oracle(point), **_LIMITS)
        if order >= 3:
            target = exact["third" if order == 3 else "fourth"]
            torch.testing.assert_close(result, point.new_tensor(target), **_LIMITS)


def test_batch_potentials_and_products(num_regression):
    model, t, v, c = _states()
    n = (v[:, None] * c).requires_grad_()
    concentration_step = 0.1 * c.flip(-1)
    data = {"temperature_K": t.expand(2, 3), "volume_m3": v.expand(2, 3)}
    for label, volume, point, direction in (
        ("concentration", None, c.requires_grad_(), concentration_step),
        ("amount", v, n, v[:, None] * concentration_step),
    ):
        energy = _energy(model, t, volume, point)
        (mu,) = torch.autograd.grad(energy.sum(), point, create_graph=True)
        (product,) = torch.autograd.grad(mu, point, direction)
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


@pytest.mark.parametrize("external", [False, True])
def test_batch_retained_graph_with_transformed_seeds(external):
    model, t, v, c = _states()
    volume = v if external else None
    point = c * v[:, None] if external else c
    inputs = point.clone().requires_grad_()
    energy = _energy(model, t, volume, inputs)
    (mu,) = torch.autograd.grad(energy.sum(), inputs, create_graph=True)

    def action(seed):
        return torch.autograd.grad(mu, inputs, seed, retain_graph=True)[0]

    directions = torch.stack((point.flip(-1), -0.25 * point))
    reference = torch.func.grad(lambda q: _reference(model, t, volume, q).sum())
    target = torch.stack([_directional(reference, d, point) for d in directions])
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
def test_trainable_external_multiplier_and_seed(shared):
    model, t, v, c = _states()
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
def test_batch_saved_input_versions(after_first):
    model, t, _, c = _states()
    c.requires_grad_()
    value = model.residual_helmholtz_density(t, c)
    if after_first:
        (value,) = torch.autograd.grad(value.sum(), c, create_graph=True)
    with torch.no_grad():
        c[1, 0, 0].add_(0.01)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(value.sum(), c)


def test_invalid_state_in_batch():
    model, t, _, c = _states()
    for invalid in (torch.nan, -0.25, torch.inf):
        point = c.clone()
        point[1, 1, 0] = invalid
        with pytest.raises(ValueError, match=r"nonnegative|finite|densities"):
            model.residual_helmholtz_density(t, point.requires_grad_())


@pytest.mark.skipif(
    not hasattr(_helmholtz_cpu.Kernel, "batch_energy"), reason="Requires linked batch autograd"
)
@pytest.mark.parametrize("external", [False, True])
def test_saved_batch_survives_forward_release_and_checks_tables(external):
    model, t, v, c = _states()
    volume = v if external else None
    point = c * v[:, None] if external else c
    direction = point.flip(-1)
    oracle = torch.func.grad(lambda q: _reference(model, t, volume, q).sum())
    expected = _directional(oracle, direction, point)
    point.requires_grad_()
    energy = _energy(model, t, volume, point)
    (mu,) = torch.autograd.grad(energy.sum(), point, create_graph=True, retain_graph=False)
    (product,) = torch.autograd.grad(mu, point, direction, retain_graph=True)
    torch.testing.assert_close(product, expected, **_LIMITS)
    model.gamma_temperature.add_(0.01)
    with pytest.raises(RuntimeError, match="coefficients changed"):
        torch.autograd.grad(mu, point, direction)


@pytest.mark.parametrize("external", [False, True])
def test_batch_replay_and_dispatch_without_a_linked_build(monkeypatch, external):
    """Exercise the replay contract even in tensor-only wheels."""
    model, t, v, c = _states()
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
    energy = _energy(model, t, volume, point)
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
    (slope,) = torch.autograd.grad(_energy(model, t, volume, point).sum(), active)
    assert slope.isfinite().all() and slope.abs().sum() > 0
    active.requires_grad_(False)
    table = model.gamma_temperature.requires_grad_()
    (response,) = torch.autograd.grad(_energy(model, t, volume, point).sum(), table)
    assert response.isfinite().all() and response.abs().sum() > 0
    assert len(calls) == 1
