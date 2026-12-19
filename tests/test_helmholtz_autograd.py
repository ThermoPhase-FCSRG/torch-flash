"""Scalar Helmholtz pullbacks and composition derivatives through fourth order."""

from copy import deepcopy
from functools import partial

import pytest
import torch
from torch.autograd import forward_ad

from torch_flash.eos import GERG2008_COMPONENTS, _helmholtz_cpu, eoscg2021, gerg2008
from torch_flash.eos.multiparameter import MultiparameterEOS

_LIMITS = {"rtol": 2e-12, "atol": 5e-14}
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
def test_reused_graph_respects_hooks_and_requested_inputs(case, method, subtests):
    evaluate, reference, state = _setup(case, method, absent=True)
    # One full tensor derivative gives all partials at this state, irrespective
    # of which subset the scalar kernel records or in what order we request it.
    full = tuple(x.clone().requires_grad_() for x in state)
    gradient = torch.autograd.grad(reference(*full), full)
    for active in ((2, 0), (1,), (0, 1, 2)):
        with subtests.test(active=active):
            inputs = tuple(x.clone() for x in state)
            variables = tuple(inputs[i].requires_grad_() for i in active)
            _check_hooked_gradient(evaluate, inputs, variables, tuple(gradient[i] for i in active))


def _check_hooked_gradient(evaluate, inputs, variables, expected):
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


def _check_batched_seeds(evaluate, reference, inputs):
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
def test_scalar_helmholtz_derivatives(case, method, subtests):
    evaluate, reference, inputs = _setup(case, method)
    with subtests.test(check="finite differences"):
        _check_finite_differences(evaluate, inputs, method)
    with subtests.test(check="dependent coordinates"):
        _check_dependent_arguments(evaluate, reference, inputs)
    _check_retained_graph(evaluate, reference, inputs, subtests)


def _check_retained_graph(evaluate, reference, inputs, subtests):
    t, coordinate, n = inputs
    direction = (t.new_tensor(-17.0), 0.13 * coordinate, n.new_tensor([0.3, -0.15, 0.07]))

    def path(step):
        return reference(*(x + step * d for x, d in zip(inputs, direction, strict=True)))

    # Forward-mode differentiation of the tensor reference along an
    # affine path gives independent first, second and third derivatives.
    # Return the lower derivatives from the same third-order calculation.
    def slope(step):
        first = torch.func.jacfwd(path)(step)
        return first, first

    def curvature(step):
        second, first = torch.func.jacfwd(slope, has_aux=True)(step)
        return second, (first, second)

    third, (first, second) = torch.func.jacfwd(curvature, has_aux=True)(t.new_zeros(()))
    target = torch.stack((first, second, third))
    _, tangent = torch.func.jvp(evaluate, inputs, direction)
    torch.testing.assert_close(tangent, target[0], rtol=2e-12, atol=1e-14)

    inputs = tuple(x.requires_grad_() for x in inputs)
    with subtests.test(check="batched cotangents"):
        _check_batched_seeds(evaluate, reference, inputs)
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


def _check_dependent_arguments(evaluate, reference, inputs):
    """The local partial must not differentiate a second time through its siblings."""
    t, y, x = inputs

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


def _check_finite_differences(evaluate, state, method):
    """Check finite differences and propagation of undefined incoming gradients."""
    t, y, x = state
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


@pytest.fixture
def retained_state():
    model = gerg2008(("methane", "ethane"), dtype=torch.float64, device="cpu")
    temperature = torch.tensor(315.0, dtype=torch.float64)
    return model, temperature, temperature.new_tensor(1.0), temperature.new_tensor([800.0, 200.0])


@pytest.fixture
def amount_product(retained_state):
    model, temperature, volume, amounts = retained_state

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


def test_retained_product_transforms(amount_product):
    product, directions, expected = amount_product
    torch.testing.assert_close(torch.vmap(product)(directions), expected, rtol=2e-12, atol=1e-16)
    primal, tangent = directions
    result = torch.func.jvp(product, (primal,), (tangent,))
    torch.testing.assert_close(torch.stack(result), expected, rtol=2e-12, atol=1e-16)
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
def test_fixed_composition_dual_scalar_seed(retained_state, order):
    model, temperature, volume, amounts = retained_state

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


def test_freezing_amounts_preserves_temperature_curvature(retained_state):
    model, temperature, volume, amounts = retained_state

    def energy(t):
        return model.residual_helmholtz_rt(t, volume, amounts)

    expected = torch.func.hessian(energy)(temperature)
    temperature.requires_grad_()
    amounts.requires_grad_()
    (slope,) = torch.autograd.grad(energy(temperature), temperature, create_graph=True)
    amounts.requires_grad_(False)
    (curvature,) = torch.autograd.grad(slope, temperature)
    torch.testing.assert_close(curvature, expected, rtol=2e-12, atol=1e-16)


@pytest.fixture
def binary_gerg():
    return gerg2008(("methane", "nitrogen"), dtype=torch.float64, device="cpu")


def _tensor_energy(model, temperature, volume, amounts):
    # A^r = RT N alpha^r. torch.func forces the tensor equations independently
    # of both scalar nodes. At unit volume c = n and A^r/V = A^r numerically.
    total = amounts.sum(-1)
    alpha = model.alpha_residual(temperature, total / volume, amounts)
    return model.gas_constant * temperature * total * alpha


def _energy_density(model, temperature, concentrations):
    return _tensor_energy(model, temperature, 1.0, concentrations)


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
def test_amount_graph_radial_tangential_and_mixed_products(factory, names, subtests):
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
    # All five responses describe one physical state. The active variable
    # is the composition, the amounts in the vessel, or the concentrations.
    concentrations = density * fractions
    amounts = density * volume * fractions
    for method, coordinate, values in (
        ("alpha_residual", density, fractions),
        ("alpha_residual_delta", density, fractions),
        ("pressure", density.reciprocal(), fractions),
        ("residual_helmholtz_rt", volume, amounts),
        ("residual_helmholtz_density", None, concentrations),
    ):
        with subtests.test(method=method):
            _check_amount_graph(eos, method, t, coordinate, values.clone(), directions)


def _check_amount_graph(eos, method, t, coordinate, point, directions):
    count = point.numel()
    function = getattr(eos, method)
    scalar = partial(function, t) if coordinate is None else partial(function, t, coordinate)

    # A forward derivative of the pure tensor gradient tests both the
    # single direction and the batch of cotangents on the same scalar graph.
    reference = torch.func.grad(scalar)

    def directional(d):
        return torch.func.jvp(reference, (point,), (d,))

    # All three directions have the same primal gradient.
    gradient_reference, expected = torch.vmap(directional, out_dims=(None, 0))(directions)
    if method == "residual_helmholtz_density":
        direct = eos.residual_helmholtz_density_hvp(t, point, directions[-1])
        torch.testing.assert_close(direct, expected[-1], **_LIMITS)

    retained = []

    def pack(tensor):
        retained.append(tensor.numel())
        return tensor.detach()

    active = point.requires_grad_()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda v: v):
        (gradient,) = torch.autograd.grad(scalar(active), active, create_graph=True)
    torch.testing.assert_close(gradient, gradient_reference, **_LIMITS)
    if hasattr(_helmholtz_cpu.Kernel, "tracked"):
        # Only the amounts and two state scalars need saving. These hooks
        # measure PyTorch tensors, not the separate C++ slope workspace.
        assert count <= sum(retained) <= count + 2
    (one,) = torch.autograd.grad(gradient, active, directions[-1], retain_graph=True)
    (block,) = torch.autograd.grad(gradient, active, directions, is_grads_batched=True)
    torch.testing.assert_close(one, expected[-1], **_LIMITS)
    torch.testing.assert_close(block, expected, **_LIMITS)
    if count == 1 and method in ("alpha_residual", "alpha_residual_delta", "pressure"):
        # An intensive property is independent of the sole amount.
        torch.testing.assert_close(block, torch.zeros_like(block), rtol=0, atol=0)


def _composition_derivatives(energy, temperature, concentrations, direction, steps):
    rows = []
    for t, point, step in zip(temperature, concentrations, steps, strict=True):
        point = point.detach().requires_grad_()
        value = energy(t, point)
        (mu,) = torch.autograd.grad(value, point, create_graph=True)
        (product,) = torch.autograd.grad(mu, point, direction, retain_graph=True)
        (tracked,) = torch.autograd.grad(mu, point, direction, create_graph=True)
        torch.testing.assert_close(product, tracked, **_LIMITS)
        (third,) = torch.autograd.grad(tracked, point, step.flip(0), create_graph=True)
        (fourth,) = torch.autograd.grad(third, point, step)
        rows.append((value.detach(), mu.detach(), product, third.detach(), fourth))
    return tuple(torch.stack(column) for column in zip(*rows, strict=True))


def test_binary_density_graph_through_fourth_order(binary_gerg, num_regression):
    """Compare energy density with externally scaled A^r/(RT) at V = 1 m³."""
    temperature = binary_gerg.gas_constant.new_tensor([260, 300, 320, 380, 420] * 2)
    density = temperature.new_tensor([100, 1000, 3000, 6000, 8000] * 2)
    methane = temperature.new_tensor([0.90] * 5 + [0.65] * 5)
    concentrations = density[:, None] * torch.stack((methane, 1 - methane), dim=-1)
    direction = temperature.new_tensor([1.0, -2.0]) / 5**0.5
    volume = temperature.new_tensor(1.0)
    # Fixed perturbations scaled by total concentration keep fourth-order
    # contractions resolvable. Here all totals equal the nominal density.
    torch.testing.assert_close(concentrations.sum(-1), density, rtol=0, atol=0)
    steps = density[:, None] * direction

    def external_rt(t, n):
        return (float(binary_gerg.gas_constant) * t) * binary_gerg.residual_helmholtz_rt(
            t, volume, n
        )

    def energy(c):
        return _energy_density(binary_gerg, temperature, c)

    gradient = torch.func.grad(lambda c: energy(c).sum())

    def curvature(c):
        return torch.func.jvp(gradient, (c,), (direction.expand_as(c),))[1]

    def third(c):
        return torch.func.jvp(curvature, (c,), (steps.flip(-1),))[1]

    # Forward-over-reverse on the tensor equations provides one independent
    # reference for two different scalar backward graphs and their snapshots.
    first, second = torch.func.jvp(
        gradient, (concentrations,), (direction.expand_as(concentrations),)
    )
    mixed, fourth = torch.func.jvp(third, (concentrations,), (steps,))
    expected = (energy(concentrations), first, second, mixed, fourth)
    for evaluate, field, snapshot in (
        (
            binary_gerg.residual_helmholtz_density,
            "energy_J_m3",
            "test_binary_density_graph_through_fourth_order",
        ),
        (external_rt, "energy_J", "test_external_rt_binary_products"),
    ):
        actual = _composition_derivatives(evaluate, temperature, concentrations, direction, steps)
        torch.testing.assert_close(actual, expected, **_LIMITS)
        fields = {"temperature_K": temperature, "density_mol_m3": density, "x_methane": methane}
        fields[field] = actual[0]
        for label, values in zip(("mu", "hvp", "third", "fourth"), actual[1:], strict=True):
            for name, column in zip(binary_gerg.names, values.T, strict=True):
                fields[f"{label}_{name}"] = column
        num_regression.check(
            {key: value.numpy() for key, value in fields.items()},
            basename=snapshot,
            default_tolerance=_LIMITS,
        )


def test_binary_density_gradgradcheck_with_active_seed(binary_gerg):
    temperature = binary_gerg.gas_constant.new_tensor(320.0)
    concentrations = temperature.new_tensor([1950.0, 1050.0])

    def objective(scale):
        value = binary_gerg.residual_helmholtz_density(temperature, concentrations * scale)
        return value / (binary_gerg.gas_constant * temperature * concentrations.sum())

    # Match the dimensionless finite-difference checks for the scalar API.
    point = (torch.ones_like(concentrations, requires_grad=True),)
    seed = temperature.new_tensor(-0.27, requires_grad=True)
    assert torch.autograd.gradcheck(objective, point, atol=3e-9, rtol=2e-7)
    assert torch.autograd.gradgradcheck(objective, point, grad_outputs=seed, atol=8e-9, rtol=3e-7)


@pytest.mark.parametrize("other", ["water", "hydrogen"])
def test_binary_density_and_amount_curvature_at_fixed_volume(other, subtests):
    eos = eoscg2021(("carbon_dioxide", other), dtype=torch.float64, device="cpu")
    t = eos.gas_constant.new_tensor(450.0)
    volume = t.new_tensor(0.0125)
    co2 = t.new_tensor([0.0, 0.98, 1.0 - 1e-12, 1.0])
    fractions = torch.stack((co2, 1 - co2), dim=1)
    concentrations = 100.0 * fractions

    # The tensor equations act independently on each row. A shared
    # two-component displacement recovers all four Hessian blocks at once.
    def total_energy(c):
        return _energy_density(eos, t, c).sum()

    gradient = torch.func.grad(total_energy)
    matrices = torch.func.jacfwd(lambda step: gradient(concentrations + step))(t.new_zeros(2))
    for x, c, matrix in zip(fractions, concentrations, matrices, strict=True):
        with subtests.test(co2=float(x[0])):
            _check_fixed_volume_curvature(eos, t, volume, x, c.clone(), matrix)


def _check_fixed_volume_curvature(eos, t, volume, fractions, concentrations, matrix):
    amounts = concentrations * volume
    # Vary total density at fixed composition, then composition at fixed
    # density. The residual term alone has finite pure-component limits.
    directions = torch.stack((fractions, fractions.new_tensor([1.0, -1.0])))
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
    torch.testing.assert_close(scaled, expected, **_LIMITS)
    torch.testing.assert_close(products(density, concentrations), expected, **_LIMITS)


def test_binary_cached_scalar_rechecks_overrides_and_fitted_tables(binary_gerg, monkeypatch):
    """Exercise dispatch guards even on a system without native modules."""
    t = binary_gerg.gas_constant.new_tensor(300.0)
    c = t.new_tensor([900.0, 100.0], requires_grad=True)
    value = _energy_density(binary_gerg, t, c[None])[0]

    class Cached:
        supports_density_energy = True

        def current(self, buffers, with_ideal):
            return not buffers["departure_n"].requires_grad

        def cached_scalar(self, task, temperature, coordinate, amounts, replay, buffers):
            assert task == replay.task == "psir"
            assert replay.model is binary_gerg and replay.kernel is self
            assert temperature is t and amounts is c and buffers is binary_gerg._buffers
            return value if self.current(buffers, False) else None

    monkeypatch.setattr(_helmholtz_cpu, "Kernel", Cached)
    monkeypatch.setitem(_helmholtz_cpu._kernels, binary_gerg, Cached())
    assert binary_gerg.residual_helmholtz_density(t, c) is value
    with monkeypatch.context() as override:
        original = binary_gerg.alpha_residual
        # Restore the class lookup after removing this instance override.
        override.setitem(vars(binary_gerg), "alpha_residual", lambda *args: 2 * original(*args))
        scaled = binary_gerg.residual_helmholtz_density(t, c)
        torch.testing.assert_close(scaled, 2 * value, **_LIMITS)

    binary_gerg.departure_n.requires_grad_()
    active = binary_gerg.residual_helmholtz_density(t, c)
    (actual,) = torch.autograd.grad(active, binary_gerg.departure_n)
    with monkeypatch.context() as tensor_only:
        tensor_only.setattr(_helmholtz_cpu, "Kernel", None)
        (reference,) = torch.autograd.grad(
            _energy_density(binary_gerg, t, c), binary_gerg.departure_n
        )
    torch.testing.assert_close(actual, reference, **_LIMITS)


@pytest.mark.parametrize("change", ["temperature", "concentrations", "departure"])
@pytest.mark.parametrize("order", [1, 2])
def test_binary_density_graph_detects_in_place_updates(binary_gerg, change, order):
    t = binary_gerg.gas_constant.new_tensor(320.0)
    c = t.new_tensor([1950.0, 1050.0], requires_grad=True)
    direction = c.new_tensor([0.5, -1.0])
    value = binary_gerg.residual_helmholtz_density(t, c)
    stale = value
    if order == 2:
        (stale,) = torch.autograd.grad(value, c, create_graph=True)
    with torch.no_grad():
        if change == "temperature":
            t.add_(5)
        elif change == "concentrations":
            c.add_(direction)
        else:
            binary_gerg.departure_n.mul_(0.95)

    # A new forward call can refresh the kernel tables. The old graph
    # must still detect the change, even for a fixed temperature.
    current = binary_gerg.residual_helmholtz_density(t, c)
    assert current != value
    with pytest.raises(
        RuntimeError, match=r"modified by an inplace operation|coefficients changed"
    ):
        torch.autograd.grad(stale, c, None if order == 1 else direction, create_graph=order == 1)
    (mu,) = torch.autograd.grad(current, c, create_graph=True)
    (product,) = torch.autograd.grad(mu, c, direction)
    reference = torch.func.grad(lambda amounts: _energy_density(binary_gerg, t, amounts))
    expected = torch.func.jvp(reference, (c.detach(),), (direction,))
    torch.testing.assert_close((mu, product), expected, **_LIMITS)


def test_binary_density_table_replacement_between_reverse_passes(binary_gerg):
    t = binary_gerg.gas_constant.new_tensor(320.0)
    c = t.new_tensor([1950.0, 1050.0], requires_grad=True)
    direction = c.new_tensor([0.5, -1.0])

    def gradient():
        value = binary_gerg.residual_helmholtz_density(t, c)
        return torch.autograd.grad(value, c, create_graph=True)[0]

    stale = gradient()
    (before,) = torch.autograd.grad(stale, c, direction, retain_graph=True)
    binary_gerg.departure_n = 0.95 * binary_gerg.departure_n
    (current,) = torch.autograd.grad(gradient(), c, direction)
    assert not torch.equal(current, before)
    expected = (
        torch.func.hessian(lambda q: _energy_density(binary_gerg, t, q))(c.detach()) @ direction
    )
    torch.testing.assert_close(current, expected, **_LIMITS)
    if getattr(_helmholtz_cpu.Kernel, "supports_density_energy", False):
        with pytest.raises(RuntimeError, match="coefficients changed"):
            torch.autograd.grad(stale, c, direction)
    else:
        # The tensor graph still owns the original, unmodified tensor.
        (original,) = torch.autograd.grad(stale, c, direction)
        torch.testing.assert_close(original, before, rtol=0, atol=0)


def test_amount_graph_fixed_scalar_storage(binary_gerg):
    """A fixed scalar can carry a lazy sign or lack a dense data pointer."""
    t = binary_gerg.gas_constant.new_tensor(320.0)
    c = t.new_tensor([1950.0, 1050.0], requires_grad=True)
    direction = t.new_tensor([1.0, -2.0])

    def evaluate(temperature):
        value = binary_gerg.residual_helmholtz_density(temperature, c)
        (mu,) = torch.autograd.grad(value, c, create_graph=True)
        (product,) = torch.autograd.grad(mu, c, direction)
        return value, mu, product

    reference = evaluate(t)
    torch.testing.assert_close(evaluate((-t)._neg_view()), reference, **_LIMITS)
    if getattr(_helmholtz_cpu.Kernel, "supports_density_energy", False):
        torch.testing.assert_close(evaluate(t.to_sparse()), reference, **_LIMITS)


def test_portable_amount_product_dispatch(binary_gerg, monkeypatch):
    """Only fixed state axes may be omitted from the portable pullback."""
    t = binary_gerg.gas_constant.new_tensor(320.0)
    c = t.new_tensor([1950.0, 1050.0], requires_grad=True)
    direction = t.new_tensor([1.0, -2.0])
    gradient = torch.func.grad(lambda q: _energy_density(binary_gerg, t, q))
    mu, product = torch.func.jvp(gradient, (c.detach(),), (direction,))
    energy = _energy_density(binary_gerg, t, c.detach()[None])[0]

    class Portable:
        supports_density_energy = True
        supports_amount_product = True
        calls = 0

        def current(self, buffers, ideal):
            return buffers is binary_gerg._buffers and not ideal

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
    monkeypatch.setitem(_helmholtz_cpu._kernels, binary_gerg, kernel)
    value = binary_gerg.residual_helmholtz_density(t, c)
    (first,) = torch.autograd.grad(value, c, create_graph=True)
    (actual,) = torch.autograd.grad(first, c, direction)
    assert kernel.calls == 1
    torch.testing.assert_close((first, actual), (mu, product), **_LIMITS)


_EXTERNAL_CASES = [
    (gerg2008, ("methane", "nitrogen", "ethane", "carbon_dioxide")),
    (eoscg2021, ("carbon_dioxide", "hydrogen", "water")),
]


def _directional(function, direction, point):
    return torch.func.jvp(function, (point,), (direction,))[1]


@pytest.mark.parametrize(("factory", "names"), _EXTERNAL_CASES)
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
        expected = partial(_directional, expected, tangent)
        target = expected(point)
        if order == 2:
            (product,) = torch.autograd.grad(actual, q, tangent, retain_graph=True)
            torch.testing.assert_close(product, target, **_LIMITS)
        (actual,) = torch.autograd.grad(actual, q, tangent, create_graph=order < 4)
        torch.testing.assert_close(actual, target, **_LIMITS)


@pytest.mark.parametrize(("factory", "names"), _EXTERNAL_CASES)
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


def test_shared_reduced_energy_and_multiplier_version(binary_gerg):
    """Using a reduced energy twice must preserve its value, hooks and incoming gradient."""
    t = binary_gerg.gas_constant.new_tensor(320.0)
    rt = float(binary_gerg.gas_constant) * t
    volume = t.new_tensor(1.0)
    n = t.new_tensor([1950.0, 1050.0])
    step = n.new_tensor([0.25, -0.7])
    reference = torch.func.grad(lambda q: _tensor_energy(binary_gerg, t, volume, q))
    mu, product = torch.func.jvp(reference, (n,), (step,))

    n.requires_grad_()
    reduced = binary_gerg.residual_helmholtz_rt(t, volume, n)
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

    stale = rt * binary_gerg.residual_helmholtz_rt(t, volume, n)
    rt.add_(1.0)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(stale, n)


def test_external_rt_reused_directions_and_lazy_zero(binary_gerg):
    """Changing the direction layout must preserve the saved scalar factor."""
    t = binary_gerg.gas_constant.new_tensor(330.0)
    volume = t.new_tensor(1.0)
    n = t.new_tensor([1210.0, 790.0], requires_grad=True)
    value = binary_gerg.gas_constant * t * binary_gerg.residual_helmholtz_rt(t, volume, n)
    (first,) = torch.autograd.grad(value, n, create_graph=True)
    direction = t.new_tensor([0.75, 0.0, -2.0, 0.0])[::2]
    reference = torch.func.grad(lambda q: _tensor_energy(binary_gerg, t, volume, q))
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


def test_external_rt_unaligned_input_and_direction(binary_gerg):
    """A contiguous tensor backed by a byte buffer need not be double-aligned."""
    data = binary_gerg.gas_constant.new_tensor([320.0, 1.0, 1950.0, 1050.0, 1.0, -2.0])
    storage = bytearray(data.numel() * data.element_size() + 1)
    unaligned = torch.frombuffer(storage, dtype=data.dtype, offset=1).copy_(data)
    assert unaligned.is_contiguous() and unaligned.data_ptr() % data.element_size()

    def evaluate(values):
        t, volume = values[:2].unbind()
        amounts = values[2:4].requires_grad_()
        value = binary_gerg.gas_constant * t * binary_gerg.residual_helmholtz_rt(t, volume, amounts)
        (mu,) = torch.autograd.grad(value, amounts, create_graph=True)
        (product,) = torch.autograd.grad(mu, amounts, values[4:])
        return value, mu, product

    torch.testing.assert_close(evaluate(unaligned), evaluate(data), rtol=0, atol=0)
