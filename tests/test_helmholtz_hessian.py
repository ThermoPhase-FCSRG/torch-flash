"""Helmholtz Hessians and their directional products in density, volume and composition."""

from copy import deepcopy
from functools import partial

import pytest
import torch

from torch_flash.eos import _helmholtz_cpu, eoscg2021, gerg2008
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


def _tensor_model(model):
    reference = deepcopy(model)
    reference.__class__ = _TensorEOS
    return reference


def _state_responses(case, *, absent=False):
    """Bind the same coefficients and state to all four scalar responses."""
    factory, names, temperature, density, amounts = case
    model = factory(names, dtype=torch.float64, device="cpu")
    reference = _tensor_model(model)
    point = torch.tensor([1.0, 1.0, *amounts], dtype=torch.float64)
    if absent:
        # At two simultaneously absent species the pair term has no
        # unique limiting Hessian. Compare the tensor masking convention.
        point[3:-1] = 0
    total = point[2:].sum()

    def response(eos, method, q, *, coupled=False):
        coordinate = density
        if method == "pressure":
            coordinate = 1 / density
        elif method == "residual_helmholtz_rt":
            coordinate = total / density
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

    for method in _METHODS:
        yield method, partial(response, model, method), partial(response, reference, method), point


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


def _check_hessian_scaling(method, evaluate, reference, point):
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
    return hessian


@pytest.mark.parametrize("case", _CASES, ids=["gerg", "eoscg"])
def test_hessian_with_absent_species(case, subtests):
    for method, evaluate, reference, point in _state_responses(case, absent=True):
        with subtests.test(method=method):
            _check_hessian_scaling(method, evaluate, reference, point)


def _tangent(function, direction, point):
    return torch.func.jvp(function, (point,), (direction,))[1]


def _check_nonlinear_cotangent(evaluate, reference, point, order):
    q = point.clone().requires_grad_()
    value = evaluate(q, coupled=True)
    # Use the exact derivative of the outer loss as a nonconstant seed.
    seed = value.sin() + value.square()
    (actual,) = torch.autograd.grad(value, q, seed, create_graph=True)

    def loss(current):
        v = reference(current, coupled=True)
        return -v.cos() + v.pow(3) / 3

    expected = torch.func.grad(loss)
    direction = torch.linspace(-0.13, 0.21, point.numel(), dtype=point.dtype)
    for degree in range(2, order + 1):
        mixed = direction.roll(degree)
        (actual,) = torch.autograd.grad(actual, q, mixed, create_graph=degree < order)
        expected = partial(_tangent, expected, mixed)
    torch.testing.assert_close(actual, expected(point), rtol=5e-12, atol=2e-12)


def test_helmholtz_hessian_regression(num_regression, subtests):
    """Use the same checked Hessian for homogeneity, symmetry and the frozen bank."""
    rows = []
    for case in _CASES:
        factory = case[0]
        for method, evaluate, reference, point in _state_responses(case):
            with subtests.test(model=factory.__name__, method=method):
                hessian = _check_hessian_scaling(method, evaluate, reference, point)
                rows.append(hessian[[0, 0, 0, 1, 1, 2, 2], [0, 1, 2, 1, 2, 2, 3]])
            with subtests.test(model=factory.__name__, method=method, coupled=True):
                order = 4 if method == "alpha_residual" and factory is gerg2008 else 3
                _check_nonlinear_cotangent(evaluate, reference, point, order)
    assert len(rows) == len(_CASES) * len(_METHODS)
    fields = ("TT", "Ty", "Tn1", "yy", "yn1", "n1n1", "n1n2")
    num_regression.check(
        dict(zip(fields, torch.stack(rows).T.numpy(), strict=True)),
        default_tolerance={"rtol": 1e-10, "atol": 1e-13},
    )


@pytest.fixture
def co2_cancellation_state():
    """Study 41 case 74. Independent 85-digit result from verify_helmholtz_curvature.py."""
    model = eoscg2021(("carbon_dioxide", "hydrogen", "water"), dtype=torch.float64, device="cpu")
    t = torch.tensor(390.0, dtype=torch.float64)
    rho = t.new_tensor(14000.0)
    balance = (1 - 0.98) / 2
    x = t.new_tensor([0.98, balance, balance])
    expected = t.new_tensor(-0.04461396556690570313158910120528)
    return model, t, rho, x, expected


def test_native_temperature_curvature_near_cancellation(co2_cancellation_state):
    kernel = _helmholtz_cpu.Kernel
    if not getattr(kernel, "supports_hessians", False):
        pytest.skip("Requires native Hessian kernels")
    model, t, rho, x, expected = co2_cancellation_state
    hessian = model.pressure_hessian(t, rho, x)
    torch.testing.assert_close(hessian[0, 0], expected, rtol=2e-12, atol=5e-14)
    if hasattr(kernel, "tracked"):
        t.requires_grad_()
        p = model.pressure(t, rho.reciprocal(), x)
        (pt,) = torch.autograd.grad(p, t, create_graph=True)
        (ptt,) = torch.autograd.grad(pt, t)
        torch.testing.assert_close(ptt, expected, rtol=2e-12, atol=5e-14)


_DENSITY_CASES = (
    (gerg2008, ("nitrogen", "carbon_dioxide", "methane"), 325.0, 5300.0),
    (eoscg2021, ("ammonia", "water", "carbon_dioxide"), 480.0, 3200.0),
)


def _models(case, trainable=False):
    factory, names, temperature, density = case
    model = factory(names, dtype=torch.float64, device="cpu", trainable=trainable)
    reference = _tensor_model(model)
    amounts = torch.tensor([0.3, 0.5, 1.2], dtype=torch.float64)
    return model, reference, amounts.new_tensor(temperature), amounts.new_tensor(density), amounts


def _fields(model, t, rho, n):
    partials = rho[..., None] * n / n.sum(-1, keepdim=True)
    return (
        model.alpha_residual_hessian(t, rho, n),
        model.pressure_hessian(t, rho, n),
        model.residual_helmholtz_density_hessian(t, partials),
    )


def _energy_density_hessian(model, t, partials):
    # Differentiate rho RT alpha^r directly with rho = sum_i rho_i.
    def energy_density(concentrations):
        density = concentrations.sum()
        return density * model.gas_constant * t * model.alpha_residual(t, density, concentrations)

    return torch.func.hessian(energy_density)(partials)


def _reference_hessians(model, t, rho, n):
    point = torch.stack((t, rho))
    return (
        torch.func.hessian(lambda q: model.alpha_residual(q[0], q[1], n))(point),
        torch.func.hessian(lambda q: model.pressure(q[0], q[1].reciprocal(), n))(point),
        _energy_density_hessian(model, t, rho * n / n.sum()),
    )


@pytest.mark.parametrize("case", _DENSITY_CASES)
def test_hessian_broadcast_matches_independent_states(case):
    model, reference, t, rho, n = _models(case)
    t = torch.stack((t, t + 20))[:, None]
    rho = torch.stack((rho, 0.75 * rho, 0.5 * rho))
    # Both axes vary independently. Every row shares one partial-density
    # vector across temperatures, including a state with an absent species.
    n = torch.stack((n, n.flip(0), n.new_tensor([0.2, 0.0, 1.1])))
    actual = _fields(model, t, rho, n)
    rows = [
        _reference_hessians(reference, ti, ri, ni)
        for ti in t[:, 0]
        for ri, ni in zip(rho, n, strict=True)
    ]
    for field, values in zip(actual, zip(*rows, strict=True), strict=True):
        expected = torch.stack(values).reshape(2, 3, *values[0].shape)
        torch.testing.assert_close(field, expected, rtol=5e-12, atol=1e-18)
        torch.testing.assert_close(field, field.mT, rtol=5e-12, atol=1e-18)


@pytest.mark.parametrize("case", _DENSITY_CASES)
@pytest.mark.parametrize("trainable", [False, True])
def test_hessians_preserve_third_derivatives_and_parameter_gradients(case, trainable):
    model, reference, t, rho, n = _models(case, trainable)
    inputs = tuple(q.requires_grad_() for q in (t, rho, n))

    def gradients(eos, evaluate):
        alpha, p, energy = evaluate(eos, *inputs)
        # Rescale both state axes, then express pressure in units of 10 MPa.
        scale = t.new_tensor([300.0, 1e4])
        loss = scale @ (alpha + p / 1e7) @ scale + energy.square().sum()
        variables = inputs
        if trainable:
            variables += (eos.pure_n, eos.departure_n, eos.beta_temperature, eos.gamma_volume)
        return torch.autograd.grad(loss, variables)

    torch.testing.assert_close(
        gradients(model, _fields), gradients(reference, _reference_hessians), rtol=5e-12, atol=2e-12
    )


def test_density_hessian_rejects_invalid_component_vectors():
    model, _, t, _, n = _models(_DENSITY_CASES[0])
    for invalid in (n[:2], -n, torch.zeros_like(n)):
        with pytest.raises(ValueError):
            model.residual_helmholtz_density_hessian(t, invalid)


def test_helmholtz_hessian_api_regression(num_regression):
    rows = []
    for case in _DENSITY_CASES:
        model, reference, t, rho, n = _models(case)
        for amounts in (n, n.new_tensor([0.2, 0.0, 1.1])):
            fields = _fields(model, t, rho, amounts)
            expected = _reference_hessians(reference, t, rho, amounts)
            torch.testing.assert_close(fields, expected, rtol=5e-12, atol=1e-18)
            # Differentiating P = sum_i rho_i mu_i - A/V at fixed T gives
            # grad(P) = H^r rho + RT, including the ideal-gas contribution.
            partials = (rho * amounts / amounts.sum()).requires_grad_()
            p = reference.pressure(t, partials.sum().reciprocal(), partials)
            (dp,) = torch.autograd.grad(p, partials)
            torch.testing.assert_close(
                fields[2] @ partials + model.gas_constant * t, dp, rtol=5e-12, atol=1e-12
            )
            rows.append(torch.cat([h[[0, 0, 1], [0, 1, 1]] for h in fields]))
    columns = (
        "a_TT",
        "a_Trho",
        "a_rhorho",
        "p_TT",
        "p_Trho",
        "p_rhorho",
        "psi11",
        "psi12",
        "psi22",
    )
    num_regression.check(
        dict(zip(columns, torch.stack(rows).T.numpy(), strict=True)),
        default_tolerance={"rtol": 1e-10, "atol": 1e-18},
    )


def test_compiled_density_hessian_keeps_independent_state_blocks():
    model, reference, t, rho, amounts = _models(_DENSITY_CASES[0])
    densities = rho * amounts / amounts.sum()
    points = torch.stack((densities, 0.8 * densities))
    evaluate = torch.compile(
        model.residual_helmholtz_density_hessian, backend="eager", fullgraph=True
    )
    actual = evaluate(t, points)
    target = torch.stack([_energy_density_hessian(reference, t, point) for point in points])
    torch.testing.assert_close(actual, target, rtol=5e-12, atol=1e-18)


_GERG = (gerg2008, ("methane", "ethane", "nitrogen"))
_EOSCG = (eoscg2021, ("water", "carbon_dioxide", "ammonia"))
_FULL = (gerg2008, None)


def _problems(case):
    factory, names = case
    model = factory(names, dtype=torch.float64, device="cpu")
    n = torch.linspace(0.13, 1.17, len(model.names), dtype=torch.float64)
    if case == _GERG:
        n[1] = 0.0
    t = n.new_tensor(470.0)
    rho = n.new_tensor(2700.0)
    dn = torch.linspace(-0.18, 0.27, 2 * n.numel(), dtype=n.dtype).reshape(-1, 2).T
    # Keep molar volume (pressure) or total volume (extensive energy)
    # independent of the mole amounts in both reverse passes.
    coordinates = {"pressure": 1 / rho, "residual_helmholtz_rt": n.sum() / rho}
    for method in _METHODS:
        y = coordinates.get(method, rho)
        directions = (t.new_tensor([23.0, 0.0]), y * t.new_tensor([-0.17, 0.0]), dn)
        inputs = tuple(x.clone().requires_grad_() for x in (t, y, n))
        yield method, getattr(model, method), inputs, directions


def _reference_product(evaluate, inputs, direction):
    # torch.func uses the tensor equations. Differentiate the gradient
    # in forward mode without assembling a Hessian or reusing the pullback.
    gradient = torch.func.grad(evaluate, argnums=(0, 1, 2))
    return torch.func.jvp(gradient, inputs, direction)[1]


def _check_retained_products(evaluate, inputs, directions):
    v, w = zip(*directions, strict=True)
    assert not v[2].is_contiguous()
    value = evaluate(*inputs)
    first = torch.autograd.grad(value, inputs, create_graph=True)
    product = torch.autograd.grad(first, inputs, v, retain_graph=True)
    # Omit the temperature and coordinate cotangents for the second product.
    amounts = torch.autograd.grad(first[2], inputs, w[2], retain_graph=True)
    batched = torch.autograd.grad(
        first, inputs, directions, is_grads_batched=True, retain_graph=True
    )
    # The tensor reference differentiates both directions in a single pass.
    expected = torch.vmap(partial(_reference_product, evaluate, inputs))(directions)
    for block, a, b, target in zip(batched, product, amounts, expected, strict=True):
        separate = torch.stack((a, b))
        torch.testing.assert_close(separate, target, rtol=5e-12, atol=1e-16)
        torch.testing.assert_close(block, separate, rtol=5e-12, atol=1e-16)

    seed = value.new_tensor(-1.375)
    scaled = torch.autograd.grad(value, inputs, seed, create_graph=True)
    actual = torch.autograd.grad(scaled, inputs, v)
    torch.testing.assert_close(actual, tuple(seed * a for a in product), rtol=5e-12, atol=1e-16)


def _check_differentiable_seed(evaluate, inputs, directions):
    v = tuple(d[0].requires_grad_() for d in directions)
    seed = inputs[0].new_tensor(0.4375, requires_grad=True)
    first = torch.autograd.grad(evaluate(*inputs), inputs, seed, create_graph=True)
    hv = torch.autograd.grad(first, inputs, v, create_graph=True)
    expected = tuple(seed * a for a in _reference_product(evaluate, inputs, v))

    def mixed(product):
        # Mix an amount row into every state, direction and seed derivative.
        third = torch.autograd.grad(
            product[2], (*inputs, *v, seed), directions[2][1], create_graph=True
        )
        fourth = torch.autograd.grad(third[0], inputs)
        return third, fourth

    torch.testing.assert_close(mixed(hv), mixed(expected), rtol=5e-12, atol=1e-16)


def test_full_gerg_strided_and_batched_products(subtests):
    for method, evaluate, inputs, directions in _problems(_FULL):
        with subtests.test(method=method):
            _check_retained_products(evaluate, inputs, directions)


def test_hvp_regression(num_regression, subtests):
    rows = []
    for case in (_GERG, _EOSCG):
        for method, evaluate, inputs, directions in _problems(case):
            with subtests.test(model=case[0].__name__, method=method):
                _check_retained_products(evaluate, inputs, directions)
            # The terminal product must also work without retaining the graph.
            first = torch.autograd.grad(evaluate(*inputs), inputs, create_graph=True)
            dt, dy, dn = torch.autograd.grad(first, inputs, tuple(d[0] for d in directions))
            rows.append(torch.stack((dt, dy, *dn)))
            if case == _EOSCG:
                with subtests.test(method=method, differentiable_seed=True):
                    _check_differentiable_seed(evaluate, inputs, directions)
    fields = ("Hv_T", "Hv_coordinate", "Hv_n1", "Hv_n2", "Hv_n3")
    num_regression.check(
        dict(zip(fields, torch.stack(rows).T.numpy(), strict=True)),
        default_tolerance={"rtol": 1e-10, "atol": 1e-16},
    )


def _density_state(case, *, trainable=False):
    factory, names = case
    model = factory(names, dtype=torch.float64, device="cpu", trainable=trainable)
    t = torch.tensor(475.0, dtype=torch.float64)
    c = torch.linspace(140.0, 720.0, len(model.names), dtype=t.dtype)
    direction = torch.linspace(-1.3, 0.95, 2 * c.numel(), dtype=t.dtype)[::2]
    return model, t, c, direction


@pytest.mark.parametrize("case", [_GERG, _EOSCG, _FULL])
def test_density_hvp_matches_full_hessian(case):
    model, t, c, direction = _density_state(case)
    c[1] = 0.0
    actual = model.residual_helmholtz_density_hvp(t, c, direction)
    expected = model.residual_helmholtz_density_hessian(t, c) @ direction
    torch.testing.assert_close(actual, expected, rtol=5e-12, atol=1e-15)


@pytest.fixture
def gerg_product_state():
    return _density_state(_GERG)


def test_density_hvp_tracks_direction_alone(gerg_product_state):
    model, t, c, v = gerg_product_state
    # The state is fixed, but the direction still participates in autograd.
    weight = t.new_tensor([-0.7, 0.2, 0.45])
    value = model.residual_helmholtz_density_hvp(t, c, v.requires_grad_())
    (dv,) = torch.autograd.grad(value, v, weight)
    expected = model.residual_helmholtz_density_hessian(t, c).T @ weight
    torch.testing.assert_close(dv, expected, rtol=5e-12, atol=1e-15)


def test_density_hvp_broadcasts_all_three_arguments_independently():
    model, t, c, v = _density_state(_EOSCG)
    t = torch.stack((t, t + 30))[:, None, None]
    c = torch.stack((c, 0.75 * c, c.flip(0)))[:, None, :]
    vectors = torch.stack((v, v.flip(0), -v, 0 * v))
    result = model.residual_helmholtz_density_hvp(t, c, vectors)
    hessian = model.residual_helmholtz_density_hessian(t, c)
    assert result.shape == (2, 3, 4, 3)
    torch.testing.assert_close(
        result, (hessian @ vectors[..., None]).squeeze(-1), rtol=5e-12, atol=1e-15
    )


@pytest.mark.parametrize("trainable", [False, True])
def test_density_hvp_supports_mixed_third_and_parameter_derivatives(trainable):
    model, t, c, v = _density_state(_EOSCG, trainable=trainable)
    inputs = tuple(z.requires_grad_() for z in (t, c, v))
    if trainable:
        inputs += (model.pure_n, model.departure_n, model.beta_temperature, model.gamma_volume)
    actual = model.residual_helmholtz_density_hvp(t, c, v)

    expected = _energy_density_hessian(model, t, c) @ v
    torch.testing.assert_close(actual, expected, rtol=5e-12, atol=1e-15)
    weight = t.new_tensor([0.27, -1.8, 0.34])
    gradients = torch.autograd.grad(actual, inputs, weight)
    reference = torch.autograd.grad(expected, inputs, weight)
    torch.testing.assert_close(gradients[:3], reference[:3], rtol=5e-12, atol=1e-15)
    if trainable:
        # Padded pure coefficients have zero curvature up to cancellation
        # of order-one terms in the normalized composition derivatives.
        torch.testing.assert_close(
            gradients[3:], reference[3:], rtol=5e-12, atol=32 * torch.finfo(t.dtype).eps
        )


def test_density_hvp_rejects_invalid_vectors(gerg_product_state):
    model, t, c, v = gerg_product_state
    for invalid in (c[0], c[:2], -c, 0 * c, c * torch.inf):
        with pytest.raises(ValueError):
            model.residual_helmholtz_density_hvp(t, invalid, v)
    for invalid in (None, v[0], v[:2], v * torch.nan, v * torch.inf):
        with pytest.raises(ValueError):
            model.residual_helmholtz_density_hvp(t, c, invalid)


def test_wheel_and_legacy_product_dispatch(gerg_product_state, monkeypatch):
    from unittest.mock import Mock

    model, t, c, v = gerg_product_state
    expected = model.residual_helmholtz_density_hessian(t, c) @ v

    # A kernel predating the product must fall through to the tensor JVP.
    class Legacy:
        def current(self, *_):
            return True

    kernel = Legacy()
    monkeypatch.setattr(_helmholtz_cpu, "Kernel", Mock(return_value=kernel))
    monkeypatch.setitem(_helmholtz_cpu._kernels, model, kernel)
    for wheel in (False, True):
        if wheel:
            method = Mock(return_value=expected.tolist())
            monkeypatch.setattr(Legacy, "density_hvp", method, raising=False)
        actual = model.residual_helmholtz_density_hvp(t, c, v)
        torch.testing.assert_close(actual, expected, rtol=2e-12, atol=5e-14)
        if wheel:
            method.assert_called_once_with(t.item(), c.tolist(), v.tolist())


def test_compiled_and_mapped_products(gerg_product_state):
    model, t, c, v = gerg_product_state
    states = torch.stack((c, c.flip(0)))
    directions = torch.stack((v, -2 * v))
    expected = (
        model.residual_helmholtz_density_hessian(t, states) @ directions[..., None]
    ).squeeze(-1)
    compiled = torch.compile(model.residual_helmholtz_density_hvp, backend="eager", fullgraph=True)
    mapped = torch.vmap(model.residual_helmholtz_density_hvp, in_dims=(None, 0, 0))
    for call in (compiled, mapped):
        torch.testing.assert_close(call(t, states, directions), expected, rtol=2e-12, atol=5e-14)


def test_native_pressure_cancellation_with_active_composition(co2_cancellation_state):
    """Study 42, mixed direction at case 46 and temperature alone at case 74."""

    if not hasattr(_helmholtz_cpu.Kernel, "tracked"):
        pytest.skip("Requires the native double backward")
    t = torch.tensor(300.0, dtype=torch.float64, requires_grad=True)
    rho = t.new_tensor(1000.0, requires_grad=True)
    model = gerg2008(dtype=t.dtype, device=t.device)
    x = t.new_tensor([0.65] + [(1 - 0.65) / 20] * 20, requires_grad=True)
    v = torch.arange(1, 22, dtype=t.dtype)
    v[1::2] *= -1
    direction = (t.new_tensor(1.0), t.new_tensor(10.0), 0.01 * (v / torch.linalg.vector_norm(v)))
    inputs = (t, rho, x)
    first = torch.autograd.grad(model.pressure(t, 1 / rho, x), inputs, create_graph=True)
    actual = torch.autograd.grad(first, inputs, direction)
    # Independent tensor directional derivatives, saved with the benchmark.
    torch.testing.assert_close(
        actual[2][15], t.new_tensor(-6.653145213180778), rtol=2e-12, atol=5e-14
    )

    model, t, rho, x, expected = co2_cancellation_state
    t.requires_grad_()
    x.requires_grad_()
    first = torch.autograd.grad(model.pressure(t, rho.reciprocal(), x), t, create_graph=True)
    (ptt,) = torch.autograd.grad(first, t)
    torch.testing.assert_close(ptt, expected, rtol=2e-12, atol=5e-14)


def test_density_hvp_respects_overridden_energy(gerg_product_state, monkeypatch):
    model, t, c, v = gerg_product_state
    expected = model.residual_helmholtz_density_hessian(t, c) @ v
    original = model.residual_helmholtz_rt
    monkeypatch.setattr(model, "residual_helmholtz_rt", lambda *args: 2 * original(*args))
    actual = model.residual_helmholtz_density_hvp(t, c, v)
    torch.testing.assert_close(actual, 2 * expected, rtol=2e-12, atol=5e-14)
