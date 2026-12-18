"""Hessian actions on independent physical coordinates and partial densities."""

import pytest
import torch

from torch_flash.eos import eoscg2021, gerg2008

_METHODS = ("alpha_residual", "alpha_residual_delta", "pressure", "residual_helmholtz_rt")
_GERG = (gerg2008, ("methane", "ethane", "nitrogen"))
_EOSCG = (eoscg2021, ("water", "carbon_dioxide", "ammonia"))
_FULL = (gerg2008, None)


def _problem(case, method):
    factory, names = case
    model = factory(names, dtype=torch.float64, device="cpu")
    n = torch.linspace(0.13, 1.17, len(model.names), dtype=torch.float64)
    if case == _GERG:
        n[1] = 0.0
    t = n.new_tensor(470.0)
    rho = n.new_tensor(2700.0)
    # Keep molar volume (pressure) or total volume (extensive energy)
    # independent of the mole amounts in both reverse passes.
    y = {"pressure": 1 / rho, "residual_helmholtz_rt": n.sum() / rho}.get(method, rho)
    dn = torch.linspace(-0.18, 0.27, 2 * n.numel(), dtype=n.dtype).reshape(-1, 2).T
    directions = (t.new_tensor([23.0, 0.0]), y * t.new_tensor([-0.17, 0.0]), dn)
    inputs = tuple(x.requires_grad_() for x in (t, y, n))
    return getattr(model, method), inputs, directions


def _reference(evaluate, inputs, direction):
    # torch.func uses the tensor equations. Differentiate the gradient
    # in forward mode without assembling a Hessian or reusing the pullback.
    gradient = torch.func.grad(evaluate, argnums=(0, 1, 2))
    return torch.func.jvp(gradient, inputs, direction)[1]


@pytest.mark.parametrize("case", [_GERG, _EOSCG, _FULL], ids=["absent", "special", "gerg21"])
@pytest.mark.parametrize("method", _METHODS)
def test_reused_hvp_graph_with_strided_and_batched_directions(case, method):
    evaluate, inputs, directions = _problem(case, method)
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
    for actual, tangent in ((product, v), (amounts, w)):
        expected = _reference(evaluate, inputs, tangent)
        torch.testing.assert_close(actual, expected, rtol=5e-12, atol=1e-16)
    for block, a, b in zip(batched, product, amounts, strict=True):
        torch.testing.assert_close(block, torch.stack((a, b)), rtol=5e-12, atol=1e-16)

    seed = value.new_tensor(-1.375)
    scaled = torch.autograd.grad(value, inputs, seed, create_graph=True)
    actual = torch.autograd.grad(scaled, inputs, v)
    torch.testing.assert_close(actual, tuple(seed * a for a in product), rtol=5e-12, atol=1e-16)


@pytest.mark.parametrize("method", _METHODS)
def test_differentiable_hvp_direction_and_seed(method):
    evaluate, inputs, directions = _problem(_EOSCG, method)
    v = tuple(d[0].requires_grad_() for d in directions)
    seed = inputs[0].new_tensor(0.4375, requires_grad=True)
    first = torch.autograd.grad(evaluate(*inputs), inputs, seed, create_graph=True)
    hv = torch.autograd.grad(first, inputs, v, create_graph=True)
    expected = tuple(seed * a for a in _reference(evaluate, inputs, v))

    def mixed(product):
        # Mix an amount row into every state, direction and seed derivative.
        third = torch.autograd.grad(
            product[2], (*inputs, *v, seed), directions[2][1], create_graph=True
        )
        fourth = torch.autograd.grad(third[0], inputs)
        return third, fourth

    torch.testing.assert_close(mixed(hv), mixed(expected), rtol=5e-12, atol=1e-16)


def test_hvp_regression(num_regression):
    rows = []
    for case in (_GERG, _EOSCG):
        for method in _METHODS:
            evaluate, inputs, directions = _problem(case, method)
            first = torch.autograd.grad(evaluate(*inputs), inputs, create_graph=True)
            dt, dy, dn = torch.autograd.grad(first, inputs, tuple(d[0] for d in directions))
            rows.append(torch.stack((dt, dy, *dn)))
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


def test_density_hvp_tracks_direction_alone():
    model, t, c, v = _density_state(_GERG)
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

    def energy(densities):
        rho = densities.sum()
        return model.gas_constant * t * rho * model.alpha_residual(t, rho, densities)

    expected = torch.func.hessian(energy)(c) @ v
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


def test_density_hvp_rejects_invalid_vectors():
    model, t, c, v = _density_state(_GERG)
    for invalid in (c[0], c[:2], -c, 0 * c, c * torch.inf):
        with pytest.raises(ValueError):
            model.residual_helmholtz_density_hvp(t, invalid, v)
    for invalid in (None, v[0], v[:2], v * torch.nan, v * torch.inf):
        with pytest.raises(ValueError):
            model.residual_helmholtz_density_hvp(t, c, invalid)


def test_wheel_and_legacy_product_dispatch(monkeypatch):
    from unittest.mock import Mock

    from torch_flash.eos import _helmholtz_cpu

    model, t, c, v = _density_state(_GERG)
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


def test_compiled_and_mapped_products():
    model, t, c, v = _density_state(_GERG)
    states = torch.stack((c, c.flip(0)))
    directions = torch.stack((v, -2 * v))
    expected = (
        model.residual_helmholtz_density_hessian(t, states) @ directions[..., None]
    ).squeeze(-1)
    compiled = torch.compile(model.residual_helmholtz_density_hvp, backend="eager", fullgraph=True)
    mapped = torch.vmap(model.residual_helmholtz_density_hvp, in_dims=(None, 0, 0))
    for call in (compiled, mapped):
        torch.testing.assert_close(call(t, states, directions), expected, rtol=2e-12, atol=5e-14)


def test_native_pressure_cancellation_with_active_composition():
    """Study 42, mixed direction at case 46 and temperature alone at case 74."""
    from torch_flash.eos import _helmholtz_cpu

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

    model = eoscg2021(("carbon_dioxide", "hydrogen", "water"), dtype=t.dtype, device=t.device)
    t = t.new_tensor(390.0, requires_grad=True)
    x = t.new_tensor([0.98, (1 - 0.98) / 2, (1 - 0.98) / 2], requires_grad=True)
    first = torch.autograd.grad(model.pressure(t, t.new_tensor(1 / 14000), x), t, create_graph=True)
    (ptt,) = torch.autograd.grad(first, t)
    # Independent high-precision reference from verify_helmholtz_curvature.py.
    torch.testing.assert_close(
        ptt, t.new_tensor(-0.04461396556690570313158910120528), rtol=2e-12, atol=5e-14
    )


def test_density_hvp_respects_overridden_energy(monkeypatch):
    model, t, c, v = _density_state(_GERG)
    expected = model.residual_helmholtz_density_hessian(t, c) @ v
    original = model.residual_helmholtz_rt
    monkeypatch.setattr(model, "residual_helmholtz_rt", lambda *args: 2 * original(*args))
    actual = model.residual_helmholtz_density_hvp(t, c, v)
    torch.testing.assert_close(actual, 2 * expected, rtol=2e-12, atol=5e-14)
