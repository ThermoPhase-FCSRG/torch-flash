"""Check sparse coefficient selection, pressure roots and binary TPD derivatives."""

import pytest
import torch

import torch_flash as tf
from torch_flash.eos import eoscg2021, gerg2008, gerg2008_hydrogen_2021
from torch_flash.exceptions import ConvergenceError
from torch_flash.flash import _multifluid

DTYPE = torch.float64


@pytest.mark.parametrize(
    ("factory", "count"), [(gerg2008, 15), (gerg2008_hydrogen_2021, 7), (eoscg2021, 21)]
)
def test_packed_departures_match_the_full_upper_triangle(factory, count):
    model = factory()
    i, j = model._departure_rows()
    assert i.numel() == count and bool((i < j).all())
    t = torch.tensor([315.0, 325.0], dtype=DTYPE)
    v = t.new_tensor([2e-3, 4e-4])
    weights = torch.arange(1, len(model.names) + 1, dtype=DTYPE)
    x = torch.stack([weights, weights.flip(0)])

    def values(t, v, x):
        return torch.stack((model.alpha_residual(t, v.reciprocal(), x), model.pressure(t, v, x)))

    packed = values(t, v, x)
    packed_gradient = torch.func.grad(lambda z: values(t, v, z).sum())(x)
    # Compilation uses all upper-triangular pairs, including padded rows.
    full = torch.compile(values, backend="eager", fullgraph=True)(t, v, x)
    torch.testing.assert_close(packed, full, rtol=3e-14, atol=1e-15)
    model.departure_n.requires_grad_()
    assert model._departure_rows()[0].numel() == len(model.names) * (len(model.names) - 1) // 2
    torch.testing.assert_close(packed, values(t, v, x), rtol=3e-14, atol=1e-15)
    full_gradient = torch.func.grad(lambda z: values(t, v, z).sum())(x)
    torch.testing.assert_close(packed_gradient, full_gradient, rtol=2e-12, atol=1e-9)


def test_zero_pair_can_be_reloaded_and_fitted_in_both_ad_modes():
    model = gerg2008(("methane", "nitrogen", "helium"))
    t = torch.tensor(315.0, dtype=DTYPE)
    rho = t.new_tensor(1000.0)
    x = t.new_tensor([0.2, 0.3, 0.5])
    pair = (1, 2, 0)
    assert not bool(model.departure_n[1, 2].any())
    with torch.no_grad():
        model.departure_scale[1, 2] = 1.0
        model.departure_d[pair] = 1.0
    initial = model.alpha_residual(t, rho, x)
    direction = torch.zeros_like(model.departure_n)
    direction[pair] = 1.0
    # A row with n=0 still contributes to a directional derivative in n.
    expected = x[1] * x[2] * rho / model.reducing_functions(x)[1]
    with torch.autograd.forward_ad.dual_level():
        original = model.departure_n
        try:
            model.departure_n = torch.autograd.forward_ad.make_dual(original, direction)
            tangent = torch.autograd.forward_ad.unpack_dual(model.alpha_residual(t, rho, x)).tangent
            torch.testing.assert_close(tangent, expected, rtol=2e-14, atol=0)
        finally:
            model.departure_n = original
    model.departure_n.requires_grad_()
    gradient = torch.autograd.grad(model.alpha_residual(t, rho, x), model.departure_n)[0]
    torch.testing.assert_close(gradient[pair], expected, rtol=2e-14, atol=0)
    model.departure_n.requires_grad_(False)
    model.load_state_dict({**model.state_dict(), "departure_n": original + direction})
    torch.testing.assert_close(
        model.alpha_residual(t, rho, x) - initial, expected, rtol=2e-14, atol=0
    )


@pytest.mark.parametrize("factory", [gerg2008, eoscg2021])
def test_absent_species_recover_the_binary_limit_and_infinite_dilution_slope(factory):
    names = ("methane", "carbon_dioxide", "nitrogen", "hydrogen")
    model = factory(names)
    binary = factory(names[:2])
    x = torch.tensor([0.4, 0.6, 0.0, 0.0], dtype=DTYPE)
    t, v = x.new_tensor(320.0), x.new_tensor(1e-3)

    def pressure(feed):
        return model.pressure(t, v, feed)

    torch.testing.assert_close(pressure(x), binary.pressure(t, v, x[:2]), rtol=2e-14, atol=0)
    derivative = torch.func.grad(pressure)(x)
    assert bool(torch.isfinite(derivative).all())
    h = 1e-4
    direction = x.new_tensor([0.0, 0.0, 1.0, 0.0])
    one_sided = (
        -3 * pressure(x) + 4 * pressure(x + h * direction) - pressure(x + 2 * h * direction)
    ) / (2 * h)
    torch.testing.assert_close(derivative[2], one_sided, rtol=5e-8, atol=1e-6)


def test_parallel_scan_keeps_exact_nodes_and_rejects_a_jump():
    scan = gerg2008(("methane",))._bracketed_log_densities
    grid = torch.arange(7, dtype=DTYPE)
    roots = scan(grid, lambda q: (q - 1) * (q - 2.25) * (q - 4.75))
    torch.testing.assert_close(roots, grid.new_tensor([1.0, 2.25, 4.75]), atol=2e-13, rtol=0)
    with pytest.raises(ConvergenceError, match="admissible"):
        scan(grid, lambda q: torch.where(q < 3.3, 1.0, -1.0))
    with pytest.raises(ConvergenceError, match="converge"):
        scan(grid, lambda q: torch.full_like(q, torch.nan))


@pytest.mark.parametrize(
    ("factory", "expected"), [(gerg2008, 9.377173721859266e-5), (eoscg2021, 9.084396977297493e-5)]
)
def test_scalar_scan_retains_the_interior_gibbs_branch(factory, expected):
    # Frozen pre-vectorization outputs. This checks root selection only.
    model = factory(("nitrogen", "carbon_dioxide"))
    x = torch.tensor([0.2, 0.8], dtype=DTYPE)
    t, p = x.new_tensor(240.0), x.new_tensor(3.0e6)
    v = model.molar_volume(t, p, x)
    assert model.molar_volume(t, p, x, "liquid") < v < model.molar_volume(t, p, x, "vapor")
    torch.testing.assert_close(v, x.new_tensor(expected), atol=0, rtol=2e-13)
    torch.testing.assert_close(model.pressure(t, v, x), p, atol=0, rtol=1e-10)


@pytest.mark.parametrize("factory", [gerg2008, eoscg2021])
def test_scalar_implicit_density_derivatives_close_the_pressure_identity(factory):
    model = factory(("methane", "carbon_dioxide", "nitrogen"))
    q = torch.tensor([1.0, 4.0, 0.3, 0.5, 0.2], dtype=DTYPE)

    def solve(point):
        t, p, x = 320 * point[0], 1e6 * point[1], point[2:]
        volume = model.molar_volume(t, p, x)
        return model.pressure(t, volume, x) / p - 1

    torch.testing.assert_close(solve(q), q.new_zeros(()), rtol=0, atol=1e-12)
    for jac in (torch.func.jacfwd, torch.func.jacrev):
        torch.testing.assert_close(jac(solve)(q), torch.zeros_like(q), rtol=0, atol=2e-14)
    hessian = torch.func.jacrev(torch.func.grad(solve))(q)
    torch.testing.assert_close(hessian, torch.zeros_like(hessian), rtol=0, atol=5e-13)


def test_binary_minimum_and_nontrivial_stationarity_derivatives():
    model = gerg2008(("nitrogen", "carbon_dioxide"))
    q = torch.tensor([285.0, 6.0, 0.07, 0.93], dtype=DTYPE)

    def solve(point):
        state = tf.ChemicalState(point[0], 1.0e6 * point[1], point[2:])
        result = tf.tangent_plane_stability(model, state)
        assert result.converged and not result.stable
        return torch.stack((result.minimum_tpd, result.trial_composition[0]))

    expected = q.new_tensor([-0.035583085711532646, 0.015554029583364262])
    torch.testing.assert_close(solve(q), expected, rtol=2e-10, atol=1e-13)
    reverse = torch.func.jacrev(solve)(q)
    torch.testing.assert_close(torch.func.jacfwd(solve)(q), reverse, rtol=1e-10, atol=1e-12)
    shift = q.new_tensor([1.0, 0.2, 0.01, -0.01])
    step = 2e-4
    fd = (solve(q + step * shift) - solve(q - step * shift)) / (2 * step)
    torch.testing.assert_close(reverse @ shift, fd, rtol=3e-7, atol=2e-10)


def test_binary_minimum_safeguards(monkeypatch):
    model = eoscg2021(("methane", "carbon_dioxide"))
    q = torch.tensor([320.0, 4.0e6, 0.3, 0.7], dtype=DTYPE)

    def state(x):
        return tf.ChemicalState(q[0], q[1], x)

    assert _multifluid.binary_model(model, state(q[2:].float())) is None
    assert _multifluid.binary_model(model, state(q.new_tensor([1.0, 0.0]))) is None
    result = tf.tangent_plane_stability(model, state(q[2:]))
    assert result.converged and result.stable
    torch.testing.assert_close(result.trial_composition, q[2:], rtol=1e-13, atol=0)
    assert abs(result.minimum_tpd) < 1e-13

    feed = q[2:].clone().requires_grad_()

    def minimize():
        return _multifluid.binary_stability(model, state(feed), (feed,), 1e-9, 40)

    def failed(*args):
        raise ConvergenceError("no homogeneous root")

    monkeypatch.setattr(_multifluid, "minimize_tpd", failed)
    assert minimize() is None
    monkeypatch.setattr(_multifluid, "minimize_tpd", lambda *a: None)
    assert minimize() is None
    monkeypatch.setattr(_multifluid, "minimize_tpd", lambda *a: (0.0, 0.95, 1))
    monkeypatch.setattr(
        model, "log_fugacity_coefficients", lambda t, p, x, phase: torch.zeros_like(x)
    )
    for curvature, gradient in ((-1.0, 0.0), (1.0, 2.0)):
        monkeypatch.setattr(
            torch.func,
            "grad_and_value",
            lambda f, c=curvature, g=gradient: lambda x: (x.new_tensor(c), x.new_tensor(g)),
        )
        assert minimize() is None


def test_second_density_scan_resolves_a_close_pair_of_crossings():
    model = eoscg2021(("carbon_dioxide", "water"))
    x = torch.tensor([0.5, 0.5], dtype=DTYPE)
    t, p = x.new_tensor(300.0), x.new_tensor(4.0e6)
    volume = model.molar_volume(t, p, x)
    # Independent 4096-point scan and bisection of the dense crossing.
    torch.testing.assert_close(volume.reciprocal(), x.new_tensor(34778.6182), rtol=2e-9, atol=0)
    torch.testing.assert_close(model.pressure(t, volume, x), p, rtol=5e-13, atol=0)
    slope = torch.func.grad(lambda rho: model.pressure(t, rho.reciprocal(), x))(volume.reciprocal())
    assert slope > 0 and model.molar_heat_capacity_cv(t, volume.reciprocal(), x) > 0
