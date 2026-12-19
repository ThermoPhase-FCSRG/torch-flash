"""Mechanical and caloric screening of homogeneous Helmholtz pressure roots."""

import pytest
import torch

from torch_flash.eos import eoscg2021, gerg2008
from torch_flash.exceptions import ConvergenceError


@pytest.fixture
def mixture():
    return eoscg2021(("carbon_dioxide", "water"))


def test_co2_water_pressure_crossings(mixture, num_regression):
    # Density in mol/m³ from the independent teqp 0.23.2 bisection in
    # scripts/verify_eoscg_roots.py. Each row is one isobar at 250 K.
    rho = torch.tensor(
        [
            [11214.446470396559, 20688.6638215293, 24371.065346118707],
            [11214.49207075363, 20479.777698563652, 25170.56702605411],
        ],
        dtype=torch.float64,
    )
    x, t = rho.new_tensor([0.98, 0.02]), rho.new_tensor(250.0)
    p = rho.new_tensor([4e6, 15e6])
    v = rho.reciprocal()
    cv = mixture.molar_heat_capacity_cv(t, rho, x)
    slope = torch.func.grad(lambda d: mixture.pressure(t, d.reciprocal(), x).sum())(rho)
    z = p[:, None] * v / (mixture.gas_constant * t)
    gibbs = mixture.alpha_residual(t, rho, x) + z - 1 - z.log()
    assert bool((gibbs[:, 0] < gibbs[:, 2]).all())
    assert bool(((cv[:, 0] < 0) & (slope[:, 0] > 0)).all())
    assert bool((slope[:, 1] < 0).all())
    assert bool(((cv[:, 2] > 0) & (slope[:, 2] > 0)).all())
    torch.testing.assert_close(
        mixture.pressure(t, v, x), p[:, None].expand_as(v), rtol=1e-9, atol=0
    )

    for phase, column in (("stable", 2), ("liquid", 2), ("vapor", 0)):
        batch = mixture.molar_volume(t, p, x, phase)
        single = torch.stack([mixture.molar_volume(t, value, x, phase) for value in p])
        for result in (batch, single):
            torch.testing.assert_close(result, v[:, column], rtol=2e-13, atol=0)
            if phase == "stable":
                torch.testing.assert_close(mixture.pressure(t, result, x), p, rtol=1e-12, atol=0)

    num_regression.check(
        {
            "rho_mol_m3": rho.flatten().numpy(),
            "cv": cv.flatten().numpy(),
            "dp_drho": slope.flatten().numpy(),
            "g_res_rt": gibbs.flatten().numpy(),
        },
        default_tolerance={"rtol": 1e-10, "atol": 0},
    )


@pytest.mark.parametrize("batch", [False, True])
def test_stable_density_derivatives_on_admissible_branch(mixture, batch):
    # Independent scales for temperature, pressure and unnormalized mole counts.
    q = torch.tensor([250.0, 4.0, 15.0, 0.98, 0.02], dtype=torch.float64)

    def density(point):
        t, p, x = point[0], 1e6 * point[1:3], point[3:]
        if batch:
            return mixture.molar_volume(t, p, x).reciprocal()
        return torch.stack([mixture.molar_volume(t, value, x).reciprocal() for value in p])

    jac = torch.func.jacrev(density)(q)
    torch.testing.assert_close(torch.func.jacfwd(density)(q), jac, rtol=2e-12, atol=1e-11)
    assert jac[0, 1] > 0 and jac[1, 2] > 0
    assert jac[0, 2] == jac[1, 1] == 0
    torch.testing.assert_close(jac[:, 3:] @ q[3:], q.new_zeros(2), atol=2e-11, rtol=0)
    direction = q.new_tensor([2.0, 0.5, -0.2, 0.01, -0.02])
    step = 1e-4
    plus, minus = q + step * direction, q - step * direction
    fd = (density(plus) - density(minus)) / (2 * step)
    torch.testing.assert_close(jac @ direction, fd, rtol=2e-8, atol=0)
    cross = torch.func.hessian(lambda point: density(point).sum())(q)
    torch.testing.assert_close(cross, cross.T, atol=1e-10, rtol=1e-11)
    gradient = torch.func.grad(lambda point: density(point).sum())
    fd2 = (gradient(plus) - gradient(minus)) / (2 * step)
    torch.testing.assert_close(cross @ direction, fd2, atol=1e-8, rtol=2e-8)


@pytest.mark.parametrize("context", [torch.no_grad, torch.inference_mode])
def test_local_responses_are_checked_without_a_gradient_request(mixture, context):
    with context():
        x = torch.tensor([0.98, 0.02], dtype=torch.float64)
        t, p = x.new_tensor(250.0), x.new_tensor([4e6, 15e6])
        dense = mixture.molar_volume(t, p, x, "liquid")
        torch.testing.assert_close(mixture.molar_volume(t, p, x), dense, atol=0, rtol=2e-13)
        torch.testing.assert_close(mixture.molar_volume(t, p[0], x), dense[0], atol=0, rtol=2e-13)


def test_admissible_density_preserves_trainable_pressure_identity():
    model = eoscg2021(("carbon_dioxide", "water"), trainable=True)
    x = torch.tensor([0.98, 0.02], dtype=torch.float64)
    t, p = x.new_tensor(250.0), x.new_tensor([4e6, 15e6])
    volume = model.molar_volume(t, p, x)
    for pressure, value in zip(p, volume, strict=True):
        # For F = P_eos(T, v, x, n) - P, dv/dn = -F_n / F_v at a simple root.
        fixed = value.detach().requires_grad_()
        slope, direct = torch.autograd.grad(
            model.pressure(t, fixed, x) - pressure, (fixed, model.departure_n)
        )
        (gradient,) = torch.autograd.grad(value, model.departure_n, retain_graph=True)
        assert bool((direct != 0).any())
        torch.testing.assert_close(gradient, -direct / slope, rtol=1e-11, atol=1e-18)


def test_sole_thermally_unstable_crossing_requires_a_finer_scan(mixture, monkeypatch):
    x = torch.tensor([0.85, 0.15], dtype=torch.float64)
    t, p = x.new_tensor(260.0), x.new_tensor(4e6)
    scan = mixture._bracketed_log_densities
    roots = []

    def tracked(grid, residual):
        candidates = scan(grid, residual)
        roots.append(candidates.exp())
        return candidates

    monkeypatch.setattr(mixture, "_bracketed_log_densities", tracked)
    volume = mixture.molar_volume(t, p, x)
    assert [r.numel() for r in roots] == [1, 3]
    assert mixture.molar_heat_capacity_cv(t, roots[0], x) < 0
    assert mixture.molar_heat_capacity_cv(t, volume.reciprocal(), x) > 0
    torch.testing.assert_close(volume.reciprocal(), roots[1][-1], rtol=1e-13, atol=0)
    torch.testing.assert_close(mixture.pressure(t, volume, x), p, rtol=1e-12, atol=0)


def test_strict_response_limits_and_residual_only_model(monkeypatch):
    model = gerg2008(("methane",))
    x = torch.ones(1, dtype=torch.float64)
    t, p = x.new_tensor(300.0), x.new_tensor(1e6)
    response = x.new_tensor([1e-20, 0, -1e-20, torch.nan, torch.inf])
    accepted = torch.tensor([True, False, False, False, False])
    density = torch.ones_like(response)
    monkeypatch.setattr(model, "molar_heat_capacity_cv", lambda *args: response)
    mask = model._admissible_density_roots(t, p, x, density.log(), lambda d: d)
    assert torch.equal(mask, accepted)
    monkeypatch.setattr(model, "has_ideal_terms", False)
    mask = model._admissible_density_roots(t, p, x, density.log(), lambda d: response * d)
    assert torch.equal(mask, accepted)


@pytest.mark.parametrize("batch", [False, True])
def test_no_admissible_density_raises_even_after_fallback(mixture, monkeypatch, batch):
    x = torch.tensor([0.98, 0.02], dtype=torch.float64)
    t, p = x.new_tensor(350.0), x.new_tensor(4e6)
    monkeypatch.setattr(mixture, "molar_heat_capacity_cv", lambda t, d, x: torch.zeros_like(d))
    with pytest.raises(ConvergenceError, match="locally admissible"):
        mixture.molar_volume(t, p[None] if batch else p, x)
