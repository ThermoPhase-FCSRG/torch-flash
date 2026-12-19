"""Exercise MultiparameterEOS density inversion across competing pressure roots.

Check branch admissibility, equilibrium responses and implicit derivatives
for GERG and EOS-CG mixtures, including scalar fallback from batched solves.
"""

import pytest
import torch

from torch_flash.eos import _density, _helmholtz_cpu, eoscg2021, gerg2008, gerg2008_hydrogen_2021
from torch_flash.exceptions import ConvergenceError

DTYPE = torch.float64


def _scalar_volumes(model, temperature, pressure, composition, phase):
    states = zip(temperature, pressure, composition, strict=True)
    return torch.stack([model.molar_volume(t, p, x, phase) for t, p, x in states])


def _directional_differences(solve, point, direction, step):
    """Check values without autodiff and slopes with the implicit correction."""
    plus, minus = point + step * direction, point - step * direction
    # The implicit adjoint corrects the root with Newton steps. Keep the
    # numerical slope independent by using uncorrected primal solves.
    slope = (solve(plus) - solve(minus)) / (2 * step)
    gradient = torch.func.grad(lambda current: solve(current).sum())
    curvature = (gradient(plus) - gradient(minus)) / (2 * step)
    return slope, curvature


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
    # The interior crossing passes both local response checks. It is
    # disconnected from both outer branches by spinodals.
    outer = model.molar_volume(t, p, x)
    vapor = model.molar_volume(t, p, x, "vapor")
    torch.testing.assert_close(outer, vapor, rtol=2e-13, atol=0)
    torch.testing.assert_close(model.pressure(t, outer, x), p, atol=0, rtol=2e-13)
    model.density_root_policy = "homogeneous-gibbs"
    v = model.molar_volume(t, p, x)
    assert model.molar_heat_capacity_cv(t, v.reciprocal(), x) > 0
    assert outer > v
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


@pytest.fixture
def co2_water():
    return eoscg2021(("carbon_dioxide", "water"))


def test_second_density_scan_resolves_a_close_pair_of_crossings(co2_water):
    model = co2_water
    x = torch.tensor([0.5, 0.5], dtype=DTYPE)
    t, p = x.new_tensor(300.0), x.new_tensor(4.0e6)
    volume = model.molar_volume(t, p, x)
    # Independent 4096-point scan and bisection of the dense crossing.
    torch.testing.assert_close(volume.reciprocal(), x.new_tensor(34778.6182), rtol=2e-9, atol=0)
    torch.testing.assert_close(model.pressure(t, volume, x), p, rtol=5e-13, atol=0)
    slope = torch.func.grad(lambda rho: model.pressure(t, rho.reciprocal(), x))(volume.reciprocal())
    assert slope > 0 and model.molar_heat_capacity_cv(t, volume.reciprocal(), x) > 0


def test_co2_water_pressure_crossings(co2_water, num_regression):
    # Density in mol/m³ from the independent teqp 0.23.2 bisection in
    # scripts/verify_eoscg_roots.py. Each row is one isobar at 250 K.
    rho = torch.tensor(
        [
            [11214.446470396559, 20688.6638215293, 24371.065346118707],
            [11214.49207075363, 20479.777698563652, 25170.56702605411],
        ],
        dtype=DTYPE,
    )
    x, t = rho.new_tensor([0.98, 0.02]), rho.new_tensor(250.0)
    p = rho.new_tensor([4e6, 15e6])
    v = rho.reciprocal()
    cv = co2_water.molar_heat_capacity_cv(t, rho, x)
    slope = torch.func.grad(lambda d: co2_water.pressure(t, d.reciprocal(), x).sum())(rho)
    z = p[:, None] * v / (co2_water.gas_constant * t)
    gibbs = co2_water.alpha_residual(t, rho, x) + z - 1 - z.log()
    assert bool((gibbs[:, 0] < gibbs[:, 2]).all())
    assert bool(((cv[:, 0] < 0) & (slope[:, 0] > 0)).all())
    assert bool((slope[:, 1] < 0).all())
    assert bool(((cv[:, 2] > 0) & (slope[:, 2] > 0)).all())
    torch.testing.assert_close(
        co2_water.pressure(t, v, x), p[:, None].expand_as(v), rtol=1e-9, atol=0
    )

    for phase in ("stable", "liquid", "vapor"):
        batch = co2_water.molar_volume(t, p, x, phase)
        single = torch.stack([co2_water.molar_volume(t, value, x, phase) for value in p])
        for result in (batch, single):
            torch.testing.assert_close(result, v[:, 2], rtol=2e-13, atol=0)
            torch.testing.assert_close(co2_water.pressure(t, result, x), p, rtol=1e-12, atol=0)

    # Explicitly reproduce every mathematical crossing from the original search.
    co2_water.density_root_policy = "homogeneous-gibbs"
    for phase, column in (("stable", 2), ("liquid", 2), ("vapor", 0)):
        batch = co2_water.molar_volume(t, p, x, phase)
        single = torch.stack([co2_water.molar_volume(t, value, x, phase) for value in p])
        for result in (batch, single):
            torch.testing.assert_close(result, v[:, column], rtol=2e-13, atol=0)
            if phase == "stable":
                torch.testing.assert_close(co2_water.pressure(t, result, x), p, rtol=1e-12, atol=0)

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
def test_stable_density_derivatives_on_admissible_branch(co2_water, batch):
    # Independent scales for temperature, pressure and unnormalized mole counts.
    q = torch.tensor([250.0, 4.0, 15.0, 0.98, 0.02], dtype=DTYPE)

    def density(point):
        t, p, x = point[0], 1e6 * point[1:3], point[3:]
        if batch:
            return co2_water.molar_volume(t, p, x).reciprocal()
        return torch.stack([co2_water.molar_volume(t, value, x).reciprocal() for value in p])

    jac = torch.func.jacrev(density)(q)
    torch.testing.assert_close(torch.func.jacfwd(density)(q), jac, rtol=2e-12, atol=1e-11)
    assert jac[0, 1] > 0 and jac[1, 2] > 0
    assert jac[0, 2] == jac[1, 1] == 0
    torch.testing.assert_close(jac[:, 3:] @ q[3:], q.new_zeros(2), atol=2e-11, rtol=0)
    direction = q.new_tensor([2.0, 0.5, -0.2, 0.01, -0.02])
    step = 1e-4
    fd, fd2 = _directional_differences(density, q, direction, step)
    torch.testing.assert_close(jac @ direction, fd, rtol=2e-8, atol=0)
    cross = torch.func.hessian(lambda point: density(point).sum())(q)
    torch.testing.assert_close(cross, cross.T, atol=1e-10, rtol=1e-11)
    torch.testing.assert_close(cross @ direction, fd2, atol=1e-8, rtol=2e-8)


@pytest.mark.parametrize("context", [torch.no_grad, torch.inference_mode])
def test_local_responses_are_checked_without_a_gradient_request(co2_water, context):
    with context():
        x = torch.tensor([0.98, 0.02], dtype=DTYPE)
        t, p = x.new_tensor(250.0), x.new_tensor([4e6, 15e6])
        dense = co2_water.molar_volume(t, p, x, "liquid")
        torch.testing.assert_close(co2_water.molar_volume(t, p, x), dense, atol=0, rtol=2e-13)
        torch.testing.assert_close(co2_water.molar_volume(t, p[0], x), dense[0], atol=0, rtol=2e-13)


def test_admissible_density_preserves_trainable_pressure_identity():
    model = eoscg2021(("carbon_dioxide", "water"), trainable=True)
    x = torch.tensor([0.98, 0.02], dtype=DTYPE)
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


def test_sole_thermally_unstable_crossing_requires_a_finer_scan(co2_water, monkeypatch):
    x = torch.tensor([0.85, 0.15], dtype=DTYPE)
    t, p = x.new_tensor(260.0), x.new_tensor(4e6)
    co2_water.density_root_policy = "homogeneous-gibbs"
    scan = co2_water._bracketed_log_densities
    roots = []

    def tracked(grid, residual):
        candidates = scan(grid, residual)
        roots.append(candidates.exp())
        return candidates

    monkeypatch.setattr(co2_water, "_bracketed_log_densities", tracked)
    volume = co2_water.molar_volume(t, p, x)
    assert [r.numel() for r in roots] == [1, 3]
    assert co2_water.molar_heat_capacity_cv(t, roots[0], x) < 0
    assert co2_water.molar_heat_capacity_cv(t, volume.reciprocal(), x) > 0
    torch.testing.assert_close(volume.reciprocal(), roots[1][-1], rtol=1e-13, atol=0)
    torch.testing.assert_close(co2_water.pressure(t, volume, x), p, rtol=1e-12, atol=0)


def test_strict_response_limits_and_residual_only_model(monkeypatch):
    model = gerg2008(("methane",))
    x = torch.ones(1, dtype=DTYPE)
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
def test_no_admissible_density_raises_even_after_fallback(co2_water, monkeypatch, batch):
    x = torch.tensor([0.98, 0.02], dtype=DTYPE)
    t, p = x.new_tensor(350.0), x.new_tensor(4e6)
    monkeypatch.setattr(co2_water, "molar_heat_capacity_cv", lambda t, d, x: torch.zeros_like(d))
    with pytest.raises(ConvergenceError, match="locally admissible"):
        co2_water.molar_volume(t, p[None] if batch else p, x)


# T in K, P in MPa, mole fraction of component 1.
_DENSITY_CASES = (
    (
        gerg2008,
        ("nitrogen", "carbon_dioxide"),
        [[230.0, 2.1, 0.1775], [240.0, 6.0, 0.1775], [255.0, 10.728, 0.1775]],
    ),
    (
        eoscg2021,
        ("carbon_dioxide", "water"),
        [[320.0, 5.0, 0.99], [340.0, 8.5, 0.99], [365.0, 12.0, 0.99]],
    ),
)


def _density_inputs(point):
    t, p, x = point.unbind(1)
    return t, 1e6 * p, torch.stack((x, 1 - x), dim=-1)


def test_density_branches_before_shared_search(num_regression, subtests):
    """Verify pressure closure, phase selection and stable-branch derivatives."""
    bank = _density_bank("homogeneous-gibbs", subtests)
    num_regression.check(bank, default_tolerance={"rtol": 1e-11, "atol": 0})


def test_outer_density_branches(num_regression, subtests):
    bank = _density_bank("outer-branches", subtests)
    num_regression.check(bank, default_tolerance={"rtol": 1e-11, "atol": 0})


def _density_bank(policy, subtests):
    bank = {}
    for factory, names, conditions in _DENSITY_CASES:
        model = factory(names)
        model.density_root_policy = policy
        point = torch.tensor(conditions, dtype=DTYPE)
        t, p, x = _density_inputs(point)
        volumes = {}
        for phase in ("liquid", "vapor", "stable"):
            volume = model.molar_volume(t, p, x, phase)
            torch.testing.assert_close(model.pressure(t, volume, x), p, rtol=2e-12, atol=0)
            bank[f"{factory.__name__}_{phase}_mol_per_m3"] = volume.reciprocal().numpy()
            volumes[phase] = volume
        assert torch.all(volumes["liquid"] <= volumes["vapor"] * (1 + 1e-13))
        assert torch.all(
            (volumes["stable"] == volumes["liquid"]) | (volumes["stable"] == volumes["vapor"])
        )
        with subtests.test(derivatives=factory.__name__):
            _check_stable_density_gradients_and_curvature(model, point)
    return bank


def _check_stable_density_gradients_and_curvature(model, point):
    def volumes(current):
        return 1e3 * model.molar_volume(*_density_inputs(current), "stable")

    jacobian = torch.func.jacrev(volumes)(point)
    torch.testing.assert_close(jacobian, torch.func.jacfwd(volumes)(point), rtol=1e-10, atol=2e-13)
    hessian = torch.func.hessian(lambda x: volumes(x).sum())(point).reshape(9, 9)
    torch.testing.assert_close(hessian, hessian.T, atol=1e-12, rtol=1e-10)
    direction = point.new_tensor([0.8, 0.03, -0.02]).expand_as(point)
    step = 1e-5
    centered, curvature = _directional_differences(volumes, point, direction, step)
    torch.testing.assert_close(
        jacobian.flatten(1) @ direction.flatten(), centered, atol=1e-10, rtol=1e-7
    )
    torch.testing.assert_close(
        hessian @ direction.flatten(), curvature.flatten(), atol=1e-9, rtol=1e-7
    )


def test_shared_cold_seeds_have_bounded_detached_workspaces(monkeypatch):
    model = gerg2008(("nitrogen", "carbon_dioxide"), trainable=True)
    t = torch.full((3, 40), 230.0, dtype=DTYPE)
    p = t.new_tensor([2.1e6, 3e6, 4e6])[:, None]
    x = t.new_tensor([0.1775, 0.8225])
    prepare = model._density_residual
    work = []

    def counted(*args):
        evaluate = prepare(*args)

        def residual(log_density):
            if log_density.shape[-1] > 2:
                assert not torch.is_grad_enabled()
                work.append(log_density.numel())
            return evaluate(log_density)

        return residual

    monkeypatch.setattr(model, "_density_residual", counted)
    v = model.molar_volume(t, p, x, "stable")
    assert v.shape == t.shape and v.requires_grad
    # Ten common seeds plus two restarts. Ten centered Newton steps and
    # one residual check per seed are sufficient across the entire batch.
    assert 0 < sum(work) <= 12 * 31 * t.numel()
    assert max(work) < 12 * t.numel()
    torch.testing.assert_close(model.pressure(t, v, x), p.expand_as(t), rtol=2e-12, atol=0)


def test_scalar_fallback_preserves_the_density_adjoint(monkeypatch, subtests):
    model = gerg2008(("methane", "hydrogen"))
    p = torch.tensor([1e5, 2e5], dtype=DTYPE)
    x = p.new_tensor([0.5, 0.5])

    def pressure(temperature, volume, composition):
        # The scalar ideal-gas solve is always well defined. Force an
        # undefined adjoint in just the warmer states of the batched search.
        ideal = model.gas_constant * temperature / volume
        if not volume.ndim:
            return ideal
        return ideal / torch.where(temperature > 310.0, 0.0, 1.0)

    monkeypatch.setattr(model, "pressure", pressure)

    def volumes(current):
        return model.molar_volume(current, p, x, "stable")

    expected = torch.diag(model.gas_constant / p)
    reverse, forward = torch.func.jacrev(volumes), torch.func.jacfwd(volumes)
    for temperatures in ([300.0, 320.0], [315.0, 320.0]):
        with subtests.test(temperatures=temperatures):
            t = p.new_tensor(temperatures)
            torch.testing.assert_close(reverse(t), expected, rtol=1e-13, atol=0)
            torch.testing.assert_close(forward(t), expected, rtol=1e-13, atol=0)


def test_hydrogen_gerg_batched_stable_roots_match_scalar_and_reject_discontinuity():
    model = gerg2008_hydrogen_2021(("methane", "hydrogen"))
    temperature = torch.tensor([60.0, 380.0, 700.0], dtype=DTYPE)
    pressure = torch.tensor([0.1e6, 35.05e6, 70.0e6], dtype=DTYPE)
    composition = torch.tensor(
        [[0.75, 0.25], [0.75, 0.25], [0.25, 0.75]],
        dtype=DTYPE,
    )
    with pytest.raises(ConvergenceError, match="locally admissible"):
        model.molar_volume(temperature[0], pressure[0], composition[0])
    with pytest.raises(ConvergenceError, match="locally admissible"):
        model.molar_volume(temperature, pressure, composition, "liquid")
    outer = model.molar_volume(temperature[1:], pressure[1:], composition[1:])
    model.density_root_policy = "homogeneous-gibbs"
    batched = model.molar_volume(temperature, pressure, composition, "liquid")
    torch.testing.assert_close(outer, batched[1:], rtol=2e-11, atol=1e-15)
    scalar = _scalar_volumes(model, temperature, pressure, composition, "liquid")
    torch.testing.assert_close(batched, scalar, rtol=2.0e-11, atol=1.0e-15)
    pressure_residual = (model.pressure(temperature, batched, composition) - pressure) / pressure
    assert pressure_residual.abs().max() < 1.0e-8
    # Keep the dense crossing and its original tolerance as an explicit
    # liquid-root regression. The sign change near 10.9 kmol/m³ is a pole.
    torch.testing.assert_close(
        batched[0].reciprocal(),
        torch.tensor(33_596.7603953449, dtype=DTYPE),
        rtol=2.0e-11,
        atol=2.0e-7,
    )
    cv = model.molar_heat_capacity_cv(temperature, batched.reciprocal(), composition)
    torch.testing.assert_close(cv[0], cv.new_tensor(-53.93547088757711), rtol=2e-11, atol=1e-10)
    assert bool((cv[1:] > 0).all())
    # No crossing at 60 K satisfies both local stability inequalities.
    with pytest.raises(ConvergenceError, match="locally admissible"):
        model.molar_volume(temperature[0], pressure[0], composition[0], "stable")
    with pytest.raises(ConvergenceError, match="locally admissible"):
        model.molar_volume(temperature, pressure, composition, "stable")
    stable = model.molar_volume(temperature[1:], pressure[1:], composition[1:], "stable")
    reference = _scalar_volumes(model, temperature[1:], pressure[1:], composition[1:], "stable")
    torch.testing.assert_close(stable, reference, rtol=2e-11, atol=1e-15)
    torch.testing.assert_close(stable, batched[1:], rtol=2e-11, atol=1e-15)
    residual = (model.pressure(temperature[1:], stable, composition[1:]) - pressure[1:]) / pressure[
        1:
    ]
    assert residual.abs().max() < 1e-8


@pytest.mark.parametrize("constructor", [gerg2008, gerg2008_hydrogen_2021])
def test_gerg_batched_stable_subreducing_multiple_roots_match_scalar(constructor):
    model = constructor(("methane", "hydrogen"))
    temperature = torch.tensor(
        [100.33351709028807, 61.08398971620922, 80.47340262213496, 82.23703959248205],
        dtype=DTYPE,
    )
    pressure = (
        torch.tensor(
            [1.6402384884188868, 31.818839712354517, 50.08630196825132, 31.508474133469587],
            dtype=DTYPE,
        )
        * 1.0e6
    )
    hydrogen = torch.tensor(
        [0.3834694208197475, 0.5143382254152788, 0.17002802054457583, 0.17602746517778295],
        dtype=DTYPE,
    )
    composition = torch.stack((1.0 - hydrogen, hydrogen), dim=-1)
    batched = model.molar_volume(temperature, pressure, composition, "stable")
    scalar = _scalar_volumes(model, temperature, pressure, composition, "stable")
    torch.testing.assert_close(batched, scalar, rtol=3.0e-11, atol=2.0e-15)
    pressure_residual = (model.pressure(temperature, batched, composition) - pressure) / pressure
    assert pressure_residual.abs().max() < 1.0e-8


@pytest.mark.serial
def test_gerg_batched_kernels_roots_and_compiled_graph_match_scalar_calls():
    model = gerg2008(("hydrogen", "methane"))
    temperatures = torch.tensor([280.0, 320.0, 360.0], dtype=DTYPE)
    densities = torch.tensor([100.0, 1000.0, 5000.0], dtype=DTYPE)
    compositions = torch.tensor(
        [[0.2, 0.8], [0.5, 0.5], [0.8, 0.2]],
        dtype=DTYPE,
    )
    batched_pressure = model.pressure(
        temperatures,
        densities.reciprocal(),
        compositions,
    )
    scalar_pressure = torch.stack(
        [
            model.pressure(temperature, density.reciprocal(), composition)
            for temperature, density, composition in zip(
                temperatures,
                densities,
                compositions,
                strict=True,
            )
        ]
    )
    torch.testing.assert_close(batched_pressure, scalar_pressure, rtol=3.0e-14, atol=2.0e-7)

    compiled_pressure = torch.compile(
        lambda current_temperature, current_volume, current_composition: model.pressure(
            current_temperature,
            current_volume,
            current_composition,
        ),
        backend="eager",
        fullgraph=True,
    )
    torch.testing.assert_close(
        compiled_pressure(temperatures, densities.reciprocal(), compositions),
        batched_pressure,
        rtol=2.0e-14,
        atol=2.0e-7,
    )

    target_pressures = batched_pressure.detach().requires_grad_()
    differentiable_temperatures = temperatures.detach().requires_grad_()
    volumes = model.molar_volume(
        differentiable_temperatures,
        target_pressures,
        compositions,
        "vapor",
    )
    scalar_volumes = _scalar_volumes(
        model, temperatures, target_pressures.detach(), compositions, "vapor"
    )
    torch.testing.assert_close(volumes.detach(), scalar_volumes, rtol=2.0e-10, atol=1.0e-14)
    volumes.sum().backward()
    assert differentiable_temperatures.grad is not None
    assert target_pressures.grad is not None
    assert torch.isfinite(differentiable_temperatures.grad).all()
    assert torch.all(target_pressures.grad < 0.0)


@pytest.mark.parametrize(
    ("phase", "compositions"),
    [
        ("liquid", [[0.0129, 0.9871], [0.1775, 0.8225]]),
        ("vapor", [[0.3312, 0.6688], [0.6960, 0.3040]]),
    ],
)
def test_gerg_batched_fugacity_matches_scalar_and_retains_parameter_gradients(
    phase,
    compositions,
):
    model = gerg2008(("nitrogen", "carbon_dioxide"), trainable=True)
    temperatures = torch.full((2,), 240.0, dtype=DTYPE)
    pressures = torch.tensor([21.0e5, 107.28e5], dtype=DTYPE)
    composition = torch.tensor(compositions, dtype=DTYPE)
    batched = model.log_fugacity_coefficients(
        temperatures,
        pressures,
        composition,
        phase,
    )
    scalar = torch.stack(
        [
            model.log_fugacity_coefficients(temperature, pressure, current, phase)
            for temperature, pressure, current in zip(
                temperatures,
                pressures,
                composition,
                strict=True,
            )
        ]
    )
    torch.testing.assert_close(batched, scalar, rtol=2.0e-10, atol=2.0e-11)
    batched_gradient = torch.autograd.grad(
        batched.sum(),
        model.departure_scale,
        retain_graph=True,
    )[0]
    scalar_gradient = torch.autograd.grad(
        scalar.sum(),
        model.departure_scale,
    )[0]
    torch.testing.assert_close(
        batched_gradient,
        scalar_gradient,
        rtol=3.0e-9,
        atol=2.0e-10,
    )
    batched.sum().backward()
    assert model.departure_scale.grad is not None
    assert torch.isfinite(model.departure_scale.grad).all()


def test_gerg_batched_vapor_root_accepts_a_unique_dense_co2_rich_phase():
    model = gerg2008(("carbon_dioxide", "water"))
    temperatures = torch.full((2,), 300.95, dtype=DTYPE)
    pressures = torch.tensor([5.0e6, 34.753e6], dtype=DTYPE)
    compositions = torch.tensor([[0.99, 0.01], [0.99, 0.01]], dtype=DTYPE)

    batched = model.molar_volume(temperatures, pressures, compositions, "vapor")
    scalar = _scalar_volumes(model, temperatures, pressures, compositions, "vapor")
    torch.testing.assert_close(batched, scalar, rtol=2.0e-10, atol=1.0e-14)
    density_scale = torch.sum(compositions[1] * model.critical_density)
    assert batched[1].reciprocal() > density_scale


def test_pressure_roots_keep_converged_rows_during_bisection():
    # The analytic curve q = delta² has a flat endpoint. The root at
    # 1e-15 needs the full bisection budget on the first grid interval.
    # Both outer searches must preserve the other row's early solution.
    target = torch.tensor([[1e-30], [1e-4]], dtype=DTYPE)
    grid = target.new_tensor([[0.0, 1 / 12]]).expand(2, -1)
    roots = _density._pressure_roots(torch.square, target, grid, grid.square())
    expected = target.sqrt().expand(2, 2)
    torch.testing.assert_close(roots, expected, rtol=1e-13, atol=0)
    torch.testing.assert_close(roots.square(), target.expand_as(roots), rtol=2e-13, atol=0)


def test_outer_density_search_is_local_to_each_row(monkeypatch):
    # At 285 K the interior crossing has lower Gibbs energy. At 295 K
    # only one pressure crossing survives above the two turning points.
    model = eoscg2021(("carbon_dioxide", "nitrogen", "methane", "oxygen"))
    t = torch.tensor([285.0, 295.0], dtype=DTYPE)
    p = t.new_tensor([6e6, 6963514.085410291])
    x = t.new_tensor([[0.9298, 0.07, 0.0001, 0.0001], [0.95, 0.01, 0.03, 0.01]])
    reference = _scalar_volumes(model, t, p, x, "stable")
    assert reference[0].reciprocal() < 5300
    assert 11400 < reference[1].reciprocal() < 11420
    torch.testing.assert_close(model.pressure(t, reference, x), p, rtol=2e-12, atol=0)
    torch.testing.assert_close(model.molar_volume(t, p, x), reference, rtol=2e-13, atol=0)

    # A failure in the native search must only retry the affected row.
    def incomplete(*args):
        volumes = reference.clone()
        volumes[1] = torch.nan
        return volumes

    monkeypatch.setattr(_helmholtz_cpu, "outer_volumes", incomplete)
    recovered = model.molar_volume(t, p, x)
    assert recovered[0] == reference[0]
    torch.testing.assert_close(recovered, reference, rtol=2e-12, atol=0)
    model.density_root_policy = "unknown"
    with pytest.raises(ValueError, match="density root policy"):
        model.molar_volume(t, p, x)


@pytest.mark.parametrize("factory", [gerg2008, eoscg2021])
def test_tensor_outer_branches_and_implicit_derivatives(factory, monkeypatch):
    model = factory(("nitrogen", "carbon_dioxide"))
    t = torch.tensor([240.0, 240.0, 380.0], dtype=DTYPE)
    p = t.new_tensor([3e6, 6e6, 2e6])
    x = t.new_tensor([[0.2, 0.8], [0.1775, 0.8225], [0.7, 0.3]])
    phases = ("stable", "vapor", "liquid")
    reference = {phase: model.molar_volume(t, p, x, phase) for phase in phases}
    assert reference["liquid"][0] < reference["vapor"][0]
    assert reference["stable"][0] == reference["vapor"][0]
    assert reference["stable"][1].reciprocal() > 2e4
    monkeypatch.setattr(_helmholtz_cpu, "Kernel", None)
    with torch.inference_mode():
        for phase in phases:
            v = model.molar_volume(t, p, x, phase)
            torch.testing.assert_close(v, reference[phase], rtol=2e-12, atol=0)
            torch.testing.assert_close(model.pressure(t, v, x), p, rtol=2e-12, atol=0)

    def closure(temp):
        v = model.molar_volume(temp, p, x)
        return (model.pressure(temp, v, x) / p - 1).sum()

    derivative = closure
    for _ in range(3):
        derivative = torch.func.grad(derivative)
    torch.testing.assert_close(derivative(t[0]), t.new_zeros(()), rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "factory,temperature,pressure,density",
    [
        (gerg2008, 285.0, 6139096.117148616, 14212.6571858179),
        (eoscg2021, 289.0, 6664022.469507834, 8040.662847997055),
    ],
)
def test_outer_branches_close_to_a_spinodal(factory, temperature, pressure, density, monkeypatch):
    # A 0.01 Pa offset from the pressure extremum leaves two crossings
    # inside one grid interval. Vanishing stiffness amplifies density
    # roundoff. Require pressure closure and the independent slope sign.
    model = factory(("nitrogen", "carbon_dioxide"))
    x = torch.tensor([0.07, 0.93], dtype=DTYPE)
    t, p = x.new_tensor(temperature), x.new_tensor(pressure)
    expected = x.new_tensor(density)
    native = model.molar_volume(t, p, x)
    monkeypatch.setattr(_helmholtz_cpu, "Kernel", None)
    fallback = model.molar_volume(t, p, x)
    for volume in (native, fallback):
        torch.testing.assert_close(volume.reciprocal(), expected, rtol=2e-9, atol=0)
        torch.testing.assert_close(model.pressure(t, volume, x), p, rtol=2e-13, atol=0)
        assert model.pressure_and_derivatives(t, volume.reciprocal(), x)[2] > 0


def test_vapor_root_disappears_across_the_pressure_maximum(monkeypatch):
    model = gerg2008(("nitrogen", "carbon_dioxide"))
    x = torch.tensor([0.07, 0.93], dtype=DTYPE)
    t = x.new_tensor(230.0)
    # Locate the vapor spinodal independently of the pressure inversion.
    densities = x.new_tensor([1992.0, 1992.023703922314, 1993.0])
    pressures, _, slopes = model.pressure_and_derivatives(t, densities, x)
    assert slopes[0] > 0 > slopes[2]
    assert slopes[1].abs() < 1e-8
    # At 50 µPa below the maximum, the dilute root still exists. At
    # 50 µPa above, all five refinements run and only the dense root remains.
    p = pressures[1] + x.new_tensor([-5e-5, 5e-5])
    assert pressures[0] < p[0] < pressures[1] < p[1]
    native = model.molar_volume(t, p, x, "vapor")
    monkeypatch.setattr(_helmholtz_cpu, "Kernel", None)
    fallback = model.molar_volume(t, p, x, "vapor")
    for volume in (native, fallback):
        rho = volume.reciprocal()
        # The dilute root is ill-conditioned. Its bracket, positive slope
        # and pressure residual distinguish it from the descending crossing.
        assert densities[0] < rho[0] < densities[1]
        torch.testing.assert_close(rho[1], x.new_tensor(24763.145213004), rtol=2e-12, atol=0)
        assert (model.pressure_and_derivatives(t, rho, x)[2] > 0).all()
        torch.testing.assert_close(model.pressure(t, volume, x), p, rtol=2e-13, atol=0)


def test_density_series_match_autodiff():
    # Exercise pure, Gaussian and departure terms independently of root choice.
    model = eoscg2021(("carbon_dioxide", "water", "hydrogen"))
    x = torch.tensor([0.94, 0.04, 0.02], dtype=DTYPE)
    pure, pairs, _ = model._residual_series(x.new_tensor(1.06), x)
    delta = x.new_tensor([0.2, 0.8, 1.3, 2.1])
    tau = x.new_tensor(1.06)

    def derivative(d):
        return model._evaluate_nonanalytic(d, tau)

    for actual in _density._critical_derivatives(model, delta, tau):
        derivative = torch.func.jacrev(derivative)
        expected = torch.vmap(derivative)(delta)
        torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-11)
    for series in (pure, pairs):

        def values(d, series=series):
            return series.evaluate(d, False)

        derivative = values
        for actual in series.density_derivatives(delta):
            derivative = torch.func.jacrev(derivative)
            expected = torch.vmap(derivative)(delta)
            torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-11)


def test_single_interior_crossing_is_not_an_outer_branch(monkeypatch):
    # At 260 K the second pair of spinodals lies between consecutive
    # coarse samples. The sole crossing is inside both outer bounds.
    model = gerg2008(("nitrogen", "carbon_dioxide"))
    x = torch.tensor([0.2, 0.8], dtype=DTYPE)
    t, p = x.new_tensor(260.0), x.new_tensor(5643289.060784679)
    rho = x.new_tensor([13500.0, 13700.0, 13900.0])
    slopes = model.pressure_and_derivatives(t, rho, x)[2]
    assert slopes[0] > 0 and slopes[1] < 0 and slopes[2] > 0
    for phase in ("stable", "liquid", "vapor"):
        with pytest.raises(ConvergenceError, match="locally admissible"):
            model.molar_volume(t, p, x, phase)
    monkeypatch.setattr(_helmholtz_cpu, "Kernel", None)
    with pytest.raises(ConvergenceError, match="locally admissible"):
        model.molar_volume(t, p, x)


def test_reducing_temperature_with_padded_critical_terms(monkeypatch):
    model = eoscg2021(("nitrogen", "carbon_dioxide"))
    x = torch.tensor([0.2, 0.8], dtype=DTYPE)
    t, _ = model.reducing_functions(x)
    p = x.new_tensor([1e5, 3e6, 15e6])
    expected = model.molar_volume(t, p, x)
    monkeypatch.setattr(_helmholtz_cpu, "Kernel", None)
    t = t.expand_as(p).clone().requires_grad_()
    v = model.molar_volume(t, p, x)
    torch.testing.assert_close(v, expected, rtol=2e-12, atol=0)
    residual = model.pressure(t, v, x) / p - 1
    torch.testing.assert_close(residual, torch.zeros_like(p), rtol=0, atol=2e-12)
    for _ in range(3):
        (residual,) = torch.autograd.grad(residual.sum(), t, create_graph=True)
        torch.testing.assert_close(residual, torch.zeros_like(p), rtol=0, atol=2e-12)


def test_tensor_search_uses_live_fitted_tables(monkeypatch):
    model = eoscg2021(("nitrogen", "carbon_dioxide"), trainable=True)
    x = torch.tensor([0.2, 0.8], dtype=DTYPE)
    t, _ = model.reducing_functions(x)
    t = t.detach()
    p = x.new_tensor(3e6)
    before = model.molar_volume(t, p, x)
    # Include a nonzero amplitude for a linear padded entry at tau = 1.
    with torch.no_grad():
        model.pure_nonanalytic_n[0, 0].fill_(1e-6)
        model.pure_n[1, 0].add_(1e-5)
    after = model.molar_volume(t, p, x)
    assert before != after
    # A fitted table can be a noncontiguous optimizer view. It cannot
    # back the native kernel, but the tensor solve must retain its gradient.
    model.pure_n = torch.nn.Parameter(model.pure_n.mT.contiguous().mT)
    assert not model.pure_n.is_contiguous()
    fallback = model.molar_volume(t, p, x)
    torch.testing.assert_close(fallback, after, rtol=2e-12, atol=0)
    (sensitivity,) = torch.autograd.grad(fallback, model.pure_n)
    assert bool(torch.isfinite(sensitivity).all() & (sensitivity != 0).any())
    monkeypatch.setattr(_helmholtz_cpu, "Kernel", None)
    v = model.molar_volume(t, p, x)
    torch.testing.assert_close(v, after, rtol=2e-12, atol=0)
    residual = model.pressure(t, v, x) / p - 1
    (gradient,) = torch.autograd.grad(residual, model.pure_n)
    torch.testing.assert_close(gradient, torch.zeros_like(gradient), rtol=0, atol=2e-12)


def test_density_tangent_on_first_use_inside_transform():
    # Instantiating inside the transform wraps both the state and tables.
    # The tangent comes exclusively from implicit differentiation of P.
    names = ("nitrogen", "carbon_dioxide")
    x = torch.tensor([0.2, 0.8], dtype=DTYPE)
    t, p = x.new_tensor(240.0), x.new_tensor(3e6)
    model = gerg2008(names)

    def density(pressure):
        return gerg2008(names).molar_volume(t, pressure, x).reciprocal()

    rho, tangent = torch.func.jvp(density, (p,), (torch.ones_like(p),))
    expected = model.molar_volume(t, p, x).reciprocal()
    slope = model.pressure_and_derivatives(t, expected, x)[2]
    torch.testing.assert_close(rho, expected, rtol=2e-12, atol=0)
    torch.testing.assert_close(tangent, slope.reciprocal(), rtol=2e-12, atol=0)

    if hasattr(_helmholtz_cpu.Kernel, "outer_volumes"):
        # The discrete native search supplies only a primal seed. The
        # implicit pressure equation supplies the entire tangent above.
        def seed_density(pressure):
            states = torch.stack((t, pressure, *x)).unsqueeze(0)
            volume = _helmholtz_cpu._VolumeSearch.apply(states, model, "stable")
            return volume[0].reciprocal()

        seed, seed_tangent = torch.func.jvp(seed_density, (p,), (torch.ones_like(p),))
        torch.testing.assert_close(seed, expected, rtol=2e-12, atol=0)
        assert seed_tangent == 0
