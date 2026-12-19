"""Total homogeneous properties from one Helmholtz state and its derivatives."""

import json
from pathlib import Path

import pytest
import torch

from torch_flash import MolarHelmholtzProperties
from torch_flash.eos import _helmholtz_cpu as cpu
from torch_flash.eos import eoscg2021, gerg2008, leachman_normal_hydrogen

# Temperature in K, molar density in mol/m³, unnormalized amounts in mol.
_CASES = (
    (gerg2008, ("methane", "nitrogen", "ethane"), 325.0, 3500.0, [3.1, 0.7, 0.2]),
    (eoscg2021, ("carbon_dioxide", "water", "ammonia"), 510.0, 3700.0, [2.2, 1.3, 0.5]),
)
_BINARY_GERG = (gerg2008, ("methane", "nitrogen"), 320.0, 3000.0, [9.0, 1.0])
_LIMITS = {"rtol": 2e-12, "atol": 5e-14}


def _state(case, *, trainable=False):
    factory, names, t, rho, n = case
    model = factory(names, trainable=trainable, dtype=torch.float64, device="cpu")
    tensor = model.gas_constant.new_tensor
    return model, tensor(t), tensor(rho), tensor(n)


def _reference(model, t, rho, n):
    """Differentiate total molar energy in T and molar volume instead of density."""

    def energy(temperature, volume):
        alpha = model.alpha_total(temperature, volume.reciprocal(), n)
        return model.gas_constant * temperature * alpha

    def first(temperature, volume):
        (dt, dv), a = torch.func.grad_and_value(energy, argnums=(0, 1))(temperature, volume)
        return (-dt, -dv), (a, -dt, -dv)

    v = rho.reciprocal()
    ((ds_dt, ds_dv), (dp_dt, dp_dv)), (a, s, p) = torch.func.jacrev(
        first, argnums=(0, 1), has_aux=True
    )(t, v)
    # Maxwell relation from da = -s dT - p dv. Eliminate dT at fixed
    # entropy for the acoustic response, and dv at fixed pressure for Cp.
    torch.testing.assert_close(ds_dv, dp_dt, **_LIMITS)
    mass = (n @ model.molar_mass) / n.sum()
    speed = torch.sqrt(-v.square() * (dp_dv - dp_dt * ds_dv / ds_dt) / mass)
    cv = t * ds_dt
    cp = t * (ds_dt - ds_dv * dp_dt / dp_dv)
    u = a + t * s
    h = u + p * v
    return a, s, u, h, h - t * s, p, dp_dt, -v.square() * dp_dv, cv, cp, speed


def _separate(model, t, rho, n):
    return (
        model.molar_helmholtz_energy(t, rho, n),
        model.molar_entropy(t, rho, n),
        model.molar_internal_energy(t, rho, n),
        model.molar_enthalpy(t, rho, n),
        model.molar_gibbs_energy(t, rho, n),
        *model.pressure_and_derivatives(t, rho, n),
        model.molar_heat_capacity_cv(t, rho, n),
        model.molar_heat_capacity_cp(t, rho, n),
        model.speed_of_sound(t, rho, n),
    )


def test_molar_helmholtz_properties_regression(num_regression):
    rows = []
    for case in _CASES:
        model, t, rho, n = _state(case)
        factory, names, *_ = case
        other = factory(names[::-1], dtype=t.dtype, device=t.device)
        # Include both a single absent species and an absent pair. The
        # entropy of mixing has a finite value here but singular n slopes.
        for amounts in (n, n * n.new_tensor([1, 0, 1]), n * n.new_tensor([1, 0, 0])):
            state = model.molar_helmholtz_properties(t, rho, amounts)
            assert isinstance(state, MolarHelmholtzProperties)
            target = _reference(model, t, rho, amounts)
            torch.testing.assert_close(tuple(state), target, **_LIMITS)
            torch.testing.assert_close(_separate(model, t, rho, amounts), target, **_LIMITS)
            reversed_state = other.molar_helmholtz_properties(t, rho, amounts.flip(0))
            torch.testing.assert_close(state, reversed_state, **_LIMITS)
            rows.append(torch.stack((t, rho, *amounts, *state)))
    columns = ("T_K", "rho_mol_m3", "n1_mol", "n2_mol", "n3_mol", *MolarHelmholtzProperties._fields)
    num_regression.check(
        dict(zip(columns, torch.stack(rows).T.numpy(), strict=True)), default_tolerance=_LIMITS
    )


@pytest.mark.parametrize("case", _CASES, ids=["gerg", "eoscg"])
@pytest.mark.parametrize("trainable", [False, True])
def test_mixed_derivatives_through_fourth_order(case, trainable):
    model, t, rho, n = _state(case, trainable=trainable)
    variables = (t.requires_grad_(), rho.requires_grad_(), n.requires_grad_())
    if trainable:
        variables += (
            model.ideal_lead_constant,
            model.ideal_log_tau,
            model.ideal_gerg_n,
            model.ideal_planck_n,
            model.pure_n,
            model.departure_n,
            model.gamma_temperature,
        )

    direction = n.new_tensor([0.2, -0.1, 0.07])
    target = _weighted_derivatives(_reference(model, t, rho, n), variables, direction)
    state = model.molar_helmholtz_properties(t, rho, n)
    torch.testing.assert_close(
        _weighted_derivatives(state, variables, direction), target, **_LIMITS
    )
    separate = _separate(model, t, rho, n)
    torch.testing.assert_close(
        _weighted_derivatives(separate, variables, direction), target, **_LIMITS
    )


def _weighted_derivatives(values, variables, direction):
    """Differentiate a dimensionless property sum twice, including fourth energy derivatives."""
    t, rho = variables[:2]
    weights = t.new_tensor([1e-4, -0.02, -2e-4, 3e-4, -1e-4, 1e-7, -2e-5, 3e-4, 0.02, -0.01, 0.003])
    objective = torch.stack(values, dim=-1) @ weights
    gradient = torch.autograd.grad(objective.sum(), variables, create_graph=True)
    # Include both state/parameter and state/state entries in the second pass.
    contraction = 0.03 * t.detach() * gradient[0] + 0.07 * rho.detach() * gradient[1]
    contraction = contraction + (direction * gradient[2]).sum(-1)
    return gradient, torch.autograd.grad(contraction.sum(), variables)


@pytest.fixture(scope="module")
def derivative_grid():
    path = Path(__file__).parents[1] / "notebooks/performance/results/helmholtz_generic/after.json"
    rows = json.loads(path.read_text(encoding="utf-8"))["checks"]
    assert len(rows) == 80
    return rows


@pytest.mark.parametrize("start", range(0, 80, 10))
def test_mixed_derivatives_across_study_grid(start, derivative_grid):
    # The independent oracle differentiates the tensor equations in T and
    # molar volume, one state at a time.
    rows = derivative_grid[start : start + 10]
    assert [row["case"] for row in rows] == list(range(start, start + 10))
    factory = {"GERG-2008": gerg2008, "EOS-CG-2021": eoscg2021}[rows[0]["model"]]
    model = factory(rows[0]["components"], device="cpu", dtype=torch.float64)
    batch = tuple(
        model.gas_constant.new_tensor([row[key] for row in rows]).requires_grad_()
        for key in ("T_K", "rho_mol_m3", "composition")
    )
    directions = 0.04 * batch[2].detach().roll(1, dims=-1)
    expected = []
    for state, direction in zip(zip(*batch, strict=True), directions, strict=True):
        target = _weighted_derivatives(_reference(model, *state), state, direction)
        single = _weighted_derivatives(model.molar_helmholtz_properties(*state), state, direction)
        torch.testing.assert_close(single, target, **_LIMITS)
        expected.append(target)

    result = _weighted_derivatives(model.molar_helmholtz_properties(*batch), batch, directions)
    for order, derivatives in enumerate(result):
        for axis, actual in enumerate(derivatives):
            reference = torch.stack([row[order][axis] for row in expected])
            torch.testing.assert_close(actual, reference, **_LIMITS)


def test_one_residual_evaluation_per_broadcast_batch(monkeypatch):
    model, t, rho, n = _state(_CASES[1], trainable=True)
    temperatures = torch.stack((t, t + 20))[:, None]
    densities = torch.stack((rho, rho * 0.3, rho * 0.6))
    prepare = model._prepare_residual
    calls = []

    def counted(*args, **kwargs):
        calls.append("prepare")
        evaluate = prepare(*args, **kwargs)

        def residual(delta):
            calls.append("evaluate")
            return evaluate(delta)

        return residual

    monkeypatch.setattr(model, "_prepare_residual", counted)
    state = model.molar_helmholtz_properties(temperatures, densities, n)
    assert calls == ["prepare", "evaluate"]
    # Shared composition and two independent broadcast axes. A derivative of
    # the summed energy with respect to unexpanded T or rho would mix rows.
    reference = [
        _reference(model, temperature, density, n)
        for temperature in temperatures[:, 0]
        for density in densities
    ]
    for field, values in zip(state, zip(*reference, strict=True), strict=True):
        torch.testing.assert_close(field, torch.stack(values).reshape(2, 3), **_LIMITS)


@pytest.fixture
def ternary_gerg_state():
    return _state(_CASES[0])


def test_molar_helmholtz_forward_mode(ternary_gerg_state):
    model, t, rho, n = ternary_gerg_state
    point = (t, rho, n)
    tangent = (0.02 * t, 0.08 * rho, n.roll(1) * 0.04)
    actual = torch.func.jvp(
        lambda *args: tuple(model.molar_helmholtz_properties(*args)), point, tangent
    )
    expected = torch.func.jvp(lambda *args: _reference(model, *args), point, tangent)
    torch.testing.assert_close(actual, expected, **_LIMITS)


@pytest.mark.parametrize("case", _CASES, ids=["gerg", "eoscg"])
def test_selected_outputs_at_constant_density_and_constant_pressure(case):
    model, t, rho, n = _state(case)
    # A missing component does not make T or rho partials singular.
    n[1] = 0
    coordinates = t.requires_grad_(), rho.requires_grad_()
    state = model.molar_helmholtz_properties(t, rho, n)

    def slopes(value):
        return torch.autograd.grad(value, coordinates, retain_graph=True)

    da_dt, da_drho = slopes(state.molar_helmholtz_energy)
    du_dt, _ = slopes(state.molar_internal_energy)
    dh_dt, dh_drho = slopes(state.molar_enthalpy)
    dp_dt, dp_drho = slopes(state.pressure)
    torch.testing.assert_close(-da_dt, state.molar_entropy, **_LIMITS)
    torch.testing.assert_close(rho.square() * da_drho, state.pressure, **_LIMITS)
    torch.testing.assert_close(du_dt, state.molar_heat_capacity_cv, **_LIMITS)
    # Following the local isobar gives d rho / dT = -p_T / p_rho.
    cp = dh_dt - dh_drho * dp_dt / dp_drho
    torch.testing.assert_close(cp, state.molar_heat_capacity_cp, **_LIMITS)


def test_custom_ideal_tau_log_tau_response(ternary_gerg_state):
    model, t, rho, n = ternary_gerg_state
    initial = model.molar_helmholtz_properties(t, rho, n)
    # The published tables here have no tau log(tau) term. Perturb one
    # ideal coefficient to verify that branch against its analytic response.
    increment = 0.5
    model.ideal_tau_log_tau[0].add_(increment)
    custom = model.molar_helmholtz_properties(t, rho, n)
    tc = model.critical_temperature[0]
    scale = model.gas_constant * increment * tc * model.ideal_gas_scale[0] * n[0] / n.sum()
    # Delta a = scale log(Tc/T), hence Delta s = -Delta Cv = scale / T.
    shift = scale * torch.log(tc / t)
    torch.testing.assert_close(
        custom.molar_helmholtz_energy - initial.molar_helmholtz_energy, shift, **_LIMITS
    )
    torch.testing.assert_close(custom.molar_entropy - initial.molar_entropy, scale / t, **_LIMITS)
    torch.testing.assert_close(
        custom.molar_heat_capacity_cv - initial.molar_heat_capacity_cv, -scale / t, **_LIMITS
    )
    torch.testing.assert_close(custom.pressure, initial.pressure, **_LIMITS)


def test_small_enthalpy_relative_to_pressure_work():
    # Study 48, state 37. scripts/verify_molar_enthalpy.py differentiates
    # A(sT, sV, n) at 70 and 100 digits. Both round to the same binary64 h.
    names = (
        "methane",
        "nitrogen",
        "carbon_dioxide",
        "ethane",
        "propane",
        "n_butane",
        "isobutane",
        "n_pentane",
    )
    model = gerg2008(names, dtype=torch.float64, device="cpu")
    tensor = model.gas_constant.new_tensor
    n = tensor([0.65] + [(1 - 0.65) / 7] * 7)
    for t in (tensor(320.0), tensor([320.0])):
        target = torch.full_like(t, 6.381656244849786)
        state = model.molar_helmholtz_properties(t, tensor(3000.0), n)
        torch.testing.assert_close(state.molar_enthalpy, target, **_LIMITS)
        torch.testing.assert_close(model.molar_enthalpy(t, tensor(3000.0), n), target, **_LIMITS)


def test_prescribed_density_does_not_select_a_different_root():
    # Study 38, EOS-CG-2021, 250 K. This pressure crossing fails the Cv screen.
    model = eoscg2021(("carbon_dioxide", "water"), dtype=torch.float64, device="cpu")
    tensor = model.gas_constant.new_tensor
    state = model.molar_helmholtz_properties(
        tensor(250.0), tensor(11214.446470396542), tensor([0.98, 0.02])
    )
    assert state.pressure_density_derivative > 0
    torch.testing.assert_close(state.molar_heat_capacity_cv, tensor(-10741945.348192006), **_LIMITS)


def test_pure_hydrogen_and_mapped_states():
    model = leachman_normal_hydrogen(dtype=torch.float64, device="cpu")
    tensor = model.gas_constant.new_tensor
    t = tensor([82.0, 125.0]).requires_grad_()
    rho = tensor([1000.0, 3500.0])
    state = model.molar_helmholtz_properties(t, rho)
    mapped = torch.vmap(model.molar_helmholtz_properties)(t, rho)
    torch.testing.assert_close(mapped, state, **_LIMITS)
    torch.testing.assert_close(model.molar_enthalpy(t, rho), state.molar_enthalpy, **_LIMITS)
    (cv,) = torch.autograd.grad(state.molar_internal_energy.sum(), t)
    torch.testing.assert_close(cv, state.molar_heat_capacity_cv, **_LIMITS)


@pytest.fixture
def binary_gerg_state():
    return _state(_BINARY_GERG)


def test_state_checks_and_missing_ideal_table(binary_gerg_state):
    model, t, rho, n = binary_gerg_state
    for args in (
        (-t, rho, n),
        (t, rho * torch.nan, n),
        (t, rho * 0, n),
        (t, rho, n * 0),
        (t, rho, -n),
        (t, rho, n[:1]),
    ):
        with pytest.raises(ValueError):
            model.molar_helmholtz_properties(*args)
    model.has_ideal_terms = False
    with pytest.raises(RuntimeError, match="ideal Helmholtz"):
        model.molar_helmholtz_properties(t, rho, n)


def test_model_overrides_and_older_kernel(binary_gerg_state, monkeypatch):
    model, t, rho, n = binary_gerg_state
    state = model.molar_helmholtz_properties(t, rho, n)
    monkeypatch.setattr(cpu, "Kernel", object)
    torch.testing.assert_close(model.molar_helmholtz_properties(t, rho, n), state, **_LIMITS)
    energy = model.molar_helmholtz_energy
    monkeypatch.setattr(model, "molar_helmholtz_energy", lambda *args: energy(*args) + 31.0)
    shifted = model.molar_helmholtz_properties(t, rho, n)
    torch.testing.assert_close(shifted.molar_enthalpy, state.molar_enthalpy + 31.0, **_LIMITS)
    torch.testing.assert_close(shifted.molar_entropy, state.molar_entropy, **_LIMITS)
    # The joint API derives p from a. Existing separate property methods
    # still respect an independently defined pressure law.
    monkeypatch.setattr(
        model, "molar_helmholtz_energy", lambda t, rho, n: energy(t, rho, n) + 0.1 * rho
    )
    joint = model.molar_helmholtz_properties(t, rho, n)
    torch.testing.assert_close(joint.pressure, state.pressure + 0.1 * rho.square(), **_LIMITS)
    torch.testing.assert_close(
        model.molar_enthalpy(t, rho, n), state.molar_enthalpy + 0.1 * rho, **_LIMITS
    )
    pressure = model.pressure
    monkeypatch.setattr(model, "pressure", lambda *args: pressure(*args) + 2e5)
    torch.testing.assert_close(
        model.molar_gibbs_energy(t, rho, n),
        state.molar_gibbs_energy + 0.1 * rho + 2e5 / rho,
        **_LIMITS,
    )
    torch.testing.assert_close(model.speed_of_sound(t, rho, n), state.speed_of_sound, **_LIMITS)


def test_replay_with_saved_tensor_hooks_and_changed_tables(binary_gerg_state, monkeypatch):
    model, t, rho, n = binary_gerg_state
    t.requires_grad_()
    fields = model.molar_helmholtz_properties(t[None], rho, n)
    target = torch.autograd.grad((fields.molar_heat_capacity_cv + fields.molar_enthalpy).sum(), t)
    if cpu.Kernel is None or not getattr(cpu.Kernel, "supports_molar", False):
        # Exercise the portable backward even when testing a pure Python wheel.
        class Portable:
            supports_molar = True

            def __init__(self, *args):
                self.version = model.ideal_log_tau._version

            def current(self, buffers, with_ideal):
                assert with_ideal
                return self.version == buffers["ideal_log_tau"]._version

            def evaluate(self, task, *args):
                if task == "cv":
                    return fields.molar_heat_capacity_cv.item()
                assert task == "molar"
                return tuple(field.item() for field in fields)

        monkeypatch.setattr(cpu, "Kernel", Portable)

    with torch.autograd.graph.saved_tensors_hooks(lambda v: v.detach(), lambda v: v):
        state = model.molar_helmholtz_properties(t, rho, n)
        cv = model.molar_heat_capacity_cv(t, rho, n)
        actual = torch.autograd.grad(cv + state.molar_enthalpy, t, create_graph=True)
        torch.testing.assert_close(actual, target, **_LIMITS)
        assert torch.isfinite(torch.autograd.grad(actual, t)[0])
    stale = model.molar_helmholtz_properties(t, rho, n)
    model.ideal_log_tau.add_(1.0)
    with pytest.raises(RuntimeError, match="coefficients changed"):
        torch.autograd.grad(stale.molar_heat_capacity_cv, t)
    if hasattr(cpu.Kernel, "operators"):
        updated = model.molar_helmholtz_properties(t, rho, n)
        torch.testing.assert_close(
            updated.molar_heat_capacity_cv,
            state.molar_heat_capacity_cv
            + model.gas_constant * (n @ model.ideal_gas_scale) / n.sum(),
            **_LIMITS,
        )


def test_compiled_and_inference_molar_properties(binary_gerg_state):
    model, t, rho, n = binary_gerg_state
    t = torch.stack([t, t + 20.0])
    expected = model.molar_helmholtz_properties(t, rho, n)
    compiled = torch.compile(model.molar_helmholtz_properties, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(t, rho, n), expected, **_LIMITS)

    with torch.inference_mode():
        inputs = t.clone(), rho.clone(), n.clone()
        actual = model.molar_helmholtz_properties(*inputs)
        assert torch.is_inference_mode_enabled()
        assert all(not v.requires_grad for v in actual)
        torch.testing.assert_close(actual, expected, **_LIMITS)
        torch.testing.assert_close(
            model.molar_heat_capacity_cv(*inputs), expected.molar_heat_capacity_cv, **_LIMITS
        )
        torch.testing.assert_close(
            model.molar_enthalpy(*inputs), expected.molar_enthalpy, **_LIMITS
        )
        torch.testing.assert_close(
            model.pressure_and_derivatives(*inputs), tuple(expected[5:8]), **_LIMITS
        )


def test_caloric_derivatives_of_the_entropy_reference():
    model, t, rho, n = _state(_BINARY_GERG, trainable=True)
    state = model.molar_helmholtz_properties(t, rho, n)
    reference = model.ideal_lead_constant
    # Adding a constant to alpha shifts a and s, and cancels exactly in u.
    expected = -model.gas_constant * model.ideal_gas_scale * n / n.sum()
    (ds,) = torch.autograd.grad(state.molar_entropy, reference, retain_graph=True)
    torch.testing.assert_close(ds, expected, **_LIMITS)
    for field in (
        state.molar_internal_energy,
        state.molar_enthalpy,
        state.molar_heat_capacity_cv,
        state.molar_heat_capacity_cp,
        state.speed_of_sound,
        model.molar_heat_capacity_cv(t, rho, n),
    ):
        (grad,) = torch.autograd.grad(field, reference, retain_graph=True)
        torch.testing.assert_close(grad, torch.zeros_like(grad), atol=0, rtol=0)
