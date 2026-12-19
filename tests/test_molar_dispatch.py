"""Boundary cases for the shared molar Helmholtz graph and scalar adapter."""

import pytest
import torch

from torch_flash.eos import _helmholtz_cpu as cpu
from torch_flash.eos import eoscg2021, gerg2008, leachman_normal_hydrogen

_LIMITS = {"rtol": 2e-12, "atol": 5e-14}


def _state():
    model = gerg2008(("methane", "nitrogen"), device="cpu", dtype=torch.float64)
    tensor = model.gas_constant.new_tensor
    return model, tensor(320.0), tensor(3000.0), tensor([9.0, 1.0])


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


def test_state_checks_and_missing_ideal_table():
    model, t, rho, n = _state()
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


def test_model_overrides_and_older_kernel(monkeypatch):
    model, t, rho, n = _state()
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


def test_replay_with_saved_tensor_hooks_and_changed_tables(monkeypatch):
    model, t, rho, n = _state()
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


def test_inference_preserves_internal_derivatives():
    model, t, rho, n = _state()
    t = torch.stack([t, t + 20.0])
    expected = model.molar_helmholtz_properties(t, rho, n)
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


def test_compiled_molar_properties():
    model, t, rho, n = _state()
    inputs = (torch.stack([t, t + 20.0]), rho, n)
    compiled = torch.compile(model.molar_helmholtz_properties, backend="eager", fullgraph=True)
    torch.testing.assert_close(
        compiled(*inputs), model.molar_helmholtz_properties(*inputs), **_LIMITS
    )


def test_caloric_derivatives_of_the_entropy_reference():
    model = gerg2008(("methane", "nitrogen"), device="cpu", dtype=torch.float64, trainable=True)
    tensor = model.gas_constant.new_tensor
    t, rho, n = tensor(320.0), tensor(3000.0), tensor([9.0, 1.0])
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
