"""Scalar Helmholtz kernels and their derivatives against the tensor equations."""

from copy import deepcopy
from functools import partial
from unittest.mock import Mock

import pytest
import torch

from torch_flash.eos import _helmholtz_cpu, eoscg2021, gerg2008
from torch_flash.eos.multiparameter import MultiparameterEOS

# Temperature in K, density in mol/m³ and independent amounts in mol.
_CASES = (
    (gerg2008, ("methane",), 220, 12500, [2.4]),
    (
        gerg2008,
        ("nitrogen", "methane", "carbon_dioxide", "ethane"),
        315,
        7200,
        [0.6, 2.8, 0.4, 0.2],
    ),
    (gerg2008, ("hydrogen", "nitrogen", "carbon_dioxide", "methane"), 260, 3700, [0, 0, 2, 1]),
    # CO2 and water have nonanalytic terms. Ammonia also exercises Gao-B terms.
    (eoscg2021, ("carbon_dioxide", "water", "ammonia"), 510, 3700, [2.2, 1.3, 0.5]),
    (eoscg2021, ("carbon_dioxide", "hydrogen"), 322, 10250, [1.9, 0.1]),
    (eoscg2021, ("carbon_dioxide", "water", "ammonia"), 430, 1000, [2, 0, 0.5]),
)


class _TensorEOS(MultiparameterEOS):
    """Use the general tensor path, with exactly the same coefficients."""


def _reference(model):
    other = deepcopy(model)
    other.__class__ = _TensorEOS
    return other


def _state(case, *, trainable=False):
    factory, names, t, rho, n = case
    model = factory(names, trainable=trainable, dtype=torch.float64, device="cpu")
    # Scale coordinates while varying density, molar volume and total volume
    # independently. In particular, dA/dn must hold the total volume fixed.
    point = torch.tensor(
        [t / 300, rho / 1e4, 1e4 / rho, sum(n) * 1e4 / rho, *n], dtype=torch.float64
    )
    return model, point


def _values(model, point):
    t, rho, v, volume = point[:4].unbind()
    amounts = point[4:]
    return torch.stack(
        (
            model.alpha_residual(300 * t, 1e4 * rho, amounts),
            model.pressure(300 * t, 1e-4 * v, amounts) / 1e7,
            model.residual_helmholtz_rt(300 * t, 1e-4 * volume, amounts),
        )
    )


def _properties(model, point):
    t, rho, amounts = 300 * point[0], 1e4 * point[1], point[4:]
    return torch.stack(
        (
            *_values(model, point),
            model.alpha_ideal(t, rho, amounts),
            model.alpha_residual_delta(t, rho, amounts),
            model.molar_heat_capacity_cv(t, rho, amounts),
            model.molar_heat_capacity_cp(t, rho, amounts),
        )
    )


def _check_state_gradients_and_curvature(model, tensor_model, point):
    values = partial(_values, model)
    reference = partial(_values, tensor_model)
    weights = point.new_tensor([0.73, -0.41, 0.37])
    direction = torch.linspace(-0.4, 0.7, point.numel(), dtype=point.dtype)
    jacobian = torch.func.jacrev(reference)(point)
    expected = weights @ jacobian

    # Exercise first-order autograd separately from transforms and graph replay.
    variable = point.clone().requires_grad_()
    (derivative,) = torch.autograd.grad(weights @ values(variable), variable)
    torch.testing.assert_close(derivative, expected, rtol=2e-12, atol=2e-13)
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(point, direction)
        _, tangent = torch.autograd.forward_ad.unpack_dual(values(dual))
        torch.testing.assert_close(tangent, jacobian @ direction, rtol=2e-12, atol=2e-13)
    for transform in (torch.func.jacfwd, torch.func.jacrev):
        torch.testing.assert_close(transform(values)(point), jacobian, rtol=2e-12, atol=2e-13)

    hessian = torch.func.hessian(lambda q: weights @ reference(q))(point)
    actual = torch.func.hessian(lambda q: weights @ values(q))(point)
    torch.testing.assert_close(actual, hessian, rtol=5e-12, atol=2e-12)
    (gradient,) = torch.autograd.grad(weights @ values(variable), variable, create_graph=True)
    basis = torch.eye(point.numel(), dtype=point.dtype)
    (curvature,) = torch.autograd.grad(gradient, variable, basis, is_grads_batched=True)
    torch.testing.assert_close(gradient, expected, rtol=2e-12, atol=2e-13)
    torch.testing.assert_close(curvature, hessian, rtol=5e-12, atol=2e-12)


def _check_pressure_from_molar_and_extensive_energies(model, point):
    t, volume, n = (
        value.requires_grad_() for value in (300 * point[0], 1e-4 * point[3], point[4:])
    )
    density = n.sum() / volume
    alpha = model.alpha_residual(t, density, n)
    energy = model.residual_helmholtz_rt(t, volume, n)
    (alpha_rho,) = torch.autograd.grad(alpha, density, create_graph=True)
    (energy_v,) = torch.autograd.grad(energy, volume, create_graph=True)
    pressure = model.pressure(t, density.reciprocal(), n)
    rt = model.gas_constant * t
    # Kunz and Wagner (2012), Eq. (18). Neumann et al. (2023), Eq. (11).
    # Compare dP/dT, dP/dV and all dP/dn_i through both energy surfaces.
    direct = torch.autograd.grad(pressure, (t, volume, n), retain_graph=True)
    for estimate in (rt * density * (1 + density * alpha_rho), rt * (density - energy_v)):
        torch.testing.assert_close(estimate, pressure, rtol=2e-12, atol=0)
        derivatives = torch.autograd.grad(estimate, (t, volume, n), retain_graph=True)
        torch.testing.assert_close(derivatives, direct, rtol=1e-11, atol=1e-10)


@pytest.mark.parametrize("factory", (gerg2008, eoscg2021))
def test_full_component_tables_and_batch_fallback(factory):
    model = factory(dtype=torch.float64, device="cpu")
    reference = _reference(model)
    x = torch.arange(1, len(model.names) + 1, dtype=torch.float64)
    x /= x.sum()
    t, rho = x.new_tensor([605.0, 620.0]), x.new_tensor([1700.0, 1900.0])
    with torch.no_grad():
        for method in (
            "alpha_residual",
            "alpha_residual_delta",
            "alpha_ideal",
            "pressure",
            "residual_helmholtz_rt",
            "molar_heat_capacity_cv",
            "molar_heat_capacity_cp",
        ):
            coordinate = (
                rho.reciprocal() if method in ("pressure", "residual_helmholtz_rt") else rho
            )
            expected = torch.stack(
                [
                    getattr(reference, method)(ti, vi, x)
                    for ti, vi in zip(t, coordinate, strict=True)
                ]
            )
            single = getattr(model, method)(t[0], coordinate[0], x)
            torch.testing.assert_close(single, expected[0], rtol=2e-12, atol=1e-13)
            batch = getattr(model, method)(t, coordinate, x)
            torch.testing.assert_close(batch, expected, rtol=2e-12, atol=1e-13)


@pytest.fixture
def gerg_state():
    return _state(_CASES[1])


@pytest.mark.parametrize("update", ["replace", "in_place", "delete_pair"])
def test_updated_helmholtz_tables_are_visible_after_first_call(gerg_state, update):
    model, point = gerg_state
    reference = _reference(model)
    original = deepcopy(model.state_dict())
    with torch.no_grad():
        initial = _values(model, point)
        if update == "replace":
            model.pure_n = 1.03 * model.pure_n
        elif update == "in_place":
            model.beta_volume[0, 1] *= 1.02
        else:
            model.departure_n[0, 1].zero_()
        reference.load_state_dict(model.state_dict())
        updated = _values(model, point)
        assert bool(((updated - initial).abs() > 1e-6).all())
        torch.testing.assert_close(updated, _values(reference, point), rtol=2e-12, atol=1e-13)
        model.load_state_dict(original)
        torch.testing.assert_close(_values(model, point), initial, rtol=0, atol=0)


@pytest.mark.parametrize("trainable", [True, False])
def test_trainable_helmholtz_coefficients_keep_parameter_gradients(trainable):
    model, point = _state(_CASES[3], trainable=trainable)
    reference = _reference(model)

    def gradients(eos):
        parameters = (
            eos.pure_n,
            eos.pure_nonanalytic_n,
            eos.pure_gaob_n,
            eos.departure_n,
            eos.departure_scale,
            eos.beta_temperature,
            eos.gamma_volume,
        )
        if not trainable:
            # An existing buffer may become a fitted parameter after warmup.
            _values(eos, point)
            for table in parameters:
                table.requires_grad_()
        return torch.autograd.grad(_values(eos, point).sum(), parameters)

    actual = gradients(model)
    for gradient in actual:
        assert torch.isfinite(gradient).all() and gradient.abs().max() > 0
    torch.testing.assert_close(actual, gradients(reference), rtol=2e-12, atol=1e-14)


def test_helmholtz_kernel_regression(num_regression):
    rows = []
    for case in _CASES:
        model, point = _state(case)
        reference = _reference(model)
        with torch.no_grad():
            values = _properties(model, point)
            torch.testing.assert_close(
                values, _properties(reference, point), rtol=2e-12, atol=1e-13
            )
        point.requires_grad_()
        (gradient,) = torch.autograd.grad(_values(model, point)[1], point)
        rows.append(torch.cat((values, gradient[[0, 2, 4]])))
    columns = (
        "alpha_r",
        "p_10MPa",
        "A_r_RT",
        "alpha_ideal",
        "alpha_delta",
        "cv",
        "cp",
        "dp_scaled_dT",
        "dp_scaled_dv",
        "dp_scaled_dn1",
    )
    num_regression.check(
        dict(zip(columns, torch.stack(rows).T.numpy(), strict=True)),
        default_tolerance={"rtol": 1e-10, "atol": 1e-12},
    )


def _pressure_ad(model, t, rho, amounts):
    """Obtain isochoric and isothermal slopes independently from scalar pressure."""
    p = model.pressure(t, rho.reciprocal(), amounts)
    return p, *torch.autograd.grad(p, (t, rho), create_graph=True)


@pytest.fixture
def eoscg_state():
    return _state(_CASES[3])


def test_pressure_and_derivatives_broadcast(eoscg_state, num_regression):
    model, _ = eoscg_state
    reference = _reference(model)
    t = torch.tensor([[480.0], [510.0]], dtype=torch.float64)
    rho = t.new_tensor([750.0, 1700.0, 3700.0])
    amounts = t.new_tensor([[[2.2, 1.3, 0.5]], [[2.0, 0.0, 0.5]]])
    actual = model.pressure_and_derivatives(t, rho, amounts)
    # An independent scalar calculation per cell catches accidental sums of
    # slopes when one argument is shared by several broadcast states.
    rows = [
        torch.stack(_pressure_ad(reference, ti.requires_grad_(), ri.requires_grad_(), n))
        for ti, n in zip(t[:, 0], amounts[:, 0], strict=True)
        for ri in rho
    ]
    expected = torch.stack(rows).detach().T
    for field, values in zip(actual, expected, strict=True):
        torch.testing.assert_close(field, values.reshape(2, 3), rtol=2e-12, atol=1e-12)
    num_regression.check(
        dict(zip(("P_Pa", "dP_dT_Pa_K", "dP_drho_Pa_m3_mol"), expected.numpy(), strict=True)),
        default_tolerance={"rtol": 1e-10, "atol": 1e-12},
    )


def _density_fields(model, t, rho, n):
    alpha, dt, drho = model.alpha_residual_and_derivatives(t, rho, n)
    log_phi = model.log_fugacity_coefficients_at_density(t, rho, n)
    return torch.cat((torch.stack((alpha, 300 * dt, 1e4 * drho), -1), log_phi), -1)


def _density_reference(model, t, rho, n):
    # Differentiate the molar function at fixed density. By the product
    # rule, d(N alpha)/dn_i at fixed V adds alpha + rho * alpha_rho to
    # N * d(alpha)/dn_i at fixed density. The last term in ln(phi) is -ln Z.
    alpha = model.alpha_residual(t, rho, n)
    dt, drho, dn = torch.autograd.grad(alpha, (t, rho, n), create_graph=True)
    z_minus_one = rho * drho
    log_phi = n.sum() * dn + alpha + z_minus_one - torch.log1p(z_minus_one)
    return torch.cat((torch.stack((alpha, 300 * dt, 1e4 * drho)), log_phi))


def _check_pressure_derivatives(model, reference, t, rho, n, plain, trainable):
    expected = _pressure_ad(reference, t, rho, n)
    tracked = model.pressure_and_derivatives(t, rho, n)
    for result in (plain, tracked):
        torch.testing.assert_close(result, expected, rtol=2e-12, atol=1e-12)

    def gradients(eos, fields):
        p, dp_dt, dp_drho = fields
        inputs = (t, rho, n)
        if trainable:
            inputs += (eos.pure_n, eos.departure_n, eos.gamma_temperature, eos.beta_volume)
        # Scale pressure and both slopes so each affects the loss.
        return torch.autograd.grad(p / 1e7 + dp_dt / 1e5 + dp_drho / 1e3, inputs)

    torch.testing.assert_close(
        gradients(model, tracked), gradients(reference, expected), rtol=1e-11, atol=1e-12
    )


def _check_fugacities_and_residual_slopes(model, reference, t, rho, n, plain, trainable):
    expected = _density_reference(reference, t, rho, n)
    tracked = _density_fields(model, t, rho, n)
    for result in (plain, tracked):
        torch.testing.assert_close(result, expected, rtol=2e-12, atol=2e-13)

    def gradients(eos, fields):
        inputs = (t, rho, n)
        if trainable:
            inputs += (eos.pure_n, eos.departure_n, eos.beta_temperature)
        weights = torch.linspace(0.1, 1.0, fields.numel(), dtype=fields.dtype)
        return torch.autograd.grad(weights @ fields, inputs)

    torch.testing.assert_close(
        gradients(model, tracked), gradients(reference, expected), rtol=1e-11, atol=1e-12
    )


@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("trainable", [False, True])
def test_pressure_fugacities_and_slopes_match_scalar_autodiff(case, trainable, subtests):
    """Check the pressure and fugacity responses at the same independent T, rho, n."""
    model, point = _state(case, trainable=trainable)
    reference = _reference(model)
    if not trainable:
        # These transformations probe fixed-coefficient scalar kernels.
        # Only the model and the coordinates are shared, never an active graph.
        with subtests.test(check="state gradients and curvature"):
            _check_state_gradients_and_curvature(model, reference, point)
        with subtests.test(check="pressure from both energy representations"):
            _check_pressure_from_molar_and_extensive_energies(model, point)

    t, rho, n = 300 * point[0], 1e4 * point[1], point[4:]
    pressure = model.pressure_and_derivatives(t, rho, n)
    fields = _density_fields(model, t, rho, n)
    t.requires_grad_()
    rho.requires_grad_()
    n.requires_grad_()
    _check_pressure_derivatives(model, reference, t, rho, n, pressure, trainable)
    _check_fugacities_and_residual_slopes(model, reference, t, rho, n, fields, trainable)


def test_density_fields_shared_feed_broadcast(eoscg_state, num_regression):
    model, _ = eoscg_state
    reference = _reference(model)
    t = torch.tensor([[480.0], [510.0]], dtype=torch.float64)
    rho = t.new_tensor([750.0, 1700.0, 3700.0])
    n = t.new_tensor([2.2, 1.3, 0.5])
    actual = _density_fields(model, t, rho, n)
    # Shared amounts must still give one fugacity vector per state.
    rows = [
        _density_reference(reference, ti.requires_grad_(), ri.requires_grad_(), n.requires_grad_())
        for ti in t[:, 0]
        for ri in rho
    ]
    expected = torch.stack(rows).detach()
    torch.testing.assert_close(actual, expected.reshape(2, 3, 6), rtol=2e-12, atol=2e-13)
    columns = (
        "alpha_r",
        "300_dalpha_dT",
        "10000_dalpha_drho",
        "ln_phi_CO2",
        "ln_phi_H2O",
        "ln_phi_NH3",
    )
    num_regression.check(
        dict(zip(columns, expected.T.numpy(), strict=True)),
        default_tolerance={"rtol": 1e-10, "atol": 1e-12},
    )


@pytest.mark.skipif(_helmholtz_cpu.Kernel is None, reason="Optional native adapter is absent")
@pytest.mark.parametrize("replace", [False, True])
def test_native_graph_replay_rejects_changed_coefficients(gerg_state, replace):
    model, point = gerg_state
    t = (300 * point[0]).requires_grad_()
    rho, n = 1e4 * point[1], point[4:]
    energy = model.alpha_residual(t, rho, n)
    if replace:
        model.pure_n = 1.03 * model.pure_n
    else:
        model.pure_n[0, 0] += 0.5
    # A later call may refresh the cache, but cannot change this graph's model.
    model.alpha_residual(t, rho, n)
    with pytest.raises(
        RuntimeError, match="Helmholtz coefficients changed between forward and backward"
    ):
        torch.autograd.grad(energy, t, create_graph=True)


def test_scalar_adapter_chain_rule_without_a_compiler(gerg_state, monkeypatch):
    """Replay tensor partials through the adapter, even on pure Python installs."""
    model, point = gerg_state
    reference = _reference(model)
    t, rho, n = 300 * point[0], 1e4 * point[1], point[4:]
    inputs = tuple(y.requires_grad_() for y in (t, rho, n))
    expected = reference.alpha_residual(*inputs)
    dt, dr, dn = torch.autograd.grad(expected, inputs, create_graph=True)
    kernel = Mock()
    kernel.current.return_value = True
    kernel.evaluate.return_value = (expected.item(), dt.item(), dr.item(), dn.tolist())
    monkeypatch.setattr(_helmholtz_cpu, "Kernel", Mock(return_value=kernel))
    actual = model.alpha_residual(*inputs)
    kernel.evaluate.assert_called_once_with("alpha", t.item(), rho.item(), n.tolist(), True)
    # Non-unit cotangents test both the first pullback and differentiable replay.
    torch.testing.assert_close(actual, expected)
    for replay in (False, True):
        gradients = torch.autograd.grad(
            actual.square(), inputs, create_graph=replay, retain_graph=True
        )
        target = torch.autograd.grad(
            expected.square(), inputs, create_graph=replay, retain_graph=True
        )
        torch.testing.assert_close(gradients, target, rtol=2e-12, atol=2e-13)
    torch.testing.assert_close(
        torch.autograd.grad(gradients[1], t, retain_graph=True),
        torch.autograd.grad(target[1], t),
        rtol=2e-12,
        atol=2e-13,
    )
    kernel.current.return_value = False
    with pytest.raises(RuntimeError, match="Helmholtz coefficients changed"):
        torch.autograd.grad(actual, t, create_graph=True)


def test_scalar_adapter_state_and_scan_layout(eoscg_state, monkeypatch):
    """Check the density, volume, derivative order and tensor conversion at the ABI."""
    model, point = eoscg_state
    reference = _reference(model)
    t, rho, n = 300 * point[0], 1e4 * point[1], point[4:]
    x = n / n.sum()
    kernel = Mock()
    kernel.current.return_value = True
    monkeypatch.setattr(_helmholtz_cpu, "Kernel", Mock(return_value=kernel))
    for task, method in (
        ("alpha_partials", "alpha_residual_and_derivatives"),
        ("partials", "pressure_and_derivatives"),
    ):
        expected = getattr(reference, method)(t, rho, x)
        kernel.evaluate.return_value = tuple(y.item() for y in expected)
        torch.testing.assert_close(getattr(model, method)(t, rho, x), expected)
        kernel.evaluate.assert_called_with(task, t.item(), rho.item(), x.tolist(), False)
    for task, method, coordinate in (
        ("alpha", "alpha_residual", rho),
        ("delta", "alpha_residual_delta", rho),
        ("ideal", "alpha_ideal", rho),
        ("pressure", "pressure", rho.reciprocal()),
        ("extensive", "residual_helmholtz_rt", rho.reciprocal()),
        ("log_phi", "log_fugacity_coefficients_at_density", rho),
    ):
        value = getattr(reference, method)(t, coordinate, x)
        kernel.evaluate.return_value = value.tolist()
        torch.testing.assert_close(getattr(model, method)(t, coordinate, x), value)
        kernel.evaluate.assert_called_with(task, t.item(), coordinate.item(), x.tolist(), False)
    cv = reference.molar_heat_capacity_cv(t, rho, x)
    cp = reference.molar_heat_capacity_cp(t, rho, x)
    kernel.evaluate.return_value = cv.item()
    torch.testing.assert_close(model.molar_heat_capacity_cv(t, rho, x), cv)
    kernel.evaluate.return_value = cv.item(), cp.item(), expected[2].item()
    torch.testing.assert_close(model.molar_heat_capacity_cp(t, rho, x), cp)
    kernel.evaluate.assert_called_with("heat", t.item(), rho.item(), x.tolist(), False)

    densities = torch.stack([rho, 2 * rho])
    volumes = densities.reciprocal()
    pressure = reference.pressure(t, volumes, x)
    target = pressure[0]
    residual = model._density_residual(t, target, x)
    kernel.isotherm.return_value = pressure.tolist()
    torch.testing.assert_close(residual(densities.log()), pressure / target - 1)
    kernel.isotherm.return_value = [True, False]
    admissible = model._admissible_density_roots(t, target, x, densities.log(), residual)
    torch.testing.assert_close(admissible, torch.tensor([True, False]))
    assert [call.args[-1] for call in kernel.isotherm.call_args_list] == [False, True]
    model.pure_n.requires_grad_()
    kernel.current.return_value = False
    assert _helmholtz_cpu.evaluate(model, "alpha", t, rho, x) is None


def test_optional_adapter_missing(gerg_state, monkeypatch):
    """An absent binary must be harmless even when other extensions are installed."""
    import runpy
    import sys

    monkeypatch.setitem(sys.modules, "_torch_flash_libtorch_v1._torch_flash_helmholtz_v1", None)
    monkeypatch.setitem(sys.modules, "_torch_flash_helmholtz_v1", None)
    monkeypatch.setitem(sys.modules, "_torch_flash_portable_v1._torch_flash_helmholtz_v1", None)
    portable = runpy.run_path(_helmholtz_cpu.__file__)
    model, point = gerg_state
    assert portable["scalar"](model, "alpha", 300 * point[0], 1e4 * point[1], point[4:]) is None


def test_legacy_scalar_extension_defers_matrix_tasks(monkeypatch):
    model = gerg2008(("methane", "nitrogen"), dtype=torch.float64, device="cpu")
    t = torch.tensor(325.0, dtype=torch.float64)
    rho, x = t.new_tensor(900.0), t.new_tensor([0.75, 0.25])
    expected = model.alpha_residual_hessian(t, rho, x)
    monkeypatch.setattr(_helmholtz_cpu, "Kernel", object)
    torch.testing.assert_close(
        model.alpha_residual_hessian(t, rho, x), expected, rtol=2e-12, atol=1e-18
    )


def test_portable_derivative_graph_contract(monkeypatch):
    """Exercise the graph callbacks even when the native extension is absent."""
    model = gerg2008(("methane", "nitrogen"), dtype=torch.float64, device="cpu")
    t = torch.tensor(320.0, dtype=torch.float64, requires_grad=True)
    rho = t.new_tensor(1000.0, requires_grad=True)
    x = t.new_tensor([0.72, 0.28])
    expected = model.alpha_residual_hessian(t, rho, x)
    torch.testing.assert_close(expected, expected.T, rtol=2e-12, atol=1e-18)
    kernel = Mock()
    kernel.current.return_value = True
    kernel.hessian.return_value = expected.detach()
    callback = _helmholtz_cpu._DerivativeGraph(model, kernel, "alpha")
    torch.testing.assert_close(callback.hessian(t, rho, x), expected)
    kernel.hessian.assert_called_once_with("alpha", t, rho, x)
    direction = t.new_tensor(-0.7)
    dt, drho, dx = callback(t, rho, x, None, (direction, None, None))
    assert dx is None
    torch.testing.assert_close(
        torch.stack((dt, drho)), expected[0] * direction, rtol=2e-12, atol=1e-18
    )
    torch.testing.assert_close(
        torch.autograd.grad(drho, t),
        torch.autograd.grad(expected[0, 1] * direction, t),
        rtol=2e-12,
        atol=1e-20,
    )
    # A modification between building the first graph and requesting a
    # differentiable Hessian must be rejected before any recomputation.
    kernel.current.return_value = False
    with pytest.raises(RuntimeError, match="Helmholtz coefficients changed"):
        callback(t, rho, x, None, (None, direction, None))

    # Verify the order of the matrix axes at the independent wheel boundary.
    kernel.current.return_value = True
    kernel.evaluate.return_value = expected.detach().flatten().tolist()
    monkeypatch.setattr(_helmholtz_cpu, "Kernel", Mock(return_value=kernel, supports_hessians=True))
    t, rho = t.detach(), rho.detach()
    torch.testing.assert_close(model.alpha_residual_hessian(t, rho, x), expected)
    kernel.evaluate.assert_called_once_with(
        "alpha_hessian", t.item(), rho.item(), x.tolist(), False
    )


@pytest.mark.skipif(
    not hasattr(_helmholtz_cpu.Kernel, "operators"), reason="Requires native tensor bridge"
)
def test_cached_scalar_values_use_tensor_bridge(monkeypatch):
    model = eoscg2021(("carbon_dioxide", "hydrogen", "water"), device="cpu", dtype=torch.float64)
    tensor = model.gas_constant.new_tensor
    t, rho = tensor(425.0), tensor(1200.0)
    # Strided amounts must retain their logical values.
    x = tensor([0.8, 7.0, 0.15, 7.0, 0.05])[::2]
    v = rho.reciprocal()

    def values():
        return (
            model.pressure(t, v, x),
            model.alpha_residual(t, rho, x),
            model.alpha_residual_delta(t, rho, x),
            model.residual_helmholtz_rt(t, v, x),
            model.residual_helmholtz_density(t, rho * x),
        )

    with monkeypatch.context() as patch:
        patch.setattr(_helmholtz_cpu, "Kernel", None)
        reference = values()
    model.molar_helmholtz_properties(t, rho, x)

    def unexpected_conversion(*args):
        pytest.fail("A cached scalar crossed the bridge as a Python number")

    monkeypatch.setattr(_helmholtz_cpu, "_cpu_tensor", unexpected_conversion)
    t.requires_grad_()
    with torch.no_grad():
        result = values()
        assert all(not item.requires_grad for item in result)
        torch.testing.assert_close(result, reference, rtol=2e-12, atol=5e-14)
    for value, expected in zip(values(), reference, strict=True):
        torch.testing.assert_close(value, expected, rtol=2e-12, atol=5e-14)
        (slope,) = torch.autograd.grad(value, t, create_graph=True)
        (curvature,) = torch.autograd.grad(slope, t)
        assert torch.isfinite(curvature)
