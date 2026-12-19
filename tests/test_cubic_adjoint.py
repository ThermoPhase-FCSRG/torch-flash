"""Independent tensor checks of implicit cubic sensitivities and phase pullbacks."""

from dataclasses import replace

import pytest
import torch

import torch_flash as tf
from torch_flash.constants import R
from torch_flash.flash._binary_cubic import coefficients
from torch_flash.flash._scalar_cubic import _Equilibrium, _PhaseTable, _tensor_properties


def _point(n):
    components = tf.component_set(
        ("methane", "n_butane", "ethane", "propane")[:n], dtype=torch.float64, device="cpu"
    )
    omega = components.acentric_factor.clone()
    omega[1] = 0.52  # Synthetic value exercises the PR78 high-omega polynomial.
    feed = omega.new_tensor([0.5] + [0.5 / (n - 1)] * (n - 1))
    pairs = 1 - torch.eye(n, dtype=omega.dtype)
    return components, (
        omega.new_tensor(0.9),
        omega.new_tensor(3.0),
        feed,
        components.critical_temperature / 300,
        components.critical_pressure / 1e6,
        omega,
        0.01 * pairs,
        0.012 * pairs,
    )


@pytest.fixture(scope="module")
def adjoint_points():
    """Share read-only inputs while each test builds its own models and derivative graphs."""
    return {n: _point(n) for n in (2, 4)}


def _solve(factory, components, mode, t, p, feed, tc, pc, omega, kij, lij):
    # Scale derivatives to order-one inputs and vary all raw pairs separately.
    t, p, tc, pc = 300 * t, 1e6 * p, 300 * tc, 1e6 * pc
    current = replace(
        components, critical_temperature=tc, critical_pressure=pc, acentric_factor=omega
    )
    model = factory(current, kij=kij, lij=lij)
    feed = feed / feed.sum()
    rows, split, *_ = _Equilibrium.apply(
        t, p, feed, tc, pc, omega, kij, lij, mode, 1e-12, 100, coefficients(model.constants)
    )
    assert split == (mode == "flash")
    return model, t, p, feed, rows


@pytest.mark.parametrize("factory", [tf.peng_robinson_1978, tf.soave_redlich_kwong])
@pytest.mark.parametrize("n", [2, 4])
def test_total_derivative_of_complete_equilibrium_is_zero(n, factory, subtests, adjoint_points):
    components, point = adjoint_points[n]
    for mode in ("flash", "stability"):
        with subtests.test(mode=mode):
            _check_equilibrium_conditions(components, point, mode, factory)


def _check_equilibrium_conditions(components, point, mode, factory):
    n = components.ncomponents

    def equations(model, t, p, feed, rows):
        if n == 2:
            u, z, *_, b, h = rows.unbind(1)
            x = torch.stack((u, 1 - u), 1)
            phi = rows[:, 2:4]
        else:
            x, phi, thermo = rows.split((n, n, 4), 1)
            z, b, h, amounts = thermo.unbind(1)
        difference = (x.log() + phi).diff(dim=0).squeeze(0)
        if mode == "flash":
            conditions = [difference]
            if n > 2:
                conditions.extend((amounts @ x - feed, x.sum(1) - 1))
        else:
            distance = difference[0] if n == 2 else amounts[1]
            conditions = [x[0] - feed, difference - distance, x[1].sum().view(1) - 1]
            if n > 2:
                conditions.append(amounts[:1] - 1)

        # Recompute every phase field independently through the homogeneous
        # EOS, including the isobaric temperature derivative of log phi.
        pure = model.pure_parameters(t)
        for i, trial in enumerate(x):
            direct = tf.phase_properties(model, tf.ChemicalState(t, p, trial))
            covolume = model.mixing(t, trial, *pure)[1]
            conditions.append(phi[i] - direct.log_fugacity_coefficients)
            conditions.append(
                torch.stack(
                    (
                        z[i] - direct.compressibility_factor,
                        b[i] - covolume * p / (R * t),
                        h[i] - direct.residual_enthalpy / (R * t),
                    )
                )
            )
        return torch.cat(conditions)

    model, t, p, feed, rows = _solve(factory, components, mode, *point)
    assert equations(model, t, p, feed, rows).abs().max() < 3e-12
    if factory is tf.peng_robinson_1978 and mode == "flash":
        _check_phase_table(n, t, p, rows)

    # F(q(theta), theta) = 0 implies F_q q_theta + F_theta = 0.
    def residual(*args):
        return equations(*_solve(factory, components, mode, *args))

    for derivative in torch.func.jacrev(residual, argnums=tuple(range(len(point))))(*point):
        assert derivative.abs().max() < 3e-11


def _check_phase_table(n, t, p, rows):
    args = (t, p, rows)

    def direct(temperature, pressure, values):
        table = _tensor_properties(temperature, pressure, values)
        scalars, x, phi, _, logs, mu = table.split((11, n, n, n, n, n), 1)
        # Differentiate P*x*exp(ln phi) directly. The equivalent exp(log x)
        # expression loses the exact zero of the second x derivative.
        return torch.cat((scalars, x, phi, pressure * x * phi.exp(), logs, mu), 1)

    for transform in (torch.func.jacrev, torch.func.hessian):
        torch.testing.assert_close(
            transform(_PhaseTable.apply, argnums=(0, 1, 2))(*args),
            transform(direct, argnums=(0, 1, 2))(*args),
            rtol=1e-11,
            atol=1e-11,
        )


def test_cubic_adjoint_regression(num_regression, adjoint_points):
    derivatives = []
    for n in (2, 4):
        components, point = adjoint_points[n]
        for mode in ("flash", "stability"):

            def loss(*args, components=components, mode=mode):
                rows = _solve(tf.peng_robinson_1978, components, mode, *args)[-1]
                weights = torch.arange(1, rows.numel() + 1, dtype=rows.dtype)
                return weights @ rows.flatten()

            t, p, x, tc, pc, omega, kij, lij = torch.func.grad(loss, argnums=tuple(range(8)))(
                *point
            )
            derivatives.append(
                torch.stack((t, p, x[0], tc[0], pc[0], omega[1], kij[0, 1], lij[0, 1]))
            )
    fields = ("t", "p", "feed1", "tc1", "pc1", "omega2", "k12", "l12")
    num_regression.check(
        dict(zip(fields, torch.stack(derivatives).T.numpy(), strict=True)),
        default_tolerance={"rtol": 1e-10, "atol": 1e-11},
    )
