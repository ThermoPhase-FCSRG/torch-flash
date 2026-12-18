"""Compare matched scalar multicomponent PR78 flashes on one CPU thread.

Run with pixi run -e benchmarks python scripts/benchmark_multicomponent.py.
Use --tensor for the general implementation or --grid for 180 verification states.
Use --external-stability only with the build described in thermopack_stability.py.
JSON retains every requested state, including exceptions and failed numerical checks.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
from contextlib import ExitStack
from importlib.metadata import version
from itertools import product
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import torch
from thermopack.cubic import PengRobinson78

import torch_flash as tf
from torch_flash.constants import R

NAMES = (
    "methane",
    "ethane",
    "propane",
    "n_butane",
    "n_pentane",
    "n_hexane",
    "n_heptane",
    "n_octane",
)
CODES = ("C1", "C2", "C3", "NC4", "NC5", "NC6", "NC7", "NC8")
DEFAULT = ((235.0, 1.0e6, "equimolar"), (300.0, 3.0e6, "equimolar"), (300.0, 8.0e6, "equimolar"))
GRID = tuple(
    product(
        (235.0, 270.0, 300.0, 335.0, 370.0),
        (0.5e6, 1e6, 3e6, 5e6, 8e6, 14e6),
        ("equimolar", "methane-rich"),
    )
)


def _models(n, factory=tf.peng_robinson_1978, external=PengRobinson78):
    """Verify the untranslated cubic constants and all pair interactions."""
    selected = (0, 3) if n == 2 else range(n)
    reference = external(",".join(CODES[i] for i in selected), mixing="vdW", volume_shift=False)
    indices = range(1, n + 1)
    components = tf.ComponentSet(
        tuple(NAMES[i] for i in selected),
        torch.tensor([reference.critical_temperature(i) for i in indices]),
        torch.tensor([reference.critical_pressure(i) for i in indices]),
        torch.tensor([reference.acentric_factor(i) for i in indices]),
        torch.tensor([reference.compmoleweight(i) / 1000 for i in indices]),
    )
    kij = torch.tensor([[reference.get_kij(i, j) for j in indices] for i in indices])
    lij = np.array([[reference.get_lij(i, j) for j in indices] for i in indices])
    np.testing.assert_equal(reference.Rgas, R)
    np.testing.assert_equal(lij, 0.0)
    torch.testing.assert_close(kij, kij.T, rtol=0, atol=0)
    model = factory(components, kij=kij)
    torch.testing.assert_close(model.mixing.kij, kij, rtol=0, atol=0)
    attraction, covolume = model.pure_parameters(components.critical_temperature)
    # Each diagonal entry is evaluated at its own Tc. Convert L² and L to SI.
    np.testing.assert_allclose(
        attraction.diagonal().numpy(), reference.get_energy_constants() * 1e-6, rtol=1e-13, atol=0
    )
    np.testing.assert_allclose(
        covolume.numpy(), reference.get_covolumes() * 1e-3, rtol=1e-13, atol=0
    )
    inputs = dict(
        ncomponents=n,
        components=components.names,
        Tc_K=components.critical_temperature.tolist(),
        Pc_Pa=components.critical_pressure.tolist(),
        acentric_factor=components.acentric_factor.tolist(),
        molar_mass_kg_mol=components.molar_mass.tolist(),
        kij=kij.tolist(),
        lij=lij.tolist(),
    )
    return model, reference, inputs


def _check_split(row, feed, fractions, x, y, residual, prefix=""):
    """Preserve unrounded split values and flag failed closure independently."""
    balance = float(np.max(np.abs(fractions @ np.stack([x, y]) - feed)))
    metrics = dict(
        beta_vapor=float(fractions[1]),
        x=x.tolist(),
        y=y.tolist(),
        max_balance_error=balance,
        max_log_fugacity_error=float(residual),
    )
    row.update({prefix + key: value for key, value in metrics.items()})
    if not (np.all(fractions > 0) and np.all(x > 0) and np.all(y > 0) and y[0] > x[0]):
        row["issues"].append(prefix + "nonphysical_split")
    if max(abs(values.sum() - 1) for values in (fractions, x, y)) > 2e-13 or balance > 2e-13:
        row["issues"].append(prefix + "balance")
    if not residual <= 1e-8:
        row["issues"].append(prefix + "fugacity")


def _verify(row, model, state, reference, other, flash, stability):
    """Compare the actual returned states, retaining differences beyond 1e-8."""
    feed = np.asarray(row["z"])
    if stability is not None:
        row.update(
            stable=stability.stable,
            minimum_tpd=float(stability.minimum_tpd),
            tpd_converged=stability.converged,
            tpd_iterations=stability.iterations,
            trial_composition=stability.trial_composition.tolist(),
        )
        if not stability.converged:
            row["issues"].append("tpd_convergence")
    if flash is not None:
        row.update(
            nphases=flash.nphases,
            solver=flash.diagnostics.get("solver", "general"),
            phase_kinds=flash.phase_kinds,
            converged=flash.converged,
            iterations=flash.iterations,
            residual_norm=float(flash.residual_norm),
        )
        if not flash.converged:
            row["issues"].append("flash_convergence")
        if "family" in row and "minimum_phase_curvature" in flash.diagnostics:
            row["minimum_phase_curvature"] = flash.diagnostics["minimum_phase_curvature"]
            if not flash.stable:
                row["issues"].append("local_instability")
        if stability is not None and stability.stable != (flash.nphases == 1):
            row["issues"].append("tpd_phase_count")
        if flash.nphases == 2:
            liquid, vapor = flash.phases
            residual = (liquid.log_fugacities - vapor.log_fugacities).abs().max().item()
            _check_split(
                row,
                feed,
                flash.phase_fractions.numpy(),
                liquid.composition.numpy(),
                vapor.composition.numpy(),
                residual,
            )
        else:
            row["max_balance_error"] = float(
                np.max(np.abs(flash.phases[0].composition.numpy() - feed))
            )
            if row["max_balance_error"] > 2e-13:
                row["issues"].append("balance")
    if other is None:
        return
    if other.phase not in (reference.TWOPH, reference.SINGLEPH, reference.LIQPH, reference.VAPPH):
        row["issues"].append("unknown_thermopack_phase")
        return
    count = 2 if other.phase == reference.TWOPH else 1
    row.update(thermopack_nphases=count, thermopack_phase=int(other.phase))
    if flash is not None and count != flash.nphases:
        row["issues"].append("phase_count")
    if count == 2:
        T, P = row["T_K"], row["P_Pa"]
        ln_l = reference.thermo(T, P, other.x, reference.LIQPH)[0]
        ln_v = reference.thermo(T, P, other.y, reference.VAPPH)[0]
        # Evaluate both models at the same returned split to separate differences
        # between fugacity coefficients from the stopping error of each solver.
        log_ratio = np.log(other.x / other.y)
        residual = np.max(np.abs(log_ratio + ln_l - ln_v))
        native_l = model.log_fugacity_coefficients(
            state.temperature, state.pressure, torch.tensor(other.x), "liquid"
        ).numpy()
        native_v = model.log_fugacity_coefficients(
            state.temperature, state.pressure, torch.tensor(other.y), "vapor"
        ).numpy()
        row["native_residual_at_thermopack_split"] = float(
            np.max(np.abs(log_ratio + native_l - native_v))
        )
        row["max_log_phi_abs_error"] = float(
            max(np.max(abs(native_l - ln_l)), np.max(abs(native_v - ln_v)))
        )
        _check_split(
            row,
            feed,
            np.array([other.betaL, other.betaV]),
            other.x,
            other.y,
            residual,
            "thermopack_",
        )
        if flash is not None and flash.nphases == 2:
            dx = float(np.max(np.abs(row["x"] - other.x)))
            dy = float(np.max(np.abs(row["y"] - other.y)))
            db = abs(row["beta_vapor"] - other.betaV)
            row.update(
                max_x_abs_error=dx,
                max_y_abs_error=dy,
                max_composition_abs_error=max(dx, dy),
                max_fraction_abs_error=db,
            )
            if max(dx, dy, db) > 1e-8:
                row["issues"].append("split_difference")


def _check_derivatives(row, model, gradients):
    """Check all beta derivatives outside the timers on the original phase branch."""
    # Work in dimensionless coordinates T/(300 K), P/(1 MPa) and amounts
    # divided by 1 mol. ChemicalState normalizes each perturbed feed.
    point = np.array([row["T_K"], row["P_Pa"], *row["z"]])
    scale = np.array([300.0, 1e6, *np.ones(len(row["z"]))])
    step = 1e-5

    def beta(values):
        state = tf.ChemicalState(
            torch.tensor(values[0]), torch.tensor(values[1]), torch.tensor(values[2:])
        )
        flash = tf.two_phase_flash(model, state, raise_on_failure=True)
        if not flash.converged or flash.nphases != 2 or flash.residual_norm > 1e-12:
            raise ArithmeticError("Unresolved perturbed two-phase branch")
        return flash.phase_fractions[1].item()

    numerical = np.array(
        [(beta(point + d) - beta(point - d)) / (2 * step) for d in np.diag(step * scale)]
    )
    analytic = np.array([gradients[0].item(), gradients[1].item(), *gradients[2].tolist()]) * scale
    row["fd_beta_scaled"] = numerical.tolist()
    row["max_scaled_gradient_difference"] = float(np.max(abs(analytic - numerical)))
    np.testing.assert_allclose(analytic, numerical, rtol=1e-6, atol=1e-8)


def _benchmark(model, reference, key, args, check=None):
    """Time first call and warmed blocks independently for each operation."""
    n, T, P = key["ncomponents"], key["T_K"], key["P_Pa"]
    feed = [1 / n] * n if key["feed"] == "equimolar" else [0.6] + [0.4 / (n - 1)] * (n - 1)
    inputs = tuple(torch.tensor(x) for x in (T, P, feed))
    state = tf.ChemicalState(*inputs)
    row = dict(key, z=feed, issues=[])
    timings = []

    def record(operation, library, samples, calls):
        values = np.array(samples[2:]) / (calls * 1.0e3)
        q25, median, q75 = np.percentile(values, [25, 50, 75])
        timings.append(
            dict(
                key,
                operation=operation,
                library=library,
                first_us=samples[0] / 1.0e3,
                median_us=median,
                q25_us=q25,
                q75_us=q75,
                calls_per_repeat=calls,
                samples_us=values.tolist(),
            )
        )

    def measure(operation, function, library="torch-flash", calls=args.calls):
        try:
            samples = []
            for index in range(2 + args.repeats):
                block = 1 if index < 2 else calls
                start = perf_counter_ns()
                for _ in range(block):
                    result = function()
                samples.append(perf_counter_ns() - start)
            record(operation, library, samples, calls)
            return result
        except (ArithmeticError, ValueError, RuntimeError) as error:
            row["issues"].append(f"{library} {operation} {type(error).__name__}: {error}")
            return None

    other = measure("TP flash", lambda: reference.two_phase_tpflash(T, P, feed), "ThermoPack", 100)
    flash = measure("TP flash", lambda: tf.two_phase_flash(model, state))
    stability = measure("TPD", lambda: tf.tangent_plane_stability(model, state))
    if not args.tensor:
        row["decision"] = measure("stability decision", lambda: tf.is_stable_tp(model, state))
        if stability is not None and row["decision"] != stability.stable:
            row["issues"].append("decision_disagreement")
    if check is not None:
        decision = measure("stability decision", lambda: check(T, P, feed), "ThermoPack", 100)
        row["thermopack_stable"] = decision
        if decision is not None:
            if stability is not None and decision != stability.stable:
                row["issues"].append("stability_disagreement")
            if other is not None and decision != (other.phase != reference.TWOPH):
                row["issues"].append("thermopack_stability_phase_count")
    try:
        _verify(row, model, state, reference, other, flash, stability)
    except (ArithmeticError, ValueError, RuntimeError) as error:
        row["issues"].append(f"verification {type(error).__name__}: {error}")
    if not (args.tensor or args.no_grad) and flash is not None and flash.converged:
        forward, backward = [], []
        targets = tuple(x.clone().requires_grad_() for x in inputs)
        try:
            for _ in range(2 + args.repeats):
                grad_state = tf.ChemicalState(*targets)
                start = perf_counter_ns()
                result = tf.two_phase_flash(model, grad_state, raise_on_failure=True)
                forward.append(perf_counter_ns() - start)
                if result.nphases != flash.nphases:
                    raise ArithmeticError("Gradient tracking changed phase count")
                torch.testing.assert_close(
                    result.phase_fractions.detach(), flash.phase_fractions, rtol=0, atol=1e-12
                )
                if result.nphases == 2:
                    beta = result.phase_fractions[1]
                    start = perf_counter_ns()
                    gradients = torch.autograd.grad(beta, targets)
                    backward.append(perf_counter_ns() - start)
                    if not all(torch.isfinite(g).all() for g in gradients):
                        raise ArithmeticError("Nonfinite beta gradient")
                del result
            record("forward (grad)", "torch-flash", forward, 1)
            if backward:
                record("backward (beta)", "torch-flash", backward, 1)
                row["grad_beta"] = [g.tolist() for g in gradients]
                _check_derivatives(row, model, gradients)
        except (ArithmeticError, AssertionError, ValueError, RuntimeError) as error:
            row["issues"].append(f"gradient {type(error).__name__}: {error}")
    return row, timings


def main():
    """Print all state diagnostics, SI inputs and per-call timings as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tensor", action="store_true")
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--no-grad", action="store_true")
    parser.add_argument(
        "--external-stability",
        action="store_true",
        help="Benchmark the Boolean test from thermopack_stability.py",
    )
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--calls", type=int, default=1, help="Native flash and TPD calls per block")
    args = parser.parse_args()
    if args.calls < 1 or args.repeats < 1:
        parser.error("Both --calls and --repeats must be positive")
    tf.configure(device="cpu", dtype=torch.float64, num_threads=1, num_interop_threads=1)
    mixtures, checks, timings = [], [], []
    with ExitStack() as stack:
        if args.tensor:
            for module in ("two_phase", "stability"):
                stack.enter_context(
                    patch(
                        f"torch_flash.flash.{module}.scalar_equilibrium",
                        new=lambda *args: None,
                    )
                )
        for n in (3, 5, 8):
            model, reference, inputs = _models(n)
            mixtures.append(inputs)
            check = None
            if args.external_stability:
                from thermopack_stability import ThermoPackStability

                check = ThermoPackStability(reference)
            for T, P, feed in GRID if args.grid else DEFAULT:
                key = dict(ncomponents=n, T_K=T, P_Pa=P, feed=feed)
                row, samples = _benchmark(model, reference, key, args, check)
                # Keep a valid JSON record even when a numerical result is nonfinite.
                for field, value in row.items():
                    if (
                        isinstance(value, (float, list))
                        and field not in ("issues", "grad_beta")
                        and not np.isfinite(value).all()
                    ):
                        row["issues"].append(f"nonfinite {field}")
                        row[field] = None
                checks.append(row)
                timings.extend(samples)
    compiled = os.environ.get("TORCH_FLASH_NUMBA") == "1"
    packages = ["torch", "torch-flash", "thermopack", "numpy"]
    if compiled:
        packages.extend(("numba", "scipy"))
    report = dict(
        versions=dict(
            python=platform.python_version(),
            **{name: version(name) for name in packages},
        ),
        inputs=dict(
            model="cubic.pr-1978",
            mixing="vdW",
            volume_shift=False,
            R=R,
            mixtures=mixtures,
            dtype="torch.float64",
            threads=1,
            tensor=args.tensor,
            compiled=compiled,
            external_stability=args.external_stability,
            grid=args.grid,
            repeats=args.repeats,
            warmups_after_first=1,
            gradient_order=["T_K", "P_Pa", "feed_amounts"],
        ),
        checks=checks,
        timings=timings,
    )
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
