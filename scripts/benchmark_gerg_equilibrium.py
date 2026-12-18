"""Time two seeded binary GERG-2008 solves with identical SciPy drivers.

Both backends supply pressure and log fugacity coefficients at prescribed
temperature, density and composition. The timings include the NumPy bridge.
A local stationary point on a specified density branch does not establish
global stability. The two public torch-flash searches are separate context.
"""

from __future__ import annotations

import argparse
import json
import platform
from importlib.metadata import version
from time import perf_counter_ns

import numpy as np
import scipy
import teqp
import torch
from benchmark_gerg_teqp import _native_calls, _reference, _teqp_calls
from scipy.optimize import root

import torch_flash as tf
from torch_flash.eos import gerg2008

# Same feeds and initial partial densities as benchmark_gerg_teqp._check_splits.
CASES = (
    (("carbon_dioxide", "hydrogen"), 260.0, 4e6, [0.94, 0.06], [22400, 250], [1500, 700]),
    (("nitrogen", "carbon_dioxide"), 285.0, 6e6, [0.07, 0.93], [500, 18100], [500, 3800]),
)
OPTIONS = {"xtol": 1e-12, "maxfev": 100}
PUBLIC_TOL = 1e-12


def _solve(residual, initial):
    result = root(residual, np.log(initial), method="hybr", options=OPTIONS)
    if not result.success or not np.max(abs(result.fun)) < 1e-10:
        raise ArithmeticError(f"Local solve failed: {result.message}, residual {result.fun}")
    return result


def _local_calls(thermo, P, z, liquid, vapor):
    def phase(partial):
        rho = partial.sum()
        x = partial / rho
        calls = thermo(rho, x)
        # The common ln(P) cancels at pressure closure. Michelsen (1982), I, Eq. (11).
        return float(calls["pressure"]()) / P - 1, np.log(x) + np.asarray(calls["log_phi"]())

    def vle():
        def residual(u):
            densities = np.exp(u)
            pl, hl = phase(densities[:2])
            pv, hv = phase(densities[2:])
            return [pl, pv, *(hl - hv)]

        result = _solve(residual, np.concatenate((liquid, vapor)))
        partial = np.exp(result.x).reshape(2, 2)
        rho = partial.sum(axis=1)
        x, y = partial / rho[:, None]
        beta = (z[0] - x[0]) / (y[0] - x[0])
        return dict(
            nfev=result.nfev,
            max_relative_pressure_error=max(abs(result.fun[:2])),
            max_log_fugacity_error=max(abs(result.fun[2:])),
            rho_mol_m3=rho.tolist(),
            phases=[x.tolist(), y.tolist()],
            beta_vapor=beta,
        )

    def tpd():
        def feed_pressure(u):
            return [float(thermo(np.exp(u[0]), z)["pressure"]()) / P - 1]

        feed = _solve(feed_pressure, [sum(vapor)])
        rho = np.exp(feed.x[0])
        reference = np.log(z) + np.asarray(thermo(rho, z)["log_phi"]())

        def residual(u):
            pressure, h = phase(np.exp(u))
            delta = h - reference
            # Gibbs-Duhem at fixed T,P gives d(TPD)/dx1 = delta_1 - delta_2.
            return [pressure, delta[0] - delta[1]]

        result = _solve(residual, liquid)
        trial = np.exp(result.x)
        x = trial / trial.sum()
        delta = np.log(x) + np.asarray(thermo(trial.sum(), x)["log_phi"]()) - reference
        return dict(
            nfev=feed.nfev + result.nfev,
            feed_nfev=feed.nfev,
            max_relative_pressure_error=max(abs(feed.fun[0]), abs(result.fun[0])),
            stationarity_error=abs(result.fun[1]),
            rho_mol_m3=[rho, trial.sum()],
            trial_composition=x.tolist(),
            tpd=x @ delta,
        )

    return {"local_vle": vle, "local_tpd": tpd}


def _measure(case, operation, calls, repeats, timings):
    """Keep the first call separate, warm once, then alternate backend order."""
    samples = {name: [] for name in calls}
    first = {}
    for i in range(repeats + 2):
        order = list(calls) if (i + case) % 2 == 0 else list(reversed(calls))
        for name in order:
            call = calls[name]
            start = perf_counter_ns()
            value = call()
            samples[name].append((perf_counter_ns() - start) / 1e3)
            if len(calls) == 1:
                value = _public_record(operation, value)
            if not i:
                first[name] = value
            elif value != first[name]:
                raise ArithmeticError(f"Nonrepeatable {operation} with {name}")
    for name, times in samples.items():
        q25, median, q75 = np.percentile(times[2:], [25, 50, 75])
        timings.append(
            dict(
                case=case,
                operation=operation,
                library=name,
                paired=len(calls) == 2,
                first_us=times[0],
                q25_us=q25,
                median_us=median,
                q75_us=q75,
                samples_us=times[2:],
            )
        )
    return first


def _check_split(split, z, P, external):
    rho = split["rho_mol_m3"]
    phases = np.array(split["phases"])
    beta = split["beta_vapor"]
    if not (rho[0] > rho[1] > 0 and np.all(phases > 0) and 0 < beta < 1):
        raise ArithmeticError("Expected two distinct phases and an interior vapor fraction")
    np.testing.assert_allclose(phases.sum(axis=1), 1, rtol=0, atol=2e-13)
    balance = np.array([1 - beta, beta]) @ phases - z
    np.testing.assert_allclose(balance, 0, rtol=0, atol=1e-12)
    split["max_balance_error"] = max(abs(balance))
    calls = [external(r, x) for r, x in zip(rho, phases, strict=True)]
    pressure_error = max(abs(call["pressure"]() / P - 1) for call in calls)
    log_f = np.log(phases) + np.stack([call["log_phi"]() for call in calls])
    mismatch = max(abs(log_f[0] - log_f[1]))
    if not (pressure_error < 1e-10 and mismatch < 1e-10):
        raise ArithmeticError("Pressure or fugacity closure failed in teqp")
    split.update(
        teqp_max_relative_pressure_error=pressure_error, teqp_max_log_fugacity_error=mismatch
    )


def _diagnose(model, state, result):
    """Audit feed and trial roots with torch-flash outside the timed calls."""
    t, p, z = state.temperature, state.pressure, state.composition
    trial = t.new_tensor(result["trial_composition"])
    np.testing.assert_allclose(float(trial.sum()), 1, rtol=0, atol=2e-13)
    if not (torch.all(trial > 0) and result["tpd"] < 0):
        raise ArithmeticError("Expected an interior, negative TPD stationary point")
    potentials = []
    for i, (label, x) in enumerate((("feed", z), ("trial", trial))):
        if "rho_mol_m3" in result:
            rho = t.new_tensor(result["rho_mol_m3"][i])
        else:
            rho = model.molar_volume(t, p, x, "stable").reciprocal()
        calls = _native_calls(model, t, rho, x)
        pressure, _, slope = calls["pressure_and_derivatives"]()
        cv = model.molar_heat_capacity_cv(t, rho, x)
        np.testing.assert_allclose(float(pressure / p), 1, rtol=0, atol=1e-10)
        if not (rho > 0 and slope > 0 and cv > 0):
            raise ArithmeticError("Nonpositive density, pressure slope or heat capacity")
        h = x.log() + calls["log_phi"]()
        potentials.append(h)
        result[label] = dict(
            rho_mol_m3=float(rho),
            dp_drho_Pa_m3_mol=float(slope),
            cv_J_mol_K=float(cv),
            sum_x_log_x_phi=float(x @ h),
        )
    delta = potentials[1] - potentials[0]
    np.testing.assert_allclose(delta.numpy(), result["tpd"], rtol=0, atol=1e-10)


def _public_record(operation, result):
    if operation == "public_tp_flash":
        if not result.converged or result.nphases != 2:
            raise ArithmeticError("Public TP flash failed")
        np.testing.assert_allclose(float(result.phase_fractions.sum()), 1, rtol=0, atol=2e-13)
        return dict(
            rho_mol_m3=[1 / float(phase.molar_volume) for phase in result.phases],
            phases=[phase.composition.tolist() for phase in result.phases],
            beta_vapor=float(result.phase_fractions[1]),
        )
    if not result.converged or result.stable:
        raise ArithmeticError("Expected a converged negative TPD")
    return dict(
        trial_composition=result.trial_composition.tolist(),
        tpd=float(result.minimum_tpd),
        iterations=result.iterations,
    )


def _case(case, inputs, cfg, repeats, timings):
    names, T, P, composition, liquid, vapor = inputs
    z = np.array(composition)
    state = tf.ChemicalState(cfg.tensor(T), cfg.tensor(P), cfg.tensor(z))
    model, reference = gerg2008(names), _reference(names)
    np.testing.assert_equal(float(model.gas_constant), reference.get_R(z))

    def native(rho, x):
        return _native_calls(
            model, state.temperature, state.temperature.new_tensor(rho), torch.from_numpy(x)
        )

    def external(rho, x):
        return _teqp_calls(reference, T, rho, x)

    def public_vle():
        return tf.two_phase_flash(
            model, state, check_stability=True, raise_on_failure=True, tolerance=PUBLIC_TOL
        )

    def public_tpd():
        return tf.tangent_plane_stability(model, state, tolerance=PUBLIC_TOL)

    row = dict(
        case=case,
        components=names,
        T_K=T,
        P_Pa=P,
        z=composition,
        initial_rhovec_mol_m3=[liquid, vapor],
    )
    a, b = (_local_calls(f, P, z, liquid, vapor) for f in (native, external))
    for op in a:
        row[op] = _measure(case, op, {"torch-flash": a[op], "teqp": b[op]}, repeats, timings)
    for op, call in (("public_tp_flash", public_vle), ("public_tpd", public_tpd)):
        row[op] = _measure(case, op, {"torch-flash": call}, repeats, timings)["torch-flash"]

    for split in (*row["local_vle"].values(), row["public_tp_flash"]):
        _check_split(split, z, P, external)
    for op, keys in (
        ("local_vle", ("rho_mol_m3", "phases", "beta_vapor")),
        ("local_tpd", ("rho_mol_m3", "trial_composition", "tpd")),
    ):
        for key in keys:
            np.testing.assert_allclose(
                row[op]["torch-flash"][key], row[op]["teqp"][key], rtol=2e-12, atol=1e-13
            )
    public, local = row["public_tp_flash"], row["local_vle"]["teqp"]
    np.testing.assert_allclose(public["rho_mol_m3"], local["rho_mol_m3"], rtol=1e-10, atol=0)
    for key in ("phases", "beta_vapor"):
        np.testing.assert_allclose(public[key], local[key], rtol=0, atol=1e-10)
    for stationary in (*row["local_tpd"].values(), row["public_tpd"]):
        _diagnose(model, state, stationary)
    # Compare the explicit liquid request with homogeneous root selection
    # at that same composition. Local equal-fugacity solutions need not
    # minimize Gibbs energy over all formal roots of the model.
    x = np.array(public["phases"][0])
    t, p = state.temperature, state.pressure
    selected = model.molar_volume(t, p, cfg.tensor(x), "stable").reciprocal().item()
    row["liquid_roots"] = {}
    for label, density in (("liquid", public["rho_mol_m3"][0]), ("stable", selected)):
        calls = external(density, x)
        pressure, _, slope = calls["pressure_and_derivatives"]()
        np.testing.assert_allclose(pressure / P, 1, rtol=0, atol=1e-10)
        phi = calls["log_phi"]()
        np.testing.assert_allclose(
            phi, native(density, x)["log_phi"]().numpy(), rtol=2e-12, atol=1e-13
        )
        row["liquid_roots"][label] = dict(
            rho_mol_m3=density,
            dp_drho_Pa_m3_mol=slope,
            cv_J_mol_K=model.molar_heat_capacity_cv(t, cfg.tensor(density), cfg.tensor(x)).item(),
            sum_x_log_x_phi=float(x @ (np.log(x) + phi)),
        )
    return row


def main():
    """Print the checked solutions and CPU samples without machine identifiers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 1 or teqp.__version__ != "0.23.2":
        parser.error("Use positive --repeats and teqp 0.23.2")
    cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1, num_interop_threads=1)
    timings = []
    checks = [_case(i, case, cfg, args.repeats, timings) for i, case in enumerate(CASES)]
    report = dict(
        versions=dict(
            python=platform.python_version(),
            teqp=teqp.__version__,
            torch=str(torch.__version__),
            scipy=scipy.__version__,
            numpy=np.__version__,
            torch_flash=version("torch-flash"),
        ),
        inputs=dict(
            model="GERG2008resid",
            R=8.314472,
            dtype="float64",
            device="cpu",
            threads=1,
            repeats=args.repeats,
            warmups_after_first=1,
            solver="scipy.optimize.root(hybr)",
            options=OPTIONS,
            public_tolerance=PUBLIC_TOL,
            tpd_feed_seed="vapor total density",
            tpd_trial_seed="liquid partial densities",
            tpd_diagnostics="torch-flash",
        ),
        checks=checks,
        timings=timings,
    )
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
