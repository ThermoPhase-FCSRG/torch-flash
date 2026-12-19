"""Compare homogeneous GERG-2008 results and CPU latency with teqp 0.23.2.

Run with pixi run -e benchmarks python scripts/benchmark_gerg_teqp.py.
Add --write-bank to regenerate the independent teqp values without timing.
All homogeneous calls start at prescribed T, molar density and composition.
Density recovery and binary equilibrium checks have no paired timing.

Kunz and Wagner (2012), doi:10.1021/je300655b. The scaled residual derivatives
Aij follow https://pages.nist.gov/teqp-docs/en/latest/derivs/derivs.html.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
from importlib.metadata import version
from itertools import product
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import teqp
import torch

import torch_flash as tf
from torch_flash.eos import GERG2008_COMPONENTS, gerg2008

SIZES = (2, 3, 5, 8, 21)
STATES = ((260.0, 100.0), (300.0, 1000.0), (320.0, 3000.0), (380.0, 6000.0), (420.0, 8000.0))
FRACTIONS = (0.9, 0.65)
RTOL, ATOL = 2e-12, 5e-14
BANK = Path(__file__).resolve().parents[1] / "tests/data/teqp_0.23.2_gerg2008.csv"


def _reference(names):
    labels = [s.replace("_", "-") if s.startswith("n_") else s.replace("_", "") for s in names]
    return teqp.make_model({"kind": "GERG2008resid", "model": {"names": labels}})


def _teqp_calls(model, T, rho, x):
    R = model.get_R(x)
    rhovec = rho * x

    def derivatives():
        # Kunz and Wagner, Eq. (18) and Table B2. Aij scales the derivatives
        # with respect to 1/T and density by (1/T)^i rho^j at fixed x.
        _, A01, A02 = model.get_Ar02n(T, rho, x)
        A11 = model.get_Ar11(T, rho, x)
        Z = 1 + A01
        return rho * R * T * Z, rho * R * (Z - A11), R * T * (1 + 2 * A01 + A02)

    return {
        "alpha_residual": lambda: model.get_Ar00(T, rho, x),
        "pressure": lambda: rho * R * T * (1 + model.get_Ar01(T, rho, x)),
        "pressure_and_derivatives": derivatives,
        "log_phi": lambda: np.log(model.get_fugacity_coefficients(T, rhovec)),
    }


def _native_calls(model, T, rho, x):
    v = rho.reciprocal()
    tg, rg, vg, ng = (value.clone().requires_grad_() for value in (T, rho, v, x))

    def derivatives():
        pressure = model.pressure(tg, rg.reciprocal(), x)
        return pressure.detach(), *torch.autograd.grad(pressure, (tg, rg))

    def log_phi():
        # Table B3 at one mole. Eq. (18) gives Z - 1 = -V d(A^r/RT)/dV.
        energy = model.residual_helmholtz_rt(T, vg, ng)
        dv, dn = torch.autograd.grad(energy, (vg, ng))
        return dn - torch.log1p(-v * dv)

    return {
        "alpha_residual": lambda: model.alpha_residual(T, rho, x),
        "pressure": lambda: model.pressure(T, v, x),
        "pressure_and_derivatives": derivatives,
        "log_phi": log_phi,
    }


def _measure(key, calls, repeats, *, paired_calls=None):
    """Alternate which library runs first in each block, with prepared inputs."""
    libraries = ("torch-flash", "teqp")
    block_sizes = (4, 100 if key["operation"] != "log_phi" else 10)
    if paired_calls is not None:
        block_sizes = (paired_calls, paired_calls)
    samples = [[], []]
    first = {}
    for index in range(repeats + 2):
        order = (index + key["case"]) % 2
        for i in (order, 1 - order):
            count = 1 if index < 2 else block_sizes[i]
            call = calls[i]
            start = perf_counter_ns()
            for _ in range(count):
                result = call()
            elapsed = (perf_counter_ns() - start) / (count * 1e3)
            values = np.asarray(result, dtype=np.float64)
            if index == 0:
                first[i] = values
            else:
                np.testing.assert_allclose(values, first[i], rtol=RTOL, atol=ATOL, equal_nan=False)
            samples[i].append(elapsed)
    timings = []
    for i, library in enumerate(libraries):
        warm = samples[i][2:]
        q25, median, q75 = np.percentile(warm, [25, 50, 75])
        timings.append(
            dict(
                key,
                library=library,
                first_us=samples[i][0],
                median_us=median,
                q25_us=q25,
                q75_us=q75,
                calls_per_repeat=block_sizes[i],
                samples_us=warm,
            )
        )
    return first[0], first[1], timings


def _cases():
    for n in SIZES:
        names = GERG2008_COMPONENTS[:n]
        reference = _reference(names)
        for methane, (T, rho) in product(FRACTIONS, STATES):
            x = np.array([methane] + [(1 - methane) / (n - 1)] * (n - 1))
            yield names, reference, T, rho, x


def _write_bank():
    rows = []
    for names, reference, T, rho, x in _cases():
        calls = _teqp_calls(reference, T, rho, x)
        p, dt, drho = calls["pressure_and_derivatives"]()
        alpha, log_phi = calls["alpha_residual"](), calls["log_phi"]()
        if not (p > 0 and drho > 0 and np.isfinite([p, dt, drho, alpha, *log_phi]).all()):
            raise ArithmeticError("Invalid teqp reference state")
        np.testing.assert_allclose(p, calls["pressure"](), rtol=RTOL, atol=0)
        row = dict(
            components="|".join(names),
            x="|".join(map(str, x)),
            T_K=T,
            rho_mol_m3=rho,
            R_J_mol_K=reference.get_R(x),
            Tr_K=reference.get_Tr(x),
            rhor_mol_m3=reference.get_rhor(x),
            alpha_residual=alpha,
            pressure_Pa=p,
            dp_dT_Pa_K=dt,
            dp_drho_Pa_m3_mol=drho,
            log_phi="|".join(map(str, log_phi)),
        )
        rows.append(row)
    with BANK.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _check_splits(cfg):
    """Audit both native phases in teqp. Its binary solver needs two initial density vectors."""
    results = []
    for names, T, P, z, liquid0, vapor0 in (
        (
            ("carbon_dioxide", "hydrogen"),
            260.0,
            4e6,
            [0.94, 0.06],
            [22400.0, 250.0],
            [1500.0, 700.0],
        ),
        (
            ("nitrogen", "carbon_dioxide"),
            285.0,
            6e6,
            [0.07, 0.93],
            [500.0, 18100.0],
            [500.0, 3800.0],
        ),
    ):
        reference = _reference(names)
        state = tf.ChemicalState(cfg.tensor(T), cfg.tensor(P), cfg.tensor(z))
        split = tf.two_phase_flash(
            gerg2008(names), state, check_stability=True, raise_on_failure=True, tolerance=1e-12
        )
        if not split.converged or split.nphases != 2:
            raise ArithmeticError("Expected a resolved binary split")
        phases = np.stack([phase.composition.numpy() for phase in split.phases])
        density = np.array([1 / float(phase.molar_volume) for phase in split.phases])
        fractions = split.phase_fractions.numpy()
        if not (density[0] > density[1] > 0 and np.all(phases > 0) and np.all(fractions > 0)):
            raise ArithmeticError("Nonphysical phase split")
        np.testing.assert_allclose([fractions.sum(), *phases.sum(axis=1)], 1, rtol=0, atol=2e-13)
        balance = float(np.max(abs(fractions @ phases - z)))
        checks = [_teqp_calls(reference, T, r, x) for r, x in zip(density, phases, strict=True)]
        closure = float(np.max([abs(call["pressure"]() / P - 1) for call in checks]))
        # At the common specified pressure, ln(P) cancels between phases.
        log_f = np.log(phases) + np.stack([call["log_phi"]() for call in checks])
        mismatch = float(np.max(abs(log_f[0] - log_f[1])))
        if not (closure < 1e-10 and mismatch < 1e-10 and balance < 1e-12):
            raise ArithmeticError("teqp rejected pressure, fugacity or balance closure")
        candidate = reference.mix_VLE_Tp(T, P, np.array(liquid0), np.array(vapor0))
        results.append(
            dict(
                components=names,
                T_K=T,
                P_Pa=P,
                z=z,
                phases=phases.tolist(),
                rho_mol_m3=density.tolist(),
                beta_vapor=float(fractions[1]),
                max_balance_error=balance,
                teqp_max_relative_pressure_error=closure,
                teqp_max_log_fugacity_error=mismatch,
                teqp_initial_rhovec_mol_m3=[liquid0, vapor0],
                teqp_solver_success=candidate.success,
                teqp_return_code=candidate.return_code.name,
                teqp_iterations=candidate.num_iter,
            )
        )
    return results


def main():
    """Print matched checks, unaggregated warm timings and first-call latencies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-bank", action="store_true")
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 1 or teqp.__version__ != "0.23.2":
        parser.error("Use positive --repeats and teqp 0.23.2")
    if args.write_bank:
        _write_bank()
        return
    cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1, num_interop_threads=1)
    checks, timings = [], []
    models = {}
    for case, (names, reference, T, rho, x) in enumerate(_cases()):
        n = len(names)
        if n not in models:
            models[n] = gerg2008(names)
        model = models[n]
        t, r, z = map(cfg.tensor, (T, rho, x))
        tr, rhor = model.reducing_functions(z)
        np.testing.assert_equal(float(model.gas_constant), reference.get_R(x))
        np.testing.assert_allclose(
            model.critical_temperature.numpy(), reference.get_Tcvec(), rtol=0, atol=0
        )
        np.testing.assert_allclose(
            model.critical_density.numpy(), 1 / np.array(reference.get_vcvec()), rtol=1e-14, atol=0
        )
        np.testing.assert_allclose(
            [float(tr), float(rhor)],
            [reference.get_Tr(x), reference.get_rhor(x)],
            rtol=1e-14,
            atol=0,
        )
        native = _native_calls(model, t, r, z)
        external = _teqp_calls(reference, T, rho, x)
        row = dict(
            case=case,
            ncomponents=n,
            components=names,
            T_K=T,
            rho_mol_m3=rho,
            composition=x.tolist(),
            Tr_K=float(tr),
            rhor_mol_m3=float(rhor),
            torch_flash={},
            teqp={},
            max_abs_error={},
        )
        for operation in native:
            key = dict(case=case, ncomponents=n, operation=operation)
            a, b, times = _measure(key, (native[operation], external[operation]), args.repeats)
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                raise ArithmeticError("Nonfinite homogeneous value")
            np.testing.assert_allclose(a, b, rtol=RTOL, atol=ATOL, err_msg=str(key))
            row["torch_flash"][operation] = a.tolist()
            row["teqp"][operation] = b.tolist()
            if operation == "pressure_and_derivatives":
                row["max_abs_error"]["dp_dT_Pa_K"] = float(abs(a[1] - b[1]))
                row["max_abs_error"]["dp_drho_Pa_m3_mol"] = float(abs(a[2] - b[2]))
                np.testing.assert_allclose(a[0], row["torch_flash"]["pressure"], rtol=RTOL, atol=0)
            else:
                row["max_abs_error"][operation] = float(np.max(np.abs(a - b)))
            timings.extend(times)
        pressure = row["teqp"]["pressure"]
        if not (pressure > 0 and row["teqp"]["pressure_and_derivatives"][2] > 0):
            raise ArithmeticError("Nonpositive pressure or isothermal slope")
        volume = model.molar_volume(t, cfg.tensor(pressure), z, "vapor")
        recovered = float(volume.reciprocal())
        recovered_pressure = _teqp_calls(reference, T, recovered, x)["pressure"]()
        row["relative_density_error"] = abs(recovered / rho - 1)
        row["relative_pressure_closure"] = abs(recovered_pressure / pressure - 1)
        np.testing.assert_allclose(
            [recovered, recovered_pressure], [rho, pressure], rtol=1e-10, atol=0
        )
        checks.append(row)
    report = dict(
        versions=dict(
            python=platform.python_version(),
            teqp=teqp.__version__,
            torch=str(torch.__version__),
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
            rtol=RTOL,
            atol=ATOL,
            pressure_and_derivatives=["pressure_Pa", "dp_dT_Pa_K", "dp_drho_Pa_m3_mol"],
            density_root="vapor",
        ),
        checks=checks,
        timings=timings,
        equilibrium=_check_splits(cfg),
    )
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
