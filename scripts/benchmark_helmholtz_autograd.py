"""Measure scalar Helmholtz autograd costs on the 80 states of study 39.

Only the combined calls produce the same outputs as teqp. Separate timings
measure construction of a fresh graph and repeated reverse passes through
one retained graph. The latter exclude scaling and fugacity reconstruction.
Higher derivatives use one interior state per family, with a forward-mode
check against the tensor equations. First calls are per task and state in a
shared process, with model construction and input preparation excluded.
"""

from __future__ import annotations

import argparse
import json
import platform
from importlib.metadata import version
from time import perf_counter_ns

import numpy as np
import teqp
import torch
from benchmark_gerg_teqp import ATOL, RTOL, _measure
from benchmark_helmholtz_kernels import _calls, _states

import torch_flash as tf

OPERATIONS = ("alpha_and_derivatives", "pressure_and_derivatives", "log_phi")
HIGHER_CASES = (32, 72)


def _problem(operation, model, t, rho, z):
    """Reconstruct the three study 39 outputs from scalar values and raw partials."""
    if operation == "log_phi":
        v = rho.reciprocal()

        def energy(volume, moles):
            return model.residual_helmholtz_rt(t, volume, moles)

        def log_phi(value, dv, dn):
            # Kunz and Wagner (2012), Table B3. At one mole, Z = 1 - V d(A^r/RT)/dV.
            return dn - torch.log1p(-v * dv)

        return energy, (v, z), log_phi
    if operation == "pressure_and_derivatives":

        def pressure(temperature, density):
            return model.pressure(temperature, density.reciprocal(), z)

        return pressure, (t, rho), lambda value, dt, drho: (value, dt, drho)

    def alpha(temperature, density):
        return model.alpha_residual(temperature, density, z)

    return alpha, (t, rho), lambda value, dt, drho: (value, -t * dt, rho * drho)


def _flat(values):
    if isinstance(values, torch.Tensor):
        values = (values,)
    return np.concatenate([v.detach().numpy().reshape(-1) for v in values])


def _check(values, target):
    if not (np.isfinite(values).all() and np.isfinite(target).all()):
        raise ArithmeticError("Nonfinite Helmholtz response")
    np.testing.assert_allclose(values, target, rtol=RTOL, atol=ATOL, equal_nan=False)
    return float(np.max(abs(values - target)))


def _time_stage(key, stage, call, args, timings):
    samples = []
    for block in range(args.repeats + 2):
        count = 1 if block < 2 else args.paired_calls
        start = perf_counter_ns()
        for _ in range(count):
            result = call()
        samples.append((perf_counter_ns() - start) / (count * 1e3))
        if block == 0:
            first = _flat(result)
        else:
            _check(_flat(result), first)
    q25, median, q75 = np.percentile(samples[2:], [25, 50, 75])
    timings.append(
        dict(
            key,
            stage=stage,
            library="torch-flash",
            calls_per_repeat=args.paired_calls,
            first_us=samples[0],
            samples_us=samples[2:],
            q25_us=q25,
            median_us=median,
            q75_us=q75,
        )
    )
    return result


def _split(key, problem, args, timings, row, combined, target):
    function, point, assemble = problem
    inputs = tuple(v.clone().requires_grad_() for v in point)
    value = _time_stage(key, "forward", lambda: function(*inputs), args, timings)
    first = _time_stage(
        key, "reverse", lambda: torch.autograd.grad(value, inputs, retain_graph=True), args, timings
    )
    operation = key["operation"]
    result = _flat(assemble(value, *first))
    _check(result, combined)
    row["split_max_abs_error"][operation] = _check(result, target)
    row["split"][operation] = result.tolist()
    if args.skip_higher_order or key["case"] not in HIGHER_CASES:
        return
    tracked = _time_stage(
        key,
        "first_create_graph",
        lambda: torch.autograd.grad(value, inputs, retain_graph=True, create_graph=True),
        args,
        timings,
    )
    second = _time_stage(
        key,
        "second_reverse",
        lambda: torch.autograd.grad(tracked[0], inputs, retain_graph=True),
        args,
        timings,
    )
    # Reverse-over-reverse gives the first row of the scalar Hessian. Check
    # the corresponding column by forward-over-reverse on the tensor path.
    direction = torch.ones_like(point[0]), torch.zeros_like(point[1])
    grad = torch.func.grad(function, argnums=(0, 1))
    tensor_first, tensor_second = torch.func.jvp(grad, point, direction)
    _check(_flat(assemble(value, *tracked)), target)
    _check(_flat(tracked), _flat(first))
    row["higher_order"][operation] = dict(
        first=_flat(tracked).tolist(),
        tensor_first=_flat(tensor_first).tolist(),
        second=_flat(second).tolist(),
        tensor_second=_flat(tensor_second).tolist(),
        first_max_abs_error=_check(_flat(tracked), _flat(tensor_first)),
        second_max_abs_error=_check(_flat(second), _flat(tensor_second)),
    )


def main():
    """Print matched comparisons, graph timings and accuracy checks as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--paired-calls", type=int, default=100)
    parser.add_argument("--skip-higher-order", action="store_true")
    args = parser.parse_args()
    if min(args.repeats, args.paired_calls) < 1 or teqp.__version__ != "0.23.2":
        parser.error("Use positive repeat and call counts with teqp 0.23.2")
    cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1, num_interop_threads=1)
    checks, timings, models = [], [], {}
    for case, (family, source, names, reference, T, rho, x) in enumerate(_states()):
        key = family, names
        if key not in models:
            factory = tf.gerg2008 if family == "GERG-2008" else tf.eoscg2021
            models[key] = factory(names)
        model = models[key]
        t, r, z = map(cfg.tensor, (T, rho, x))
        np.testing.assert_equal(float(model.gas_constant), reference.get_R(x))
        np.testing.assert_equal(model.critical_temperature.numpy(), reference.get_Tcvec())
        np.testing.assert_allclose(
            model.critical_density.numpy(), 1 / np.array(reference.get_vcvec()), rtol=1e-14, atol=0
        )
        np.testing.assert_allclose(
            [float(v) for v in model.reducing_functions(z)],
            [reference.get_Tr(x), reference.get_rhor(x)],
            rtol=1e-14,
            atol=0,
        )
        label = dict(case=case, model=family, ncomponents=len(names))
        row = dict(
            label,
            components=names,
            reference=source,
            R_J_mol_K=reference.get_R(x),
            T_K=T,
            rho_mol_m3=rho,
            composition=x.tolist(),
            torch_flash={},
            teqp={},
            max_abs_error={},
            split={},
            split_max_abs_error={},
            higher_order={},
        )
        native, external = _calls(model, reference, T, rho, x, cfg)
        for op in OPERATIONS:
            task = dict(label, operation=op)
            a, b, samples = _measure(
                dict(task, stage="combined"),
                (native[op], external[op]),
                args.repeats,
                paired_calls=args.paired_calls,
            )
            timings.extend(samples)
            row["max_abs_error"][op] = _check(a, b)
            row["torch_flash"][op] = a.tolist()
            row["teqp"][op] = b.tolist()
            _split(task, _problem(op, model, t, r, z), args, timings, row, a, b)
        for backend in ("torch_flash", "teqp", "split"):
            pressure, _, slope = row[backend]["pressure_and_derivatives"]
            if not (pressure > 0 and slope > 0):
                raise ArithmeticError(f"Invalid homogeneous point at {case}")
        checks.append(row)
    report = dict(
        versions=dict(
            python=platform.python_version(),
            torch=str(torch.__version__),
            teqp=teqp.__version__,
            numpy=np.__version__,
            torch_flash=version("torch-flash"),
        ),
        inputs=dict(
            dtype="float64",
            device="cpu",
            threads=1,
            repeats=args.repeats,
            paired_calls=args.paired_calls,
            warmups_after_first=1,
            rtol=RTOL,
            atol=ATOL,
            alpha_and_derivatives=["Ar00", "Ar10", "Ar01"],
            pressure_and_derivatives=["pressure_Pa", "dp_dT_Pa_K", "dp_drho_Pa_m3_mol"],
            higher_cases=[] if args.skip_higher_order else HIGHER_CASES,
            reverse_inputs=dict(
                alpha_and_derivatives=["T", "rho"],
                pressure_and_derivatives=["T", "rho"],
                log_phi=["V", "n_i"],
            ),
            second_reverse="gradient of first raw partial with respect to all reverse inputs",
        ),
        checks=checks,
        timings=timings,
    )
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
