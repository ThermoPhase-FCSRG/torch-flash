"""Time both generic gradients and the external-RT HVP from study 46.

Each call starts from prepared inputs, constructs a new scalar objective and
uses torch.autograd.grad. The default sums batch outputs. --unit-seed passes
ones directly for both scalar and vector outputs. The HVP differentiates
the first gradient with a prescribed direction. Only the thermodynamic
calculations have a paired teqp reference.

After all scalar pairs, time the same reverse passes on simple linear and
quadratic functions. These controls have different graphs and do not establish
a lower bound on latency. Finally, compare each ten-state batch with ten
individual teqp calls. Batch times refer to the entire batch.

Run in the benchmarks environment with teqp 0.23.2. A short check uses
--binary-gerg --repeats 1 --paired-calls 1 --batch-repeats 1 --batch-calls 1.
"""

from __future__ import annotations

import argparse
import json
import platform

import numpy as np
import teqp
import torch
from benchmark_gerg_teqp import ATOL, RTOL
from benchmark_helmholtz_autograd import _check, _time_stage
from benchmark_helmholtz_hvp import _direction, _reverse_calls
from benchmark_helmholtz_kernels import _states
from benchmark_helmholtz_operators import _pair, _reference_calls

import torch_flash as tf

TASKS = (("hvp", "external_rt"), ("gradient", "autograd"), ("gradient", "external_rt"))
BATCH_SIZE = 10


def _check_model(model, reference, x):
    """Verify constants and reducing functions before comparing derivatives."""
    composition = x.numpy()
    np.testing.assert_equal(float(model.gas_constant), reference.get_R(composition))
    np.testing.assert_equal(model.critical_temperature.numpy(), reference.get_Tcvec())
    np.testing.assert_allclose(
        model.critical_density.numpy(), 1 / np.array(reference.get_vcvec()), rtol=1e-14, atol=0
    )
    np.testing.assert_allclose(
        [float(v) for v in model.reducing_functions(x)],
        [reference.get_Tr(composition), reference.get_rhor(composition)],
        rtol=1e-14,
        atol=0,
    )


def _controls(row, cfg, args, controls):
    """Match the state, input shape, direction and number of reverse passes."""
    c = cfg.tensor(row["composition"]) * row["rho_mol_m3"]
    d = cfg.tensor(row["direction"])
    rt = row["R_J_mol_K"] * cfg.tensor(row["T_K"])
    seed = rt.new_ones(()) if args.unit_seed else None
    quadratic, _ = _reverse_calls(lambda x: rt * torch.dot(x, x), (c,), (d,), seed)
    c.requires_grad_()

    def linear():
        return torch.autograd.grad(c.sum(), c, seed)[0]

    label = {key: row[key] for key in ("case", "model", "ncomponents")}

    def scaled_linear():
        return torch.autograd.grad(rt * c.sum(), c, seed)[0]

    calls = {
        ("hvp", "external_rt"): (quadratic, (2 * rt * d,)),
        ("gradient", "autograd"): (linear, torch.ones_like(c)),
        ("gradient", "external_rt"): (scaled_linear, rt.expand_as(c)),
    }

    for operation, stage in TASKS:
        call, target = calls[operation, stage]
        result = _time_stage(dict(label, operation=operation), stage, call, args, controls)
        controls[-1]["library"] = "torch"
        torch.testing.assert_close(result, target, rtol=0, atol=0)
        vector = result[0] if operation == "hvp" else result
        row["control"][f"{operation}.{stage}"] = vector.tolist()


def _batch(rows, model, reference, cfg, args, timings):
    """Check each row against both the teqp loop and the original scalar references."""
    first = rows[0]
    if any(
        row["components"] != first["components"] or row["model"] != first["model"] for row in rows
    ):
        raise ValueError("Every state in a batch must use the same mixture and model")
    temperatures = [row["T_K"] for row in rows]
    densities = np.array([row["rho_mol_m3"] for row in rows])
    concentrations = densities[:, None] * np.array([row["composition"] for row in rows])
    directions = np.array([row["direction"] for row in rows])
    states = tuple(zip(temperatures, concentrations, directions, strict=True))
    t = cfg.tensor(temperatures)
    c = cfg.tensor(concentrations).requires_grad_()
    d = cfg.tensor(directions).contiguous()
    calls = _objectives(model, t, c, d, args.unit_seed)

    def reference_gradient():
        return tuple(reference.build_Psir_gradient_autodiff(T, point) for T, point, _ in states)

    def reference_hvp():
        return tuple(reference.build_Psir_Hessian_autodiff(T, point) @ v for T, point, v in states)

    label = {key: first[key] for key in ("case", "model", "ncomponents")}
    label["batch_size"] = len(rows)
    result = dict(
        label,
        cases=[row["case"] for row in rows],
        components=first["components"],
        torch_flash={},
        teqp={},
        max_abs_error={},
    )
    reference_calls = {"gradient": reference_gradient, "hvp": reference_hvp}
    for operation, stage in TASKS:
        pair = calls[operation, stage], reference_calls[operation]
        _pair(label, operation, stage, pair, args, timings, result)
        task = f"{operation}.{stage}"
        target = np.array([row["teqp"][task] for row in rows])
        for library in ("teqp", "torch_flash"):
            values = np.array(result[library][task]).reshape(c.shape)
            _check(values, target)
            result[library][task] = values.tolist()
    return result


def _objectives(model, t, c, d, unit_seed):
    """Build the same three calls for one state or an independent batch."""
    v = t.new_tensor(1.0)
    rt = float(model.gas_constant) * t
    c.requires_grad_()
    seed = torch.ones_like(t) if unit_seed else None
    reduce_batch = t.ndim > 0 and seed is None

    def density_gradient():
        energy = model.residual_helmholtz_density(t, c)
        return torch.autograd.grad(energy.sum() if reduce_batch else energy, c, seed)[0]

    def external(n):
        # At V = 1 m³, c and n have the same numerical values.
        energy = rt * model.residual_helmholtz_rt(t, v, n)
        return energy.sum() if reduce_batch else energy

    def amount_gradient():
        return torch.autograd.grad(external(c), c, seed)[0]

    product, _ = _reverse_calls(external, (c.detach(),), (d,), seed)
    return {
        ("gradient", "autograd"): density_gradient,
        ("gradient", "external_rt"): amount_gradient,
        ("hvp", "external_rt"): product,
    }


def main():
    """Print checked values, first calls and individual warm blocks in microseconds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--paired-calls", type=int, default=25)
    parser.add_argument("--unit-seed", action="store_true")
    parser.add_argument("--binary-gerg", action="store_true")
    parser.add_argument("--skip-batches", action="store_true")
    parser.add_argument("--batch-repeats", type=int, default=5)
    parser.add_argument("--batch-calls", type=int, default=3)
    args = parser.parse_args()
    if (
        min(args.repeats, args.paired_calls, args.batch_repeats, args.batch_calls) < 1
        or teqp.__version__ != "0.23.2"
    ):
        parser.error("Use positive repeat and call counts with teqp 0.23.2")
    cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1, num_interop_threads=1)
    models, references = {}, {}
    checks, timings, controls = [], [], []
    for case, (family, source, names, reference, T, rho, x) in enumerate(_states()):
        if args.binary_gerg and case >= 10:
            break
        key = family, names
        if key not in models:
            factory = tf.gerg2008 if family == "GERG-2008" else tf.eoscg2021
            models[key] = factory(names)
            references[key] = reference
        model = models[key]
        t, density, composition = map(cfg.tensor, (T, rho, x))
        _check_model(model, reference, composition)
        label = dict(case=case, model=family, ncomponents=len(names))
        d = _direction(len(names))
        row = dict(
            label,
            components=names,
            reference=source,
            R_J_mol_K=reference.get_R(x),
            T_K=T,
            rho_mol_m3=rho,
            composition=x.tolist(),
            direction=d.tolist(),
            torch_flash={},
            teqp={},
            control={},
            max_abs_error={},
        )
        operators = _objectives(model, t, density * composition, cfg.tensor(d), args.unit_seed)
        external = _reference_calls(reference, T, rho, x, d)
        for operation, stage in TASKS:
            calls = operators[operation, stage], external[operation]
            _pair(label, operation, stage, calls, args, timings, row)
            if len(row["torch_flash"][f"{operation}.{stage}"]) != len(names):
                raise ArithmeticError(f"Expected one entry per component at {label}")

        # Check the state outside the paired timings, as in study 46.
        pressure = np.asarray(model.pressure_and_derivatives(t, density, composition))
        target = np.asarray(external["pressure"]())
        _check(pressure, target)
        if not (pressure[[0, 2]] > 0).all() or not (target[[0, 2]] > 0).all():
            raise ArithmeticError(f"Nonpositive pressure or isothermal slope at {label}")
        row["pressure_Pa"], _, row["dp_drho_Pa_m3_mol"] = pressure.tolist()
        checks.append(row)
    if len(checks) != (10 if args.binary_gerg else 80):
        raise ArithmeticError("Unexpected number of states")
    for row in checks:
        _controls(row, cfg, args, controls)
    batches, batch_timings = [], []
    if not args.skip_batches:
        batch_args = argparse.Namespace(
            repeats=args.batch_repeats, paired_calls=args.batch_calls, unit_seed=args.unit_seed
        )
        for start in range(0, len(checks), BATCH_SIZE):
            rows = checks[start : start + BATCH_SIZE]
            key = rows[0]["model"], rows[0]["components"]
            batches.append(
                _batch(rows, models[key], references[key], cfg, batch_args, batch_timings)
            )
    report = dict(
        versions=dict(
            python=platform.python_version(),
            torch=str(torch.__version__),
            teqp=teqp.__version__,
            numpy=np.__version__,
            torch_flash=tf.__version__,
        ),
        inputs=dict(
            dtype="float64",
            device="cpu",
            threads=1,
            repeats=args.repeats,
            paired_calls=args.paired_calls,
            binary_gerg=args.binary_gerg,
            skip_batches=args.skip_batches,
            unit_seed=args.unit_seed,
            batch_size=BATCH_SIZE,
            batch_repeats=args.batch_repeats,
            batch_calls=args.batch_calls,
            warmups_after_first=1,
            rtol=RTOL,
            atol=ATOL,
            volume_m3=1.0,
            gradient="Residual chemical potentials from either energy in J/mol",
            hvp="Hessian of RT times the reduced extensive energy applied to d, J/mol per step",
            teqp_hvp="build_Psir_Hessian_autodiff(T, c) @ d with prepared NumPy arrays",
            controls={
                "gradient.autograd": "sum(c)",
                "gradient.external_rt": "RT * sum(n)",
                "hvp.external_rt": "RT * dot(c, c)",
            },
        ),
        checks=checks,
        timings=timings,
        controls=controls,
        batches=batches,
        batch_timings=batch_timings,
    )
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
