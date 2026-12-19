"""Measure CPU Hessian-vector products on the 80 states of study 41.

The concentration timings pair torch-flash with teqp's dense residual
Helmholtz Hessian followed by the same matrix-vector product. Inputs are
prepared CPU tensors or NumPy arrays before timing. Mixed pressure products
use a tensor JVP for verification only. A second_reverse timing measures
reuse of the first gradient graph and has no paired reference timing.
"""

from __future__ import annotations

import argparse
import json
import platform
from functools import partial
from importlib.metadata import version

import numpy as np
import teqp
import torch
from benchmark_gerg_teqp import ATOL, RTOL, _measure
from benchmark_helmholtz_autograd import _check, _flat, _time_stage
from benchmark_helmholtz_kernels import _states

import torch_flash as tf


def _direction(n):
    """Use a dense, unit-norm direction with nonzero total density change."""
    vector = np.arange(1, n + 1, dtype=np.float64)
    vector[1::2] *= -1
    return vector / np.linalg.norm(vector)


def _reverse_calls(function, point, direction, seed_one=None):
    """Use a scalar seed of one, then the requested cotangents for the gradient."""
    inputs = tuple(v.clone().requires_grad_() for v in point)
    for active, seed in zip(inputs, direction, strict=True):
        if active.shape != seed.shape or active.dtype != seed.dtype or seed.requires_grad:
            raise ValueError("Invalid direction for active inputs")

    def gradient():
        return torch.autograd.grad(
            function(*inputs), inputs, grad_outputs=seed_one, create_graph=True
        )

    def combined():
        return torch.autograd.grad(gradient(), inputs, grad_outputs=direction)

    def retained():
        return partial(
            torch.autograd.grad, gradient(), inputs, grad_outputs=direction, retain_graph=True
        )

    return combined, retained


def _checked_parts(values, point):
    for value, active in zip(values, point, strict=True):
        if value.shape != active.shape or value.dtype != active.dtype:
            raise ArithmeticError("Hessian product shape or precision differs from its input")
    return _flat(values)


def _concentrations(model, reference, t, rho, x, direction, row, label, args, timings):
    operation = "psir_hvp"
    task = dict(label, operation=operation)
    concentrations = rho * x
    volume = t.new_tensor(1.0)
    rt = float(model.gas_constant) * t

    def psir(amounts):
        # Kunz and Wagner (2012), Eq. (10), Neumann et al. (2023), Eq. (3).
        # Psi^r = A^r/V. At V = 1 m³, n_i and rho_i are numerically equal.
        return rt * model.residual_helmholtz_rt(t, volume, amounts)

    point = (concentrations,)
    combined, retained = _reverse_calls(psir, point, (direction,))
    temperature = t.item()
    partial_densities, vector = concentrations.numpy(), direction.numpy()

    def external():
        return reference.build_Psir_Hessian_autodiff(temperature, partial_densities) @ vector

    def matrix():
        return model.residual_helmholtz_density_hessian(t, concentrations) @ direction

    calls = {"combined": lambda: combined()[0], "matrix": matrix}
    if args.density:
        # Both scalar expressions use the exact same pair of autograd.grad calls.
        density, _ = _reverse_calls(
            partial(model.residual_helmholtz_density, t), point, (direction,)
        )
        calls["density"] = lambda: density()[0]
        row["density"] = {}
        # Explicit scalar cotangent. Only the constant is prepared in advance.
        seeded, _ = _reverse_calls(
            partial(model.residual_helmholtz_density, t), point, (direction,), volume
        )
        calls["seeded"] = lambda: seeded()[0]
        row["seeded"] = {}
    if args.direct:
        calls["direct"] = partial(
            model.residual_helmholtz_density_hvp, t, concentrations, direction
        )
    if args.external_rt:
        # Keep the multiplication inside the objective for both calls.
        # Only the scalar cotangent of one is prepared outside the timer.
        external_seeded, _ = _reverse_calls(psir, point, (direction,), t.new_ones(()))
        calls["external_seeded"] = lambda: external_seeded()[0]
        row["external_seeded"] = {}
    for stage, call in calls.items():
        actual, target, samples = _measure(
            dict(task, stage=stage), (call, external), args.repeats, paired_calls=args.paired_calls
        )
        timings.extend(samples)
        if actual.shape != vector.shape or target.shape != vector.shape:
            raise ArithmeticError(f"Expected one product entry per component at {task}")
        error = _check(actual, target)
        if stage == "combined":
            row["torch_flash"][operation] = actual.tolist()
            row["teqp"][operation] = target.tolist()
            row["max_abs_error"][operation] = error
        else:
            _check(actual, np.asarray(row["torch_flash"][operation]))
            _check(target, np.asarray(row["teqp"][operation]))
            row[stage][operation] = actual.tolist()
            row["max_abs_error"][stage] = error

    if args.density:
        # Control for two engine calls. It has a different graph and no EoS,
        # so report it separately from comparisons with teqp.
        quadratic, _ = _reverse_calls(lambda c: torch.dot(c, c), point, (direction,))
        control = _time_stage(
            dict(label, operation="quadratic"), "combined", quadratic, args, timings
        )
        torch.testing.assert_close(control[0], 2 * direction, rtol=0, atol=0)
    if args.external_rt:
        # This polynomial has no thermodynamic parameters. Its gradient
        # graph differs from that of the Helmholtz objective.
        scaled_dot, _ = _reverse_calls(lambda c: rt * torch.dot(c, c), point, (direction,))
        control = _time_stage(
            dict(label, operation="scaled_dot"), "combined", scaled_dot, args, timings
        )
        torch.testing.assert_close(control[0], 2 * rt * direction, rtol=0, atol=0)
    result = _time_stage(task, "second_reverse", retained(), args, timings)
    value = _checked_parts(result, point)
    _check(value, np.asarray(row["torch_flash"][operation]))
    _check(value, np.asarray(row["teqp"][operation]))
    row["second_reverse"][operation] = value.tolist()


def _mixed_pressure(model, t, rho, x, direction, row, label, args, timings):
    operation = "pressure_hvp"
    task = dict(label, operation=operation)
    # The unnormalized amounts start at one mole in total. Temperature,
    # molar density and each amount vary independently.
    point = (t, rho, x)
    seeds = (t.new_tensor(1.0), 0.01 * rho, 0.01 * direction)
    row["pressure_direction"] = _flat(seeds).tolist()

    def pressure(temperature, density, amounts):
        return model.pressure(temperature, density.reciprocal(), amounts)

    combined, retained = _reverse_calls(pressure, point, seeds)
    full = _time_stage(task, "combined", combined, args, timings)
    second = _time_stage(task, "second_reverse", retained(), args, timings)
    # Forward-over-reverse on the tensor equations, outside all timers.
    grad = torch.func.grad(pressure, argnums=(0, 1, 2))
    first, reference = torch.func.jvp(grad, point, seeds)
    if not (first[1] > 0 and pressure(*point) > 0):
        raise ArithmeticError(f"Nonpositive pressure or isothermal slope at {task}")
    actual, reused, target = (_checked_parts(v, point) for v in (full, second, reference))
    _check(actual, reused)
    _check(reused, target)
    row["max_abs_error"][operation] = _check(actual, target)
    row["torch_flash"][operation] = actual.tolist()
    row["second_reverse"][operation] = reused.tolist()
    row["tensor_jvp"][operation] = target.tolist()


def main():
    """Print model checks, product values, first calls and timed warm blocks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--paired-calls", type=int, default=20)
    parser.add_argument("--direct", action="store_true", help="Also measure the direct product API")
    parser.add_argument(
        "--density", action="store_true", help="Differentiate the physical energy density"
    )
    parser.add_argument(
        "--binary-gerg",
        action="store_true",
        help="Restrict the campaign to the ten methane-nitrogen states",
    )
    parser.add_argument(
        "--external-rt",
        action="store_true",
        help="Also time an explicit unit seed and the RT-scaled quadratic control",
    )
    args = parser.parse_args()
    if min(args.repeats, args.paired_calls) < 1 or teqp.__version__ != "0.23.2":
        parser.error("Use positive repeat and call counts with teqp 0.23.2")
    cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1, num_interop_threads=1)
    checks, timings, models = [], [], {}
    for case, (family, source, names, reference, T, density, composition) in enumerate(_states()):
        if args.binary_gerg and (family != "GERG-2008" or tuple(names) != ("methane", "nitrogen")):
            continue
        key = family, names
        if key not in models:
            factory = tf.gerg2008 if family == "GERG-2008" else tf.eoscg2021
            models[key] = factory(names)
        model = models[key]
        t, rho, x = map(cfg.tensor, (T, density, composition))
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
        label = dict(case=case, model=family, ncomponents=len(names))
        direction = cfg.tensor(_direction(len(names)))
        row = dict(
            label,
            components=names,
            reference=source,
            R_J_mol_K=reference.get_R(composition),
            T_K=T,
            rho_mol_m3=density,
            composition=composition.tolist(),
            direction=direction.tolist(),
            torch_flash={},
            teqp={},
            tensor_jvp={},
            matrix={},
            direct={},
            second_reverse={},
            max_abs_error={},
        )
        _concentrations(model, reference, t, rho, x, direction, row, label, args, timings)
        _mixed_pressure(model, t, rho, x, direction, row, label, args, timings)
        checks.append(row)
    if args.binary_gerg and len(checks) != 10:
        raise ArithmeticError("Expected exactly ten binary GERG states")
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
            direct=args.direct,
            density=args.density,
            binary_gerg=args.binary_gerg,
            external_rt=args.external_rt,
            warmups_after_first=1,
            rtol=RTOL,
            atol=ATOL,
            psir_hvp="Hessian of A^r/V in component molar densities at fixed T, times d",
            direction="d = (1, -2, 3, ...) normalized to unit Euclidean norm",
            pressure_hvp=["T_K", "rho_mol_m3", "n_i_mol"],
            pressure_direction="(1 K, 0.01 rho, 0.01 d mol)",
            teqp="build_Psir_Hessian_autodiff(T, rho_i) @ d with prepared NumPy inputs",
            second_reverse="one product using a retained first gradient graph",
        ),
        checks=checks,
        timings=timings,
    )
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
