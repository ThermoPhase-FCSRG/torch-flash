"""Compare complete homogeneous Hessians with teqp 0.23.2 on the study 40 grid.

The paired 'combined' timing includes a fresh scalar evaluation, a tracked
first reverse pass and all second derivatives. The optional 'direct' timing
pairs the matrix methods with the same teqp calls. The two isolated stages
repeat a reverse pass on an existing graph. The concentration Hessian uses an
identity seed for the full matrix and a single component for the row timing.
First calls are per case and task in a shared process, excluding model setup.
Discrepancies beyond the study 40 tolerance remain visible in strict_failures.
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


def _reference_calls(model, T, rho, x):
    R = model.get_R(x)
    concentrations = rho * x

    def alpha():
        # Ar_ij = (1/T)^i rho^j times the residual derivative in 1/T and rho.
        # Chain rule in T. Only entries with i+j <= 2 are defined here.
        a = model.get_deriv_mat2(T, rho, x)
        tt = (a[2, 0] + 2 * a[1, 0]) / T**2
        mixed = -a[1, 1] / (T * rho)
        return np.array([[tt, mixed], [mixed, a[0, 2] / rho**2]])

    def pressure():
        # Kunz and Wagner (2012), Eq. (18), Neumann et al. (2023), Eq. (11).
        # Differentiate P = rho R T (1 + Ar01) with the same scaling as above.
        _, a01, a02, a03 = model.get_Ar03n(T, rho, x)
        a11 = model.get_Ar11(T, rho, x)
        a12 = model.get_Ar12(T, rho, x)
        a21 = model.get_Ar21(T, rho, x)
        tt = R * rho / T * a21
        mixed = R * (1 + 2 * a01 + a02 - 2 * a11 - a12)
        rr = R * T / rho * (2 * a01 + 4 * a02 + a03)
        return np.array([[tt, mixed], [mixed, rr]])

    return dict(
        alpha_hessian=alpha,
        pressure_hessian=pressure,
        psir_hessian=lambda: model.build_Psir_Hessian_autodiff(T, concentrations),
    )


def _problems(model, t, rho, x):
    state = (t.clone().requires_grad_(), rho.clone().requires_grad_())
    volume = t.new_tensor(1.0)
    amounts = (rho * x).requires_grad_()
    # Psi^r = A^r/V = R T rho alpha^r. With V = 1 m^3 the amounts
    # are numerically equal to the partial molar densities.
    rt = float(model.gas_constant) * t

    def psir():
        return rt * model.residual_helmholtz_rt(t, volume, amounts)

    def pressure():
        return model.pressure(state[0], state[1].reciprocal(), x)

    return dict(
        alpha_hessian=(lambda: model.alpha_residual(*state, x), state),
        pressure_hessian=(pressure, state),
        psir_hessian=(psir, (amounts,)),
    )


def _full_hessian(function, inputs):
    if len(inputs) == 1:
        identity = torch.eye(inputs[0].numel(), dtype=inputs[0].dtype, device=inputs[0].device)

        def concentrations():
            (grad,) = torch.autograd.grad(function(), inputs, create_graph=True)
            return torch.autograd.grad(grad, inputs, grad_outputs=identity, is_grads_batched=True)[
                0
            ]

        return concentrations

    def state():
        dt, drho = torch.autograd.grad(function(), inputs, create_graph=True)
        first = torch.autograd.grad(dt, inputs, retain_graph=True)
        second = torch.autograd.grad(drho, inputs)
        return torch.stack((*first, *second)).reshape(2, 2)

    return state


def _stages(task, function, inputs, args, timings):
    value = function()
    gradient = _time_stage(
        task,
        "first_create_graph",
        lambda: torch.autograd.grad(value, inputs, create_graph=True, retain_graph=True),
        args,
        timings,
    )
    first = gradient[0] if len(inputs) == 2 else gradient[0][0]
    row = _time_stage(
        task,
        "second_reverse",
        lambda: torch.autograd.grad(first, inputs, retain_graph=True),
        args,
        timings,
    )
    return _flat(row)


def _matrix_check(task, a, b, failures):
    _check(a, a.T)
    _check(b, b.T)
    error = abs(a - b)
    tolerance = ATOL + RTOL * abs(b)
    for i, j in np.argwhere(error > tolerance):
        failures.append(
            dict(
                task,
                index=[int(i), int(j)],
                torch_flash=a[i, j],
                teqp=b[i, j],
                abs_error=error[i, j],
                allowed=tolerance[i, j],
            )
        )
    return float(error.max()), float((error / tolerance).max())


def main():
    """Print Hessians, numerical discrepancies and raw CPU timing blocks as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--paired-calls", type=int, default=20)
    parser.add_argument("--direct", action="store_true", help="Also time the matrix methods")
    parser.add_argument(
        "--report-failures",
        action="store_true",
        help="Record baseline discrepancies without returning a failing exit status",
    )
    args = parser.parse_args()
    if min(args.repeats, args.paired_calls) < 1 or teqp.__version__ != "0.23.2":
        parser.error("Use positive repeat and call counts with teqp 0.23.2")
    cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1, num_interop_threads=1)
    checks, timings, models, failures = [], [], {}, []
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
            second_reverse={},
            max_abs_error={},
            max_error_over_tolerance={},
        )
        external = _reference_calls(reference, T, rho, x)
        if args.direct:
            concentrations = r * z
            direct = {
                "alpha_hessian": partial(model.alpha_residual_hessian, t, r, z),
                "pressure_hessian": partial(model.pressure_hessian, t, r, z),
                "psir_hessian": partial(
                    model.residual_helmholtz_density_hessian, t, concentrations
                ),
            }
            row["direct"] = {}
        for op, (function, inputs) in _problems(model, t, r, z).items():
            task = dict(label, operation=op)
            native = _full_hessian(function, inputs)
            a, b, samples = _measure(
                dict(task, stage="combined"),
                (native, external[op]),
                args.repeats,
                paired_calls=args.paired_calls,
            )
            timings.extend(samples)
            size = len(names) if op == "psir_hessian" else 2
            if a.shape != b.shape or a.shape != (size, size):
                raise ArithmeticError(f"Invalid Hessian shape at {task}")
            absolute, scaled = _matrix_check(task, a, b, failures)
            if args.direct:
                direct_task = dict(task, stage="direct")
                matrix, ref, samples = _measure(
                    direct_task,
                    (direct[op], external[op]),
                    args.repeats,
                    paired_calls=args.paired_calls,
                )
                timings.extend(samples)
                _check(ref, b)
                _check(matrix, a)
                _matrix_check(direct_task, matrix, ref, failures)
                row["direct"][op] = matrix.tolist()
            second = _stages(task, function, inputs, args, timings)
            _check(second, a[0])
            row["second_reverse"][op] = second.tolist()
            row["torch_flash"][op] = a.tolist()
            row["teqp"][op] = b.tolist()
            row["max_abs_error"][op] = absolute
            row["max_error_over_tolerance"][op] = scaled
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
            report_failures=args.report_failures,
            direct=args.direct,
            warmups_after_first=1,
            rtol=RTOL,
            atol=ATOL,
            alpha_hessian=["T_K", "rho_mol_m3"],
            pressure_hessian=["T_K", "rho_mol_m3"],
            psir_hessian="d2(A^r/V)/d(rho_i)d(rho_j) at fixed T, J m^3/mol^2",
            second_reverse="first row of the Hessian on a retained graph",
        ),
        checks=checks,
        timings=timings,
        strict_failures=failures,
    )
    print(json.dumps(report, allow_nan=False), flush=True)
    if failures and not args.report_failures:
        raise SystemExit(f"{len(failures)} Hessian entries outside tolerance. See strict_failures.")


if __name__ == "__main__":
    main()
