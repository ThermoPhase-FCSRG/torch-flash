"""Verify and time scalar Helmholtz operators on the 80 states of study 45.

Each pair returns the same numerical quantities. The tracked calls additionally
leave a PyTorch graph on the outputs. Only the HVP VJP measures differentiation
through one of these operators, against a tensor reference rather than teqp.
Inputs and models are prepared before timing. The first call is per stage
within a process, followed by one warmup and alternating paired blocks.

Run in the benchmarks environment with teqp 0.23.2. For a smoke test use
--binary-gerg --repeats 1 --paired-calls 1. APIs missing in earlier revisions
are omitted. The separate property timing uses the best available public
methods and reports how the chemical potentials were obtained.
"""

from __future__ import annotations

import argparse
import json
import platform
from functools import partial
from importlib.metadata import version
from time import perf_counter_ns

import numpy as np
import teqp
import torch
from benchmark_gerg_teqp import ATOL, RTOL, _teqp_calls
from benchmark_helmholtz_autograd import _check, _flat
from benchmark_helmholtz_hvp import _direction, _reverse_calls
from benchmark_helmholtz_kernels import _states

import torch_flash as tf


def _reference_calls(model, T, rho, x, direction):
    gas = model.get_R(x)
    concentrations = rho * x

    def gradient():
        return model.build_Psir_gradient_autodiff(T, concentrations)

    def hessian():
        return model.build_Psir_Hessian_autodiff(T, concentrations)

    def alpha():
        # A10 = -T d(alpha)/dT and A01 = rho d(alpha)/d(rho) at fixed composition.
        value, a01 = model.get_Ar01n(T, rho, x)
        return value, -model.get_Ar10(T, rho, x) / T, a01 / rho

    def properties():
        # Kunz and Wagner (2012), Eq. (18), Table B2. Neumann et al. (2023),
        # Eqs. (3), (11). Only the pressure and its slopes include ideal terms.
        value, a01, a02 = model.get_Ar02n(T, rho, x)
        z = 1 + a01
        dp_dt = rho * gas * (z - model.get_Ar11(T, rho, x))
        dp_drho = gas * T * (1 + 2 * a01 + a02)
        return rho * gas * T * value, rho * gas * T * z, gradient(), dp_dt, dp_drho

    return dict(
        gradient=gradient,
        hessian=hessian,
        hvp=lambda: hessian() @ direction,
        alpha=alpha,
        pressure=_teqp_calls(model, T, rho, x)["pressure_and_derivatives"],
        properties=properties,
    )


def _operator_calls(model, t, rho, x, d):
    """Return distinct callables for graph construction and values alone."""
    c = rho * x
    volume = t.new_tensor(1.0)
    rt = float(model.gas_constant) * t
    tg, rg, xg, cg, dg = (v.clone().requires_grad_() for v in (t, rho, x, c, d))

    def gradient():
        return torch.autograd.grad(model.residual_helmholtz_density(t, cg), cg)[0]

    def external(amounts):
        # Same expression and seeds as study 45. With V = 1 m³ the numerical
        # entries of the amount and concentration directions coincide.
        return rt * model.residual_helmholtz_rt(t, volume, amounts)

    reverse, _ = _reverse_calls(external, (c,), (d,))
    calls = {
        ("hvp", "external_rt"): reverse,
        ("gradient", "autograd"): gradient,
    }
    for stage, state, point, direction in (
        ("value", (t, rho, x), c, d),
        ("tracked", (tg, rg, xg), cg, dg),
    ):
        calls["pressure", stage] = partial(model.pressure_and_derivatives, *state)
        calls["alpha", stage] = partial(model.alpha_residual_and_derivatives, *state)
        calls["hessian", stage] = partial(model.residual_helmholtz_density_hessian, state[0], point)
        calls["hvp", stage] = partial(
            model.residual_helmholtz_density_hvp, state[0], point, direction
        )
        if hasattr(model, "residual_chemical_potentials"):
            calls["gradient", stage] = partial(
                model.residual_chemical_potentials, state[0], volume, point
            )
        if hasattr(model, "residual_helmholtz_properties"):
            key = "fused" if stage == "value" else stage
            calls["properties", key] = partial(model.residual_helmholtz_properties, state[0], point)

    chemical_potentials = calls.get(("gradient", "value"), gradient)

    def separate():
        energy = model.residual_helmholtz_density(t, c)
        pressure, dt, drho = model.pressure_and_derivatives(t, rho, x)
        return energy, pressure, chemical_potentials(), dt, drho

    calls["properties", "separate"] = separate
    return calls, (tg, cg, dg)


def _vjp_calls(model, inputs, cotangent):
    """Time a fresh action followed by a pullback to T, concentrations and direction."""

    def energy(t, c):
        rho = c.sum()
        return model.gas_constant * t * rho * model.alpha_residual(t, rho, c)

    def tensor_hvp(t, c, d):
        # torch.func selects the underlying tensor equations. Differentiate
        # the concentration gradient in forward mode along d.
        gradient = torch.func.grad(partial(energy, t))
        return torch.func.jvp(gradient, (c,), (d,))[1]

    def reverse(action):
        return torch.autograd.grad(action(*inputs), inputs, cotangent)

    return partial(reverse, model.residual_helmholtz_density_hvp), partial(reverse, tensor_hvp)


def _values(result, library, stage):
    if library == "teqp":
        values = result if isinstance(result, tuple) else (result,)
        return np.concatenate([np.asarray(v).reshape(-1) for v in values])
    values = (result,) if isinstance(result, torch.Tensor) else result
    if stage == "tracked" and any(value.grad_fn is None for value in values):
        raise ArithmeticError("Tracked output has no autograd graph")
    if any(value.dtype != torch.float64 or not value.is_cpu for value in values):
        raise ArithmeticError("Wrong precision or device")
    return _flat(values)


def _pair(label, operation, stage, calls, args, timings, row):
    """Alternate block order. Flatten and test graph-bearing outputs outside the timers."""
    other = "tensor" if operation == "hvp_vjp" else "teqp"
    libraries = ("torch-flash", other)
    samples = [[], []]
    first = {}
    for block in range(args.repeats + 2):
        start_index = (label["case"] + block) % 2
        count = 1 if block < 2 else args.paired_calls
        for i in (start_index, 1 - start_index):
            call = calls[i]
            start = perf_counter_ns()
            for _ in range(count):
                result = call()
            elapsed = (perf_counter_ns() - start) / (count * 1e3)
            values = _values(result, libraries[i], stage)
            del result
            if block == 0:
                first[i] = values
            else:
                _check(values, first[i])
            samples[i].append(elapsed)
    key = f"{operation}.{stage}"
    row["max_abs_error"][key] = _check(first[0], first[1])
    row["torch_flash"][key] = first[0].tolist()
    row[other][key] = first[1].tolist()
    for library, series in zip(libraries, samples, strict=True):
        warm = series[2:]
        q25, median, q75 = np.percentile(warm, [25, 50, 75])
        timings.append(
            dict(
                label,
                operation=operation,
                stage=stage,
                library=library,
                first_us=series[0],
                median_us=median,
                q25_us=q25,
                q75_us=q75,
                calls_per_repeat=args.paired_calls,
                samples_us=warm,
            )
        )


def main():
    """Print matched values, full inputs, first times and repeated warm samples."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--paired-calls", type=int, default=5)
    parser.add_argument("--binary-gerg", action="store_true")
    args = parser.parse_args()
    if min(args.repeats, args.paired_calls) < 1 or teqp.__version__ != "0.23.2":
        parser.error("Use positive repeat and call counts with teqp 0.23.2")
    cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1, num_interop_threads=1)
    checks, timings, models = [], [], {}
    for case, (family, source, names, reference, T, rho, x) in enumerate(_states()):
        if args.binary_gerg and case >= 10:
            break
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
            tensor={},
            max_abs_error={},
        )
        operators, active = _operator_calls(model, t, r, z, cfg.tensor(d))
        external = _reference_calls(reference, T, rho, x, d)
        for (operation, stage), call in operators.items():
            _pair(label, operation, stage, (call, external[operation]), args, timings, row)
        if case % 10 == 2:
            seed = cfg.tensor(d).flip(0)
            row["cotangent"] = seed.tolist()
            _pair(label, "hvp_vjp", "combined", _vjp_calls(model, active, seed), args, timings, row)
        for values in (row["torch_flash"], row["teqp"]):
            pressure, _, slope = values["pressure.value"]
            if not (pressure > 0 and slope > 0):
                raise ArithmeticError(f"Nonpositive pressure or isothermal slope at {label}")
        checks.append(row)
    if len(checks) != (10 if args.binary_gerg else 80):
        raise ArithmeticError("Unexpected number of states")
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
            binary_gerg=args.binary_gerg,
            warmups_after_first=1,
            rtol=RTOL,
            atol=ATOL,
            volume_m3=1.0,
            separate_mu="value" if "gradient.value" in checks[0]["torch_flash"] else "autograd",
            alpha=["alpha", "dalpha_dT_K_inv", "dalpha_drho_m3_mol"],
            pressure=["p_Pa", "dp_dT_Pa_K", "dp_drho_Pa_m3_mol"],
            properties=[
                "psir_J_m3",
                "p_Pa",
                "mu_residual_J_mol[]",
                "dp_dT_Pa_K",
                "dp_drho_Pa_m3_mol",
            ],
            gradient="Residual chemical potentials in J/mol",
            hessian="Residual concentration Hessian, row major, J m^3/mol^2",
            hvp="Concentration Hessian times unit direction in mol/m^3 per step, J/mol per step",
            hvp_vjp="VJP in T, component densities, direction with reversed direction as seed",
            teqp_hvp="build_Psir_Hessian_autodiff(T, c) @ d with prepared NumPy arrays",
        ),
        checks=checks,
        timings=timings,
    )
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
