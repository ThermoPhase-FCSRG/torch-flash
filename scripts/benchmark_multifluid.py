"""Measure identical GERG and EOS-CG workloads in two source trees.

Run with --save-values on the original checkout and --check-values on the
new one, using the same device, section and model. Each run prints JSON.
The adjoints section compares the scalar output and derivatives with respect
to T in K, P in Pa and feed amounts before mole-fraction normalization.
"""

from __future__ import annotations

import argparse
import json
import platform
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from benchmark_reuse import ATOL, RTOL, _arrays, _compare
from benchmark_scaling import _peak_bytes

import torch_flash as tf
from torch_flash.eos import eoscg2021, gerg2008

MODELS = {"GERG": gerg2008, "EOSCG": eoscg2021}
BINARY = ("methane", "carbon_dioxide")
FEED = [0.3, 0.7]


def _equilibrium(cfg, factory):
    for names, t, feed in (
        (("carbon_dioxide", "hydrogen"), 260.0, [0.94, 0.06]),
        (BINARY, 320.0, FEED),
    ):
        model = factory(names)
        state = tf.ChemicalState(cfg.tensor(t), cfg.tensor(4e6), cfg.tensor(feed))
        for function in (
            (tf.is_stable_tp, tf.two_phase_flash)
            if names != BINARY
            else (tf.tangent_plane_stability,)
        ):
            row = dict(
                operation=function.__name__,
                components=names,
                T_K=t,
                P_Pa=4e6,
                composition=feed,
                states=1,
            )
            yield row, partial(function, model, state), model


def _outer_branches(cfg, factory):
    """Run cold CO2-rich feeds with an internal pressure loop."""
    components = ("carbon_dioxide", "hydrogen", "nitrogen", "methane", "oxygen")
    for feed in (
        [0.94, 0.06],
        [0.94, 0.05, 0.01],
        [0.94, 0.03, 0.01, 0.02],
        [0.94, 0.02, 0.01, 0.02, 0.01],
    ):
        model = factory(components[: len(feed)])
        state = tf.ChemicalState(cfg.tensor(260.0), cfg.tensor(4e6), cfg.tensor(feed))
        for function in (tf.is_stable_tp, tf.tangent_plane_stability, tf.two_phase_flash):
            row = dict(
                operation=function.__name__,
                components=model.names,
                T_K=260.0,
                P_Pa=4e6,
                composition=feed,
                states=1,
                density_root_policy="outer-branches",
            )
            yield row, partial(function, model, state), model


def _adjoint_cases(cfg, model, feed, operation):
    """Time the same scalar derivative with and without the forward search."""
    t, p, z = inputs = tuple(cfg.tensor(v).requires_grad_() for v in (295.0, 7e6, feed))
    flash = operation == "vapor_fraction"

    def solve():
        state = tf.ChemicalState(t, p, z)
        if flash:
            result = tf.two_phase_flash(model, state)
            return result.phase_fractions[1], result
        result = tf.tangent_plane_stability(model, state)
        return result.minimum_tpd, result

    retained, solution = solve()

    def differentiate(reuse):
        output = retained if reuse else solve()[0]
        return output, *torch.autograd.grad(output, inputs, retain_graph=reuse)

    with torch.no_grad():
        if not solution.converged:
            raise ArithmeticError("Unresolved equilibrium")
        if flash:
            liquid, vapor = solution.phases
            mismatch = (liquid.log_fugacities - vapor.log_fugacities).abs().max()
            balance = solution.phase_fractions @ torch.stack(
                (liquid.composition, vapor.composition)
            )
            errors = dict(log_fugacity=float(mismatch), balance=float((balance - z).abs().max()))
            if not (0 < retained < 1 and mismatch <= 1e-12 and errors["balance"] <= 1e-13):
                raise ArithmeticError("Invalid split")
        else:

            def potentials(x):
                return x.log() + model.log_fugacity_coefficients(t, p, x, "stable")

            delta = potentials(solution.trial_composition) - potentials(z) - retained
            errors = dict(stationarity=float(delta.abs().max()))
            if not (retained < 0 and errors["stationarity"] <= 1e-9):
                raise ArithmeticError("Invalid TPD stationary point")
    for label, reuse in (("backward", True), ("forward_backward", False)):
        row = dict(
            operation=f"{operation}_{label}",
            components=model.names,
            T_K=295.0,
            P_Pa=7e6,
            composition=feed,
            states=1,
            equilibrium_errors=errors,
        )
        yield row, partial(differentiate, reuse), model


def _adjoints(cfg, factory):
    names = ("carbon_dioxide", "nitrogen", "methane", "oxygen", "hydrogen")
    for feed in ([0.95, 0.01, 0.04], [0.95, 0.01, 0.03, 0.01], [0.95, 0.01, 0.025, 0.01, 0.005]):
        model = factory(names[: len(feed)])
        for operation in ("vapor_fraction", "minimum_tpd"):
            yield from _adjoint_cases(cfg, model, feed, operation)


def _properties(cfg, factory):
    model = factory(BINARY).to(cfg.device)
    for size in (1, 256):
        t = cfg.tensor(320.0) if size == 1 else torch.linspace(315, 325, size, **cfg.tensor_options)
        x = cfg.tensor(FEED).expand(*t.shape, 2)
        density = torch.full_like(t, 1700.0)
        pressure = torch.full_like(t, 4e6)
        case = dict(
            components=BINARY, composition=FEED, T_K=320 if size == 1 else [315, 325], states=size
        )
        for op in ("molar_heat_capacity_cp", "speed_of_sound"):
            yield (
                dict(**case, operation=op, rho=1700),
                partial(getattr(model, op), t, density, x),
                model,
            )
        for phase in ("vapor", "stable"):
            yield (
                dict(**case, operation=phase, P_Pa=4e6),
                partial(model.molar_volume, t, pressure, x, phase),
                model,
            )
        if size == 1:
            yield (
                dict(**case, operation="dV_dP", P_Pa=4e6),
                partial(torch.func.grad(model.molar_volume, argnums=1), t, pressure, x),
                model,
            )
            yield (
                dict(**case, operation="log_phi", P_Pa=4e6),
                partial(model.log_fugacity_coefficients, t, pressure, x, "stable"),
                model,
            )
    full = factory()
    for names in (BINARY, (*BINARY, "nitrogen", "hydrogen", "oxygen"), full.names):
        model = factory(names).to(cfg.device)
        count = len(names)
        if cfg.device.type == "cpu":
            yield (
                dict(operation="construct", components=names, states=1),
                partial(factory, names),
                model,
            )
        x = cfg.tensor([1 / count] * count)
        for size in (1, 128, 1024):
            t = (
                cfg.tensor(320.0)
                if size == 1
                else torch.linspace(315, 325, size, **cfg.tensor_options)
            )
            v = torch.full_like(t, 0.001)
            row = dict(
                operation="pressure",
                components=names,
                states=size,
                T_K=320 if size == 1 else [315, 325],
                rho=1000,
                composition="equimolar",
            )
            yield row, partial(model.pressure, t, v, x), model


def _verify(row, result, model, cfg):
    op = row["operation"]
    checks = {}
    if op.endswith("_backward"):
        value, dt, dp, dz = result
        return checks, dict(value=value, dT=dt, dP=dp, dz=dz)
    if op == "construct":
        # EOS-CG lacks an acentric factor for some species. Compare every
        # serialized bit, including the NaN placeholders in this metadata.
        return checks, {
            name: value.contiguous().reshape(-1).view(torch.uint8)
            for name, value in result.state_dict().items()
        }
    outer = row.get("density_root_policy") == "outer-branches"
    if op == "two_phase_flash":
        if not result.converged or result.nphases != 2:
            raise ArithmeticError("Expected a converged phase split")
        liquid, vapor = result.phases
        x, y = liquid.composition, vapor.composition
        residual = (
            torch.log(x / y) + liquid.log_fugacity_coefficients - vapor.log_fugacity_coefficients
        )
        balance = result.phase_fractions @ torch.stack((x, y)) - cfg.tensor(row["composition"])
        checks.update(
            log_fugacity=float(residual.abs().max()),
            balance=float(balance.abs().max()),
            vapor_fraction=float(result.phase_fractions[1]),
        )
        if not (
            checks["log_fugacity"] <= 1e-8
            and checks["balance"] < 1e-12
            and 0 < checks["vapor_fraction"] < 1
        ):
            raise ArithmeticError("Invalid split")
        if outer:
            t = cfg.tensor(row["T_K"])
            checks["pressure_error"] = max(
                float(
                    (
                        model.pressure(t, phase.molar_volume, phase.composition) / row["P_Pa"] - 1
                    ).abs()
                )
                for phase in result.phases
            )
            if not (
                result.diagnostics.get("density_root_policy") == row["density_root_policy"]
                and result.stable
                and 0 < liquid.molar_volume < vapor.molar_volume
                and checks["log_fugacity"] <= 1e-12
                and checks["balance"] <= 1e-13
                and checks["pressure_error"] <= 2e-12
            ):
                raise ArithmeticError("Invalid outer-branch split")
        return checks, dict(fractions=result.phase_fractions, liquid=liquid, vapor=vapor)
    if op == "is_stable_tp" and result:
        raise ArithmeticError("Expected an unstable feed")
    if op == "tangent_plane_stability":
        if not result.converged or result.stable != (not outer):
            raise ArithmeticError("Unexpected stability result")
        if outer:
            t, p = cfg.tensor(row["T_K"]), cfg.tensor(row["P_Pa"])
            # Verify the potentials with independent phase-specific solves.
            z, trial = cfg.tensor(row["composition"]), result.trial_composition
            reference = z.log() + model.log_fugacity_coefficients(t, p, z, "liquid")
            potential = trial.log() + model.log_fugacity_coefficients(t, p, trial, "vapor")
            checks["stationarity"] = float((potential - reference - result.minimum_tpd).abs().max())
            if not (result.minimum_tpd < 0 and checks["stationarity"] <= 1e-9):
                raise ArithmeticError("Invalid outer-branch TPD minimum")
        checks.update(minimum_tpd=float(result.minimum_tpd), iterations=result.iterations)
        return checks, dict(minimum=result.minimum_tpd, trial=result.trial_composition)
    if op in ("vapor", "stable"):
        t = (
            cfg.tensor(320.0)
            if result.ndim == 0
            else torch.linspace(315, 325, row["states"], **cfg.tensor_options)
        )
        error = model.pressure(t, result, cfg.tensor(FEED)) / row["P_Pa"] - 1
        checks["pressure_error"] = float(error.abs().max())
        if not checks["pressure_error"] <= 1e-9:
            raise ArithmeticError("Pressure mismatch")
    return checks, dict(value=result)


def main():
    """Time complete calls after two warmups with live-tensor peaks sampled separately."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    sections = {
        "properties": _properties,
        "equilibrium": _equilibrium,
        "adjoints": _adjoints,
        "outer": _outer_branches,
    }
    parser.add_argument("--section", choices=sections, default="properties")
    parser.add_argument("--repeats", type=int, default=7)
    files = parser.add_mutually_exclusive_group(required=True)
    files.add_argument("--save-values", type=Path)
    files.add_argument("--check-values", type=Path)
    args = parser.parse_args()
    if args.repeats < 5 or (args.section != "properties" and args.device != "cpu"):
        parser.error("Use at least five repeats and CPU for scalar equilibrium")
    cfg = tf.configure(
        device=args.device, dtype=torch.float64, num_threads=1, num_interop_threads=1
    )
    gpu = args.device == "cuda"
    rows, outputs = [], {}
    baseline = None
    if args.check_values:
        with np.load(args.check_values, allow_pickle=False) as archive:
            baseline = dict(archive)
    cases = sections[args.section]
    for row, call, model in cases(cfg, MODELS[args.model]):
        samples = []
        for index in range(args.repeats + 2):
            if gpu:
                torch.cuda.synchronize()
            start = perf_counter_ns()
            result = call()
            if gpu:
                torch.cuda.synchronize()
            samples.append((perf_counter_ns() - start) / 1e6)
            if index < args.repeats + 1:
                del result
        checks, fields = _verify(row, result, model, cfg)
        key = f"{args.model}.{row['operation']}.{len(row['components'])}.{row['states']}"
        values = {
            k: v for name, value in fields.items() for k, v in _arrays(f"{key}.{name}", value)
        }
        del result, fields
        if baseline is not None:
            checks["max_error_over_tolerance"] = _compare(values, baseline)
        outputs.update(values)
        peak = _peak_bytes(call, cfg.device) if row["states"] > 1 else None
        rows.append(
            dict(**row, first_ms=samples[0], samples_ms=samples[2:], peak_bytes=peak, checks=checks)
        )
    if baseline is not None and outputs.keys() != baseline.keys():
        raise AssertionError("Output set changed")
    if args.save_values:
        np.savez_compressed(args.save_values, **outputs)
    config = dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        torch_flash=tf.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name() if gpu else None,
        device=args.device,
        model=args.model,
        section=args.section,
        threads=1,
        dtype="float64",
        repeats=args.repeats,
        warmups=2,
        checked=baseline is not None,
        rtol=RTOL,
        atol=ATOL,
    )
    print(json.dumps(dict(config=config, rows=rows), allow_nan=False))


if __name__ == "__main__":
    main()
