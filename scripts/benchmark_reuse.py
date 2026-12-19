"""Compare property and batch calls in two torch-flash source trees.

Run with the first src directory on PYTHONPATH and --save-values before.npz,
then the second and --check-values before.npz. Keep device and section fixed.
Standard output contains JSON. Timings exclude setup, checks and peak sampling.
"""

from __future__ import annotations

import argparse
import json
import platform
from dataclasses import is_dataclass
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from benchmark_scaling import _peak_bytes

import torch_flash as tf
from torch_flash.eos import cpa_folas_2005, gerg2008
from torch_flash.standard_state import IdealGasPolynomial

RTOL, ATOL = 1e-9, 1e-13
BINARY = ("methane", "n_butane")
TERNARY = ("methane", "ethane", "n_butane")
CUBICS = {
    "PR78": tf.peng_robinson_1978,
    "SRK": tf.soave_redlich_kwong,
    "PPR78": tf.predictive_peng_robinson_1978,
}


def _properties(cfg):
    for family, names, t, p, feed, phase in (
        ("PR78", BINARY, 270.0, 1.5e6, [0.4, 0.6], "liquid"),
        ("SRK", TERNARY, 320.0, 2e6, [0.5, 0.3, 0.2], "vapor"),
        ("GERG2008", ("hydrogen", "methane"), 310.0, 4e6, [0.4, 0.6], "vapor"),
        ("CPA", ("water", "methanol"), 330.0, 2e6, [0.4, 0.6], "liquid"),
    ):
        if family in CUBICS:
            model = CUBICS[family](tf.component_set(names))
        else:
            model = gerg2008(names) if family == "GERG2008" else cpa_folas_2005(names)
        if family == "CPA":
            # Synthetic constant Cp in J/(mol K). Methanol has no bundled Poling fit.
            zero = cfg.tensor([0.0, 0.0])
            ideal = IdealGasPolynomial(cfg.tensor([[35.0], [45.0]]), zero, zero)
            reference = "constant Cp (35, 45) J/(mol K)"
        else:
            ideal = tf.poling_ideal_gas(names)
            reference = "Poling"
        state = tf.ChemicalState(cfg.tensor(t), cfg.tensor(p), cfg.tensor(feed))
        case = dict(family=family, components=names, T_K=t, P_Pa=p, composition=feed, phase=phase)
        for function in (tf.phase_properties, tf.thermal_properties, tf.state_derivatives):
            args = (ideal, phase) if function is tf.thermal_properties else (phase,)
            row = dict(**case, operation=function.__name__, states=1)
            if function is tf.thermal_properties:
                row["ideal"] = reference
            yield row, partial(function, model, state, *args), model, state
        if family in CUBICS:
            for size in (1, 64):
                x = state.composition
                if size > 1:
                    ramp = torch.linspace(-0.1, 0.1, size, **cfg.tensor_options)
                    transfer = torch.zeros_like(x)
                    transfer[0], transfer[1] = 1.0, -1.0
                    x = x + ramp[:, None] * transfer
                function = tf.molar_enthalpy_of_mixing
                row = dict(**case, operation=function.__name__, states=size)
                row["transfer_to_first_from_second"] = [-0.1, 0.1] if size > 1 else None
                call = partial(function, model, state.temperature, state.pressure, x, phase)
                yield row, call, model, state


def _batches(cfg):
    for family, factory in CUBICS.items():
        names, feed = (BINARY, [0.5, 0.5]) if family == "PR78" else (TERNARY, [0.45, 0.2, 0.35])
        model = factory(tf.component_set(names))
        for size in (16, 1024):
            temperatures, pressures = (260.0, 280.0), (2.75e6, 3.2e6)
            state = tf.ChemicalState(
                torch.linspace(*temperatures, size, **cfg.tensor_options),
                torch.linspace(*pressures, size, **cfg.tensor_options),
                cfg.tensor(feed),
            )
            for function in (tf.batched_tangent_plane_stability, tf.batched_two_phase_flash):
                row = dict(
                    family=family,
                    components=names,
                    composition=feed,
                    states=size,
                    T_K=temperatures,
                    P_Pa=pressures,
                    operation=function.__name__,
                )
                yield row, partial(function, model, state), model, state


def _check(result, model, state, row):
    """Check the selected branch outside the timing interval."""
    if hasattr(result, "dgibbs_dpressure"):
        volume = model.molar_volume(
            state.temperature, state.pressure, state.composition, row["phase"]
        )
        torch.testing.assert_close(result.dgibbs_dpressure, volume, atol=0, rtol=1e-9)
        return dict(relative_volume_error=float((result.dgibbs_dpressure / volume - 1).abs()))
    if not hasattr(result, "converged"):
        return {}
    if not bool(result.converged.all()):
        raise ArithmeticError("Batch contains unconverged states")
    checks = dict(iterations=result.iterations, max_residual=float(result.residual_norm.max()))
    if hasattr(result, "minimum_tpd"):
        if bool(result.stable.any()) or checks["max_residual"] > 1e-7:
            raise ArithmeticError("Expected negative TPD at every feed")
        checks["max_tpd"] = float(result.minimum_tpd.max())
        return checks
    beta, x, y = result.vapor_fraction, result.liquid_composition, result.vapor_composition
    if not bool(((beta > 0) & (beta < 1) & (y[:, 0] > x[:, 0])).all()):
        raise ArithmeticError("Unexpected split branch")
    for composition in (x, y):
        if not bool((composition > 0).all()):
            raise ArithmeticError("Nonpositive phase composition")
        torch.testing.assert_close(composition.sum(-1), torch.ones_like(beta), atol=1e-12, rtol=0)
    t, p = state.temperature, state.pressure
    delta = (
        torch.log(x / y)
        + model.log_fugacity_coefficients(t, p, x, "liquid")
        - model.log_fugacity_coefficients(t, p, y, "vapor")
    )
    balance = x + beta[:, None] * (y - x) - state.composition
    checks.update(max_balance=float(balance.abs().max()), max_log_fugacity=float(delta.abs().max()))
    if not (checks["max_balance"] < 1e-12 and checks["max_log_fugacity"] <= 1e-8):
        raise ArithmeticError("Material balance or fugacity equality failed")
    return checks


def _arrays(name, value):
    """Capture every public result field, including branch and convergence flags."""
    if is_dataclass(value):
        for field, item in vars(value).items():
            yield from _arrays(f"{name}.{field}", item)
    elif isinstance(value, torch.Tensor):
        if not bool(torch.isfinite(value).all()):
            raise ArithmeticError(f"Nonfinite {name}")
        yield name, value.detach().cpu().numpy()
    else:
        yield name, np.asarray("None" if value is None else value)


def _compare(values, baseline):
    worst = 0.0
    for key, actual in values.items():
        expected = baseline[key]
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise AssertionError(f"Output shape or dtype changed for {key}")
        if actual.dtype.kind == "f":
            np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL, err_msg=key)
            error = np.abs(actual - expected) / (ATOL + RTOL * np.abs(expected))
            worst = max(worst, float(np.max(error)))
        else:
            np.testing.assert_array_equal(actual, expected, err_msg=key)
    return worst


def main():
    """Print first-call and warm wall times with synchronized CUDA memory peaks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--section", choices=("all", "properties", "batch"), default="all")
    parser.add_argument("--repeats", type=int, default=7)
    files = parser.add_mutually_exclusive_group()
    files.add_argument("--save-values", type=Path)
    files.add_argument("--check-values", type=Path)
    args = parser.parse_args()
    if args.repeats < 5:
        parser.error("At least five warmed replicates are required")
    cfg = tf.configure(
        device=args.device, dtype=torch.float64, num_threads=1, num_interop_threads=1
    )
    gpu = args.device == "cuda"
    rows, outputs = [], {}
    baseline = None
    if args.check_values:
        with np.load(args.check_values, allow_pickle=False) as archive:
            baseline = dict(archive)
    sections = {"properties": _properties, "batch": _batches}
    for section, cases in sections.items():
        if args.section not in (section, "all"):
            continue
        for row, call, model, state in cases(cfg):
            samples = []
            for index in range(args.repeats + 3):
                if gpu:
                    torch.cuda.synchronize(cfg.device)
                start = perf_counter_ns()
                result = call()
                if gpu:
                    torch.cuda.synchronize(cfg.device)
                samples.append((perf_counter_ns() - start) / 1e6)
                if index < args.repeats + 2:
                    del result
            checks = _check(result, model, state, row)
            key = f"{row['family']}.{row['operation']}.{row['states']}"
            values = dict(_arrays(key, result))
            del result
            if baseline is not None:
                checks["max_error_over_tolerance"] = _compare(values, baseline)
            outputs.update(values)
            peak = _peak_bytes(call, cfg.device) if gpu else None
            rows.append(
                dict(
                    **row,
                    section=section,
                    first_ms=samples[0],
                    samples_ms=samples[3:],
                    peak_bytes=peak,
                    checks=checks,
                )
            )
    if baseline is not None and baseline.keys() != outputs.keys():
        raise AssertionError("Different benchmark outputs or sections")
    if args.save_values:
        with args.save_values.open("wb") as file:
            np.savez_compressed(file, **outputs)
    config = dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        torch_flash=tf.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(cfg.device) if gpu else None,
        device=args.device,
        section=args.section,
        threads=1,
        dtype="float64",
        repeats=args.repeats,
        warmups_after_first=2,
        checked=baseline is not None,
        rtol=RTOL,
        atol=ATOL,
    )
    print(json.dumps(dict(config=config, rows=rows), allow_nan=False))


if __name__ == "__main__":
    main()
