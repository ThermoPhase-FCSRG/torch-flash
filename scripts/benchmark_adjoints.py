"""Measure differentiable equilibrium calls through the public torch-flash API.

Run once per source tree with its src directory on PYTHONPATH. Each backward
consumes one fresh graph. Timings exclude input construction and checks.
The batch loss is the sum of independent outputs, so each temperature
gradient is the corresponding state's derivative. CUDA fences separate
forward and backward. Scalar cubic and GERG specializations run on CPU.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
from functools import partial
from time import perf_counter_ns

import numpy as np
import torch

import torch_flash as tf

COMPONENTS = (
    "methane",
    "n_butane",
    "ethane",
    "propane",
    "n_pentane",
    "n_hexane",
    "n_heptane",
    "n_octane",
)
WARMUPS = 2


def _cases(cfg, section, size):
    """Prepare one differentiable temperature per state, or all K values for RR."""
    if section in ("all", "scalar") and cfg.device.type == "cpu":
        for n in (2, 3, 5, 8):
            names = COMPONENTS[:n]
            feed = [0.5] + [0.5 / (n - 1)] * (n - 1)
            model = tf.peng_robinson_1978(tf.component_set(names))
            t = cfg.tensor(270.0, requires_grad=True)
            state = tf.ChemicalState(t, cfg.tensor(3e6), cfg.tensor(feed))
            for operation in (tf.two_phase_flash, tf.tangent_plane_stability):
                row = dict(
                    section="scalar",
                    model="PR78",
                    operation=operation.__name__,
                    components=names,
                    composition=feed,
                    T_K=270,
                    P_Pa=3e6,
                    states=1,
                )
                yield row, partial(operation, model, state), t

    if section in ("all", "batch"):
        for n in (2, 3):
            names = COMPONENTS[:n]
            feed = [0.5, 0.5] if n == 2 else [0.45, 0.35, 0.20]
            model = tf.peng_robinson_1978(tf.component_set(names))
            temperatures, pressures = (260.0, 280.0), (2.75e6, 3.2e6)
            t = torch.linspace(*temperatures, size, requires_grad=True, **cfg.tensor_options)
            p = torch.linspace(*pressures, size, **cfg.tensor_options)
            state = tf.ChemicalState(t, p, cfg.tensor(feed))
            for operation, options in (
                (tf.batched_two_phase_flash, dict(substitution_iterations=60, newton_iterations=0)),
                (tf.batched_tangent_plane_stability, {}),
            ):
                row = dict(
                    section="batch",
                    model="PR78",
                    operation=operation.__name__,
                    components=names,
                    composition=feed,
                    T_K=temperatures,
                    P_Pa=pressures,
                    states=size,
                    **options,
                )
                yield row, partial(operation, model, state, **options), t

    if section in ("all", "rr"):
        feed = [0.30, 0.20, 0.20, 0.20, 0.10]
        ratios = [4.0, 2.0, 0.8, 0.35, 0.05]
        for count in (1, size):
            x, k = cfg.tensor(feed), cfg.tensor(ratios)
            if count > 1:
                x = x.repeat(count, 1)
                k = k.repeat(count, 1)
            row = dict(
                section="rr", operation="rachford_rice", composition=feed, K=ratios, states=count
            )
            yield row, partial(tf.rachford_rice, x, k), k.requires_grad_()

    if section in ("all", "gerg") and cfg.device.type == "cpu":
        names, feed = ("carbon_dioxide", "hydrogen"), [0.94, 0.06]
        model = tf.gerg2008(names)
        t = cfg.tensor(260.0, requires_grad=True)
        state = tf.ChemicalState(t, cfg.tensor(4e6), cfg.tensor(feed))
        row = dict(
            section="gerg",
            model="GERG2008",
            operation="two_phase_flash",
            components=names,
            composition=feed,
            T_K=260,
            P_Pa=4e6,
            states=1,
        )
        yield row, partial(tf.two_phase_flash, model, state), t


def _observable(result):
    if hasattr(result, "minimum_tpd"):
        return result.minimum_tpd
    if hasattr(result, "vapor_fraction"):
        return result.vapor_fraction
    return result.phase_fractions[1]


def _run(call, variable, gpu, *, check=False):
    """Time one fresh forward and reverse pass. Use the first call for verification."""
    if gpu:
        torch.cuda.synchronize()
    start = perf_counter_ns()
    result = call()
    value = _observable(result)
    loss = value.sum() if value.ndim else value
    if gpu:
        torch.cuda.synchronize()
    forward = perf_counter_ns()
    (derivative,) = torch.autograd.grad(loss, variable)
    if gpu:
        torch.cuda.synchronize()
    end = perf_counter_ns()
    if check:
        return _check(result, value.detach(), derivative)
    return (forward - start, end - forward, end - start)


def _check(result, value, derivative):
    converged = result.converged
    if not bool(converged.all() if isinstance(converged, torch.Tensor) else converged):
        raise ArithmeticError("Unconverged equilibrium")
    if hasattr(result, "minimum_tpd"):
        if not bool((value < 0).all()):
            raise ArithmeticError("Expected negative TPD")
    elif getattr(result, "nphases", 2) != 2 or not bool(((value > 0) & (value < 1)).all()):
        raise ArithmeticError("Expected a two-phase split")
    checks = dict(iterations=result.iterations)
    for name, data in (("value", value), ("derivative", derivative)):
        if not bool(torch.isfinite(data).all()):
            raise ArithmeticError(f"Nonfinite {name}")
        checks[name] = dict(min=float(data.min()), mean=float(data.mean()), max=float(data.max()))
    residual = getattr(result, "residual_norm", getattr(result, "residual", None))
    if residual is not None:
        checks["max_residual"] = float(residual.detach().abs().max())
    if hasattr(result, "diagnostics"):
        checks["solver"] = result.diagnostics.get("solver", "general")
    return checks


def _measure(row, call, variable, args):
    gpu = variable.is_cuda
    checks = _run(call, variable, gpu, check=True)
    for _ in range(WARMUPS):
        _run(call, variable, gpu)
    samples = []
    for _ in range(args.repeats):
        block = [_run(call, variable, gpu) for _ in range(args.calls)]
        samples.append(np.mean(block, axis=0) / 1e3)
    peak = None
    if gpu:
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        _run(call, variable, gpu)
        peak = torch.cuda.max_memory_allocated() - base
    times = {}
    for name, column in zip(("forward", "backward", "total"), np.transpose(samples), strict=True):
        q1, median, q3 = np.percentile(column, [25, 50, 75])
        times[name] = dict(q1=q1, median=median, q3=q3)
    return dict(
        **row,
        variable="K" if row["section"] == "rr" else "T_K",
        checks=checks,
        times_us=times,
        peak_bytes=peak,
    )


def main():
    """Write quartiles of block means per complete call as one JSON document."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--section", choices=("all", "scalar", "batch", "rr", "gerg"), default="all"
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--calls", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or args.calls < 1 or args.batch_size < 2:
        parser.error("Use positive repeats and calls, and a batch of at least two states")
    if args.device == "cuda" and args.section in ("scalar", "gerg"):
        parser.error("The scalar specializations run on CPU")
    cfg = tf.configure(
        device=args.device, dtype=torch.float64, num_threads=1, num_interop_threads=1
    )
    rows = [_measure(*case, args) for case in _cases(cfg, args.section, args.batch_size)]
    config = dict(
        **vars(args),
        python=platform.python_version(),
        torch=str(torch.__version__),
        torch_flash=tf.__version__,
        cuda=torch.version.cuda,
        dtype="float64",
        threads=1,
        compiled=os.environ.get("TORCH_FLASH_NUMBA") == "1",
        gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
        warmups_after_check=WARMUPS,
    )
    print(json.dumps(dict(config=config, rows=rows), allow_nan=False))


if __name__ == "__main__":
    main()
