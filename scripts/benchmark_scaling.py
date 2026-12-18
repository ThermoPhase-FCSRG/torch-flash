"""Measure strong and weak scaling of independent, device-resident states.

Run once for each CPU thread count or number of GPUs. See docs/performance.md
for the study commands. The default smoke run uses small CPU batches.
Use --predictive for ternary PPR78 stability and two-phase splits.
Use --multifluid for full-mixture pressure and binary stable volume with
GERG-2008 and EOS-CG-2021. Both workloads span 315 to 325 K.
"""

from __future__ import annotations

import argparse
import json
import platform
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import torch
import torch.multiprocessing as mp

import torch_flash as tf
from torch_flash.constants import R

# Nested component sets for the pressure-only contraction experiment.
NAMES = (
    "methane",
    "n_butane",
    "ethane",
    "propane",
    "n_pentane",
    "n_hexane",
    "n_heptane",
    "n_octane",
    "n_nonane",
    "n_decane",
    "isobutane",
    "isopentane",
    "benzene",
    "toluene",
    "nitrogen",
    "oxygen",
    "carbon_dioxide",
    "hydrogen",
    "argon",
    "water",
    "hydrogen_sulfide",
    "methanol",
    "ethanol",
    "1_propanol",
    "2_propanol",
    "1_butanol",
    "1_pentanol",
    "1_octanol",
    "o_xylene",
    "m_xylene",
    "p_xylene",
    "carbon_monoxide",
)
OPERATIONS = ("pressure", "pressure gradient", "liquid volume", "known split")
MULTIFLUID = {"GERG2008": (tf.gerg2008, 21), "EOSCG2021": (tf.eoscg2021, 16)}


def _cases(gpu: bool, count: int, full: bool):
    """Yield distinct workloads. Shared strong/weak points are measured once."""
    for operation in OPERATIONS:
        flash = operation == "known split"
        strong = (65536 if flash else 1048576) if gpu else (16384 if flash else 262144)
        weak = strong // (2 if gpu else 16)
        if not full:
            strong, weak = 64, 16
        sizes = {strong, weak * count}
        if count == 1:
            sizes.update((1, 16, 256, 4096, 16384) if full else (1,))
        for size in sorted(sizes):
            yield operation, size, 2, size == strong, size == weak * count
    if count == 1:
        for components in (4, 8, 16, 32) if full else (4,):
            yield "pressure", 4096 if full else 16, components, False, False


def _predictive_cases(gpu: bool, count: int, full: bool):
    """Use the same ternary ramp for both fixed-work and fixed-work-per-resource runs."""
    strong = (16384 if gpu else 4096) if full else 64
    weak = strong // (2 if gpu else 8)
    sizes = {strong, weak * count}
    if count == 1:
        sizes.update((16, 256, 1024) if full else (1,))
    for operation in ("stability", "known split"):
        for size in sorted(sizes):
            yield operation, size, 3, size == strong, size == weak * count


def _multifluid_cases(gpu: bool, count: int, full: bool):
    """Hold global work fixed or fix local work per CPU thread or GPU."""
    for family, (_, number) in MULTIFLUID.items():
        for operation, components, strong, local in (
            ("pressure", number, 65536 if gpu else 8192, 32768 if gpu else 1024),
            ("stable volume", 2, 8192 if gpu else 512, 4096 if gpu else 64),
        ):
            if not full:
                strong, local = 64, 8
            weak = local * count
            for size in sorted({strong, weak}):
                yield family, operation, size, components, size == strong, size == weak


def _multifluid_workload(cfg, family, operation, size, rank, ranks):
    """Use a common feed and partition a single global temperature ramp."""
    width = size // ranks
    index = torch.arange(rank * width, (rank + 1) * width, **cfg.tensor_options)
    temperature = 315.0 + 10.0 * index / (size - 1)
    factory, number = MULTIFLUID[family]
    if operation == "pressure":
        model = factory()
        composition = torch.full((number,), 1.0 / number, **cfg.tensor_options)
        fixed = torch.full_like(temperature, 1e-3)  # m³/mol
        function = model.pressure
    else:
        model = factory(("methane", "carbon_dioxide"))
        composition = cfg.tensor([0.3, 0.7])
        fixed = torch.full_like(temperature, 4e6)  # Pa
        function = model.molar_volume  # stable root

    def evaluate():
        return function(temperature, fixed, composition)

    def check(result):
        if not bool((torch.isfinite(result) & (result > 0)).all()):
            raise ArithmeticError("Nonfinite or nonpositive pressure or volume")
        # Compare the ends of each shard with scalar calls, including the
        # independent density scan used for a scalar stable-root request.
        scalar = torch.stack([function(temperature[i], fixed[i], composition) for i in (0, -1)])
        ends = torch.stack((result[0], result[-1]))
        torch.testing.assert_close(ends, scalar, rtol=2e-12, atol=0)
        errors = dict(endpoint_relative=float((ends / scalar - 1).abs().max()))
        if operation == "stable volume":
            recovered = model.pressure(temperature, result, composition)
            torch.testing.assert_close(recovered, fixed, rtol=1e-11, atol=0)
            errors["pressure_relative"] = float((recovered / fixed - 1).abs().max())
        return errors

    return evaluate, check


def _predictive_workload(cfg, operation, size, rank, ranks):
    """Partition the global T,P ramp without repeating the endpoints on each rank."""
    width = size // ranks
    grid = torch.arange(rank * width, (rank + 1) * width, **cfg.tensor_options) / max(size - 1, 1)
    model = tf.predictive_peng_robinson_1978(tf.component_set(("methane", "ethane", "n_butane")))
    state = tf.ChemicalState(260 + 20 * grid, 2.75e6 + 0.45e6 * grid, cfg.tensor([0.45, 0.2, 0.35]))
    function = (
        tf.batched_tangent_plane_stability
        if operation == "stability"
        else tf.batched_two_phase_flash
    )

    def evaluate():
        return function(model, state)

    def check(result):
        if operation == "stability":
            if not bool((result.converged & ~result.stable & (result.minimum_tpd < -1e-8)).all()):
                raise ArithmeticError("Unresolved or nonnegative tangent-plane distance")
            return dict(
                max_tpd=float(result.minimum_tpd.max()),
                residual=float(result.residual_norm.max()),
                iterations=result.iterations,
            )
        return _check_split(model, state, result)

    return evaluate, check


def _pressure_check(model, temperature, volume, composition):
    """Independently materialize the original dense quadratic attraction."""
    # Peng and Robinson (1976), Eqs. (4), (20)-(22), doi:10.1021/i160057a011.
    pure_a, pure_b = model.pure_parameters(temperature)
    cross = model.mixing.cross_a(pure_a)
    attraction = torch.einsum("...i,...ij,...j->...", composition, cross, composition)
    covolume = (composition * pure_b).sum(dim=-1)
    return R * temperature / (volume - covolume) - attraction / (
        volume * (volume + covolume) + covolume * (volume - covolume)
    )


def _check_split(model, state, result):
    temperature, pressure, composition = state.temperature, state.pressure, state.composition
    beta = result.vapor_fraction
    x, y = result.liquid_composition, result.vapor_composition
    if not bool((result.converged & (beta > 0) & (beta < 1)).all()):
        raise ArithmeticError("Nonconverged or nonphysical split")
    if not bool(((y[:, 0] > x[:, 0]) & (x > 0).all(-1) & (y > 0).all(-1)).all()):
        raise ArithmeticError("Invalid phase composition or collapsed branch")
    delta = (
        torch.log(x / y)
        + model.log_fugacity_coefficients(temperature, pressure, x, "liquid")
        - model.log_fugacity_coefficients(temperature, pressure, y, "vapor")
    )
    balance = x + beta[:, None] * (y - x) - composition
    errors = torch.stack([balance.abs().max(), *[(z.sum(-1) - 1).abs().max() for z in (x, y)]])
    if not (errors.max() < 1e-12 and delta.abs().max() <= 1e-8):
        raise ArithmeticError("Mass balance, normalization or fugacity check failed")
    return dict(
        balance=float(errors.max()),
        log_fugacity=float(delta.abs().max()),
        iterations=result.iterations,
    )


def _workload(cfg, operation, size, components, rank, ranks):
    """Build a disjoint shard of the same global input ramp on every rank."""
    if size % ranks:
        raise ValueError("Choose a total batch size divisible by the number of GPUs")
    width = size // ranks
    row = torch.arange(rank * width, (rank + 1) * width, **cfg.tensor_options)
    offset = row / max(size - 1, 1) - 0.5 if size > 1 else row
    temperature = 270.0 + 10.0 * offset
    pressure = torch.full_like(temperature, 3e6)
    volume = torch.full_like(temperature, 1e-3)
    if components == 2:
        methane = 0.5 + 0.1 * offset
        composition = torch.stack((methane, 1.0 - methane), dim=-1)
    else:
        composition = torch.full((width, components), 1.0 / components, **cfg.tensor_options)
    kij = torch.zeros((components, components), **cfg.tensor_options)
    kij[0, 1] = kij[1, 0] = 0.0133
    model = tf.peng_robinson_1978(tf.component_set(NAMES[:components]), kij=kij)
    state = tf.ChemicalState(temperature, pressure, composition)
    if operation == "pressure gradient":
        temperature.requires_grad_()
        volume.requires_grad_()

    def evaluate():
        if operation == "known split":
            return tf.batched_two_phase_flash(model, state, tolerance=1e-8)
        if operation == "liquid volume":
            return model.molar_volume(temperature, pressure, composition, "liquid")
        value = model.pressure(temperature, volume, composition)
        if operation == "pressure gradient":
            return value, *torch.autograd.grad(value.sum(), (temperature, volume))
        return (value,)

    def check(result):
        if operation == "known split":
            return _check_split(model, state, result)
        if operation == "liquid volume":
            recovered = model.pressure(temperature, result, composition)
            torch.testing.assert_close(recovered, pressure, rtol=1e-11, atol=0)
            return dict(relative=float((recovered / pressure - 1).abs().max()))
        dense = _pressure_check(model, temperature, volume, composition)
        expected = (dense,)
        if operation == "pressure gradient":
            expected = dense, *torch.autograd.grad(dense.sum(), (temperature, volume))
        torch.testing.assert_close(result, expected, rtol=1e-12, atol=1e-8)
        return dict(
            relative=max(
                float((a.detach() / b.detach() - 1).abs().max())
                for a, b in zip(result, expected, strict=True)
            )
        )

    return evaluate, check


def _peak_bytes(evaluate: Callable, device: torch.device) -> int:
    """Measure extra live tensor storage in an untimed call, including results."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        before = torch.cuda.memory_allocated(device)
        evaluate()
        torch.cuda.synchronize(device)
        return torch.cuda.max_memory_allocated(device) - before
    # Count raw allocation and free events once. Summing inclusive per-op
    # totals double counts child operations and ignores temporary lifetimes.
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as trace:
        evaluate()
    events = trace.profiler.kineto_results.events()
    live = peak = 0
    for event in sorted(events, key=lambda e: e.start_ns()):
        if event.name() == "[memory]":
            live += event.nbytes()
            peak = max(peak, live)
    if peak <= 0:
        raise RuntimeError("No CPU allocations recorded by the profiler")
    return peak


def _worker(rank, args, directory, barrier):
    """Measure local execution intervals on a common monotonic clock."""
    device = torch.device("cuda", rank) if args.gpus else torch.device("cpu")
    if args.gpus:
        torch.cuda.set_device(device)
    cfg = tf.configure(
        device=device, dtype=torch.float64, num_threads=args.threads, num_interop_threads=1
    )
    rows = []
    count = args.gpus or args.threads
    ranks = args.gpus or 1
    if args.multifluid:
        workloads = _multifluid_cases(bool(args.gpus), count, args.full)
    else:
        cases = _predictive_cases if args.predictive else _cases
        workloads = ((None, *case) for case in cases(bool(args.gpus), count, args.full))
    for family, operation, size, components, strong, weak in workloads:
        if family is not None:
            evaluate, check = _multifluid_workload(cfg, family, operation, size, rank, ranks)
        elif args.predictive:
            evaluate, check = _predictive_workload(cfg, operation, size, rank, ranks)
        else:
            evaluate, check = _workload(cfg, operation, size, components, rank, ranks)

        def timed_call(evaluate=evaluate):
            if args.gpus:
                torch.cuda.synchronize(device)
            if barrier is not None:
                barrier.wait(timeout=180)
            start = perf_counter_ns()
            result = evaluate()
            if args.gpus:
                torch.cuda.synchronize(device)
            return (start, perf_counter_ns()), result

        first, result = timed_call()
        errors = check(result)
        del result
        for _ in range(2):
            evaluate()
        intervals = [first] + [timed_call()[0] for _ in range(args.repeats)]
        # Limit CPU profiler overhead for full Helmholtz tables. At one
        # thread, measure only the smaller weak-scaling batch.
        profile = count == 1 and (not args.multifluid or args.gpus or weak)
        peak = _peak_bytes(evaluate, device) if profile else None
        rows.append(
            dict(
                operation=operation,
                states=size,
                components=components,
                strong=strong,
                weak=weak,
                intervals=intervals,
                peak_bytes=peak,
                errors=errors,
                **({"family": family} if family is not None else {}),
            )
        )
    Path(directory, f"{rank}.json").write_text(json.dumps(rows, allow_nan=False))


def main() -> None:
    """Print JSON with first-call and warmed wall times, checks and tensor peaks."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--threads", type=int, default=1)
    group.add_argument("--gpus", type=int, choices=(1, 2), default=0)
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--predictive", action="store_true")
    study.add_argument("--multifluid", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 1 or args.threads < 1:
        parser.error("Positive repeat and thread counts required")
    if args.gpus > torch.cuda.device_count():
        parser.error("Too few visible CUDA devices")
    with TemporaryDirectory() as directory:
        if args.gpus > 1:
            barrier = mp.get_context("spawn").Barrier(args.gpus)
            mp.spawn(_worker, args=(args, directory, barrier), nprocs=args.gpus)
        else:
            _worker(0, args, directory, None)
        shards = [
            json.loads(Path(directory, f"{i}.json").read_text()) for i in range(args.gpus or 1)
        ]
    rows = []
    for parts in zip(*shards, strict=True):
        intervals = [part.pop("intervals") for part in parts]
        times = [
            (max(end for _, end in calls) - min(start for start, _ in calls)) / 1e6
            for calls in zip(*intervals, strict=True)
        ]
        row = parts[0]
        for key in row["errors"]:
            row["errors"][key] = max(part["errors"][key] for part in parts)
        rows.append(dict(**row, first_ms=times[0], samples_ms=times[1:]))
    metadata = dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        torch_flash=tf.__version__,
        chemicals=version("chemicals"),
        cuda=torch.version.cuda,
        gpu_names=[torch.cuda.get_device_name(i) for i in range(args.gpus)],
        dtype="float64",
        **vars(args),
    )
    print(json.dumps(dict(config=metadata, rows=rows), allow_nan=False))


if __name__ == "__main__":
    main()
