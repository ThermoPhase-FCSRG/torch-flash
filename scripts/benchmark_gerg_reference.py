"""Compare the two GERG-2008 databases at the 50 prescribed states of study 49.

Time only the joint call, with and without a fresh graph. Model construction,
input preparation, and checks against the two teqp references are untimed.
"""

import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from benchmark_gerg_teqp import ATOL, RTOL
from benchmark_helmholtz_autograd import _check
from benchmark_helmholtz_operators import _values
from benchmark_molar_teqp import _native_calls

import torch_flash as tf
from torch_flash.eos import _helmholtz_cpu

_GRID = Path(__file__).parents[1] / "notebooks/performance/results/molar_teqp/after.json"
_REPEATS = 7
_CALLS = 25


def _compare(row, methods, mode):
    """Alternate execution order and check the last result of each block."""
    targets = {"article": np.array(row["teqp"]), "iso": np.array(row["stock_gerg"])}
    timings = {name: {"samples_us": [], "max_error_fraction": 0.0} for name in targets}
    for block in range(_REPEATS + 2):
        count = 1 if block < 2 else _CALLS
        order = ("article", "iso") if (row["case"] + block) % 2 else ("iso", "article")
        for name in order:
            call = methods[name][mode]
            start = perf_counter_ns()
            for _ in range(count):
                result = call()
            elapsed = (perf_counter_ns() - start) / (1000 * count)
            values = _values(result, "torch-flash", mode)
            del result
            target = targets[name]
            _check(values, target)
            fraction = np.max(abs(values - target) / (ATOL + RTOL * abs(target)))
            timing = timings[name]
            timing["max_error_fraction"] = max(timing["max_error_fraction"], float(fraction))
            if block == 0:
                timing["first_us"] = elapsed
            elif block > 1:
                timing["samples_us"].append(elapsed)
    return timings


def main():
    """Write paired first calls and warmed latencies to standard output as JSON."""
    cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1, num_interop_threads=1)
    grid = json.loads(_GRID.read_text(encoding="utf-8"))
    assert grid["versions"]["teqp"] == "0.23.2"
    assert tuple(grid["protocol"]["fields"]) == tf.MolarHelmholtzProperties._fields
    results = []
    models = {}
    for row in grid["checks"]:
        if row["model"] != "GERG-2008":
            continue
        names = tuple(row["components"])
        if names not in models:
            models[names] = {
                "article": tf.gerg2008(names),
                "iso": tf.gerg2008(names, parameter_set="GERG-2008-ISO"),
            }
        inputs = [cfg.tensor(row[k]) for k in ("T_K", "rho_mol_m3", "composition")]
        methods = {k: _native_calls(model, *inputs) for k, model in models[names].items()}
        for mode in ("joint", "tracked"):
            timings = _compare(row, methods, mode)
            results.append(dict(case=row["case"], mode=mode, **timings))
    assert len(results) == 100
    report = dict(
        generator=Path(__file__).name,
        grid=_GRID.name,
        versions=dict(
            python=platform.python_version(),
            torch=str(torch.__version__),
            torch_flash=tf.__version__,
            numpy=np.__version__,
        ),
        protocol=dict(
            device="cpu",
            dtype="float64",
            threads=1,
            warmups=1,
            repeats=_REPEATS,
            paired_calls=_CALLS,
            linked=hasattr(_helmholtz_cpu.Kernel, "operators"),
        ),
        timings=results,
    )
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
