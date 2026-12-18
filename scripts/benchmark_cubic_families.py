"""Compare scalar CPU TP flashes with ThermoPack at matched inputs.

Run with pixi run -e benchmarks python scripts/benchmark_cubic_families.py.
The default run pairs eight states across four mixtures and three EOS models.
All acentric factors lie below the PR78 switch, so PR76 and PR78 use the same
alpha correlation here. SRK uses its own interaction parameters and alpha.
Each operation has a first call, a warm-up, and seven timed blocks by default.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
from dataclasses import asdict
from importlib.metadata import version
from itertools import product

import numpy as np
import torch
from benchmark_multicomponent import _benchmark, _models
from thermopack.cubic import PengRobinson, PengRobinson78, SoaveRedlichKwong

import torch_flash as tf
from torch_flash.constants import R

FAMILIES = {
    "PR76": (tf.peng_robinson_1976, PengRobinson),
    "PR78": (tf.peng_robinson_1978, PengRobinson78),
    "SRK": (tf.soave_redlich_kwong, SoaveRedlichKwong),
}
SIZES = (2, 3, 5, 8)
STATES = (
    (270.0, 3e6, "equimolar"),
    (300.0, 14e6, "equimolar"),
    (235.0, 1e6, "equimolar"),
    (300.0, 8e6, "equimolar"),
    (300.0, 3e6, "methane-rich"),
    (335.0, 5e6, "methane-rich"),
    (370.0, 0.5e6, "methane-rich"),
    (370.0, 5e6, "equimolar"),
)


def _check_alpha(model, reference, inputs, states):
    """Check the temperature dependence of each pure attraction via pressure."""
    volume = 0.004
    pure = torch.eye(inputs["ncomponents"])
    errors = []
    for temperature in sorted({t for t, _, _ in states}):
        actual = model.pressure(torch.tensor(temperature), torch.tensor(volume), pure).numpy()
        expected = np.array(
            [reference.pressure_tv(temperature, volume, x.numpy())[0] for x in pure]
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0)
        errors.append(float(np.max(abs(actual / expected - 1))))
    inputs.update(alpha_check_volume_m3_mol=volume, max_pure_pressure_rel_error=max(errors))


def main():
    """Write inputs, solver diagnostics and per-call timings in microseconds as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--external-stability",
        action="store_true",
        help="Use the source build in thermopack_stability.py",
    )
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument("--sizes", nargs="+", type=int, choices=SIZES, default=SIZES)
    parser.add_argument(
        "--states", type=int, default=len(STATES), help="Number of states per mixture"
    )
    parser.add_argument(
        "--offset", type=int, default=0, help="Start at this zero-based state index"
    )
    parser.add_argument("--calls", type=int, default=1, help="Native calls per timed block")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument(
        "--gradients",
        dest="no_grad",
        action="store_false",
        help="Time reverse AD and check vapor fraction derivatives",
    )
    parser.set_defaults(tensor=False, no_grad=True)
    args = parser.parse_args()
    if (
        args.calls < 1
        or args.repeats < 1
        or not 1 <= args.states
        or args.offset < 0
        or args.offset + args.states > len(STATES)
    ):
        parser.error("Positive --calls and --repeats and a valid --states count are required")
    if version("thermopack") != "2.2.3":
        parser.error("Use the ThermoPack 2.2.3 wheel")
    tf.configure(device="cpu", dtype=torch.float64, num_threads=1, num_interop_threads=1)
    states = STATES[args.offset : args.offset + args.states]
    checks, timings, mixtures = [], [], []
    for family, n in product(args.families, args.sizes):
        model, reference, inputs = _models(n, *FAMILIES[family])
        inputs.update(family=family, constants=asdict(model.constants))
        _check_alpha(model, reference, inputs, states)
        mixtures.append(inputs)
        check = None
        if args.external_stability:
            from thermopack_stability import ThermoPackStability

            check = ThermoPackStability(reference)
        for T, P, feed in states:
            key = dict(family=family, ncomponents=n, T_K=T, P_Pa=P, feed=feed)
            row, samples = _benchmark(model, reference, key, args, check)
            if row.get("max_log_phi_abs_error", 0) > 1e-10:
                row["issues"].append("log_phi_difference")
            for field, value in row.items():
                if (
                    field not in ("issues", "grad_beta")
                    and isinstance(value, (float, list))
                    and not np.isfinite(value).all()
                ):
                    row["issues"].append(f"nonfinite {field}")
                    row[field] = None
            checks.append(row)
            timings.extend(samples)
    compiled = os.environ.get("TORCH_FLASH_NUMBA") == "1"
    from torch_flash.flash._multicomponent_cubic import numerical_solver

    backend = "numba" if compiled else numerical_solver().__module__
    packages = ["torch", "torch-flash", "thermopack", "numpy"]
    if compiled:
        packages.extend(("numba", "scipy"))
    report = dict(
        versions=dict(
            python=platform.python_version(), **{name: version(name) for name in packages}
        ),
        inputs=dict(
            search_backend=backend,
            families=args.families,
            sizes=args.sizes,
            mixing="vdW",
            volume_shift=False,
            R=R,
            mixtures=mixtures,
            dtype="torch.float64",
            threads=1,
            gradients=not args.no_grad,
            compiled=compiled,
            external_stability=args.external_stability,
            repeats=args.repeats,
            warmups_after_first=1,
        ),
        checks=checks,
        timings=timings,
    )
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
