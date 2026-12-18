"""Measure TP flash defaults on a binary feed and a known two-phase batch.

Run once per source tree with identical command-line options. Use --batch-only
for the batched CUDA study. The Wilson parameters are illustrative.
The first measurement includes any lazy solver initialization. Model and input
construction are outside both the first call and the warmed blocks.
"""

import argparse
import json
import platform
from functools import partial
from time import perf_counter_ns

import numpy as np
import torch

import torch_flash as tf
from torch_flash.activity import Wilson
from torch_flash.eos.cubic import PR78
from torch_flash.mixing import HuronVidalMixing


def _models(components):
    interaction = components.critical_temperature.new_tensor([[0.0, 0.0133], [0.0133, 0.0]])
    activity = Wilson(1000 * interaction, interaction.new_full((2,), 1e-4))
    mixing = HuronVidalMixing(activity, delta1=PR78.delta1, delta2=PR78.delta2)
    return {
        "PR78": tf.peng_robinson_1978(components, kij=interaction),
        "SRK": tf.soave_redlich_kwong(components, kij=interaction),
        "PPR78": tf.predictive_peng_robinson_1978(components),
        "PR78-HV-Wilson": tf.peng_robinson_1978(components, mixing=mixing),
    }


def _measure(solve, args, calls):
    def block(count):
        if args.device == "cuda":
            torch.cuda.synchronize()
        start = perf_counter_ns()
        for _ in range(count):
            result = solve()
        if args.device == "cuda":
            torch.cuda.synchronize()
        return (perf_counter_ns() - start) / count / 1000, result

    first, result = block(1)
    block(1)
    samples = [block(calls)[0] for _ in range(args.repeats)]
    q1, median, q3 = np.percentile(samples, [25, 50, 75])
    return result, dict(first_us=first, calls=calls, q1_us=q1, median_us=median, q3_us=q3)


def _check(result, feed):
    if isinstance(result, tf.FlashResult):
        assert result.converged and result.nphases == 2
        beta = result.phase_fractions[1]
        liquid, vapor = (phase.composition for phase in result.phases)
        solver = result.diagnostics.get("solver", "general")
    else:
        assert bool(result.converged.all())
        beta, liquid, vapor = (
            result.vapor_fraction,
            result.liquid_composition,
            result.vapor_composition,
        )
        solver = "batched"
    balance = ((1 - beta[..., None]) * liquid + beta[..., None] * vapor - feed).abs().max()
    assert bool(((beta > 0) & (beta < 1)).all())
    assert float((vapor[..., 0] - liquid[..., 0]).min()) > 0.1
    assert float(balance) < 1e-12 and float(result.residual_norm.max()) <= 1e-8
    return dict(
        solver=solver,
        iterations=result.iterations,
        balance=float(balance),
        residual=float(result.residual_norm.max()),
        mean_beta=float(beta.mean()),
        mean_x1=float(liquid[..., 0].mean()),
        mean_y1=float(vapor[..., 0].mean()),
    )


def main():
    """Report microseconds per complete solve, including convergence checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--calls", type=int, default=3)
    parser.add_argument(
        "--fast-calls", type=int, default=100, help="Calls per scalar CPU cubic control block"
    )
    parser.add_argument("--batch-only", action="store_true")
    args = parser.parse_args()
    if min(args.batch, args.repeats, args.calls, args.fast_calls) < 1:
        parser.error("Batch size, calls and repeats must be positive")
    tf.configure(device=args.device, dtype=torch.float64, num_threads=1, num_interop_threads=1)
    names = ("methane", "n_butane")
    components = tf.component_set(names)
    feed = components.critical_temperature.new_tensor([0.5, 0.5])
    state = tf.ChemicalState(feed.new_tensor(270.0), feed.new_tensor(3e6), feed)
    batch = tf.ChemicalState(
        torch.linspace(264, 279, args.batch, dtype=feed.dtype, device=feed.device),
        torch.linspace(2.5e6, 3.1e6, args.batch, dtype=feed.dtype, device=feed.device),
        feed,
    )
    rows = []
    for family, model in _models(components).items():
        solves = {"batch_default": partial(tf.batched_two_phase_flash, model, batch)}
        if not args.batch_only:
            solves["scalar_default"] = partial(tf.two_phase_flash, model, state)
            solves["scalar_initial_k"] = partial(
                tf.two_phase_flash, model, state, initial_k_values=feed.new_tensor([3.0, 0.15])
            )
        for operation, solve in solves.items():
            fast = (
                args.device == "cpu"
                and operation == "scalar_default"
                and family != "PR78-HV-Wilson"
            )
            result, timing = _measure(solve, args, args.fast_calls if fast else args.calls)
            rows.append(dict(family=family, operation=operation, **timing, **_check(result, feed)))
    report = dict(
        inputs=dict(
            **vars(args),
            species=names,
            feed=feed.tolist(),
            dtype=str(feed.dtype),
            threads=1,
            scalar_T_K=270.0,
            scalar_P_Pa=3e6,
            initial_K=[3.0, 0.15],
            PR78_SRK_k12=0.0133,
            Wilson_symmetric_energy_J_mol=13.3,
            Wilson_pure_volumes_m3_mol=[1e-4, 1e-4],
            batch_T_K=[264, 279],
            batch_P_Pa=[2.5e6, 3.1e6],
            warmups_after_first=1,
        ),
        versions=dict(
            python=platform.python_version(), torch=torch.__version__, numpy=np.__version__
        ),
        rows=rows,
    )
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
