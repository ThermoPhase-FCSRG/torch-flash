"""Compare separate and joint calls for eleven homogeneous molar properties.

Run this driver unchanged with the study 47 build, then the current build.
It reads the 80 state coordinates from study 47 and prints one JSON report.
Use --smoke for the first mixture, one warm block and one call per block.
Use --cuda with the current build for device-resident batches of 128 copies
of each ten-state group, with and without a weighted reverse pass.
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

import torch_flash as tf

_GRID = Path(__file__).resolve().parents[1] / (
    "notebooks/performance/results/helmholtz_generic/after.json"
)
_FIELDS = (
    "molar_helmholtz_energy",
    "molar_entropy",
    "molar_internal_energy",
    "molar_enthalpy",
    "molar_gibbs_energy",
    "pressure",
    "pressure_temperature_derivative",
    "pressure_density_derivative",
    "molar_heat_capacity_cv",
    "molar_heat_capacity_cp",
    "speed_of_sound",
)
# Scale each field by a fixed SI reference magnitude for the dimensionless
# objective. Each reverse pass receives the same cotangents in field order.
_SCALES = (1e4, 100, 1e4, 1e4, 1e4, 1e7, 1e5, 1e4, 100, 100, 500)
_LIMITS = dict(rtol=2e-12, atol=5e-14)


def _separate(model, *state):
    """Use the pressure call that already returns both slopes."""
    return (
        model.molar_helmholtz_energy(*state),
        model.molar_entropy(*state),
        model.molar_internal_energy(*state),
        model.molar_enthalpy(*state),
        model.molar_gibbs_energy(*state),
        *model.pressure_and_derivatives(*state),
        model.molar_heat_capacity_cv(*state),
        model.molar_heat_capacity_cp(*state),
        model.speed_of_sound(*state),
    )


def _measure(model, rows, task, cfg, repeats, count):
    """Time whole calls, including a fresh graph for each reverse pass."""
    state = tuple(
        cfg.tensor([row[k] for row in rows]) for k in ("T_K", "rho_mol_m3", "composition")
    )
    device = state[0].device
    cuda = device.type == "cuda"
    if cuda:
        state = tuple(v.repeat_interleave(128, dim=0) for v in state)
    elif task != "batch":
        state = tuple(v[0] for v in state)
    if task == "reverse":
        for v in state:
            v.requires_grad_()
        weights = tuple(torch.full_like(state[0], 1 / scale) for scale in _SCALES)

    def evaluate(method):
        values = method(*state)
        if task == "reverse":
            return torch.autograd.grad(values, state, weights)
        return values

    methods = {"separate": partial(_separate, model)}
    if hasattr(model, "molar_helmholtz_properties"):
        methods["joint"] = model.molar_helmholtz_properties

    samples = {key: [] for key in methods}
    peaks = {key: [] for key in methods}
    results = {}
    for block in range(repeats + 2):
        calls = 1 if block < 2 else count
        order = list(methods)
        if (block + rows[0]["case"] + rows[0]["case"] // 10) % 2:
            order.reverse()
        for key in order:
            method = methods[key]
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                baseline = torch.cuda.memory_allocated()
            start = perf_counter_ns()
            for _ in range(calls):
                values = evaluate(method)
            if cuda:
                torch.cuda.synchronize()
            elapsed = (perf_counter_ns() - start) / (1000 * calls)
            samples[key].append(elapsed)
            if cuda:
                peaks[key].append(torch.cuda.max_memory_allocated() - baseline)

            if task != "reverse":
                if key == "joint" and values._fields != _FIELDS:
                    raise ArithmeticError("Unexpected property order")
                if len(values) != len(_FIELDS) or any(v.shape != state[0].shape for v in values):
                    raise ArithmeticError("Unexpected property shape")
            if any(
                v.dtype != torch.float64 or v.device != device or not v.isfinite().all()
                for v in values
            ):
                raise ArithmeticError(f"Invalid {task} result at case {rows[0]['case']}")
            if cuda:
                # Keep the first result per distinct state on the host. Check
                # every copy before discarding repeated values from the report.
                for v in values:
                    torch.testing.assert_close(v, v[::128].repeat_interleave(128, dim=0), **_LIMITS)
                del v
                values = tuple(v[::128].cpu() for v in values)
            if key in results:
                torch.testing.assert_close(tuple(values), results[key], **_LIMITS)
            else:
                results[key] = tuple(values)
            del values

    if "joint" in results:
        torch.testing.assert_close(results["joint"], results["separate"], **_LIMITS)
    if task != "reverse":
        for fields in results.values():
            if cuda:
                distinct = tuple(v[::128].cpu() for v in state)
                _check_properties(distinct, fields, model.molar_mass.cpu())
            else:
                _check_properties(state, fields, model.molar_mass)

    return dict(
        task=task,
        case=rows[0]["case"],
        calls=count,
        results={key: [v.tolist() for v in values] for key, values in results.items()},
        timings={
            key: dict(
                first_us=times[0],
                samples_us=times[2:],
                median_us=float(np.median(times[2:])),
                **({"peak_bytes": peaks[key][2:]} if cuda else {}),
            )
            for key, times in samples.items()
        },
    )


def _check_properties(state, fields, masses):
    """Check mechanical and thermal conditions and closure at fixed composition."""
    t, rho, x = state
    a, s, u, h, g, p, dp_dt, dp_drho, cv, cp, w = fields
    if any((v <= 0).any() for v in (p, dp_drho, cv, cp, w)):
        raise ArithmeticError("Nonpositive pressure, pressure slope, heat capacity or sound speed")
    # Kunz and Wagner (2012), Tables B1 and B2. Neumann et al. (2023), Table 1.
    expected = (
        a + t * s,
        u + p / rho,
        a + p / rho,
        cv + t * dp_dt.square() / (rho.square() * dp_drho),
        (cp / cv) * dp_drho,
    )
    torch.testing.assert_close((u, h, g, cp, w.square() * (x @ masses)), expected, **_LIMITS)


def main():
    """Write timing blocks, input coordinates, values and weighted gradients."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    device = "cuda" if args.cuda else "cpu"
    cfg = tf.configure(device=device, dtype=torch.float64, num_threads=1, num_interop_threads=1)
    source = json.loads(_GRID.read_text(encoding="utf-8"))["checks"]
    keys = ("case", "model", "components", "T_K", "rho_mol_m3", "composition")
    states = [{k: r[k] for k in keys} for r in source[: 10 if args.smoke else 80]]
    if [r["case"] for r in states] != list(range(10 if args.smoke else 80)):
        raise ValueError("Expected the ordered states of study 47")
    repeats = 1 if args.smoke else 5
    calls = 1 if args.smoke else 5
    factories = {"GERG-2008": tf.gerg2008, "EOS-CG-2021": tf.eoscg2021}
    records = []
    for start in range(0, len(states), 10):
        batch = states[start : start + 10]
        first = batch[0]
        if any(r[k] != first[k] for r in batch for k in ("model", "components")):
            raise ValueError("A batch requires one model and one component order")
        model = factories[first["model"]](first["components"])
        if args.cuda:
            # Keep Python-owned graphs on the calling thread at shutdown.
            with torch.autograd.set_multithreading_enabled(False):
                for task in ("batch", "reverse"):
                    records.append(_measure(model, batch, task, cfg, repeats, 1))
            continue
        for row in batch:
            records.append(_measure(model, [row], "scalar", cfg, repeats, calls))
        records.append(_measure(model, batch, "batch", cfg, repeats, 1))
        records.append(_measure(model, [batch[2]], "reverse", cfg, repeats, 1))

    report = dict(
        versions=dict(
            python=platform.python_version(),
            torch=str(torch.__version__),
            numpy=np.__version__,
            torch_flash=tf.__version__,
        ),
        inputs=dict(
            device=device,
            dtype="float64",
            threads=1,
            warmups=1,
            repeats=repeats,
            smoke=args.smoke,
            fields=_FIELDS,
            scales=_SCALES,
            **_LIMITS,
        ),
        states=states,
        records=records,
    )
    if args.cuda:
        report["inputs"].update(batch_size=1280, copies=128)
        report["versions"].update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
