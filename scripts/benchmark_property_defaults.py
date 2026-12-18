"""Benchmark public homogeneous-state calls with the same CPU float64 inputs."""

from __future__ import annotations

import argparse
import json
import platform
from dataclasses import fields
from statistics import median, quantiles
from time import perf_counter_ns

import torch

import torch_flash as tf
from torch_flash.eos import cpa_folas_2005

CASES = (
    ("PR78", ("methane", "n_butane"), 270.0, 1.5e6, (0.4, 0.6), "liquid"),
    ("SRK", ("methane", "n_butane"), 340.0, 1.5e6, (0.7, 0.3), "vapor"),
    ("GERG-2008", ("hydrogen", "methane"), 310.0, 4e6, (0.4, 0.6), "vapor"),
    ("EOS-CG-2021", ("carbon_dioxide", "hydrogen"), 330.0, 2e6, (0.95, 0.05), "vapor"),
    ("CPA", ("water", "methanol"), 330.0, 2e6, (0.4, 0.6), "liquid"),
)
FACTORIES = {
    "PR78": lambda names: tf.peng_robinson_1978(tf.component_set(names)),
    "SRK": lambda names: tf.soave_redlich_kwong(tf.component_set(names)),
    "CPA": cpa_folas_2005,
    "GERG-2008": tf.gerg2008,
    "EOS-CG-2021": tf.eoscg2021,
}


def _values(result):
    if isinstance(result, torch.Tensor):
        return {"value": result}
    return {
        field.name: value
        for field in fields(result)
        if isinstance(value := getattr(result, field.name), torch.Tensor)
    }


def _measure(call, repeats, calls):
    start = perf_counter_ns()
    result = call()
    first_us = (perf_counter_ns() - start) / 1000
    values = _values(result)
    for value in values.values():
        if not torch.isfinite(value).all():
            raise ArithmeticError("nonfinite property")
    call()
    samples = []
    for _ in range(repeats):
        start = perf_counter_ns()
        for _ in range(calls):
            last = call()
        samples.append((perf_counter_ns() - start) / (calls * 1000))
        torch.testing.assert_close(_values(last), values, rtol=2e-12, atol=5e-14)
    q25, _, q75 = quantiles(samples, n=4, method="inclusive")
    return {
        "first_us": first_us,
        "samples_us": samples,
        "median_us": median(samples),
        "q25_us": q25,
        "q75_us": q75,
        "values": {name: value.tolist() for name, value in values.items()},
    }


def _case(config, case, args):
    family, names, temperature, pressure, fractions, phase = case
    model = FACTORIES[family](names)
    t, p, x = map(config.tensor, (temperature, pressure, fractions))
    state = tf.ChemicalState(t, p, x)
    volume = model.molar_volume(t, p, x, phase)
    recovered = model.pressure(t, volume, x)
    torch.testing.assert_close(recovered, p, rtol=1e-9, atol=0)
    operations = {
        "pressure": lambda: model.pressure(t, volume, x),
        "molar_volume": lambda: model.molar_volume(t, p, x, phase),
        "phase_properties": lambda: tf.phase_properties(model, state, phase),
        "phase_identification_parameter": lambda: tf.phase_identification_parameter(
            model, state, phase
        ),
        "phase_response_derivatives": lambda: tf.phase_response_derivatives(model, state, phase),
    }
    if family == "CPA":
        density = volume.reciprocal()
        operations["site_fractions"] = lambda: model.site_fractions(t, density, x)
        operations["stable_volume"] = lambda: model.molar_volume(t, p, x, "stable")
    return {
        "family": family,
        "components": names,
        "T_K": temperature,
        "P_Pa": pressure,
        "composition": fractions,
        "phase": phase,
        "relative_pressure_error": abs((recovered / p).item() - 1),
        "operations": {
            name: _measure(call, args.repeats, args.calls) for name, call in operations.items()
        },
    }


def main() -> None:
    """Print per-case outputs and timings as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--calls", type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 2 or args.calls < 1:
        parser.error("need at least two repeats and one call per block")
    config = tf.configure(device="cpu", dtype=torch.float64, num_threads=1, num_interop_threads=1)
    data = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": "cpu",
        "threads": 1,
        "dtype": "float64",
        "repeats": args.repeats,
        "calls": args.calls,
        "cases": [_case(config, case, args) for case in CASES],
    }
    print(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    main()
