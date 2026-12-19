"""Time complete deterministic Adam fits on one CPU thread.

Select one build per process with PYTHONPATH. Redirect stdout to JSON, then
pass that file with --check to the other build. Synthetic targets exercise
the equations and optimizer trajectory, not experimental validation. Data
generation, resetting parameters and verification are outside each timer.
"""

from __future__ import annotations

import argparse
import json
import platform
from itertools import combinations
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

import torch_flash as tf
from torch_flash.fitting import fit_parameters, least_squares_loss, phase_equilibrium_residual


def _cubic(names):
    indices = tuple(range(len(names)))
    system = tf.CubicInteractionFitSystem(tf.component_set(names), indices, ())
    pairs = tuple(combinations(indices, 2))

    def build(values):
        return tf.build_cubic_interaction_models(
            tf.peng_robinson_1978, (system,), values, kij_pairs=pairs, lij_pairs=pairs
        )[0]

    return build, 2 * len(pairs)


def _bubble():
    names = ("methane", "n_butane")
    build, count = _cubic(names)
    reference = build(torch.zeros(count))
    temperature = torch.linspace(260.0, 280.0, 6)
    methane = torch.linspace(0.46, 0.51, 6)
    liquid = torch.stack((methane, 1 - methane), -1)
    points = [
        tf.binary_bubble_point(reference, t, x, tolerance=1e-10)
        for t, x in zip(temperature, liquid, strict=True)
    ]
    if not all(p.converged and p.residual_norm <= 1e-10 for p in points):
        raise ArithmeticError("Unresolved synthetic bubble point")
    pressure = torch.stack([p.pressure for p in points])
    vapor = torch.stack([p.vapor_composition for p in points])
    if not torch.all(vapor[:, 0] - methane > 0.1):
        raise ArithmeticError("Degenerate phase pair")

    def loss(parameters):
        residual = phase_equilibrium_residual(
            build(parameters), temperature, pressure, liquid, vapor
        )
        return residual.square().mean()

    return (
        dict(case="PR78-fugacity", components=names, states=len(points)),
        torch.tensor([0.04, -0.02]),
        loss,
    )


def _pressure(factory, names):
    states = 64
    generator = torch.Generator().manual_seed(43)
    temperature = torch.linspace(335.0, 425.0, states)
    rho = 300.0 + 1700.0 * torch.rand(states, generator=generator)
    fractions = torch.rand((states, len(names)), generator=generator)
    fractions /= fractions.sum(-1, keepdim=True)
    volume = rho.reciprocal()
    if factory is tf.peng_robinson_1978:
        build, count = _cubic(names)
        target = torch.linspace(-0.02, 0.04, count)
        initial = torch.zeros_like(target)

        def predict(parameters):
            return build(parameters).pressure(temperature, volume, fractions)

    else:
        model = factory(names)
        pairs = torch.triu_indices(len(names), len(names), offset=1).unbind()
        base = model.gamma_temperature
        target = base[pairs]
        initial = target + torch.linspace(-0.04, 0.04, len(target))

        def predict(parameters):
            # Keep the reduction table symmetric and its diagonal fixed.
            change = torch.zeros_like(base).index_put(pairs, parameters - target)
            model.gamma_temperature = base + (change + change.T)
            return model.pressure(temperature, volume, fractions)

    observations = predict(target)
    if not torch.all(torch.isfinite(observations) & (observations > 0)):
        raise ArithmeticError("Invalid synthetic pressure")

    def loss(parameters):
        return least_squares_loss(predict(parameters), observations, scale=observations)

    return dict(case=f"{factory.__name__}-pressure", components=names, states=states), initial, loss


def _measure(problem, args):
    label, initial, objective = problem
    samples = []
    reference = None
    for repeat in range(args.repeats + 1):
        values = torch.nn.Parameter(initial.clone())
        calls = 0

        def closure(values=values):
            nonlocal calls
            calls += 1
            return objective(values)

        start = perf_counter_ns()
        result = fit_parameters(
            [values], closure, max_iterations=args.iterations, learning_rate=0.005, tolerance=0.0
        )
        elapsed = perf_counter_ns() - start
        if result.iterations != args.iterations or result.final_loss >= result.losses[0]:
            raise ArithmeticError(f"Incomplete fit for {label}")
        selected = objective(values).detach()
        torch.testing.assert_close(selected, selected.new_tensor(result.final_loss), rtol=0, atol=0)
        trajectory = dict(
            parameters=values.detach().tolist(), losses=result.losses, final_loss=result.final_loss
        )
        if repeat == 0:
            reference = trajectory
        else:
            if trajectory != reference:
                raise ArithmeticError(f"Nondeterministic fit for {label}")
            samples.append(elapsed)
    return dict(**label, **reference, calls=calls, median_ns=median(samples), samples_ns=samples)


def main():
    """Verify fitted parameters and report all elapsed times in nanoseconds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    if min(args.iterations, args.repeats) < 1:
        parser.error("Use positive iterations and repeats")
    tf.configure(device="cpu", dtype=torch.float64, num_threads=1, num_interop_threads=1)
    names = (
        "methane",
        "ethane",
        "propane",
        "n_butane",
        "nitrogen",
        "carbon_dioxide",
        "hydrogen",
        "n_pentane",
    )
    problems = (
        _bubble(),
        _pressure(tf.peng_robinson_1978, names),
        _pressure(tf.gerg2008, ("methane", "ethane", "nitrogen")),
        _pressure(tf.eoscg2021, ("carbon_dioxide", "hydrogen", "water")),
    )
    rows = [_measure(problem, args) for problem in problems]
    if args.check:
        previous = json.loads(args.check.read_text())["rows"]
        for row, old in zip(rows, previous, strict=True):
            if row["case"] != old["case"] or list(row["components"]) != old["components"]:
                raise ValueError("Mismatched calibration problems")
            for key in ("parameters", "losses", "final_loss"):
                torch.testing.assert_close(
                    torch.tensor(row[key]), torch.tensor(old[key]), rtol=2e-12, atol=1e-16
                )
    report = dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        dtype="float64",
        threads=1,
        optimizer="adam",
        learning_rate=0.005,
        iterations=args.iterations,
        warmups=1,
        repeats=args.repeats,
        checked=args.check is not None,
        rows=rows,
    )
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
