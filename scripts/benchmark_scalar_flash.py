"""Time scalar PR78 flash, stability and vapor-fraction derivatives on one CPU thread.

Run with pixi run -e benchmarks python scripts/benchmark_scalar_flash.py.
Use --tensor to time the general implementation on the same revision.
Both implementations use the same default tolerances and phase checks.
"""

from __future__ import annotations

import argparse
import json
import platform
from contextlib import ExitStack
from importlib.metadata import version
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import torch
from benchmark_thermopack import _check_split
from thermopack.cubic import PengRobinson78

import torch_flash as tf
from torch_flash.constants import R

TEMPERATURE = 270.0
FEED = [0.5, 0.5]
PRESSURES = (3e6, 8.4e6, 8.47e6, 14e6)
# Central perturbations in K, Pa, two unnormalized feed amounts and symmetric k12.
STEPS = np.array([1e-3, 25.0, 1e-5, 1e-5, 1e-5])


def _finite_differences(components: tf.ComponentSet, pressure: float, k12: float) -> np.ndarray:
    """Differentiate a tighter solve on the same two-phase branch outside timing."""
    point = np.array([TEMPERATURE, pressure, *FEED, k12])

    def beta(values):
        temperature, pressure, z1, z2, kij = values
        model = tf.peng_robinson_1978(components, kij=torch.tensor([[0.0, kij], [kij, 0.0]]))
        state = tf.ChemicalState(
            torch.tensor(temperature), torch.tensor(pressure), torch.tensor([z1, z2])
        )
        split = tf.two_phase_flash(
            model, state, check_stability=False, tolerance=1e-12, raise_on_failure=True
        )
        if not (
            split.converged
            and split.phase_kinds == ("liquid", "vapor")
            and 0 < split.phase_fractions[1] < 1
        ):
            raise ArithmeticError("Perturbation left the physical two-phase branch")
        return float(split.phase_fractions[1])

    return np.array([beta(point + h) - beta(point - h) for h in np.diag(STEPS)]) / (2 * STEPS)


def _check_flash(flash, stability, reference, other, pressure):
    """Require a matching regime and record component, phase and TPD diagnostics."""
    homogeneous = pressure == PRESSURES[-1]
    if not flash.converged or not stability.converged or stability.stable != homogeneous:
        raise ArithmeticError(f"Unexpected stability or convergence at {pressure} Pa")
    checks = dict(
        P_Pa=pressure,
        nphases=flash.nphases,
        phase_kinds=flash.phase_kinds,
        converged=flash.converged,
        iterations=flash.iterations,
        residual_norm=float(flash.residual_norm),
        stable=stability.stable,
        minimum_tpd=float(stability.minimum_tpd),
        tpd_converged=stability.converged,
        tpd_iterations=stability.iterations,
        trial_composition=stability.trial_composition.tolist(),
        beta_vapor=None,
    )
    if homogeneous:
        # SINGLEPH uses sentinels for both phase fractions in ThermoPack.
        if flash.nphases != 1 or other.phase not in (reference.SINGLEPH, reference.LIQPH):
            raise ArithmeticError("Expected a homogeneous phase")
        np.testing.assert_equal(flash.phase_fractions.numpy(), [1.0])
        np.testing.assert_allclose(flash.phases[0].composition.numpy(), FEED, atol=2e-13, rtol=0)
        volume = float(flash.phases[0].molar_volume)
        ref_volume = reference.specific_volume(TEMPERATURE, pressure, FEED, reference.LIQPH)[0]
        np.testing.assert_allclose(volume, ref_volume, rtol=1e-12, atol=0)
        return dict(
            checks, volume_m3_mol=volume, relative_volume_error=abs(volume / ref_volume - 1)
        )

    if flash.phase_kinds != ("liquid", "vapor") or other.phase != reference.TWOPH:
        raise ArithmeticError("Expected a liquid-vapor split")
    fractions = flash.phase_fractions.numpy()
    phases = np.stack([phase.composition.numpy() for phase in flash.phases])
    ref_fractions = np.array([other.betaL, other.betaV])
    ref_phases = np.stack([other.x, other.y])
    liquid, vapor = flash.phases
    residual = (liquid.log_fugacities - vapor.log_fugacities).abs().max().item()
    ref_liquid = reference.thermo(TEMPERATURE, pressure, other.x, reference.LIQPH)[0]
    ref_vapor = reference.thermo(TEMPERATURE, pressure, other.y, reference.VAPPH)[0]
    ref_residual = float(np.max(np.abs(np.log(other.x / other.y) + ref_liquid - ref_vapor)))
    np.testing.assert_allclose([residual, ref_residual], 0, atol=1e-8, rtol=0)
    np.testing.assert_allclose(fractions, ref_fractions, atol=1e-8, rtol=0)
    np.testing.assert_allclose(phases, ref_phases, atol=1e-8, rtol=0)
    checks.update(
        beta_vapor=float(fractions[1]),
        x=phases[0].tolist(),
        y=phases[1].tolist(),
        max_fraction_abs_error=float(np.max(np.abs(fractions - ref_fractions))),
        max_composition_abs_error=float(np.max(np.abs(phases - ref_phases))),
        max_log_fugacity_error=residual,
        thermopack_max_log_fugacity_error=ref_residual,
        max_balance_error=_check_split(fractions, phases, np.array(FEED)),
        thermopack_max_balance_error=_check_split(ref_fractions, ref_phases, np.array(FEED)),
    )
    return checks


def _benchmark(pressure, components, k12, reference, repeats, warmups, calls_per_block):
    """Exclude model and state setup and use a fresh graph for each reverse pass."""
    kij = torch.tensor([[0.0, k12], [k12, 0.0]])
    model = tf.peng_robinson_1978(components, kij=kij)
    trainable = tf.peng_robinson_1978(components, kij=kij, trainable=True)
    inputs = (torch.tensor(TEMPERATURE), torch.tensor(pressure), torch.tensor(FEED))
    state = tf.ChemicalState(*inputs)
    grad_inputs = tuple(x.clone().requires_grad_() for x in inputs)
    timings = []

    def record(operation, samples, library="torch-flash", calls=1):
        # The first call is always separate, even when no extra warmup is requested.
        warmed = np.array(samples[1 + warmups :]) / (calls * 1e3)
        q25, median, q75 = np.percentile(warmed, [25, 50, 75])
        timings.append(
            dict(
                P_Pa=pressure,
                operation=operation,
                library=library,
                first_us=samples[0] / 1e3,
                median_us=median,
                q25_us=q25,
                q75_us=q75,
                calls_per_repeat=calls,
                samples_us=warmed.tolist(),
            )
        )

    def measure(operation, function, library="torch-flash", calls=1):
        start = perf_counter_ns()
        result = function()
        samples = [perf_counter_ns() - start]
        for _ in range(warmups + repeats):
            start = perf_counter_ns()
            for _ in range(calls):
                result = function()
            samples.append(perf_counter_ns() - start)
        record(operation, samples, library, calls)
        return result

    flash = measure(
        "TP flash",
        lambda: tf.two_phase_flash(model, state, check_stability=True, raise_on_failure=True),
        calls=calls_per_block,
    )
    stability = measure(
        "TPD", lambda: tf.tangent_plane_stability(model, state), calls=calls_per_block
    )
    other = measure(
        "TP flash",
        lambda: reference.two_phase_tpflash(TEMPERATURE, pressure, FEED),
        "ThermoPack",
        calls=100,
    )
    checks = _check_flash(flash, stability, reference, other, pressure)
    checks["solver"] = flash.diagnostics.get("solver", "tensor")

    forward, backward = [], []
    for _ in range(1 + warmups + repeats):
        # Normalization is differentiable. Rebuild its graph before starting the clock.
        grad_state = tf.ChemicalState(*grad_inputs)
        start = perf_counter_ns()
        result = tf.two_phase_flash(
            trainable, grad_state, check_stability=True, raise_on_failure=True
        )
        forward.append(perf_counter_ns() - start)
        if not result.converged or result.phase_kinds != flash.phase_kinds:
            raise ArithmeticError("Differentiable flash changed the regime")
        torch.testing.assert_close(
            result.phase_fractions.detach(), flash.phase_fractions, atol=1e-12, rtol=0
        )
        if flash.nphases == 2:
            beta = result.phase_fractions[1]
            targets = (*grad_inputs, trainable.mixing.raw_kij)
            start = perf_counter_ns()
            grad_T, grad_P, grad_feed, grad_k = torch.autograd.grad(beta, targets)
            backward.append(perf_counter_ns() - start)
            del beta
        del result

    record("forward (grad)", forward)
    if backward:
        record("backward (beta)", backward)
        # k12 changes both off-diagonal entries of the raw symmetric matrix.
        gradient = np.array([grad_T, grad_P, *grad_feed, grad_k[0, 1] + grad_k[1, 0]])
        finite = _finite_differences(components, pressure, k12)
        np.testing.assert_allclose(gradient, finite, rtol=1e-7, atol=0)
        checks.update(
            grad_beta=gradient.tolist(),
            fd_beta=finite.tolist(),
            max_grad_relative_error=float(np.max(np.abs(gradient / finite - 1))),
        )
    return checks, timings


def main() -> None:
    """Report per-pressure samples and physical checks as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument(
        "--tensor", action="store_true", help="Bypass only the scalar PR78 dispatch"
    )
    parser.add_argument("--calls", type=int, default=1, help="Native flash and TPD calls per block")
    args = parser.parse_args()
    if args.repeats < 1 or args.calls < 1:
        parser.error("--repeats and --calls must be positive")
    repeats, warmups = args.repeats, 1
    cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1, num_interop_threads=1)
    reference = PengRobinson78("C1,NC4", mixing="vdW", volume_shift=False)
    components = tf.ComponentSet(
        ("methane", "n_butane"),
        cfg.tensor([reference.critical_temperature(i) for i in (1, 2)]),
        cfg.tensor([reference.critical_pressure(i) for i in (1, 2)]),
        cfg.tensor([reference.acentric_factor(i) for i in (1, 2)]),
        cfg.tensor([reference.compmoleweight(i) / 1000 for i in (1, 2)]),
    )
    k12 = reference.get_kij(1, 2)
    np.testing.assert_equal(
        [
            reference.Rgas,
            k12,
            reference.get_kij(2, 1),
            reference.get_lij(1, 2),
            reference.get_lij(2, 1),
        ],
        [R, 0.0133, 0.0133, 0.0, 0.0],
    )
    checks, timings = [], []
    with ExitStack() as stack:
        if args.tensor:
            # Change only the two dispatch decisions. All solver, property
            # and error checks use the production implementations.
            for module in ("two_phase", "stability"):
                stack.enter_context(
                    patch(f"torch_flash.flash.{module}.scalar_equilibrium", new=lambda *args: None)
                )
        for pressure in PRESSURES:
            row, samples = _benchmark(
                pressure, components, k12, reference, repeats, warmups, args.calls
            )
            checks.append(row)
            timings.extend(samples)
    report = dict(
        versions=dict(
            python=platform.python_version(),
            **{name: version(name) for name in ("torch", "torch-flash", "thermopack", "numpy")},
        ),
        inputs=dict(
            model="cubic.pr-1978",
            components=components.names,
            Tc_K=components.critical_temperature.tolist(),
            Pc_Pa=components.critical_pressure.tolist(),
            acentric_factor=components.acentric_factor.tolist(),
            molar_mass_kg_mol=components.molar_mass.tolist(),
            k12=k12,
            l12=0.0,
            T_K=TEMPERATURE,
            z=FEED,
            dtype=str(cfg.dtype),
            threads=cfg.num_threads,
            tensor=args.tensor,
            repeats=repeats,
            warmups_after_first=warmups,
            gradient_order=["T_K", "P_Pa", "z1", "z2", "k12"],
            fd_steps=STEPS.tolist(),
        ),
        checks=checks,
        timings=timings,
    )
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
