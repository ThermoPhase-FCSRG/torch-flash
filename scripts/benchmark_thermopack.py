"""Time matched, scalar CPU calls with numerical checks before reporting.

Run with pixi run -e benchmarks python scripts/benchmark_thermopack.py.
Both cubic models use untranslated PR78 with van der Waals mixing. The
Rachford-Rice case uses prescribed K values and performs no EOS evaluation.
The first call of each operation excludes imports and model construction.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from importlib.metadata import version
from time import perf_counter_ns
from typing import TypeVar

import numpy as np
import torch
from chemicals.rachford_rice import flash_inner_loop
from thermopack.cubic import PengRobinson78

from torch_flash import (
    ChemicalState,
    ComponentSet,
    configure,
    peng_robinson_1978,
    phase_properties,
    poling_ideal_gas,
    rachford_rice,
    state_derivatives,
    thermal_properties,
    two_phase_flash,
)
from torch_flash.constants import R
from torch_flash.eos import cpa_folas_2005, gerg2008

Result = TypeVar("Result")


def _check_split(fractions: np.ndarray, phases: np.ndarray, feed: np.ndarray) -> float:
    """Return the maximum component balance error for a positive two-phase split."""
    if not (np.all(fractions > 0) and np.all(phases > 0) and phases[1, 0] > phases[0, 0]):
        raise ArithmeticError("Expected two distinct phases with methane enriched in the vapor")
    np.testing.assert_allclose(fractions.sum(), 1.0, atol=2e-13, rtol=0)
    np.testing.assert_allclose(phases.sum(axis=1), 1.0, atol=2e-13, rtol=0)
    np.testing.assert_allclose(fractions @ phases, feed, atol=2e-13, rtol=0)
    return float(np.max(np.abs(fractions @ phases - feed)))


def main() -> None:
    """Write model inputs, repeat timings in microseconds and numerical diagnostics as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument(
        "--compile", action="store_true", help="Compile pressure, its gradient and liquid volume"
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    cfg = configure(device="cpu", dtype=torch.float64, num_threads=1, num_interop_threads=1)
    timings = []

    def measure(
        operation: str, library: str, function: Callable[[], Result], calls: int = 100
    ) -> Result:
        started = perf_counter_ns()
        first = function()
        first_us = (perf_counter_ns() - started) / 1e3
        for _ in range(2):
            function()
        samples = []
        for _ in range(args.repeats):
            started = perf_counter_ns()
            for _ in range(calls):
                function()
            samples.append((perf_counter_ns() - started) / (calls * 1e3))
        q25, median, q75 = np.percentile(samples, [25, 50, 75])
        timings.append(
            dict(
                operation=operation,
                library=library,
                first_us=first_us,
                median_us=median,
                q25_us=q25,
                q75_us=q75,
                calls_per_repeat=calls,
                samples_us=samples,
            )
        )
        return first

    reference = PengRobinson78("C1,NC4", mixing="vdW", volume_shift=False)
    components = ComponentSet(
        ("methane", "n_butane"),
        cfg.tensor([reference.critical_temperature(i) for i in (1, 2)]),
        cfg.tensor([reference.critical_pressure(i) for i in (1, 2)]),
        cfg.tensor([reference.acentric_factor(i) for i in (1, 2)]),
        cfg.tensor([reference.compmoleweight(i) / 1000 for i in (1, 2)]),
    )
    k12 = reference.get_kij(1, 2)
    np.testing.assert_equal(
        [reference.Rgas, reference.get_kij(2, 1), reference.get_lij(1, 2), reference.get_lij(2, 1)],
        [R, k12, 0.0, 0.0],
    )
    model = peng_robinson_1978(components, kij=cfg.tensor([[0.0, k12], [k12, 0.0]]))
    # At T_i = Tc_i the diagonal has unit alpha. Convert L^2 and L to SI.
    attraction, covolume = model.pure_parameters(components.critical_temperature)
    np.testing.assert_allclose(
        attraction.diagonal().numpy(), reference.get_energy_constants() * 1e-6, rtol=1e-13, atol=0
    )
    np.testing.assert_allclose(
        covolume.numpy(), reference.get_covolumes() * 1e-3, rtol=1e-13, atol=0
    )

    temperature, volume, pressure = 270.0, 0.001, 3e6
    feed = [0.5, 0.5]
    T, v, p, z = map(cfg.tensor, (temperature, volume, pressure, feed))
    grad_T, grad_v = T.clone().requires_grad_(), v.clone().requires_grad_()

    def pressure_and_gradients() -> tuple[torch.Tensor, ...]:
        value = model.pressure(grad_T, grad_v, z)
        return value.detach(), *torch.autograd.grad(value, (grad_T, grad_v))

    native_pressure = measure("pressure", "torch-flash", lambda: model.pressure(T, v, z))
    ref_pressure = measure(
        "pressure", "ThermoPack", lambda: reference.pressure_tv(temperature, volume, feed)[0]
    )
    derivative_label = "pressure + dP/dT + dP/dv"
    native_values = measure(derivative_label, "torch-flash", pressure_and_gradients)
    ref_values = measure(
        derivative_label,
        "ThermoPack",
        lambda: reference.pressure_tv(temperature, volume, feed, dpdt=True, dpdv=True),
    )
    native_volume = measure(
        "liquid volume", "torch-flash", lambda: model.molar_volume(T, p, z, "liquid")
    )
    ref_volume = measure(
        "liquid volume",
        "ThermoPack",
        lambda: reference.specific_volume(temperature, pressure, feed, reference.LIQPH)[0],
    )
    native = np.array([native_pressure, *native_values, native_volume])
    expected = np.array([ref_pressure, *ref_values, ref_volume])
    np.testing.assert_allclose(native, expected, rtol=1e-12, atol=0)
    np.testing.assert_allclose(float(model.pressure(T, native_volume, z)), pressure, rtol=1e-12)
    np.testing.assert_allclose(
        reference.pressure_tv(temperature, ref_volume, feed)[0], pressure, rtol=1e-12
    )

    state = ChemicalState(T, p, z)
    properties = measure(
        "phase properties",
        "torch-flash",
        lambda: phase_properties(model, state, "liquid", caloric=False),
        calls=20,
    )
    derivatives = measure(
        "state derivatives",
        "torch-flash",
        lambda: state_derivatives(model, state, "liquid"),
        calls=1,
    )
    np.testing.assert_allclose(float(properties.molar_volume), ref_volume, rtol=1e-12, atol=0)
    # At fixed T and composition the molar Gibbs pressure derivative equals v.
    np.testing.assert_allclose(float(derivatives.dgibbs_dpressure), ref_volume, rtol=1e-11, atol=0)

    standard = poling_ideal_gas(components.names)
    thermal = measure(
        "thermal properties",
        "torch-flash",
        lambda: thermal_properties(model, state, standard, "liquid"),
        calls=3,
    )
    if not thermal.isobaric_heat_capacity > thermal.isochoric_heat_capacity > 0:
        raise ArithmeticError("Expected positive heat capacities with Cp > Cv")

    def check_flash(pressure: float) -> dict:
        label = f"TP flash at {pressure / 1e6:g} MPa"
        state = ChemicalState(T, cfg.tensor(pressure), z)
        flash = measure(
            label,
            "torch-flash",
            lambda: two_phase_flash(model, state, check_stability=True, raise_on_failure=True),
            calls=1,
        )
        other = measure(
            label, "ThermoPack", lambda: reference.two_phase_tpflash(temperature, pressure, feed)
        )
        if (
            not flash.converged
            or flash.phase_kinds != ("liquid", "vapor")
            or other.phase != reference.TWOPH
        ):
            raise ArithmeticError("Expected a converged liquid-vapor split")
        fractions = flash.phase_fractions.numpy()
        phases = np.stack([phase.composition.numpy() for phase in flash.phases])
        other_fractions = np.array([other.betaL, other.betaV])
        other_phases = np.stack([other.x, other.y])
        balance = _check_split(fractions, phases, z.numpy())
        other_balance = _check_split(other_fractions, other_phases, z.numpy())
        liquid, vapor = flash.phases
        residual = (liquid.log_fugacities - vapor.log_fugacities).abs().max().item()
        other_liquid = reference.thermo(temperature, pressure, other.x, reference.LIQPH)[0]
        other_vapor = reference.thermo(temperature, pressure, other.y, reference.VAPPH)[0]
        other_residual = float(
            np.max(np.abs(np.log(other.x / other.y) + other_liquid - other_vapor))
        )
        # Both packages must satisfy the same acceptance tests regardless of stopping rules.
        np.testing.assert_allclose([residual, other_residual], 0, atol=1e-8, rtol=0)
        np.testing.assert_allclose(fractions, other_fractions, atol=1e-8, rtol=0)
        np.testing.assert_allclose(phases, other_phases, atol=1e-8, rtol=0)

        return {
            "P_Pa": pressure,
            "beta_vapor": float(fractions[1]),
            "x": phases[0].tolist(),
            "y": phases[1].tolist(),
            "max_fraction_abs_error": float(np.max(np.abs(fractions - other_fractions))),
            "max_composition_abs_error": float(np.max(np.abs(phases - other_phases))),
            "max_log_fugacity_error": residual,
            "thermopack_max_log_fugacity_error": other_residual,
            "max_balance_error": balance,
            "thermopack_max_balance_error": other_balance,
            "iterations": flash.iterations,
        }

    flashes = [check_flash(pressure), check_flash(8.4e6), check_flash(8.47e6)]

    # An equimolar binary feed would place the solution at the initial midpoint.
    rr_feed = [0.4, 0.6]
    rr_z = cfg.tensor(rr_feed)
    ratios = [4.0, 0.1]
    k = cfg.tensor(ratios)
    split = measure("Rachford-Rice", "torch-flash", lambda: rachford_rice(rr_z, k))
    beta, x, y = measure(
        "Rachford-Rice",
        "chemicals",
        lambda: flash_inner_loop(rr_feed, ratios, check=True),
        calls=1000,
    )
    if not split.converged:
        raise ArithmeticError("Rachford-Rice did not converge")
    actual_split = np.array(
        [split.vapor_fraction, *split.liquid_composition, *split.vapor_composition]
    )
    ref_split = np.array([beta, *x, *y])
    np.testing.assert_allclose(actual_split, ref_split, atol=2e-14, rtol=0)
    _check_split(np.array([1 - beta, beta]), np.array([x, y]), rr_z.numpy())

    checks = {
        "pressure_Pa": float(native_pressure),
        "dP_dT_Pa_K": float(native_values[1]),
        "dP_dv_Pa_mol_m3": float(native_values[2]),
        "liquid_v_m3_mol": float(native_volume),
        "max_property_rel_error": float(np.max(np.abs(native / expected - 1))),
        "Cp_J_mol_K": float(thermal.isobaric_heat_capacity),
        "Cv_J_mol_K": float(thermal.isochoric_heat_capacity),
        "dG_dP_m3_mol": float(derivatives.dgibbs_dpressure),
        "flashes": flashes,
        "fixed_K_max_abs_error": float(np.max(np.abs(actual_split - ref_split))),
    }
    if args.compile:
        compiled = torch.compile(model.pressure, fullgraph=True)
        derivatives = torch.compile(
            torch.func.grad_and_value(model.pressure, argnums=(0, 1)), fullgraph=True
        )
        label = "torch-flash compiled"
        compiled_p = measure("pressure", label, lambda: compiled(T, v, z))
        grads, value = measure(derivative_label, label, lambda: derivatives(T, v, z))
        liquid_volume = torch.compile(model.molar_volume, fullgraph=True)
        compiled_v = measure("liquid volume", label, lambda: liquid_volume(T, p, z, "liquid"))
        actual = np.array([compiled_p, value, *grads, compiled_v])
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)
        checks["compiled_max_rel_error"] = float(np.max(np.abs(actual / expected - 1)))

    # These native-only probes use the bundled coefficient sets. They do not
    # compare different packages' association or reducing functions.
    checks["homogeneous"] = []
    for name, eos, root, temp, target in (
        ("GERG-2008", gerg2008(("hydrogen", "methane")), "vapor", 310.0, 4e6),
        ("CPA", cpa_folas_2005(("water", "methanol")), "liquid", 330.0, 2e6),
    ):
        state = ChemicalState(cfg.tensor(temp), cfg.tensor(target), cfg.tensor([0.4, 0.6]))
        phase = measure(
            f"{name} phase properties",
            "torch-flash",
            lambda eos=eos, state=state, root=root: phase_properties(
                eos, state, root, caloric=False
            ),
            calls=1,
        )
        recovered = eos.pressure(state.temperature, phase.molar_volume, state.composition)
        np.testing.assert_allclose(float(recovered), target, rtol=1e-9, atol=0)
        checks["homogeneous"].append(
            dict(
                model=name,
                components=eos.names,
                T_K=temp,
                P_Pa=target,
                composition=state.composition.tolist(),
                root=root,
                volume=float(phase.molar_volume),
                log_phi=phase.log_fugacity_coefficients.tolist(),
                pressure_relative_error=abs(float(recovered) / target - 1),
            )
        )
    packages = ["torch", "torch-flash", "thermopack", "chemicals", "numpy"]
    report = {
        "versions": {name: version(name) for name in packages},
        "inputs": {
            "model": model.constants.parameter_set,
            "components": components.names,
            "Tc_K": components.critical_temperature.tolist(),
            "Pc_Pa": components.critical_pressure.tolist(),
            "acentric_factor": components.acentric_factor.tolist(),
            "molar_mass_kg_mol": components.molar_mass.tolist(),
            "k12": k12,
            "l12": 0.0,
            "T_K": temperature,
            "P_Pa": pressure,
            "v_m3_mol": volume,
            "z": feed,
            "fixed_K": ratios,
            "fixed_K_feed": rr_feed,
            "dtype": str(cfg.dtype),
            "threads": cfg.num_threads,
            "warmups_after_first": 2,
        },
        "checks": checks,
        "timings": timings,
    }
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
