"""Check methane/n-butane PR78 equilibrium against ThermoPack and high precision.

Run with pixi run -e benchmarks python scripts/verify_binary_pr_flash.py.
Add --timings for seven paired calls per state after the verification calls.
The three largest differences in methane phase compositions or vapor
fraction select branches for an independent 70-digit equilibrium solve.
The solve checks the selected branch. Global stability remains untested.

Equation numbers refer to Peng and Robinson, A New Two-Constant Equation of
State (1976), doi:10.1021/i160057a011. Both acentric factors are below the
PR78 switch, so the original low-omega correlation applies.
"""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from itertools import product
from time import perf_counter_ns

import numpy as np
import torch
from mpmath import mp
from thermopack.cubic import PengRobinson78

import torch_flash as tf
from torch_flash.constants import R

GRID = {
    "T_K": [215, 235, 255, 270, 285, 305, 325, 365, 390, 450],
    "P_Pa": [
        2e5,
        5e5,
        1e6,
        2e6,
        3e6,
        4.5e6,
        6e6,
        7.5e6,
        8.4e6,
        8.47e6,
        9e6,
        11e6,
        14e6,
        18e6,
        25e6,
    ],
    "z1": [0.05, 0.25, 0.5, 0.75, 0.95],
}


def _oracle(row, inputs):
    """Solve pressure closure and equal chemical potentials on both specified roots."""
    temperature, pressure = row["T_K"], row["P_Pa"]
    # The triple root of Eq. (5) at Tc, Pc gives the unrounded critical constants.
    omega_b = mp.findroot(lambda b: 64 * b**3 + 6 * b**2 + 12 * b - 1, "0.078")
    omega_a = (1 + 4 * omega_b + 10 * omega_b**2) / 3
    A, B = [], []
    for constants in zip(inputs["Tc_K"], inputs["Pc_Pa"], inputs["acentric_factor"], strict=True):
        tc, pc, w = (mp.mpf(str(v)) for v in constants)
        # Eqs. (17)-(18). A and B are dimensionless as in Eq. (5).
        kappa = mp.mpf("0.37464") + mp.mpf("1.54226") * w - mp.mpf("0.26992") * w**2
        alpha = (1 + kappa * (1 - mp.sqrt(temperature / tc))) ** 2
        A.append(omega_a * (tc / temperature) ** 2 * (pressure / pc) * alpha)
        B.append(omega_b * (tc / temperature) * (pressure / pc))

    # Eqs. (20)-(22) extended to mole numbers. A is quadratic, B is linear.
    cross = mp.sqrt(A[0] * A[1]) * (1 - mp.mpf(str(inputs["k12"])))

    def mixture(n1, n2):
        return A[0] * n1**2 + 2 * cross * n1 * n2 + A[1] * n2**2, B[0] * n1 + B[1] * n2

    def pressure_residual(x, Z):
        # Eq. (4) divided by the specified pressure, for one mole.
        a, b = mixture(x, 1 - x)
        return 1 / (Z - b) - a / (Z**2 + 2 * b * Z - b**2) - 1

    def potentials(x, Z):
        def helmholtz(n1, n2):
            # Integrate (nRT/V - P_EOS)/(RT) from infinite volume to V using
            # Eq. (4). Hold PV/(RT) = Z fixed when varying the mole numbers.
            a, b = mixture(n1, n2)
            attraction = a * mp.atanh(mp.sqrt(2) * b / (Z + b)) / (mp.sqrt(2) * b)
            return -(n1 + n2) * mp.log1p(-b / Z) - attraction

        # The ideal term omits component constants common to both phases.
        n = [x, 1 - x]
        return [
            mp.log(n[i] / Z) + mp.diff(helmholtz, n, order)
            for i, order in enumerate([(1, 0), (0, 1)])
        ]

    def equations(x, y, zl, zv):
        liquid, vapor = potentials(x, zl), potentials(y, zv)
        return (
            pressure_residual(x, zl),
            pressure_residual(y, zv),
            liquid[0] - vapor[0],
            liquid[1] - vapor[1],
        )

    seed = [*row["native"][:2], *row["roots"]]
    x, y, zl, zv = mp.findroot(equations, seed, tol=mp.mpf("1e-60"))
    residual = max(map(abs, equations(x, y, zl, zv)))
    z = mp.mpf(str(row["z1"]))
    if not (0 < x < z < y < 1 and 0 < zl < zv and residual < mp.mpf("1e-55")):
        raise ArithmeticError("High-precision solve failed to resolve the specified split")
    # The methane balance z = x + beta (y - x) fixes the vapor fraction.
    beta = (z - x) / (y - x)

    def errors(values):
        # Re-solve the volumes at each library's own compositions before
        # measuring the dimensionless chemical-potential mismatch.
        x0, y0, beta0 = map(mp.mpf, values)
        lroot = mp.findroot(lambda root: pressure_residual(x0, root), zl, solver="newton")
        vroot = mp.findroot(lambda root: pressure_residual(y0, root), zv, solver="newton")
        if not 0 < lroot < vroot:
            raise ArithmeticError("Unexpected volume ordering in pressure recovery")
        mismatch = max(map(abs, equations(x0, y0, lroot, vroot)[2:]))
        return float(max(abs(x0 - x), abs(y0 - y), abs(beta0 - beta))), float(mismatch)

    error, mismatch = errors(row["native"])
    other_error, other_mismatch = errors(row["thermopack"])
    if not error < 1e-10:
        raise ArithmeticError("Native composition or fraction missed the high-precision root")
    return dict(
        T_K=temperature,
        P_Pa=pressure,
        z1=row["z1"],
        x1=float(x),
        y1=float(y),
        beta_vapor=float(beta),
        max_abs_error=error,
        thermopack_max_abs_error=other_error,
        max_log_fugacity_error=mismatch,
        thermopack_max_log_fugacity_error=other_mismatch,
        residual=float(residual),
    )


def _balance(fractions, phases, feed):
    """Check positivity and normalization and return the maximum balance error."""
    if not (np.all(fractions > 0) and np.all(phases > 0)):
        raise ArithmeticError("Nonpositive phase fraction or composition")
    np.testing.assert_allclose(fractions.sum(), 1, atol=2e-13, rtol=0)
    np.testing.assert_allclose(phases.sum(axis=1), 1, atol=2e-13, rtol=0)
    np.testing.assert_allclose(fractions @ phases, feed, atol=2e-13, rtol=0)
    return float(np.max(np.abs(fractions @ phases - feed)))


def _split(flash, other, reference, temperature, pressure, feed):
    """Check the ordered roots independently of heuristic physical phase labels."""
    liquid, vapor = flash.phases
    phases = np.stack([phase.composition.numpy() for phase in flash.phases])
    fractions = flash.phase_fractions.numpy()
    if not (
        0 < liquid.molar_volume < vapor.molar_volume
        and phases[0, 0] < phases[1, 0]
        and other.x[0] < other.y[0]
    ):
        raise ArithmeticError("Collapsed or reversed split")
    mismatch = float((liquid.log_fugacities - vapor.log_fugacities).abs().max())
    if not mismatch <= 1e-8:
        raise ArithmeticError("Native log-fugacity mismatch exceeds the flash tolerance")
    # Recompute the reference residual even if its difference from the native
    # result is small. ThermoPack's TP wrapper reports no stopping tolerance.
    log_phi_l = reference.thermo(temperature, pressure, other.x, reference.LIQPH)[0]
    log_phi_v = reference.thermo(temperature, pressure, other.y, reference.VAPPH)[0]
    ref_mismatch = float(np.max(np.abs(np.log(other.x / other.y) + log_phi_l - log_phi_v)))
    if not np.isfinite(ref_mismatch):
        raise ArithmeticError("Nonfinite reference fugacity")
    native = [*phases[:, 0].tolist(), float(fractions[1])]
    external = [float(other.x[0]), float(other.y[0]), float(other.betaV)]
    return dict(
        T_K=temperature,
        P_Pa=pressure,
        z1=feed[0],
        native=native,
        thermopack=external,
        roots=[float(phase.compressibility_factor) for phase in flash.phases],
        max_abs_difference=float(np.max(np.abs(np.subtract(native, external)))),
        max_log_fugacity_error=mismatch,
        thermopack_max_log_fugacity_error=ref_mismatch,
        max_balance_error=_balance(fractions, phases, feed),
        thermopack_max_balance_error=_balance(
            np.array([other.betaL, other.betaV]), np.stack([other.x, other.y]), feed
        ),
    )


def _timings(index, model, state, reference, temperature, pressure, feed, flash):
    """Alternate the first flash in each pair and time standalone stability last."""
    native, external, tpd = [], [], []
    pair = (
        (
            native,
            lambda: tf.two_phase_flash(model, state, check_stability=True, raise_on_failure=True),
        ),
        (external, lambda: reference.two_phase_tpflash(temperature, pressure, feed)),
    )
    for repeat in range(7):
        for samples, call in pair if (index + repeat) % 2 == 0 else reversed(pair):
            start = perf_counter_ns()
            result = call()
            samples.append((perf_counter_ns() - start) / 1e3)
            del result
        start = perf_counter_ns()
        result = tf.tangent_plane_stability(model, state)
        tpd.append((perf_counter_ns() - start) / 1e3)
        del result
    return dict(
        T_K=temperature,
        P_Pa=pressure,
        z1=feed[0],
        nphases=flash.nphases,
        phase_kinds=flash.phase_kinds,
        solver=flash.diagnostics.get("solver", "general"),
        native_us=native,
        thermopack_us=external,
        tpd_us=tpd,
    )


@torch.no_grad()
def main() -> None:
    """Print the grid, numerical checks, discrepancies and three oracle results as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timings", action="store_true", help="Include paired CPU wall times")
    args = parser.parse_args()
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
    model = tf.peng_robinson_1978(components, kij=cfg.tensor([[0, k12], [k12, 0]]))
    if not bool((components.acentric_factor <= 0.491).all()):
        raise ValueError("High-precision calculation requires the low-omega correlation")
    inputs = dict(
        model="cubic.pr-1978",
        components=components.names,
        Tc_K=components.critical_temperature.tolist(),
        Pc_Pa=components.critical_pressure.tolist(),
        acentric_factor=components.acentric_factor.tolist(),
        molar_mass_kg_mol=components.molar_mass.tolist(),
        k12=k12,
        l12=0.0,
        dtype=str(cfg.dtype),
        oracle_digits=70,
        split_order=["x1", "y1", "beta_vapor"],
    )
    counts = dict(
        states=0,
        phase_matches=0,
        stability_matches=0,
        fast_path=0,
        same_phase_labels=0,
        single_phase=0,
    )
    splits, timings = [], []
    for temperature, pressure, z1 in product(GRID["T_K"], GRID["P_Pa"], GRID["z1"]):
        feed = [z1, 1 - z1]
        state = tf.ChemicalState(
            cfg.tensor(float(temperature)), cfg.tensor(pressure), cfg.tensor(feed)
        )
        other = reference.two_phase_tpflash(temperature, pressure, feed)
        stability = tf.tangent_plane_stability(model, state)
        flash = tf.two_phase_flash(model, state, check_stability=True, raise_on_failure=True)
        if not (flash.converged and stability.converged and torch.isfinite(stability.minimum_tpd)):
            raise ArithmeticError(f"Unresolved state at {temperature} K, {pressure} Pa, z1={z1}")
        two = other.phase == reference.TWOPH
        if not two and other.phase not in (reference.SINGLEPH, reference.LIQPH, reference.VAPPH):
            raise ArithmeticError("Unrecognized ThermoPack phase code")
        trial = stability.trial_composition.numpy()
        if not np.all(trial > 0):
            raise ArithmeticError("Nonpositive TPD trial composition")
        np.testing.assert_allclose(trial.sum(), 1.0, atol=2e-13, rtol=0)
        counts["states"] += 1
        counts["phase_matches"] += int((flash.nphases == 2) == two)
        counts["stability_matches"] += int(stability.stable != two)
        counts["fast_path"] += int(flash.diagnostics.get("solver") == "binary-pr78")
        if flash.nphases == 1:
            counts["single_phase"] += 1
            _balance(
                flash.phase_fractions.numpy(), flash.phases[0].composition.numpy()[None, :], feed
            )
        elif two:
            counts["same_phase_labels"] += int(flash.phase_kinds[0] == flash.phase_kinds[1])
            splits.append(_split(flash, other, reference, temperature, pressure, feed))
        if args.timings:
            timings.append(
                _timings(len(timings), model, state, reference, temperature, pressure, feed, flash)
            )

    if not counts["phase_matches"] == counts["stability_matches"] == counts["states"]:
        raise ArithmeticError(f"Phase-count or stability disagreement: {counts}")
    splits.sort(key=lambda row: row["max_abs_difference"], reverse=True)
    discrepancies = [row for row in splits if row["max_abs_difference"] > 1e-8]
    residuals = [row for row in splits if row["thermopack_max_log_fugacity_error"] > 1e-8]
    with mp.workdps(inputs["oracle_digits"]):
        oracle = [_oracle(row, inputs) for row in splits[:3]]
    maxima = {
        key: max(row[key] for row in splits)
        for key in splits[0]
        if key.startswith(("max_", "thermopack_max_"))
    }
    summary = dict(
        **counts,
        **maxima,
        two_phase=len(splits),
        differences_over_1e_8=len(discrepancies),
        thermopack_residuals_over_1e_8=len(residuals),
        max_oracle_error=max(row["max_abs_error"] for row in oracle),
    )
    report = dict(
        versions={
            name: version(name)
            for name in ("torch", "torch-flash", "thermopack", "numpy", "mpmath")
        },
        inputs=inputs,
        grid=GRID,
        summary=summary,
        discrepancies=discrepancies,
        thermopack_residuals_over_1e_8=residuals,
        oracle=oracle,
    )
    if args.timings:
        report["timings"] = timings
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
