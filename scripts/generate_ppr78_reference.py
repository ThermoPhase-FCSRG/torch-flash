"""Generate independent methane/n-decane PR78 and PPR78 checks.

Use the benchmarks environment with thermo 0.6.1, NumPy 2.4.6 and SciPy 1.18.0.
Pass the CSV from extract_ppr78_validation_data.py and two output paths.
Write only predicted pressures (Pa) and mole fractions in input order.
Print the fixed-TP and critical diagnostics separately. The component
constants below match the package database (K, Pa, dimensionless).

Jaubert and Mutelet, Fluid Phase Equilibria 224 (2004), 285-304, Eqs. (2)-(7),
doi:10.1016/j.fluid.2004.06.059. No torch_flash code is used.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import scipy
import thermo
from scipy.optimize import least_squares, root
from scipy.special import expit, logit
from thermo import PR78MIX
from thermo.group_contribution.ppr78 import PPR78_kij

TC = [190.564, 617.7]
PC = [4599200.0, 2103000.0]
OMEGA = [0.01142, 0.4884]


def _potentials(temperature, predictive):
    """Return reduced chemical potentials up to composition-independent terms."""
    kij = 0.0
    if predictive:
        kij = PPR78_kij(
            temperature,
            {"CH4": 1},
            {"CH3": 2, "CH2": 8},
            TC[0],
            PC[0],
            OMEGA[0],
            TC[1],
            PC[1],
            OMEGA[1],
        )

    def evaluate(x, pressure, liquid):
        fractions = [x, 1 - x]
        state = PR78MIX(
            Tcs=TC,
            Pcs=PC,
            omegas=OMEGA,
            zs=fractions,
            kijs=[[0, kij], [kij, 0]],
            T=temperature,
            P=pressure,
        )
        use_liquid = state.phase == "l" or (liquid and state.phase == "l/g")
        return np.log(fractions) + (state.lnphis_l if use_liquid else state.lnphis_g)

    return evaluate


def _equilibrium(mu, pressure, x, y, *, bubble):
    """Divide out homogeneous solutions and require x < y on this branch."""

    def variables(q):
        if bubble:
            return x, x + (1 - x) * expit(q[0]), np.exp(q[1])
        return expit(q[0]), expit(q[1]), pressure

    def residual(q):
        liquid, vapor, p = variables(q)
        return (mu(liquid, p, True) - mu(vapor, p, False)) / (vapor - liquid)

    if bubble:
        trial = (y - x) / (1 - x) if y > x else 0.3
        seeds = [(logit(trial), np.log(pressure))]
        seeds.extend((logit(f), np.log(1.1 * pressure)) for f in (0.8, 0.5, 0.2, 0.95))
    else:
        seeds = logit([(x, y), (0.25, 0.85), (0.1, 0.9), (0.45, 0.6), (0.35, 0.7)])
    for seed in seeds:
        fit = least_squares(residual, seed, xtol=1e-14, gtol=1e-14, ftol=1e-14)
        liquid, vapor, p = variables(fit.x)
        error = abs(fit.fun).max()
        if fit.success and error < 1e-10 and vapor - liquid > 0.001:
            return liquid, vapor, p, error
    raise RuntimeError(f"No separated solution for {pressure=}, {x=}, {y=}, {bubble=}")


def _critical(mu, pressure, x):
    """At fixed T, set the first two composition derivatives of mu1-mu2 to zero."""

    def residual(q, h):
        fraction, log_p = q

        def slope(z):
            first, second = mu(z, np.exp(log_p), True)
            return first - second

        a, b, c, d, e = [slope(fraction + i * h) for i in (-2, -1, 0, 1, 2)]
        return [
            (a - 8 * b + 8 * d - e) / (12 * h),
            (-a + 16 * b - 30 * c + 16 * d - e) / (12 * h * h),
        ]

    estimates = []
    for h in (4e-4, 2e-4):
        fit = root(residual, [x, np.log(pressure)], args=(h,), options={"xtol": 1e-10})
        if not abs(fit.fun).max() < 1e-5:
            raise RuntimeError(f"Critical residual too large: {fit.fun}")
        estimates.append([fit.x[0], np.exp(fit.x[1])])
    if not np.all(np.abs(np.subtract(*estimates)) < [2e-9, 0.01]):
        raise RuntimeError(f"Critical point depends on the finite-difference step: {estimates}")
    return estimates[-1]


def _predictions(rows, model):
    bubbles = []
    errors = []
    critical = []
    contributions = []
    max_residual = 0.0
    for row in rows:
        temperature = float(row["temperature_K"])
        pressure = float(row["pressure_bar"]) * 1e5
        x, y = float(row["x1"]), float(row["y1"])
        mu = _potentials(temperature, model == "PPR78")
        _, vapor, p, residual = _equilibrium(mu, pressure, x, y, bubble=True)
        bubbles.append((p, vapor))
        max_residual = max(max_residual, residual)
        if row["flag"] == "CRIT":
            xc, pc = _critical(mu, pressure, x)
            critical.append((xc, pc))
            contributions.extend((50 * abs(xc - x) / (x * (1 - x)), 100 * abs(pc / pressure - 1)))
            print(model, "critical (K, Pa, mole fraction)", temperature, pc, xc)
        else:
            liquid, vapor, _, residual = _equilibrium(mu, pressure, x, y, bubble=False)
            max_residual = max(max_residual, residual)
            errors.append((abs(liquid - x), abs(vapor - y)))
            # Eq. (7) for binary compositions: 1/z + 1/(1-z) = 1/[z(1-z)].
            contributions.extend(
                (50 * abs(liquid - x) / (x * (1 - x)), 50 * abs(vapor - y) / (y * (1 - y)))
            )
    print(model, "max deflated residual", max_residual)
    print(
        model,
        "TP MAE (x, y)",
        np.mean(errors, axis=0).tolist(),
        "Eq. (7), %",
        np.mean(contributions),
    )
    return bubbles, critical


def main() -> None:
    """Write paired model predictions without the experimental observations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("bubbles", type=Path)
    parser.add_argument("critical", type=Path)
    args = parser.parse_args()
    print("thermo, NumPy, SciPy", thermo.__version__, np.__version__, scipy.__version__)
    with args.input.open(newline="") as stream:
        rows = [
            row
            for row in csv.DictReader(stream)
            if (row["component1"], row["component2"]) == ("methane", "n_decane")
        ]
    if len(rows) != 65 or sum(row["flag"] == "CRIT" for row in rows) != 3:
        raise ValueError("Expected 62 coexistence states and three critical observations")
    pr, pr_critical = _predictions(rows, "PR78")
    ppr, ppr_critical = _predictions(rows, "PPR78")
    with args.bubbles.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["pr78_pressure_Pa", "pr78_y1", "ppr78_pressure_Pa", "ppr78_y1"])
        for first, second in zip(pr, ppr, strict=True):
            writer.writerow([*first, *second])
    # Match the indexed CSV format of pytest-regressions.
    with args.critical.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["", "pr78_xc", "pr78_Pc_Pa", "ppr78_xc", "ppr78_Pc_Pa"])
        for i, (first, second) in enumerate(zip(pr_critical, ppr_critical, strict=True)):
            writer.writerow([i, *first, *second])


if __name__ == "__main__":
    main()
