"""Audit selected pressure temperature curvatures from the raw EOS-CG-2021 tables.

Run python scripts/verify_helmholtz_curvature.py REPORT.json on output from
benchmark_helmholtz_hessians.py. The calculation uses mpmath at 60 and 85
decimal digits. Inputs and coefficients retain their original binary64
values. The derivative is evaluated independently in physical coordinates.

The mixture equations follow Neumann et al. (2023), doi:10.1007/s10765-023-03263-6.
Only the term families of the selected water, CO2 and hydrogen cases are used.
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import mpmath as mp

import torch_flash as tf


def _factor(pair, kind, xi, xj):
    beta = mp.mpf(pair["beta_" + kind])
    gamma = mp.mpf(pair["gamma_" + kind])
    return 2 * xi * xj * beta * gamma * (xi + xj) / (beta**2 * xi + xj)


def _derivative(data, state):
    names = state["components"]
    x = list(map(mp.mpf, state["composition"]))
    if mp.fsum(x) != 1:
        raise ValueError("Expected a normalized benchmark composition")
    T, rho = mp.mpf(state["T_K"]), mp.mpf(state["rho_mol_m3"])
    R = mp.mpf(data["gas_constant"])
    fluids = [data["components"][name] for name in names]
    tc = [mp.mpf(f["critical_temperature"]) for f in fluids]
    vc = [1 / mp.mpf(f["critical_density"]) for f in fluids]
    blocks = [(xi, f["residual"]) for xi, f in zip(x, fluids, strict=True)]

    # Neumann et al. (2023), Eqs. (5)-(6). The component order fixes beta.
    tr = sum(xi**2 * ti for xi, ti in zip(x, tc, strict=True))
    vr = sum(xi**2 * vi for xi, vi in zip(x, vc, strict=True))
    for i, j in combinations(range(len(names)), 2):
        pair = data["pairs"][names[i] + "|" + names[j]]
        if [pair["first"], pair["second"]] != [names[i], names[j]]:
            raise ValueError("Unexpected component order for reducing coefficients")

        tr += _factor(pair, "temperature", x[i], x[j]) * mp.sqrt(tc[i] * tc[j])
        vr += (
            _factor(pair, "volume", x[i], x[j]) * ((mp.root(vc[i], 3) + mp.root(vc[j], 3)) / 2) ** 3
        )
        if pair["departure_scale"]:
            blocks.append((x[i] * x[j] * pair["departure_scale"], pair["departure"]))

    def residual(temperature, density):
        # Neumann et al. (2023), Eqs. (3), (4), (8). Differentiate in T and rho,
        # avoiding the scaled teqp coefficients and any derivative kernels.
        tau, delta = tr / temperature, density * vr
        values = []
        for weight, groups in blocks:
            for g in groups:
                for i, n in enumerate(g["n"]):
                    term = weight * n
                    if g["type"] == "ResidualHelmholtzNonAnalytic":
                        sq = (delta - 1) ** 2
                        theta = 1 - tau + g["A"][i] * sq ** (mp.mpf("0.5") / g["beta"][i])
                        capital = theta**2 + g["B"][i] * sq ** g["a"][i]
                        psi = mp.exp(-g["C"][i] * sq - g["D"][i] * (tau - 1) ** 2)
                        term *= delta * capital ** g["b"][i] * psi
                    else:
                        term *= delta ** g["d"][i] * tau ** g["t"][i]
                        if g["type"] == "ResidualHelmholtzGaussian":
                            term *= mp.exp(
                                -g["eta"][i] * (delta - g["epsilon"][i]) ** 2
                                - g["beta"][i] * (tau - g["gamma"][i]) ** 2
                            )
                        elif g["type"] == "ResidualHelmholtzPower":
                            if g["l"][i]:
                                term *= mp.exp(-(delta ** g["l"][i]))
                        else:
                            raise ValueError(g["type"])
                    values.append(term)
        return mp.fsum(values)

    # From Neumann et al. Eq. (11), P = R T rho (1 + rho alpha_rho).
    # Thus P_TT = R rho^2 (2 alpha_Trho + T alpha_TTrho).
    partial = mp.diff(residual, (T, rho), (1, 1))
    higher = mp.diff(residual, (T, rho), (2, 1))
    terms = 2 * R * rho**2 * partial, R * rho**2 * T * higher
    return sum(terms), terms


def main():
    """Check the two binary controls and their ternary counterpart."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--baseline", action="store_true", help="Audit the archived baseline")
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    data = tf.load_model_parameters("multiparameter.eos-cg-2021").as_dict()
    cases = []
    for index in (54, 64, 74):
        state = report["checks"][index]
        if state["case"] != index or state["model"] != "EOS-CG-2021":
            raise ValueError("Expected the full study 41 grid in the original order")
        with mp.workdps(60):
            low, _ = _derivative(data, state)
        with mp.workdps(85):
            high, terms = _derivative(data, state)
            if abs(low - high) >= mp.mpf("1e-55"):
                raise ArithmeticError(f"Unresolved precision check at case {index}")
            row = {k: state[k] for k in ("case", "T_K", "rho_mol_m3", "components", "composition")}
            row["P_TT_Pa_K2"] = mp.nstr(high, 55)
            row["P_TT_terms_Pa_K2"] = [mp.nstr(value, 30) for value in terms]
            row["precision_check_abs_error"] = float(abs(low - high))
            allowed = mp.mpf(report["inputs"]["rtol"]) * abs(high) + report["inputs"]["atol"]
            row["allowed"] = float(allowed)
            for library in ("teqp", "torch_flash", "direct"):
                if library == "direct" and library not in state:
                    continue
                value = state[library]["pressure_hessian"][0][0]
                error = abs(value - high)
                row[library] = dict(
                    value=value, abs_error=float(error), error_over_tolerance=float(error / allowed)
                )
            cases.append(row)
    print(json.dumps(dict(dps=[60, 85], mpmath=mp.__version__, checks=cases), allow_nan=False))
    if not args.baseline:
        for row in cases:
            for library in ("torch_flash", "direct"):
                if library in row and row[library]["error_over_tolerance"] > 1:
                    raise ArithmeticError(f"{library} fails the precision check at {row['case']}")
    # A discrepancy outside this independently computed reference set
    # must fail, even if the driver was run in diagnostic mode.
    audited = {r["case"] for r in cases if r["teqp"]["error_over_tolerance"] > 1}
    for mismatch in report["strict_failures"]:
        if (
            mismatch["case"] not in audited
            or mismatch["operation"] != "pressure_hessian"
            or mismatch["index"] != [0, 0]
        ):
            raise ArithmeticError(f"Unresolved discrepancy: {mismatch}")


if __name__ == "__main__":
    main()
