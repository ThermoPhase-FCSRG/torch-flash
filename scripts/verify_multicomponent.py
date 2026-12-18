"""Resolve flagged splits in multicomponent grid or cubic families benchmark JSON.

Use 70 decimal digits to check the selected branch. Global stability is
outside the scope of this check. PR refers to Peng and Robinson (1976),
doi:10.1021/i160057a011. SRK refers to Soave (1972), doi:10.1016/0009-2509(72)80096-4.
The PR78 mixtures in these benchmarks use the PR76 low-omega correlation.
"""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from itertools import product
from pathlib import Path

from mpmath import mp


def _oracle(row, mixture):
    n = row["ncomponents"]
    temperature, pressure = row["T_K"], row["P_Pa"]
    family = row.get("family", "PR78")
    if family == "PR78" and max(mixture["acentric_factor"]) >= 0.491:
        raise ValueError("Expected low-omega PR78")
    if any(map(any, mixture["lij"])):
        raise ValueError("Expected linear covolume mixing")
    # Use the triple root at Tc, Pc to avoid rounding the critical constants.
    srk = family == "SRK"
    if srk:
        # SRK Eq. (4) becomes (Z - 1/3)^3 at the critical point.
        omega_b = (mp.cbrt(2) - 1) / 3
        omega_a = 1 / (27 * omega_b)
    else:
        # PR Eq. (5) has a triple root at Z = (1 - B)/3.
        omega_b = mp.findroot(lambda b: 64 * b**3 + 6 * b**2 + 12 * b - 1, "0.078")
        omega_a = (1 + 4 * omega_b + 10 * omega_b**2) / 3
    pure, B, A = mp.matrix(n, 1), mp.matrix(n, 1), mp.matrix(n)
    for i in range(n):
        tc, pc, w = (mp.mpf(str(mixture[k][i])) for k in ("Tc_K", "Pc_Pa", "acentric_factor"))
        # SRK Eqs. (13), (15) or PR Eqs. (17)-(18).
        if srk:
            kappa = mp.mpf("0.480") + mp.mpf("1.574") * w - mp.mpf("0.176") * w**2
        else:
            kappa = mp.mpf("0.37464") + mp.mpf("1.54226") * w - mp.mpf("0.26992") * w**2
        alpha = (1 + kappa * (1 - mp.sqrt(temperature / tc))) ** 2
        # Dimensionless parameters in SRK Eqs. (2)-(3) and PR Eq. (5).
        pure[i] = omega_a * (tc / temperature) ** 2 * (pressure / pc) * alpha
        B[i] = omega_b * (tc / temperature) * (pressure / pc)
    # PR Eqs. (20)-(22) or SRK Eqs. (16)-(17) with the kij correction on p. 1201.
    for i, j in product(range(n), repeat=2):
        A[i, j] = mp.sqrt(pure[i] * pure[j]) * (1 - mp.mpf(str(mixture["kij"][i][j])))
    if A != A.T:
        raise ValueError("Expected symmetric interaction coefficients")

    def root(w, select):
        w = w / mp.fsum(w)
        a, b = mp.fdot(w, A * w), mp.fdot(w, B)
        # SRK Eq. (4) or PR Eq. (5). Select the extreme admissible root.
        if srk:
            coefficients = [1, -1, a - b - b**2, -a * b]
        else:
            coefficients = [1, b - 1, a - 2 * b - 3 * b**2, b * (b + b**2 - a)]
        roots = mp.polyroots(coefficients, extraprec=40)
        return select(mp.re(r) for r in roots if not mp.im(r) and mp.re(r) > b)

    def phase(w, Z):
        w = w / mp.fsum(w)
        cross = A * w
        a, b = mp.fdot(w, cross), mp.fdot(w, B)
        # SRK Eq. (1') or PR Eq. (4) divided by the specified pressure.
        denominator = Z * (Z + b) if srk else Z**2 + 2 * b * Z - b**2
        residual = 1 / (Z - b) - a / denominator - 1

        def helmholtz(h, i):
            # Integrate (nRT/V - P_EOS)/(RT) from infinity to V using the EOS above.
            # Perturb a one-mole phase by h moles of i at fixed T,V. The changes
            # follow directly from the quadratic and linear mixing terms.
            ah = a + 2 * h * cross[i] + h**2 * A[i, i]
            bh = b + h * B[i]
            if srk:
                attraction = ah * mp.log1p(bh / Z) / bh
            else:
                attraction = ah * mp.atanh(mp.sqrt(2) * bh / (Z + bh)) / (mp.sqrt(2) * bh)
            return -(1 + h) * mp.log1p(-bh / Z) - attraction

        # Component constants cancel between phases in the ideal contribution.
        mu = [mp.log(w[i] / Z) + mp.diff(lambda h, i=i: helmholtz(h, i), 0) for i in range(n)]
        return residual, mp.matrix(mu)

    z = mp.matrix(row["z"])
    z /= mp.fsum(z)

    def equations(beta, zl, zv, *liquid):
        x = mp.matrix(liquid)
        # Eliminate y through each component balance z = (1-beta)*x + beta*y.
        y = (z - (1 - beta) * x) / beta
        pl, ml = phase(x, zl)
        pv, mv = phase(y, zv)
        return [mp.fsum(x) - 1, pl, pv, *(ml - mv)]

    x0, y0 = mp.matrix(row["x"]), mp.matrix(row["y"])
    seed = [row["beta_vapor"], root(x0, min), root(y0, max), *x0]
    solution = mp.findroot(equations, seed, tol=mp.mpf("1e-60"))
    beta, zl, zv, *liquid = solution
    x = mp.matrix(liquid)
    y = (z - (1 - beta) * x) / beta
    residual = max(
        map(abs, [*equations(*solution), mp.fsum(y) - 1, zl - root(x, min), zv - root(y, max)])
    )
    if not (
        0 < beta < 1
        and 0 < zl < zv
        and min(*x, *y) > 0
        and x[0] < y[0]
        and residual < mp.mpf("1e-55")
    ):
        raise ArithmeticError("Unresolved two-phase branch")

    result = {k: row[k] for k in ("ncomponents", "T_K", "P_Pa", "feed", "issues")}
    if "family" in row:
        result["family"] = family
    result.update(
        x=list(map(float, x)),
        y=list(map(float, y)),
        beta_vapor=float(beta),
        residual=float(residual),
    )
    for prefix in ("", "thermopack_"):
        x0, y0 = (mp.matrix(row[prefix + k]) for k in ("x", "y"))
        dx = max(map(abs, [*(x0 - x), *(y0 - y)]))
        db = abs(beta - row[prefix + "beta_vapor"])
        _, ml = phase(x0, root(x0, min))
        _, mv = phase(y0, root(y0, max))
        result[prefix + "max_composition_abs_error"] = float(dx)
        result[prefix + "max_fraction_abs_error"] = float(db)
        result[prefix + "max_abs_error"] = float(max(dx, db))
        result[prefix + "max_log_fugacity_error"] = float(max(map(abs, ml - mv)))
    return result


def main():
    """Report errors against the selected high-precision roots as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    data = json.loads(parser.parse_args().grid.read_text(encoding="utf-8"))
    inputs = data["inputs"]
    legacy_grid = inputs.get("grid") and inputs.get("model") == "cubic.pr-1978"
    families = {"PR78"} if legacy_grid else set(inputs.get("families", []))
    if not families or not families <= {"SRK", "PR76", "PR78"}:
        raise ValueError("Expected a PR78 grid or a cubic families benchmark")
    if inputs["mixing"] != "vdW" or inputs["volume_shift"]:
        raise ValueError("Expected vdW mixing and no volume shift")

    def key(record):
        family = "PR78" if legacy_grid else record["family"]
        if family not in families:
            raise ValueError("Unexpected model family")
        return family, record["ncomponents"]

    mixtures = {key(m): m for m in inputs["mixtures"]}
    flags = {"thermopack_fugacity", "split_difference", "fugacity", "log_phi_difference"}
    with mp.workdps(70):
        checks = [
            _oracle(row, mixtures[key(row)])
            for row in data["checks"]
            if flags.intersection(row["issues"])
        ]
        print(
            json.dumps(
                dict(oracle_digits=mp.dps, mpmath=version("mpmath"), checks=checks), allow_nan=False
            )
        )


if __name__ == "__main__":
    main()
