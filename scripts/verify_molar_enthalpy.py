"""Recompute study 48 enthalpies from scalar Helmholtz equations with mpmath.

Run python scripts/verify_molar_enthalpy.py in the project environment. Only
the binary64 tables come from the models. This verifies property assembly and
differentiation independently of PyTorch AD and the compiled CPU operators.

See Kunz and Wagner (2012), doi:10.1021/je300655b, Eqs. (8)-(13), (18)-(21),
and Neumann et al. (2023), doi:10.1007/s10765-023-03263-6, Eqs. (1)-(9).
"""

import json
from pathlib import Path

import mpmath as mp
import torch
from verify_helmholtz_generic_reference import _promote, _residual_energy

import torch_flash as tf

_RESULTS = Path(__file__).resolve().parents[1] / "notebooks/performance/results"
_REFINEMENTS = ((70, "1e-18"), (100, "1e-28"))
_COORDINATES = ("case", "model", "components", "T_K", "rho_mol_m3", "composition", "R_J_mol_K")


def _ideal_energy(model):
    """Return extensive ideal-gas Helmholtz energy in J at fixed amounts."""
    tables = {k: _promote(v.tolist()) for k, v in model.named_buffers() if k.startswith("ideal_")}
    critical_t = _promote(model.critical_temperature.tolist())
    critical_rho = _promote(model.critical_density.tolist())
    gas_constant = mp.mpf(model.gas_constant.item())

    def thermal(i, tau):
        # Kunz and Wagner, Eqs. (12)-(13). Neumann et al., Eq. (2).
        value = tables["ideal_lead_constant"][i] + tables["ideal_lead_tau"][i] * tau
        value += (tables["ideal_log_tau"][i] + tables["ideal_tau_log_tau"][i] * tau) * mp.log(tau)
        for k, n in enumerate(tables["ideal_power_n"][i]):
            if n:
                value += n * tau ** tables["ideal_power_t"][i][k]
        for k, n in enumerate(tables["ideal_planck_n"][i]):
            if n:
                value += n * mp.log(-mp.expm1(-tables["ideal_planck_theta"][i][k] * tau))
        for k, n in enumerate(tables["ideal_gerg_n"][i]):
            if n:
                u = abs(tables["ideal_gerg_theta"][i][k] * tau)
                sinh = tables["ideal_gerg_sign"][i][k] > 0
                value += n * (mp.log(mp.sinh(u)) if sinh else -mp.log(mp.cosh(u)))
        return tables["ideal_gas_scale"][i] * value

    def energy(t, volume, amounts):
        # Kunz and Wagner, Eq. (9). The partial density n_i/V combines
        # ln(rho/rho_ci) and the ideal mixing term ln(x_i).
        return (
            gas_constant
            * t
            * mp.fsum(
                n * (mp.log(n / (volume * critical_rho[i])) + thermal(i, critical_t[i] / t))
                for i, n in enumerate(amounts)
                if n
            )
        )

    return energy


def _enthalpy(state, ideal, residual, step):
    """Use H = A - T A_T - V A_V at fixed amounts, then divide by N."""
    amounts = _promote(state["composition"])
    total = mp.fsum(amounts)
    volume = total / state["rho_mol_m3"]

    def molar_energy(scale):
        t = scale * state["T_K"]
        v = scale * volume
        return (ideal(t, v, amounts) + residual(t, v, amounts)) / total

    # Kunz and Wagner, Eqs. (18)-(21). A single central difference
    # along (T, V) gives T A_T + V A_V, per mole in this calculation.
    derivative = (molar_energy(1 + step) - molar_energy(1 - step)) / (2 * step)
    return molar_energy(mp.mpf(1)) - derivative


def main():
    """Write the bank only if both refinements agree after binary64 rounding."""
    grid = json.loads((_RESULTS / "helmholtz_generic/after.json").read_text(encoding="utf-8"))
    checks = [{key: row[key] for key in _COORDINATES} for row in grid["checks"]]
    if [row["case"] for row in checks] != list(range(80)):
        raise ValueError("Expected the 80 ordered states of study 47")

    factories = {"GERG-2008": tf.gerg2008, "EOS-CG-2021": tf.eoscg2021}
    previous = {}
    worst = 0
    for digits, step in _REFINEMENTS:
        with mp.workdps(digits):
            equations = {}
            for row in checks:
                key = row["model"], tuple(row["components"])
                if key not in equations:
                    model = factories[key[0]](key[1], dtype=torch.float64, device="cpu")
                    if model.gas_constant.item() != row["R_J_mol_K"]:
                        raise ValueError(f"Unexpected gas constant for {key}")
                    equations[key] = _ideal_energy(model), _residual_energy(model)
                value = _enthalpy(row, *equations[key], mp.mpf(step))
                case = row["case"]
                if case in previous:
                    worst = max(worst, abs(value - previous[case]))
                    if float(previous[case]) != float(value):
                        raise ArithmeticError(f"Unresolved binary64 rounding at case {case}")
                row["molar_enthalpy_J_mol"] = float(value)
                previous[case] = value
    report = dict(
        generator=Path(__file__).name,
        mpmath=mp.__version__,
        torch=str(torch.__version__),
        torch_flash=tf.__version__,
        refinements=[dict(decimal_digits=d, step=h) for d, h in _REFINEMENTS],
        max_absolute_refinement_change_J_mol=float(worst),
        checks=checks,
    )
    path = _RESULTS / "molar_helmholtz/enthalpy_reference.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
