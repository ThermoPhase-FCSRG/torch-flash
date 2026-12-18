"""Verify GERG-2008 against frozen teqp 0.23.2 output, without a runtime backend.

Regenerate the external records with scripts/benchmark_gerg_teqp.py --write-bank.
The separate TP snapshot samples the inverse problem on the vapor branch.
"""

import csv
from itertools import product
from pathlib import Path

import torch

from torch_flash.eos import GERG2008_COMPONENTS, gerg2008

BANK = Path(__file__).parent / "data/teqp_0.23.2_gerg2008.csv"
SIZES = (2, 3, 5, 8, 21)


def _tensor(value):
    numbers = [float(x) for x in value.split("|")] if "|" in value else float(value)
    return torch.tensor(numbers, dtype=torch.float64, device="cpu")


def _rows():
    with BANK.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            names = tuple(row.pop("components").split("|"))
            yield names, {key: _tensor(value) for key, value in row.items()}


def test_gerg_helmholtz_pressure_gradients_and_log_phi():
    models = {}
    cases = set()
    for names, row in _rows():
        n = len(names)
        assert names == GERG2008_COMPONENTS[:n]
        if n not in models:
            models[n] = gerg2008(names, dtype=torch.float64, device="cpu")
        model = models[n]
        T, rho, x = row["T_K"], row["rho_mol_m3"], row["x"]
        key = (n, x[0].item(), T.item(), rho.item())
        assert key not in cases
        cases.add(key)
        assert bool((x > 0).all()) and abs(float(x.sum()) - 1) < 1e-15
        torch.testing.assert_close(model.gas_constant, row["R_J_mol_K"], rtol=0, atol=0)
        reducing = model.reducing_functions(x)
        torch.testing.assert_close(reducing, (row["Tr_K"], row["rhor_mol_m3"]), rtol=1e-14, atol=0)
        alpha = model.alpha_residual(T, rho, x)
        torch.testing.assert_close(alpha, row["alpha_residual"], rtol=2e-13, atol=5e-15)

        # At fixed T,V differentiate only the component amounts, using the
        # external pressure in Z. Kunz and Wagner (2012), Table B3.
        volume = rho.reciprocal()
        mu = torch.func.grad(model.residual_helmholtz_rt, argnums=2)(T, volume, x)
        Z = row["pressure_Pa"] / (rho * model.gas_constant * T)
        torch.testing.assert_close(mu - Z.log(), row["log_phi"], rtol=2e-12, atol=5e-14)

        T.requires_grad_()
        rho.requires_grad_()
        pressure = model.pressure(T, rho.reciprocal(), x)
        dp_dT, dp_drho = torch.autograd.grad(pressure, (T, rho))
        assert pressure > 0 and dp_drho > 0
        torch.testing.assert_close(pressure, row["pressure_Pa"], rtol=2e-14, atol=1e-7)
        torch.testing.assert_close(dp_dT, row["dp_dT_Pa_K"], rtol=2e-13, atol=1e-12)
        torch.testing.assert_close(dp_drho, row["dp_drho_Pa_m3_mol"], rtol=2e-13, atol=1e-12)

    states = ((260, 100), (300, 1000), (320, 3000), (380, 6000), (420, 8000))
    assert cases == {(n, feed, T, rho) for n, feed, (T, rho) in product(SIZES, (0.9, 0.65), states)}


def test_gerg_density_recovery_and_inverse_slope(num_regression):
    bank = []
    for names, row in _rows():
        if row["T_K"] != 320 or row["x"][0] != 0.65:
            continue
        model = gerg2008(names, dtype=torch.float64, device="cpu")
        T, x = row["T_K"], row["x"]
        pressure = row["pressure_Pa"].requires_grad_()
        density = model.molar_volume(T, pressure, x, "vapor").reciprocal()
        (drho_dp,) = torch.autograd.grad(density, pressure)
        ln_phi = model.log_fugacity_coefficients(T, pressure.detach(), x, "vapor")
        # The TP solve also incurs density-inversion error at the EOS pressure.
        torch.testing.assert_close(density, row["rho_mol_m3"], rtol=1e-10, atol=0)
        torch.testing.assert_close(
            drho_dp, row["dp_drho_Pa_m3_mol"].reciprocal(), rtol=2e-10, atol=0
        )
        torch.testing.assert_close(ln_phi, row["log_phi"], rtol=2e-10, atol=1e-10)
        bank.append(torch.stack((density.detach(), drho_dp, ln_phi[0], ln_phi[-1])))
    assert len(bank) == len(SIZES)
    fields = ("rho_mol_m3", "drho_dp_mol_m3_Pa", "ln_phi_methane", "ln_phi_last")
    num_regression.check(
        dict(zip(fields, torch.stack(bank).T.numpy(), strict=True)),
        default_tolerance={"rtol": 1e-10, "atol": 1e-12},
    )
