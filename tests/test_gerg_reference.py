"""Verify GERG-2008 reference conventions and their effect on state properties.

The two databases differ by ideal-gas integration constants. Check the
published and ISO conventions, then compare residual properties and TP
inversion against the frozen teqp 0.23.2 bank. Regenerate it with
``scripts/benchmark_gerg_teqp.py --write-bank``.
"""

import csv
from itertools import product
from pathlib import Path

import pytest
import torch

from torch_flash import gerg2008, load_model_parameters, multiparameter_eos
from torch_flash.eos import GERG2008_COMPONENTS, gerg2008_hydrogen_2021

DTYPE = torch.float64
_NAMES = ("methane", "n_pentane", "carbon_dioxide")
_LIMITS = {"rtol": 2e-12, "atol": 5e-14}
BANK = Path(__file__).parent / "data/teqp_0.23.2_gerg2008.csv"
SIZES = (2, 3, 5, 8, 21)


def test_gerg_databases_differ_only_in_the_ideal_integration_constants():
    article = load_model_parameters("gerg-2008")
    iso = load_model_parameters("GERG-2008-ISO")
    assert iso.identifier == "multiparameter.gerg-2008-iso"
    assert iso.version == "2008-ISO-20765-2:2015"
    assert iso.units == article.units
    original, adjusted = article.as_dict(), iso.as_dict()
    assert len(original["components"]) == 21
    assert len(original["pairs"]) == 210
    assert "ISO 20765-2:2015" in adjusted.pop("reference")
    original.pop("reference")
    for name, component in original["components"].items():
        adjusted["components"][name]["ideal"]["n0"][1:3] = component["ideal"]["n0"][1:3]
    assert adjusted == original
    default = gerg2008()
    alternative = multiparameter_eos("gerg2008-iso")
    assert default.metadata.model == article.model == "GERG-2008"
    assert alternative.metadata.model == iso.model == "GERG-2008-ISO"
    assert default.ideal_lead_constant.data_ptr() != alternative.ideal_lead_constant.data_ptr()


@pytest.mark.parametrize(
    "name, alpha, scaled_slope",
    [
        ("methane", -1.00000000156428355, -1.00000000113407732),
        ("n_pentane", -5.05370616508970059, 8.997083350069702),
        ("water", -0.999700043561681803, -0.986685157744872814),
        ("n_decane", -12.3746910733686722, 22.1076979570980615),
    ],
)
def test_gerg_pure_ideal_reference(name, alpha, scaled_slope):
    # Evaluate Eq. (12) of Kunz and Wagner (2012) with the printed
    # decimals in Tables A1 and A5, at 75 digits. Compare alpha and
    # -T alpha_T before the near cancellation in ideal h and s.
    model = gerg2008((name,), dtype=DTYPE)
    tensor = model.gas_constant.new_tensor
    t = tensor(298.15, requires_grad=True)
    rho = tensor(101325.0 / (8.314472 * 298.15))
    actual = model.alpha_ideal(t, rho, tensor([1.0]))
    (slope,) = torch.autograd.grad(actual, t)
    torch.testing.assert_close(
        torch.stack((actual, -t * slope)),
        tensor([alpha, scaled_slope]),
        rtol=2e-13,
        atol=1e-14,
    )


def test_gerg_reference_in_hydrogen_mixtures():
    common = ("methane", "nitrogen", "carbon_monoxide", "carbon_dioxide")
    base = gerg2008(common, dtype=DTYPE)
    tailored = gerg2008_hydrogen_2021(common, dtype=DTYPE)
    for name in ("ideal_lead_constant", "ideal_lead_tau", "ideal_gas_scale"):
        torch.testing.assert_close(getattr(base, name), getattr(tailored, name), rtol=0, atol=0)


def test_gerg_iso_pure_ideal_zero_and_entropy_of_mixing():
    model = gerg2008(parameter_set="GERG-2008-ISO", dtype=DTYPE, device="cpu")
    # ISO 20765-2:2015, Annex B.1, after Eq. (B.4). At fixed ideal density
    # alpha^0 and -T*d(alpha^0)/dT both equal -1 for every pure component.
    pure = torch.eye(21, dtype=DTYPE)
    mixture = torch.arange(1, 22, dtype=DTYPE)
    mixture /= mixture.sum()
    x = torch.cat((pure, mixture[None]))
    temperature = x.new_full((22,), 298.15, requires_grad=True)
    density = 101325 / (model.gas_constant * 298.15)
    alpha = model.alpha_ideal(temperature, density, x)
    slope = -temperature * torch.autograd.grad(alpha.sum(), temperature)[0]
    # Cancellation of terms of order 100 limits accuracy near zero.
    torch.testing.assert_close(slope + 1, torch.zeros_like(slope), rtol=0, atol=2e-13)
    entropy_over_r = -torch.special.xlogy(x, x).sum(-1)
    torch.testing.assert_close(slope - alpha, entropy_over_r, rtol=0, atol=2e-13)


def _references(trainable=False):
    options = dict(dtype=DTYPE, device="cpu", trainable=trainable)
    article = gerg2008(_NAMES, **options)
    iso = gerg2008(_NAMES, parameter_set="GERG-2008-ISO", **options)
    # Kunz and Wagner (2012), Eqs. (9), (12)-(13). The two integration
    # constants change the pure molar energy by dh_i - T ds_i.
    # Hold these displacements fixed when comparing fitted sensitivities.
    with torch.no_grad():
        source_r = article.gas_constant * article.ideal_gas_scale
        dh = source_r * article.critical_temperature * (iso.ideal_lead_tau - article.ideal_lead_tau)
        ds = -source_r * (iso.ideal_lead_constant - article.ideal_lead_constant)
    # Independent evaluation of Eq. (12) for pure n-pentane at 75 digits,
    # with T = 298.15 K and ideal pressure 101325 Pa. ISO removes both offsets.
    expected = dh.new_tensor([-24782.368009993952, -116.82489600168643])
    torch.testing.assert_close(torch.stack((dh[1], ds[1])), expected, **_LIMITS)
    return article, iso, dh, ds


def test_gerg_chemical_potentials_shift_but_fugacity_is_invariant():
    article, iso, dh, ds = _references()
    tensor = article.gas_constant.new_tensor
    t = tensor([325.0, 390.0])
    rho = tensor([700.0, 1800.0])
    n = tensor([[8.0, 0.2, 1.8], [4.0, 0.6, 0.4]])
    # Differentiate the extensive shift, sum_i n_i (dh_i - T ds_i),
    # with respect to each amount at fixed temperature and total volume.
    shift = dh - t[:, None] * ds
    volume = rho.reciprocal()
    torch.testing.assert_close(
        iso.chemical_potentials(t, volume, n),
        article.chemical_potentials(t, volume, n) + shift,
        **_LIMITS,
    )
    torch.testing.assert_close(
        iso.log_fugacity_coefficients_at_density(t, rho, n),
        article.log_fugacity_coefficients_at_density(t, rho, n),
        **_LIMITS,
    )


@pytest.mark.parametrize("trainable", [False, True])
def test_gerg_reference_mixed_derivatives_through_fourth_order(trainable):
    article, iso, dh, ds = _references(trainable)
    tensor = article.gas_constant.new_tensor
    t = tensor(390.0, requires_grad=True)
    rho = tensor(1800.0, requires_grad=True)
    n = tensor([4.0, 0.6, 0.4], requires_grad=True)
    # A nonzero sum exercises higher derivatives of the normalized fractions.
    dn = tensor([0.14, -0.04, 0.03])

    def derivatives(model, energy):
        variables = (t, rho, n)
        if trainable:
            variables += (
                model.ideal_lead_constant,
                model.ideal_lead_tau,
                model.ideal_gerg_n,
                model.pure_n,
                model.departure_n,
            )
        result = []
        for order in range(1, 5):
            gradient = torch.autograd.grad(energy, variables, create_graph=order < 4)
            result.append(gradient)
            # Fixed direction in K, mol/m³ and mol. Each successive gradient
            # includes mixed derivatives with respect to the fitted parameters.
            energy = 8.0 * gradient[0] + 65.0 * gradient[1] + dn @ gradient[2]
        return result

    original = article.molar_helmholtz_properties(t, rho, n).molar_helmholtz_energy
    expected = original + n @ (dh - t * ds) / n.sum()
    actual = iso.molar_helmholtz_properties(t, rho, n).molar_helmholtz_energy
    torch.testing.assert_close(actual, expected, **_LIMITS)
    torch.testing.assert_close(derivatives(iso, actual), derivatives(article, expected), **_LIMITS)


def _tensor(value):
    numbers = [float(x) for x in value.split("|")] if "|" in value else float(value)
    return torch.tensor(numbers, dtype=DTYPE, device="cpu")


def _rows():
    with BANK.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            names = tuple(row.pop("components").split("|"))
            yield names, {key: _tensor(value) for key, value in row.items()}


def _check_vapor_inverse(model, row):
    # Use the pressure from teqp to check the inverse independently of the forward call.
    temperature, x = row["T_K"], row["x"]
    pressure = row["pressure_Pa"].detach().requires_grad_()
    density = model.molar_volume(temperature, pressure, x, "vapor").reciprocal()
    (drho_dp,) = torch.autograd.grad(density, pressure)
    ln_phi = model.log_fugacity_coefficients(temperature, pressure.detach(), x, "vapor")
    # The TP solve also incurs density-inversion error at the EOS pressure.
    torch.testing.assert_close(density, row["rho_mol_m3"], rtol=1e-10, atol=0)
    torch.testing.assert_close(drho_dp, row["dp_drho_Pa_m3_mol"].reciprocal(), rtol=2e-10, atol=0)
    if model.density_root_policy == "outer-branches":
        torch.testing.assert_close(ln_phi, row["log_phi"], rtol=2e-12, atol=5e-14)
    else:
        torch.testing.assert_close(ln_phi, row["log_phi"], rtol=2e-10, atol=1e-10)
    return torch.stack((density.detach(), drho_dp, ln_phi[0], ln_phi[-1]))


def test_gerg_teqp_state_bank(num_regression):
    bank = []
    models = {}
    cases = set()
    for names, row in _rows():
        n = len(names)
        assert names == GERG2008_COMPONENTS[:n]
        if n not in models:
            models[n] = gerg2008(names, dtype=DTYPE, device="cpu")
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

        if T == 320 and x[0] == 0.65:
            # Check the physical selector directly against the teqp data.
            # Keep the previous TP inversion snapshot for the legacy selector.
            _check_vapor_inverse(model, row)
            model.density_root_policy = "homogeneous-gibbs"
            bank.append(_check_vapor_inverse(model, row))
            model.density_root_policy = "outer-branches"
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
    assert len(bank) == len(SIZES)
    fields = ("rho_mol_m3", "drho_dp_mol_m3_Pa", "ln_phi_methane", "ln_phi_last")
    num_regression.check(
        dict(zip(fields, torch.stack(bank).T.numpy(), strict=True)),
        default_tolerance={"rtol": 1e-10, "atol": 1e-12},
    )
