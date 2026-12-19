"""Chemical potentials and higher derivatives under a GERG-2008 reference change."""

import pytest
import torch

from torch_flash.eos import gerg2008

_NAMES = ("methane", "n_pentane", "carbon_dioxide")
_LIMITS = {"rtol": 2e-12, "atol": 5e-14}


def _references(trainable=False):
    options = dict(dtype=torch.float64, device="cpu", trainable=trainable)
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
