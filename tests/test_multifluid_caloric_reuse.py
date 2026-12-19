"""Thermal responses from the molar Helmholtz energy at fixed composition."""

from unittest.mock import Mock

import pytest
import torch

from torch_flash.eos import eoscg2021, gerg2008

MODELS = (
    (gerg2008, ("hydrogen", "methane")),
    (eoscg2021, ("carbon_dioxide", "hydrogen")),
)


def _caloric_values(model, temperature, density, x):
    values = {
        name: getattr(model, name)(temperature, density, x)
        for name in (
            "molar_entropy",
            "molar_internal_energy",
            "molar_enthalpy",
            "molar_heat_capacity_cv",
            "molar_heat_capacity_cp",
            "speed_of_sound",
        )
    }
    mu = model.chemical_potentials(temperature, density.reciprocal(), x)
    values["mu_1"], values["mu_2"] = mu.unbind(-1)
    return values


def test_caloric_broadcast_matches_individual_states(num_regression):
    # Neither input spans the whole grid. The feed is common to all states.
    x = torch.tensor([0.4, 0.6], dtype=torch.float64)
    temperatures = x.new_tensor([[310.0], [345.0]])
    densities = x.new_tensor([850.0, 1400.0, 2200.0])
    bank = {}
    for factory, names in MODELS:
        model = factory(names, dtype=x.dtype)
        batch = _caloric_values(model, temperatures, densities, x)
        individual = [
            _caloric_values(model, t, rho, x) for t in temperatures.flatten() for rho in densities
        ]
        for name, value in batch.items():
            expected = torch.stack([state[name] for state in individual])
            assert value.shape == (2, 3)
            torch.testing.assert_close(value.flatten(), expected, rtol=2e-12, atol=1e-11)
            bank[f"{factory.__name__}_{name}"] = expected.numpy()
        gibbs = model.molar_gibbs_energy(temperatures, densities, x)
        weighted = x[0] * batch["mu_1"] + x[1] * batch["mu_2"]
        torch.testing.assert_close(weighted, gibbs, rtol=1e-12, atol=1e-10)

    num_regression.check(bank, default_tolerance={"rtol": 1e-10, "atol": 1e-11})


def _constrained_derivatives(model, temperature, density, amounts):
    """Use only the energy surface and paths of constant pressure or entropy."""
    x = amounts / amounts.sum()

    def helmholtz(t, rho):
        return model.molar_helmholtz_energy(t, rho, x)

    def thermodynamic_state(t, rho):
        (da_dt, da_drho), a = torch.func.grad_and_value(helmholtz, argnums=(0, 1))(t, rho)
        pressure = rho.square() * da_drho
        entropy = -da_dt
        internal = a + t * entropy
        return pressure, entropy, internal, internal + pressure / rho

    gradients = torch.func.jacrev(thermodynamic_state, argnums=(0, 1))(temperature, density)
    (p_t, p_rho), (s_t, s_rho), (cv, _), (h_t, h_rho) = gradients
    # Along an isobar d(rho)/dT = -p_T/p_rho. Along an isentrope dT/d(rho) = -s_rho/s_T.
    cp = h_t - h_rho * p_t / p_rho
    sound = torch.sqrt((p_rho - p_t * s_rho / s_t) / (x @ model.molar_mass))
    return torch.stack((cv, cp, sound))


@pytest.mark.parametrize(("factory", "names"), MODELS)
def test_caloric_derivatives_on_isobars_and_isentropes(factory, names):
    model = factory(names, trainable=True, dtype=torch.float64)
    amounts = torch.tensor([2.0, 3.0], dtype=torch.float64, requires_grad=True)
    temperature = amounts.new_tensor(330.0, requires_grad=True)
    density = amounts.new_tensor(1400.0, requires_grad=True)

    def responses(t):
        return torch.stack(
            (
                model.molar_heat_capacity_cv(t, density, amounts),
                model.molar_heat_capacity_cp(t, density, amounts),
                model.speed_of_sound(t, density, amounts),
            )
        )

    actual = responses(temperature)
    expected = _constrained_derivatives(model, temperature, density, amounts)
    assert actual[1] > actual[0] > 0
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=1e-12)
    inputs = (temperature, density, amounts, model.pure_n, model.departure_n, model.ideal_log_tau)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), inputs),
        torch.autograd.grad(expected.sum(), inputs),
        rtol=1e-10,
        atol=1e-12,
    )
    torch.testing.assert_close(
        torch.func.jacfwd(responses)(temperature),
        torch.func.jacrev(responses)(temperature),
        rtol=1e-10,
        atol=1e-12,
    )


def test_speed_of_sound_reuses_helmholtz_and_pressure(monkeypatch):
    model = gerg2008(("hydrogen", "methane"))
    x = torch.tensor([0.4, 0.6], dtype=torch.float64)
    energy = Mock(wraps=model.alpha_total)
    pressure = Mock(wraps=model.pressure)
    monkeypatch.setattr(model, "alpha_total", energy)
    monkeypatch.setattr(model, "pressure", pressure)
    assert model.speed_of_sound(x.new_tensor(300.0), x.new_tensor(1000.0), x) > 0
    energy.assert_called_once()
    pressure.assert_called_once()
