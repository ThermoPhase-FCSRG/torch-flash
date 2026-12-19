"""Check MultiparameterEOS terms, ideal limits, residuals and caloric properties."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch

from torch_flash.eos import eoscg2021, gerg2008, gerg2008_hydrogen_2021
from torch_flash.eos.multiparameter import (
    GaoBTerms,
    HelmholtzTerms,
    IdealHelmholtzTerms,
    MultiparameterEOS,
    MultiparameterMetadata,
    NonAnalyticTerms,
)
from torch_flash.exceptions import ConvergenceError

DTYPE = torch.float64
MODELS = (
    (gerg2008, ("hydrogen", "methane")),
    (eoscg2021, ("carbon_dioxide", "hydrogen")),
)


def _terms(shape, value=0.0):
    return HelmholtzTerms(
        torch.full(shape, value, dtype=DTYPE),
        torch.ones(shape, dtype=DTYPE),
        torch.zeros(shape, dtype=DTYPE),
        torch.zeros(shape, dtype=DTYPE),
    )


def _model(*, trainable=False, residual=0.0):
    pure = _terms((2, 1), residual)
    departure = _terms((2, 2, 1), residual)
    ones = torch.ones((2, 2), dtype=DTYPE)
    return MultiparameterEOS(
        ("methane", "carbon_dioxide"),
        torch.tensor([190.564, 304.1282], dtype=DTYPE),
        torch.tensor([10_139.0, 10_625.0], dtype=DTYPE),
        torch.tensor([0.01604246, 0.0440095], dtype=DTYPE),
        pure,
        departure,
        ones,
        ones,
        ones,
        ones,
        torch.zeros_like(ones),
        MultiparameterMetadata(
            "test-multiparameter",
            "synthetic regression",
            "1",
            ("methane", "carbon_dioxide"),
        ),
        trainable=trainable,
    )


def test_helmholtz_term_shape_validation():
    with pytest.raises(ValueError, match="equal shape"):
        HelmholtzTerms(
            torch.zeros(1),
            torch.zeros(2),
            torch.zeros(1),
            torch.zeros(1),
        )
    with pytest.raises(ValueError, match="Gaussian"):
        HelmholtzTerms(
            torch.zeros(1),
            torch.zeros(1),
            torch.zeros(1),
            torch.zeros(1),
            eta=torch.zeros(1),
        )
    with pytest.raises(ValueError, match="linear-density"):
        HelmholtzTerms(
            torch.zeros(1),
            torch.zeros(1),
            torch.zeros(1),
            torch.zeros(1),
            linear_density=torch.zeros(1),
        )
    vector = torch.zeros(2)
    table = torch.zeros((2, 1))
    with pytest.raises(ValueError, match="lead arrays"):
        IdealHelmholtzTerms(
            vector,
            vector[:1],
            vector,
            vector,
            table,
            table,
            table,
            table,
            table,
            table,
            table,
            vector,
        )
    with pytest.raises(ValueError, match="term tables"):
        IdealHelmholtzTerms(
            vector,
            vector,
            vector,
            vector,
            table,
            table[:1],
            table,
            table,
            table,
            table,
            table,
            vector,
        )
    zeros = torch.zeros((2, 1), dtype=DTYPE)
    with pytest.raises(ValueError, match="Gao-B"):
        GaoBTerms(zeros, zeros[:1], zeros, zeros, zeros, zeros, zeros, zeros)
    with pytest.raises(ValueError, match="non-analytic"):
        NonAnalyticTerms(zeros, zeros, zeros, zeros, zeros, zeros[:1], zeros, zeros)


def test_multiparameter_validation_errors():
    pure = _terms((1, 1))
    departure = _terms((2, 2, 1))
    ones = torch.ones((2, 2), dtype=DTYPE)
    metadata = MultiparameterMetadata("x", "x", "x", ())
    arguments = (
        ("a", "b"),
        torch.ones(2),
        torch.ones(2),
        torch.ones(2),
        pure,
        departure,
        ones,
        ones,
        ones,
        ones,
        ones,
        metadata,
    )
    with pytest.raises(ValueError, match="one row"):
        MultiparameterEOS(*arguments)
    valid_pure = _terms((2, 1))
    bad_departure = _terms((1, 2, 1))
    with pytest.raises(ValueError, match="component, component"):
        MultiparameterEOS(*arguments[:4], valid_pure, bad_departure, *arguments[6:])
    with pytest.raises(ValueError, match="square"):
        MultiparameterEOS(
            *arguments[:4],
            valid_pure,
            departure,
            torch.ones(1),
            *arguments[7:],
        )
    special = torch.zeros((1, 1))
    with pytest.raises(ValueError, match="Gao-B term table"):
        MultiparameterEOS(
            *arguments[:4],
            valid_pure,
            departure,
            *arguments[6:],
            pure_gaob_terms=GaoBTerms(*(special for _ in range(8))),
        )
    with pytest.raises(ValueError, match="non-analytic term table"):
        MultiparameterEOS(
            *arguments[:4],
            valid_pure,
            departure,
            *arguments[6:],
            pure_nonanalytic_terms=NonAnalyticTerms(*(special for _ in range(8))),
        )
    vector = torch.zeros(1)
    table = torch.zeros((1, 1))
    with pytest.raises(ValueError, match="ideal Helmholtz tables"):
        MultiparameterEOS(
            *arguments[:4],
            valid_pure,
            departure,
            *arguments[6:],
            ideal_terms=IdealHelmholtzTerms(
                vector,
                vector,
                vector,
                vector,
                table,
                table,
                table,
                table,
                table,
                table,
                table,
                vector,
            ),
        )


def test_multiparameter_ideal_limit_and_state_methods():
    model = _model()
    temperature = torch.tensor(300.0, dtype=DTYPE)
    pressure = torch.tensor(2.0e6, dtype=DTYPE)
    composition = torch.tensor([0.8, 0.2], dtype=DTYPE)
    reducing_temperature, reducing_density = model.reducing_functions(composition)
    assert reducing_temperature > 0.0
    assert reducing_density > 0.0
    torch.testing.assert_close(
        model.alpha_residual(temperature, torch.tensor(1000.0), composition),
        torch.tensor(0.0, dtype=DTYPE),
    )
    ideal_volume = 8.31446261815324 * temperature / pressure
    torch.testing.assert_close(
        model.pressure(temperature, ideal_volume, composition),
        pressure,
    )
    for phase in ("vapor", "liquid", "stable"):
        volume = model.molar_volume(temperature, pressure, composition, phase)
        torch.testing.assert_close(volume, ideal_volume, rtol=1.0e-10, atol=0.0)
        torch.testing.assert_close(
            model.select_z(temperature, pressure, composition, phase),
            torch.tensor(1.0, dtype=DTYPE),
            rtol=1.0e-10,
            atol=0.0,
        )
        torch.testing.assert_close(
            model.log_fugacity_coefficients(temperature, pressure, composition, phase),
            torch.zeros(2, dtype=DTYPE),
            rtol=1.0e-10,
            atol=1.0e-12,
        )
    with pytest.raises(ValueError, match="unknown phase"):
        model.molar_volume(temperature, pressure, composition, "solid")
    assert model.metadata.model == "test-multiparameter"
    with pytest.raises(RuntimeError, match="no ideal"):
        model.alpha_ideal(temperature, torch.tensor(1000.0), composition)


def test_multiparameter_residual_and_trainable_gradients():
    model = _model(trainable=True, residual=0.01)
    temperature = torch.tensor(300.0, dtype=DTYPE)
    density = torch.tensor(500.0, dtype=DTYPE)
    composition = torch.tensor([0.6, 0.4], dtype=DTYPE)
    alpha = model.alpha_residual(temperature, density, composition)
    assert alpha > 0.0
    alpha.backward()
    assert model.pure_n.grad is not None
    assert model.departure_n.grad is not None


def test_multiparameter_analytic_reduced_density_derivative_matches_autodiff():
    model = _model(residual=0.01)
    temperature = torch.tensor(280.0, dtype=DTYPE)
    density = torch.tensor(4_000.0, dtype=DTYPE)
    composition = torch.tensor([0.35, 0.65], dtype=DTYPE)
    _, reducing_density = model.reducing_functions(composition)
    autodiff = (
        torch.func.grad(
            lambda current_density: model.alpha_residual(
                temperature,
                current_density,
                composition,
            )
        )(density)
        * reducing_density
    )
    analytic = model.alpha_residual_delta(temperature, density, composition)
    torch.testing.assert_close(analytic, autodiff, rtol=2.0e-13, atol=1.0e-15)


def test_multiparameter_gaussian_terms():
    shape = (2, 1)
    pure = HelmholtzTerms(
        torch.ones(shape, dtype=DTYPE),
        torch.ones(shape, dtype=DTYPE),
        torch.zeros(shape, dtype=DTYPE),
        torch.zeros(shape, dtype=DTYPE),
        eta=torch.ones(shape, dtype=DTYPE),
        epsilon=torch.full(shape, 0.5, dtype=DTYPE),
        beta=torch.ones(shape, dtype=DTYPE),
        gamma=torch.ones(shape, dtype=DTYPE),
    )
    departure = _terms((2, 2, 1))
    ones = torch.ones((2, 2), dtype=DTYPE)
    model = MultiparameterEOS(
        ("a", "b"),
        torch.tensor([200.0, 300.0], dtype=DTYPE),
        torch.tensor([10_000.0, 12_000.0], dtype=DTYPE),
        torch.tensor([0.02, 0.03], dtype=DTYPE),
        pure,
        departure,
        ones,
        ones,
        ones,
        ones,
        torch.zeros_like(ones),
        MultiparameterMetadata("gaussian", "synthetic", "1", ("a", "b")),
    )
    value = model.alpha_residual(
        torch.tensor(250.0, dtype=DTYPE),
        torch.tensor(5000.0, dtype=DTYPE),
        torch.tensor([0.5, 0.5], dtype=DTYPE),
    )
    assert value > 0.0


@pytest.mark.parametrize(
    ("phase", "pressure"),
    [
        (
            "stable",
            lambda temperature, volume, composition: temperature.new_tensor(0.0) + 0.0 * volume,
        ),
        ("liquid", lambda temperature, volume, composition: torch.full_like(volume, torch.nan)),
    ],
    ids=["zero_slope", "nonfinite_newton_step"],
)
def test_multiparameter_density_failure(monkeypatch, phase, pressure):
    model = _model()
    monkeypatch.setattr(model, "pressure", pressure)
    with pytest.raises(ConvergenceError, match="did not converge"):
        model.molar_volume(
            torch.tensor(300.0, dtype=DTYPE),
            torch.tensor(1.0e5, dtype=DTYPE),
            torch.tensor([0.5, 0.5], dtype=DTYPE),
            phase,
        )


@pytest.fixture
def ideal_volume_batch():
    model = _model()
    temperatures = torch.tensor([300.0, 320.0], dtype=DTYPE)
    pressures = torch.tensor([1.0e5, 2.0e5], dtype=DTYPE)
    compositions = torch.tensor([[0.8, 0.2], [0.4, 0.6]], dtype=DTYPE)
    return model, temperatures, pressures, compositions


def test_multiparameter_batched_stable_liquid_and_scalar_fallbacks(monkeypatch, ideal_volume_batch):
    model, temperatures, pressures, compositions = ideal_volume_batch

    stable = model.molar_volume(temperatures, pressures, compositions, "stable")
    expected = model.gas_constant * temperatures / pressures
    torch.testing.assert_close(stable, expected, rtol=1.0e-10, atol=0.0)
    liquid = model.molar_volume(temperatures, pressures, compositions, "liquid")
    torch.testing.assert_close(liquid, expected, rtol=1.0e-10, atol=0.0)

    with pytest.raises(ValueError, match="wrong number"):
        model.molar_volume(
            torch.tensor(300.0),
            torch.tensor(1.0e5),
            torch.ones(3),
        )

    def subcritical_reducing(composition):
        shape = composition.shape[:-1]
        return (
            torch.full(shape, 1000.0, dtype=composition.dtype),
            torch.full(shape, 10_000.0, dtype=composition.dtype),
        )

    monkeypatch.setattr(model, "reducing_functions", subcritical_reducing)
    fallback_liquid = model.molar_volume(
        temperatures,
        pressures,
        compositions,
        "liquid",
    )
    torch.testing.assert_close(fallback_liquid, expected, rtol=1.0e-10, atol=0.0)

    original_molar_volume = model.molar_volume
    scalar_fallbacks = []

    def one_bad_batched_state(temperature, volume, composition):
        ideal_pressure = model.gas_constant * temperature / volume
        if volume.ndim == 0:
            return ideal_pressure
        return torch.where(
            torch.broadcast_to(temperature, volume.shape) > 310.0,
            torch.full_like(volume, torch.nan),
            ideal_pressure,
        )

    def track_scalar_fallbacks(temperature, pressure, composition, phase="stable"):
        if temperature.ndim == 0:
            scalar_fallbacks.append(float(temperature))
        return original_molar_volume(temperature, pressure, composition, phase)

    monkeypatch.setattr(model, "pressure", one_bad_batched_state)
    monkeypatch.setattr(model, "molar_volume", track_scalar_fallbacks)
    partial_fallback = original_molar_volume(
        temperatures,
        pressures,
        compositions,
        "vapor",
    )
    torch.testing.assert_close(partial_fallback, expected, rtol=1.0e-10, atol=0.0)
    assert scalar_fallbacks == [320.0]


def test_multiparameter_batched_stable_volume_falls_back_only_failed_states(
    monkeypatch, ideal_volume_batch
):
    model, temperatures, pressures, compositions = ideal_volume_batch
    expected = model.gas_constant * temperatures / pressures

    def partial_phase_volume(
        temperature,
        pressure,
        composition,
        phase,
        *,
        return_convergence=False,
    ):
        del composition, phase
        volumes = model.gas_constant * temperature / pressure
        converged = torch.tensor([True, False], device=temperature.device)
        return (volumes, converged) if return_convergence else volumes

    monkeypatch.setattr(model, "_batched_phase_volume", partial_phase_volume)
    stable = model._batched_stable_volume(temperatures, pressures, compositions)
    torch.testing.assert_close(stable, expected, rtol=1.0e-10, atol=0.0)


def test_zero_pair_can_be_reloaded_and_fitted_in_both_ad_modes():
    model = gerg2008(("methane", "nitrogen", "helium"))
    t = torch.tensor(315.0, dtype=DTYPE)
    rho = t.new_tensor(1000.0)
    x = t.new_tensor([0.2, 0.3, 0.5])
    pair = (1, 2, 0)
    assert not bool(model.departure_n[1, 2].any())
    with torch.no_grad():
        model.departure_scale[1, 2] = 1.0
        model.departure_d[pair] = 1.0
    initial = model.alpha_residual(t, rho, x)
    direction = torch.zeros_like(model.departure_n)
    direction[pair] = 1.0
    # A row with n=0 still contributes to a directional derivative in n.
    expected = x[1] * x[2] * rho / model.reducing_functions(x)[1]
    with torch.autograd.forward_ad.dual_level():
        original = model.departure_n
        try:
            model.departure_n = torch.autograd.forward_ad.make_dual(original, direction)
            tangent = torch.autograd.forward_ad.unpack_dual(model.alpha_residual(t, rho, x)).tangent
            torch.testing.assert_close(tangent, expected, rtol=2e-14, atol=0)
        finally:
            model.departure_n = original
    model.departure_n.requires_grad_()
    gradient = torch.autograd.grad(model.alpha_residual(t, rho, x), model.departure_n)[0]
    torch.testing.assert_close(gradient[pair], expected, rtol=2e-14, atol=0)
    model.departure_n.requires_grad_(False)
    model.load_state_dict({**model.state_dict(), "departure_n": original + direction})
    torch.testing.assert_close(
        model.alpha_residual(t, rho, x) - initial, expected, rtol=2e-14, atol=0
    )


@pytest.mark.parametrize("factory", [gerg2008, eoscg2021])
def test_absent_species_recover_the_binary_limit_and_infinite_dilution_slope(factory):
    names = ("methane", "carbon_dioxide", "nitrogen", "hydrogen")
    model = factory(names)
    binary = factory(names[:2])
    x = torch.tensor([0.4, 0.6, 0.0, 0.0], dtype=DTYPE)
    t, v = x.new_tensor(320.0), x.new_tensor(1e-3)

    def pressure(feed):
        return model.pressure(t, v, feed)

    at_zero = pressure(x)
    torch.testing.assert_close(at_zero, binary.pressure(t, v, x[:2]), rtol=2e-14, atol=0)
    derivative = torch.func.grad(pressure)(x)
    assert bool(torch.isfinite(derivative).all())
    h = 1e-4
    direction = x.new_tensor([0.0, 0.0, 1.0, 0.0])
    one_sided = (
        -3 * at_zero + 4 * pressure(x + h * direction) - pressure(x + 2 * h * direction)
    ) / (2 * h)
    torch.testing.assert_close(derivative[2], one_sided, rtol=5e-8, atol=1e-6)


@pytest.mark.parametrize(
    ("constructor", "names"),
    [
        (gerg2008_hydrogen_2021, ("carbon_dioxide", "hydrogen")),
        (eoscg2021, ("carbon_dioxide", "water")),
    ],
)
def test_multiparameter_analytic_pressure_derivative_matches_autodiff(constructor, names):
    model = constructor(names)
    temperature = torch.tensor([310.0, 450.0], dtype=DTYPE)
    density = torch.tensor([500.0, 12_000.0], dtype=DTYPE)
    composition = torch.tensor([[0.8, 0.2], [0.3, 0.7]], dtype=DTYPE)
    autodiff_derivative = torch.func.grad(
        lambda current: model.alpha_residual(
            temperature,
            current,
            composition,
        ).sum()
    )(density)
    autodiff_pressure = (
        model.gas_constant * temperature * density * (1.0 + density * autodiff_derivative)
    )
    analytic_pressure = model.pressure(
        temperature,
        density.reciprocal(),
        composition,
    )
    torch.testing.assert_close(
        analytic_pressure,
        autodiff_pressure,
        rtol=3.0e-13,
        atol=2.0e-4,
    )


def test_complete_ideal_and_caloric_properties():
    gerg = gerg2008(("H2", "CH4"))
    temperature = torch.tensor(300.0, dtype=DTYPE)
    density = torch.tensor(1000.0, dtype=DTYPE)
    composition = torch.tensor([0.4, 0.6], dtype=DTYPE)
    # Kunz and Wagner (2012), Eqs. (9) and (12), Table A1 at 75 digits.
    alpha = gerg.alpha_ideal(temperature, density, composition)
    torch.testing.assert_close(
        alpha,
        torch.tensor(1.5303595322933637, dtype=DTYPE),
        rtol=2.0e-14,
        atol=1.0e-14,
    )
    # The old constant terms shift alpha by (R*/R) sum(x_i delta n_i1).
    old_minus_new = 0.4 * (13.796474934 - 13.796443393) + 0.6 * (19.597538587 - 19.597508817)
    torch.testing.assert_close(
        alpha + (8.314510 / 8.314472) * old_minus_new,
        torch.tensor(1.5303900108326565, dtype=DTYPE),
        rtol=2.0e-14,
        atol=1.0e-14,
    )
    torch.testing.assert_close(
        gerg.molar_heat_capacity_cv(temperature, density, composition),
        torch.tensor(24.830305964130297, dtype=DTYPE),
        rtol=2.0e-13,
        atol=1.0e-12,
    )

    eoscg = eoscg2021(("CO2",))
    x = torch.ones(1, dtype=DTYPE)
    temperature = torch.tensor(350.0, dtype=DTYPE)
    density = torch.tensor(1000.0, dtype=DTYPE)
    expected = {
        "alpha_ideal": -4.531744864885811,
        "molar_heat_capacity_cv": 32.64358740584746,
        "molar_heat_capacity_cp": 44.984101688619255,
        "speed_of_sound": 277.0841199245435,
    }
    for method, value in expected.items():
        torch.testing.assert_close(
            getattr(eoscg, method)(temperature, density, x),
            torch.tensor(value, dtype=DTYPE),
            rtol=3.0e-13,
            atol=1.0e-11,
        )
    helmholtz = eoscg.molar_helmholtz_energy(temperature, density, x)
    entropy = eoscg.molar_entropy(temperature, density, x)
    internal = eoscg.molar_internal_energy(temperature, density, x)
    enthalpy = eoscg.molar_enthalpy(temperature, density, x)
    gibbs = eoscg.molar_gibbs_energy(temperature, density, x)
    pressure = eoscg.pressure(temperature, density.reciprocal(), x)
    torch.testing.assert_close(internal, helmholtz + temperature * entropy)
    torch.testing.assert_close(enthalpy, internal + pressure / density)
    torch.testing.assert_close(gibbs, helmholtz + pressure / density)
    torch.testing.assert_close(
        eoscg.chemical_potentials(temperature, density.reciprocal(), x)[0],
        gibbs,
        rtol=2.0e-13,
        atol=1.0e-10,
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
    x = torch.tensor([0.4, 0.6], dtype=DTYPE)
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
    model = factory(names, trainable=True, dtype=DTYPE)
    amounts = torch.tensor([2.0, 3.0], dtype=DTYPE, requires_grad=True)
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
    x = torch.tensor([0.4, 0.6], dtype=DTYPE)
    energy = Mock(wraps=model.alpha_total)
    pressure = Mock(wraps=model.pressure)
    monkeypatch.setattr(model, "alpha_total", energy)
    monkeypatch.setattr(model, "pressure", pressure)
    assert model.speed_of_sound(x.new_tensor(300.0), x.new_tensor(1000.0), x) > 0
    energy.assert_called_once()
    pressure.assert_called_once()
