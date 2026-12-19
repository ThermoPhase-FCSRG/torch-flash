from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import torch_flash.transport.heavy_oil as heavy_oil_module
from torch_flash import (
    ComponentSet,
    component_set,
    evaluate_heavy_oil_corresponding_states_profile,
    fit_heavy_oil_csp_factors,
    heavy_oil_corresponding_states_viscosity,
    peng_robinson_1976,
    stabilized_heavy_oil_viscosity,
)
from torch_flash.exceptions import ConvergenceError, InvalidStateError

DTYPE = torch.float64


def test_stabilized_heavy_oil_branches_values_and_parameter_gradients():
    temperature = torch.tensor([350.0, 600.0], dtype=DTYPE)
    pressure = torch.tensor([101_325.0, 1.0e7], dtype=DTYPE)
    third = torch.tensor(1.0, dtype=DTYPE, requires_grad=True)
    fourth = torch.tensor(1.0, dtype=DTYPE, requires_grad=True)
    viscosity = stabilized_heavy_oil_viscosity(
        temperature,
        pressure,
        torch.tensor([0.30, 0.30], dtype=DTYPE),
        torch.tensor([0.36, 0.60], dtype=DTYPE),
        third_csp=third,
        fourth_csp=fourth,
    )
    torch.testing.assert_close(
        viscosity,
        torch.tensor(
            [0.012782700971863578, 23353.684177136885],
            dtype=DTYPE,
        ),
        rtol=3.0e-14,
        atol=0.0,
    )
    gradients = torch.autograd.grad(viscosity.sum(), (third, fourth))
    assert all(torch.isfinite(gradient) for gradient in gradients)


def test_stabilized_heavy_oil_validation_and_overflow():
    with pytest.raises(InvalidStateError, match="must be physical"):
        stabilized_heavy_oil_viscosity(
            torch.tensor(300.0),
            torch.tensor(1.0e5),
            torch.tensor(0.4),
            torch.tensor(0.3),
        )
    with pytest.raises(InvalidStateError, match="non-positive viscosity"):
        stabilized_heavy_oil_viscosity(
            torch.tensor(600.0, dtype=DTYPE),
            torch.tensor(1.0e300, dtype=DTYPE),
            torch.tensor(0.3, dtype=DTYPE),
            torch.tensor(0.6, dtype=DTYPE),
        )


def test_heavy_oil_blending_is_batched_and_differentiable():
    components = component_set(("n_decane",), dtype=DTYPE)
    temperature = torch.tensor([190.0, 300.0, 500.0], dtype=DTYPE)
    pressure = torch.full((3,), 1.0e6, dtype=DTYPE)
    composition = torch.ones((3, 1), dtype=DTYPE)
    third = torch.tensor(1.0, dtype=DTYPE, requires_grad=True)
    result = heavy_oil_corresponding_states_viscosity(
        temperature,
        pressure,
        composition,
        components,
        third_csp=third,
    )
    assert result.shape == (3,)
    assert torch.isfinite(result).all()
    assert (result > 0.0).all()
    gradient = torch.autograd.grad(result.sum(), third)[0]
    assert torch.isfinite(gradient)
    assert gradient != 0.0
    with pytest.raises(ValueError, match="component set sizes"):
        heavy_oil_corresponding_states_viscosity(
            temperature,
            pressure,
            torch.ones((3, 2), dtype=DTYPE),
            components,
        )


def test_phase_aware_heavy_oil_profile_and_joint_factor_fit(num_regression):
    methane = component_set(("methane",), dtype=DTYPE)
    components = ComponentSet(
        (*methane.names, "heavy_cut"),
        torch.cat((methane.critical_temperature, torch.tensor([1000.0], dtype=DTYPE))),
        torch.cat((methane.critical_pressure, torch.tensor([1.2e6], dtype=DTYPE))),
        torch.cat((methane.acentric_factor, torch.tensor([0.8], dtype=DTYPE))),
        torch.cat((methane.molar_mass, torch.tensor([0.8], dtype=DTYPE))),
    )
    model = peng_robinson_1976(components)
    temperature = torch.tensor([310.0, 310.0, 330.0, 330.0], dtype=DTYPE)
    pressure = torch.tensor([1.0e6, 8.0e6, 1.0e6, 8.0e6], dtype=DTYPE)
    feed = torch.tensor([0.2, 0.8], dtype=DTYPE)
    profile = evaluate_heavy_oil_corresponding_states_profile(
        model,
        temperature,
        pressure,
        feed,
        components,
    )
    assert bool(profile.converged.all())
    assert float(profile.residual_norm.max()) < 1.0e-10
    assert bool((profile.vapor_fraction[[0, 2]] > 0.0).all())
    assert bool((profile.vapor_fraction[[1, 3]] == 0.0).all())

    observations = heavy_oil_corresponding_states_viscosity(
        temperature,
        pressure,
        profile.liquid_composition,
        components,
        third_csp=1.3,
        fourth_csp=1.8,
    )
    calibration = fit_heavy_oil_csp_factors(
        temperature,
        pressure,
        profile.liquid_composition,
        components,
        observations,
        tolerance=1.0e-8,
    )
    assert float(calibration.third_csp) == pytest.approx(1.3, rel=2.0e-3)
    assert float(calibration.fourth_csp) == pytest.approx(1.8, rel=2.0e-3)
    assert calibration.fit.iterations <= 200
    assert calibration.sensitivity_rank == 2
    torch.testing.assert_close(calibration.prediction, observations, rtol=3.0e-4, atol=0.0)
    num_regression.check(
        {
            "bubble_pressure_Pa": profile.bubble_pressure.detach().numpy(),
            "vapor_fraction": profile.vapor_fraction.detach().numpy(),
            "predictive_viscosity_Pa_s": profile.viscosity.detach().numpy(),
            "calibrated_viscosity_Pa_s": calibration.prediction.detach().numpy(),
            "fitted_factors": torch.stack((calibration.third_csp, calibration.fourth_csp)).numpy(),
            "sensitivity_singular_values": calibration.sensitivity_singular_values.detach().numpy(),
        },
        basename="transport_phase_aware_heavy_oil_profile",
        default_tolerance={"rtol": 1.0e-5, "atol": 0.0},
    )


def test_phase_aware_heavy_oil_profile_and_fit_validate_inputs():
    components = component_set(("methane",), dtype=DTYPE)
    model = peng_robinson_1976(components)
    temperature = torch.tensor([300.0], dtype=DTYPE)
    pressure = torch.tensor([1.0e6], dtype=DTYPE)
    composition = torch.ones((1, 1), dtype=DTYPE)
    with pytest.raises(ValueError, match="one-dimensional"):
        evaluate_heavy_oil_corresponding_states_profile(
            model,
            temperature[0],
            pressure,
            composition[0],
            components,
        )
    with pytest.raises(InvalidStateError, match="positive"):
        evaluate_heavy_oil_corresponding_states_profile(
            model,
            temperature,
            -pressure,
            composition[0],
            components,
        )
    with pytest.raises(ValueError, match="feed composition"):
        evaluate_heavy_oil_corresponding_states_profile(
            model,
            temperature,
            pressure,
            torch.ones(2, dtype=DTYPE),
            components,
        )
    ethane_model = peng_robinson_1976(component_set(("ethane",), dtype=DTYPE))
    with pytest.raises(ValueError, match="component order"):
        evaluate_heavy_oil_corresponding_states_profile(
            ethane_model,
            temperature,
            pressure,
            composition[0],
            components,
        )
    with pytest.raises(ValueError, match="iteration controls"):
        evaluate_heavy_oil_corresponding_states_profile(
            model,
            temperature,
            pressure,
            composition[0],
            components,
            tolerance=0.0,
        )
    with pytest.raises(InvalidStateError, match="feed fractions"):
        evaluate_heavy_oil_corresponding_states_profile(
            model,
            temperature,
            pressure,
            torch.zeros(1, dtype=DTYPE),
            components,
        )
    with pytest.raises(ValueError, match="initial bubble pressure"):
        evaluate_heavy_oil_corresponding_states_profile(
            model,
            temperature,
            pressure,
            composition[0],
            components,
            initial_bubble_pressure=-1.0,
        )
    with pytest.raises(ValueError, match="initial bubble pressure"):
        evaluate_heavy_oil_corresponding_states_profile(
            model,
            temperature,
            pressure,
            composition[0],
            components,
            initial_bubble_pressure=torch.ones(2, dtype=DTYPE),
        )
    with pytest.raises(ValueError, match="shapes differ"):
        fit_heavy_oil_csp_factors(
            temperature,
            pressure,
            composition,
            components,
            torch.ones(2, dtype=DTYPE),
        )
    with pytest.raises(InvalidStateError, match="observed viscosities"):
        fit_heavy_oil_csp_factors(
            temperature,
            pressure,
            composition,
            components,
            torch.zeros(1, dtype=DTYPE),
        )
    with pytest.raises(ValueError, match="strictly inside"):
        fit_heavy_oil_csp_factors(
            temperature,
            pressure,
            composition,
            components,
            torch.ones(1, dtype=DTYPE),
            initial_factors=(0.1, 1.0),
        )


def test_phase_aware_heavy_oil_profile_boundary_failure_and_no_flash(monkeypatch):
    components = component_set(("methane",), dtype=DTYPE)
    model = peng_robinson_1976(components)
    temperature = torch.tensor([300.0], dtype=DTYPE)
    pressure = torch.tensor([3.0e6], dtype=DTYPE)
    feed = torch.ones(1, dtype=DTYPE)

    def boundary(converged):
        return SimpleNamespace(
            pressure=torch.tensor(2.0e6, dtype=DTYPE),
            converged=converged,
            residual_norm=torch.tensor(2.0e-4, dtype=DTYPE),
            k_values=torch.ones(1, dtype=DTYPE),
        )

    monkeypatch.setattr(
        heavy_oil_module,
        "saturation_point",
        lambda *args, **kwargs: boundary(True),
    )
    homogeneous = evaluate_heavy_oil_corresponding_states_profile(
        model,
        temperature,
        pressure,
        feed,
        components,
    )
    assert bool(homogeneous.converged.all())
    assert homogeneous.vapor_fraction.item() == 0.0
    torch.testing.assert_close(homogeneous.liquid_composition, feed.reshape(1, 1))

    monkeypatch.setattr(
        heavy_oil_module,
        "saturation_point",
        lambda *args, **kwargs: boundary(False),
    )
    failed = evaluate_heavy_oil_corresponding_states_profile(
        model,
        temperature,
        pressure,
        feed,
        components,
        raise_on_failure=False,
    )
    assert not bool(failed.converged.any())
    assert torch.isnan(failed.viscosity).all()
    torch.testing.assert_close(failed.residual_norm, torch.tensor([2.0e-4], dtype=DTYPE))
    with pytest.raises(ConvergenceError, match="state indices"):
        evaluate_heavy_oil_corresponding_states_profile(
            model,
            temperature,
            pressure,
            feed,
            components,
        )
