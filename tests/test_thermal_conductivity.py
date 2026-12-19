from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch

import torch_flash.transport.thermal_conductivity as thermal_module
from torch_flash import (
    component_set,
    corresponding_states_thermal_conductivity,
    methane_critical_thermal_conductivity_enhancement,
    methane_thermal_conductivity,
    poling_ideal_gas,
)
from torch_flash.exceptions import InvalidStateError

DTYPE = torch.float64


def test_methane_thermal_conductivity_primary_coefficient_and_critical_term():
    temperature = torch.tensor([80.0, 300.0], dtype=DTYPE)
    density = torch.tensor([20.0, 0.0], dtype=DTYPE)
    background = methane_thermal_conductivity(
        temperature,
        density,
        include_critical_enhancement=False,
    )
    assert torch.isfinite(background).all()
    assert background.dtype == DTYPE
    assert float(background[1]) == pytest.approx(0.034689404044635011, rel=2.0e-14)

    near_critical_temperature = torch.tensor(190.0, dtype=DTYPE, requires_grad=True)
    enhancement = methane_critical_thermal_conductivity_enhancement(
        near_critical_temperature,
        torch.tensor(10.0, dtype=DTYPE),
    )
    assert float(enhancement.detach()) == pytest.approx(0.45976107131980365, rel=3.0e-13)
    gradient = torch.autograd.grad(enhancement, near_critical_temperature)[0]
    assert torch.isfinite(gradient)

    mixed_density = methane_thermal_conductivity(
        torch.tensor([300.0, 300.0], dtype=DTYPE),
        torch.tensor([0.0, 1.0], dtype=DTYPE),
    )
    assert mixed_density[1] > mixed_density[0]
    torch.testing.assert_close(mixed_density[0], background[1], rtol=0.0, atol=0.0)


def test_methane_thermal_conductivity_validation_paths():
    with pytest.raises(InvalidStateError, match="positive T"):
        methane_thermal_conductivity(torch.tensor(0.0), torch.tensor(1.0))
    with pytest.raises(InvalidStateError, match="positive finite state"):
        methane_critical_thermal_conductivity_enhancement(
            torch.tensor(190.0),
            torch.tensor(0.0),
        )
    with pytest.raises(InvalidStateError, match="non-positive isothermal"):
        methane_critical_thermal_conductivity_enhancement(
            torch.tensor(150.0, dtype=DTYPE),
            torch.tensor(5.0, dtype=DTYPE),
        )


def test_co2_methane_thermal_conductivity_against_pedersen_table_10_17():
    temperature = torch.tensor(
        [267.12, 246.77, 266.93, 228.32, 246.75, 253.94],
        dtype=DTYPE,
        requires_grad=True,
    )
    pressure = 1.0e5 * torch.tensor(
        [17.91, 11.12, 12.14, 2.64, 2.86, 2.95],
        dtype=DTYPE,
    )
    composition = torch.tensor([0.4939, 0.5061], dtype=DTYPE).expand(6, -1)
    components = component_set(("carbon_dioxide", "methane"), dtype=DTYPE)
    conductivity = corresponding_states_thermal_conductivity(
        temperature,
        pressure,
        composition,
        components,
        poling_ideal_gas(["carbon_dioxide", "methane"], dtype=DTYPE),
        poling_ideal_gas(["methane"], dtype=DTYPE),
    )
    torch.testing.assert_close(
        1000.0 * conductivity.detach(),
        torch.tensor(
            [
                24.043617174795013,
                21.71496495501753,
                23.326168796568908,
                19.04220978244893,
                20.507558764459755,
                21.08221214621377,
            ],
            dtype=DTYPE,
        ),
        rtol=4.0e-9,
        atol=2.0e-8,
    )
    measured = torch.tensor(
        [24.45, 21.77, 23.39, 19.14, 20.65, 21.68],
        dtype=DTYPE,
    )
    mean_absolute_percentage_error = torch.mean(
        torch.abs(1000.0 * conductivity.detach() - measured) / measured
    )
    assert float(mean_absolute_percentage_error) < 0.012
    gradient = torch.autograd.grad(conductivity.sum(), temperature)[0]
    assert torch.isfinite(gradient).all()


def test_mixture_thermal_conductivity_validation_paths(monkeypatch):
    components = component_set(("carbon_dioxide", "methane"), dtype=DTYPE)
    composition = torch.tensor([0.4939, 0.5061], dtype=DTYPE)
    ideal = poling_ideal_gas(["carbon_dioxide", "methane"], dtype=DTYPE)
    methane_ideal = poling_ideal_gas(["methane"], dtype=DTYPE)
    with pytest.raises(ValueError, match="component set sizes"):
        corresponding_states_thermal_conductivity(
            torch.tensor(250.0, dtype=DTYPE),
            torch.tensor(1.0e5, dtype=DTYPE),
            torch.tensor([1.0], dtype=DTYPE),
            components,
            ideal,
            methane_ideal,
        )

    bad_ideal = Mock()
    bad_ideal.heat_capacity.return_value = torch.tensor([30.0], dtype=DTYPE)
    with pytest.raises(ValueError, match="one value per component"):
        corresponding_states_thermal_conductivity(
            torch.tensor(250.0, dtype=DTYPE),
            torch.tensor(1.0e5, dtype=DTYPE),
            composition,
            components,
            bad_ideal,
            methane_ideal,
        )

    bad_methane = Mock()
    bad_methane.heat_capacity.return_value = torch.tensor([30.0, 31.0], dtype=DTYPE)
    with pytest.raises(ValueError, match="one component value"):
        corresponding_states_thermal_conductivity(
            torch.tensor(250.0, dtype=DTYPE),
            torch.tensor(1.0e5, dtype=DTYPE),
            composition,
            components,
            ideal,
            bad_methane,
        )

    monkeypatch.setattr(
        thermal_module,
        "methane_bwr_density",
        lambda temperature, pressure, phase="vapor": torch.ones_like(temperature),
    )
    monkeypatch.setattr(
        thermal_module,
        "methane_thermal_conductivity",
        lambda temperature, density, include_critical_enhancement=False: (
            -torch.ones_like(temperature)
        ),
    )
    monkeypatch.setattr(
        thermal_module,
        "corresponding_states_viscosity",
        lambda *args, **kwargs: torch.ones_like(args[0]),
    )
    monkeypatch.setattr(
        thermal_module,
        "methane_viscosity",
        lambda temperature, density: torch.ones_like(temperature),
    )
    monkeypatch.setattr(
        thermal_module,
        "_internal_energy_conductivity",
        lambda viscosity, heat_capacity, mass, density: torch.zeros_like(viscosity),
    )
    with pytest.raises(InvalidStateError, match="non-positive conductivity"):
        corresponding_states_thermal_conductivity(
            torch.tensor(250.0, dtype=DTYPE),
            torch.tensor(1.0e5, dtype=DTYPE),
            composition,
            components,
            ideal,
            methane_ideal,
        )


def test_methane_thermal_conductivity_regression(num_regression):
    methane_temperature = torch.tensor([150.0, 190.0, 250.0, 300.0], dtype=DTYPE)
    methane_density = torch.tensor([20.0, 10.0, 2.0, 0.0], dtype=DTYPE)
    background = methane_thermal_conductivity(
        methane_temperature,
        methane_density,
        include_critical_enhancement=False,
    )
    complete = methane_thermal_conductivity(
        methane_temperature,
        methane_density,
    )
    num_regression.check(
        {
            "temperature_K": methane_temperature.numpy(),
            "density_mol_L": methane_density.numpy(),
            "background_W_m_K": background.detach().numpy(),
            "complete_W_m_K": complete.detach().numpy(),
        },
        basename="transport_methane_conductivity_outputs",
        default_tolerance={"rtol": 1.0e-5, "atol": 0.0},
    )
