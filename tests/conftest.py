"""Shared thermodynamic test data and per-test model fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from torch_flash import (
    ChemicalState,
    ComponentSet,
    binary_bubble_point,
    component_set,
    load_model_parameters,
    peng_robinson_1978,
    soave_redlich_kwong,
    solve_binary_three_phase_invariant,
)
from torch_flash.activity import HuronVidalNRTL
from torch_flash.constants import R
from torch_flash.eos.cubic import SRK
from torch_flash.mixing import HuronVidalMixing


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--require-whitson",
        action="store_true",
        help="Fail if the Whitson contest corpus is unavailable.",
    )


@pytest.fixture(scope="session")
def not_cleared_data() -> Path:
    """Return local research inputs, skipping consumers in public checkouts."""
    directory = Path(__file__).parent / "data" / "not-cleared"
    if not directory.is_dir():
        pytest.skip("not-cleared research data are not present in this checkout")
    return directory


@pytest.fixture(scope="session")
def yan_cpa_parameters():
    """Share the immutable Yan document. Each mutation starts from a fresh as_dict()."""
    return load_model_parameters("cpa-yan-2009")


@pytest.fixture
def binary_components():
    return component_set(("methane", "n_butane"))


@pytest.fixture
def binary_model(binary_components):
    return peng_robinson_1978(binary_components)


@pytest.fixture
def two_phase_state():
    return ChemicalState(
        torch.tensor(270.0, dtype=torch.float64),
        torch.tensor(3.0e6, dtype=torch.float64),
        torch.tensor([0.5, 0.5], dtype=torch.float64),
    )


@pytest.fixture(scope="session")
def binary_bubble_270_k():
    """Read-only reference for the equimolar PR78 methane/n-butane tests."""
    model = peng_robinson_1978(component_set(("methane", "n_butane")))
    temperature = torch.tensor(270.0, dtype=torch.float64)
    point = binary_bubble_point(model, temperature, temperature.new_tensor([0.5, 0.5]))
    assert point.converged
    return point


def _srk_methane_co2():
    components = ComponentSet(
        ("methane", "carbon_dioxide"),
        torch.tensor([190.6, 304.2], dtype=torch.float64),
        101325.0 * torch.tensor([45.4, 72.9], dtype=torch.float64),
        torch.tensor([0.008, 0.228], dtype=torch.float64),
        torch.tensor([0.01604, 0.04401], dtype=torch.float64),
        torch.tensor([9.93e-5, 9.40e-5], dtype=torch.float64),
    )
    interaction = torch.tensor(
        [[0.0, 0.12], [0.12, 0.0]],
        dtype=torch.float64,
    )
    return soave_redlich_kwong(components, kij=interaction)


@pytest.fixture
def srk_methane_co2():
    """Use a fresh model so method overrides never leak between tests."""
    return _srk_methane_co2()


@pytest.fixture(scope="session")
def srk_invariant_180_k():
    """Read-only three-phase invariant shared by the SRK grid and flash tests."""
    return solve_binary_three_phase_invariant(
        _srk_methane_co2(),
        torch.tensor(180.0, dtype=torch.float64),
        torch.tensor(2.73e6, dtype=torch.float64),
        torch.tensor(
            [[0.199, 0.801], [0.781, 0.219], [0.958, 0.042]],
            dtype=torch.float64,
        ),
    )


class _IdealGasModel:
    def log_fugacity_coefficients(self, temperature, pressure, composition, phase="stable"):
        return torch.zeros_like(composition)

    def select_z(self, temperature, pressure, composition, phase="stable"):
        return temperature.new_tensor(1.0)

    def molar_volume(self, temperature, pressure, composition, phase="stable"):
        return R * temperature / pressure


class _FixedKModel(_IdealGasModel):
    names = ("a", "b")
    critical_temperature = torch.tensor([200.0, 400.0], dtype=torch.float64)
    critical_pressure = torch.tensor([5.0e6, 4.0e6], dtype=torch.float64)
    acentric_factor = torch.tensor([0.1, 0.2], dtype=torch.float64)
    log_k = torch.log(torch.tensor([2.0, 0.5], dtype=torch.float64))

    def log_fugacity_coefficients(self, temperature, pressure, composition, phase="stable"):
        return self.log_k if phase == "liquid" else torch.zeros_like(composition)


@pytest.fixture
def ideal_gas_model():
    return _IdealGasModel()


@pytest.fixture
def fixed_k_model():
    return _FixedKModel()


@pytest.fixture
def pedersen_propane_water_hv():
    components = component_set(("water", "propane"))
    covolumes = SRK.omega_b * R * components.critical_temperature / components.critical_pressure
    activity = HuronVidalNRTL(
        energy_over_r=torch.tensor(
            [[0.0, -2026.0], [6065.0, 0.0]],
            dtype=torch.float64,
        ),
        temperature_coefficient=torch.tensor(
            [[0.0, -3.82], [-3.92, 0.0]],
            dtype=torch.float64,
        ),
        nonrandomness=torch.tensor(
            [[0.0, 0.05], [0.05, 0.0]],
            dtype=torch.float64,
        ),
        covolumes=covolumes,
    )
    mixing = HuronVidalMixing(
        activity,
        delta1=SRK.delta1,
        delta2=SRK.delta2,
    )
    return soave_redlich_kwong(components, mixing=mixing)
