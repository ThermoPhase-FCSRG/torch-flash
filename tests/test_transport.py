"""Cross-model transport regression banks, SI units and shared temperature derivatives."""

from __future__ import annotations

import pytest
import torch

from torch_flash import (
    available_parameter_sets,
    component_set,
    hayduk_minhas_n_paraffin_diffusion_coefficient,
    kinematic_viscosity,
    lee_chien_interfacial_tension,
    lee_gas_viscosity,
    load_model_parameters,
    published_lee_chien_b,
    published_parachors,
    riedel_parameter,
    weinaug_katz_interfacial_tension,
)
from torch_flash.exceptions import InvalidStateError

DTYPE = torch.float64


def test_transport_parameter_document_is_registered():
    assert "transport.pedersen-2024" in available_parameter_sets(model_kind="transport")
    parameters = load_model_parameters("transport.pedersen-2024")
    assert parameters.model_kind == "transport"
    assert parameters.parameters["diffusion"]["temperature_exponent"] == pytest.approx(1.47)
    assert parameters.parameters["diffusion"]["volume_exponent"] == pytest.approx(0.71)
    assert parameters.references[1]["doi"] == "10.1016/0011-2275(75)90010-7"


def test_interfacial_tension_and_diffusion_regression(num_regression):
    liquid = torch.tensor(
        [[0.2, 0.8], [0.3, 0.7], [0.4, 0.6]],
        dtype=DTYPE,
    )
    vapor = torch.tensor(
        [[0.9, 0.1], [0.8, 0.2], [0.7, 0.3]],
        dtype=DTYPE,
    )
    phase_components = component_set(("methane", "n_butane"), dtype=DTYPE)
    parachor = published_parachors(phase_components.names, like=liquid)
    riedel = riedel_parameter(
        torch.tensor([111.66, 272.65], dtype=DTYPE),
        phase_components.critical_temperature,
        phase_components.critical_pressure,
    )
    b = published_lee_chien_b(phase_components.names, like=liquid)
    liquid_density = torch.tensor([8000.0, 7500.0, 7000.0], dtype=DTYPE)
    vapor_density = torch.tensor([500.0, 800.0, 1000.0], dtype=DTYPE)
    num_regression.check(
        {
            "weinaug_katz_N_m": weinaug_katz_interfacial_tension(
                liquid_density,
                vapor_density,
                liquid,
                vapor,
                parachor,
            )
            .detach()
            .numpy(),
            "lee_chien_N_m": lee_chien_interfacial_tension(
                liquid_density,
                vapor_density,
                liquid,
                vapor,
                phase_components,
                riedel,
                b,
            )
            .detach()
            .numpy(),
            "diffusion_m2_s": hayduk_minhas_n_paraffin_diffusion_coefficient(
                torch.tensor([280.0, 320.0, 360.0], dtype=DTYPE),
                torch.tensor([2.0e-3, 1.0e-3, 5.0e-4], dtype=DTYPE),
                torch.tensor([2.0e-4, 3.0e-4, 4.0e-4], dtype=DTYPE),
            )
            .detach()
            .numpy(),
        },
        basename="transport_interfacial_diffusion_outputs",
        default_tolerance={"rtol": 1.0e-5, "atol": 0.0},
    )


def test_kinematic_lee_gas_and_diffusion_si_values_and_autodiff():
    viscosity = torch.tensor([1.0e-3, 2.0e-3], dtype=DTYPE)
    density = torch.tensor([1000.0, 800.0], dtype=DTYPE)
    torch.testing.assert_close(
        kinematic_viscosity(viscosity, density),
        torch.tensor([1.0e-6, 2.5e-6], dtype=DTYPE),
        rtol=0.0,
        atol=0.0,
    )

    temperature = torch.tensor([300.0, 373.15], dtype=DTYPE, requires_grad=True)
    gas = lee_gas_viscosity(
        temperature,
        torch.tensor([0.0, 100.0], dtype=DTYPE),
        torch.tensor([0.018, 0.020], dtype=DTYPE),
    )
    torch.testing.assert_close(
        gas,
        torch.tensor(
            [1.1225758805417914e-5, 1.690271635191726e-5],
            dtype=DTYPE,
        ),
        rtol=2.0e-14,
        atol=0.0,
    )

    diffusion = hayduk_minhas_n_paraffin_diffusion_coefficient(
        temperature,
        torch.tensor([1.0e-3, 2.0e-3], dtype=DTYPE),
        torch.tensor([1.2e-4, 1.5e-4], dtype=DTYPE),
    )
    torch.testing.assert_close(
        diffusion,
        torch.tensor(
            [1.9453654600442582e-9, 1.3862795788270774e-9],
            dtype=DTYPE,
        ),
        rtol=2.0e-14,
        atol=0.0,
    )
    gradient = torch.autograd.grad((gas + diffusion).sum(), temperature)[0]
    assert torch.isfinite(gradient).all()
    assert gas.dtype == DTYPE


@pytest.mark.parametrize(
    ("operation", "arguments", "match"),
    [
        (
            kinematic_viscosity,
            (torch.tensor(-1.0), torch.tensor(1000.0)),
            "non-negative",
        ),
        (
            lee_gas_viscosity,
            (torch.tensor(300.0), torch.tensor(-1.0), torch.tensor(0.02)),
            "gas density",
        ),
        (
            hayduk_minhas_n_paraffin_diffusion_coefficient,
            (torch.tensor(300.0), torch.tensor(0.0), torch.tensor(1.0e-3)),
            "positive finite",
        ),
    ],
)
def test_simple_transport_models_reject_nonphysical_inputs(operation, arguments, match):
    with pytest.raises(InvalidStateError, match=match):
        operation(*arguments)
