from __future__ import annotations

import pytest
import torch

from torch_flash import (
    ComponentSet,
    brock_bird_surface_tension,
    component_set,
    lee_chien_interfacial_tension,
    parachor_from_molar_mass,
    published_lee_chien_b,
    published_parachors,
    riedel_parameter,
    weinaug_katz_interfacial_tension,
)
from torch_flash.exceptions import InvalidStateError

DTYPE = torch.float64


def test_brock_bird_riedel_and_parachor_values():
    alpha = riedel_parameter(
        torch.tensor(341.88, dtype=DTYPE),
        torch.tensor(507.6, dtype=DTYPE),
        torch.tensor(3.025e6, dtype=DTYPE),
    )
    assert float(alpha) == pytest.approx(7.266815581318145, rel=2.0e-14)
    tension = brock_bird_surface_tension(
        torch.tensor(300.0, dtype=DTYPE),
        torch.tensor(507.6, dtype=DTYPE),
        torch.tensor(3.025e6, dtype=DTYPE),
        torch.tensor(341.88, dtype=DTYPE),
    )
    assert float(tension) == pytest.approx(0.017643986859287919, rel=2.0e-14)
    assert float(parachor_from_molar_mass(torch.tensor(0.2, dtype=DTYPE))) == pytest.approx(527.3)


def test_surface_tension_parameter_tables_and_validation():
    like = torch.tensor(0.0, dtype=DTYPE)
    torch.testing.assert_close(
        published_parachors(("methane", "n_hexane"), like=like),
        torch.tensor([77.3, 271.0], dtype=DTYPE),
    )
    torch.testing.assert_close(
        published_lee_chien_b(("methane", "n_hexane"), like=like),
        torch.tensor([3.403, 3.726], dtype=DTYPE),
    )
    with pytest.raises(KeyError, match="no published parachor"):
        published_parachors(("water",), like=like)
    with pytest.raises(KeyError, match="no published Lee-Chien"):
        published_lee_chien_b(("water",), like=like)
    with pytest.raises(InvalidStateError, match="finite and positive"):
        parachor_from_molar_mass(torch.tensor(-1.0))
    with pytest.raises(InvalidStateError, match="0 < Tb < Tc"):
        riedel_parameter(torch.tensor(600.0), torch.tensor(500.0), torch.tensor(1.0e6))
    with pytest.raises(InvalidStateError, match="subcritical"):
        brock_bird_surface_tension(
            torch.tensor(510.0),
            torch.tensor(507.6),
            torch.tensor(3.025e6),
            torch.tensor(341.88),
        )
    with pytest.raises(InvalidStateError, match="negative surface tension"):
        brock_bird_surface_tension(
            torch.tensor(300.0),
            torch.tensor(500.0),
            torch.tensor(101_325.0),
            torch.tensor(350.0),
        )


def test_weinaug_katz_fixed_and_danesh_exponents_and_gradients():
    liquid_density = torch.tensor([8000.0, 7500.0], dtype=DTYPE, requires_grad=True)
    vapor_density = torch.tensor([500.0, 800.0], dtype=DTYPE)
    liquid = torch.tensor([[0.2, 0.8], [0.3, 0.7]], dtype=DTYPE)
    vapor = torch.tensor([[0.9, 0.1], [0.8, 0.2]], dtype=DTYPE)
    parachor = published_parachors(("methane", "n_butane"), like=liquid)
    fixed = weinaug_katz_interfacial_tension(
        liquid_density,
        vapor_density,
        liquid,
        vapor,
        parachor,
    )
    danesh = weinaug_katz_interfacial_tension(
        liquid_density,
        vapor_density,
        liquid,
        vapor,
        parachor,
        liquid_mass_density=torch.tensor([600.0, 550.0], dtype=DTYPE),
        vapor_mass_density=torch.tensor([40.0, 60.0], dtype=DTYPE),
        danesh_exponent=True,
    )
    torch.testing.assert_close(
        fixed.detach(),
        torch.tensor([0.0029108874800407502, 0.0014651970521238247], dtype=DTYPE),
        rtol=3.0e-14,
        atol=0.0,
    )
    assert (danesh < fixed).all()
    gradient = torch.autograd.grad((fixed + danesh).sum(), liquid_density)[0]
    assert torch.isfinite(gradient).all()


def test_weinaug_katz_validation_paths():
    composition = torch.tensor([0.5, 0.5])
    parachor = torch.tensor([77.3, 191.7])
    with pytest.raises(ValueError, match="same shape"):
        weinaug_katz_interfacial_tension(
            torch.tensor(8000.0),
            torch.tensor(500.0),
            composition,
            torch.tensor([[0.5, 0.5]]),
            parachor,
        )
    with pytest.raises(ValueError, match="one value"):
        weinaug_katz_interfacial_tension(
            torch.tensor(8000.0),
            torch.tensor(500.0),
            composition,
            composition,
            torch.tensor([77.3]),
        )
    with pytest.raises(InvalidStateError, match="rho_liquid"):
        weinaug_katz_interfacial_tension(
            torch.tensor(500.0),
            torch.tensor(8000.0),
            composition,
            composition,
            parachor,
        )
    with pytest.raises(ValueError, match="requires liquid"):
        weinaug_katz_interfacial_tension(
            torch.tensor(8000.0),
            torch.tensor(500.0),
            composition,
            composition,
            parachor,
            danesh_exponent=True,
        )
    with pytest.raises(InvalidStateError, match="rho_liquid"):
        weinaug_katz_interfacial_tension(
            torch.tensor(8000.0),
            torch.tensor(500.0),
            composition,
            composition,
            parachor,
            liquid_mass_density=torch.tensor(50.0),
            vapor_mass_density=torch.tensor(60.0),
            danesh_exponent=True,
        )


def test_lee_chien_values_and_validation_paths():
    names = ("methane", "n_butane")
    components = component_set(names, dtype=DTYPE)
    liquid = torch.tensor([[0.2, 0.8], [0.3, 0.7]], dtype=DTYPE)
    vapor = torch.tensor([[0.9, 0.1], [0.8, 0.2]], dtype=DTYPE)
    riedel = riedel_parameter(
        torch.tensor([111.66, 272.65], dtype=DTYPE),
        components.critical_temperature,
        components.critical_pressure,
    )
    b = published_lee_chien_b(names, like=liquid)
    result = lee_chien_interfacial_tension(
        torch.tensor([8000.0, 7500.0], dtype=DTYPE),
        torch.tensor([500.0, 800.0], dtype=DTYPE),
        liquid,
        vapor,
        components,
        riedel,
        b,
    )
    torch.testing.assert_close(
        result,
        torch.tensor([0.0026535248305568056, 0.001326063272785827], dtype=DTYPE),
        rtol=3.0e-14,
        atol=0.0,
    )

    with pytest.raises(ValueError, match="same shape"):
        lee_chien_interfacial_tension(
            torch.tensor(8000.0),
            torch.tensor(500.0),
            liquid[0],
            vapor,
            components,
            riedel,
            b,
        )
    with pytest.raises(ValueError, match="component set sizes"):
        lee_chien_interfacial_tension(
            torch.tensor(8000.0),
            torch.tensor(500.0),
            torch.tensor([1.0]),
            torch.tensor([1.0]),
            components,
            riedel,
            b,
        )
    with pytest.raises(ValueError, match="one value per component"):
        lee_chien_interfacial_tension(
            torch.tensor(8000.0),
            torch.tensor(500.0),
            liquid[0],
            vapor[0],
            components,
            torch.ones(1),
            b,
        )
    no_volumes = ComponentSet(
        components.names,
        components.critical_temperature,
        components.critical_pressure,
        components.acentric_factor,
        components.molar_mass,
    )
    with pytest.raises(ValueError, match="critical molar volumes"):
        lee_chien_interfacial_tension(
            torch.tensor(8000.0),
            torch.tensor(500.0),
            liquid[0],
            vapor[0],
            no_volumes,
            riedel,
            b,
        )
    with pytest.raises(ValueError, match="finite and B positive"):
        lee_chien_interfacial_tension(
            torch.tensor(8000.0),
            torch.tensor(500.0),
            liquid[0],
            vapor[0],
            components,
            riedel,
            torch.zeros_like(b),
        )
    with pytest.raises(InvalidStateError, match="rho_liquid"):
        lee_chien_interfacial_tension(
            torch.tensor(500.0),
            torch.tensor(8000.0),
            liquid[0],
            vapor[0],
            components,
            riedel,
            b,
        )
    with pytest.raises(InvalidStateError, match="non-finite"):
        lee_chien_interfacial_tension(
            torch.tensor(8000.0),
            torch.tensor(500.0),
            liquid[0],
            vapor[0],
            components,
            torch.zeros_like(riedel),
            b,
        )
