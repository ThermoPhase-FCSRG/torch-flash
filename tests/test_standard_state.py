"""Ideal-gas heat capacities and reference enthalpy and entropy."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from torch_flash import (
    ModelParameterSet,
    ideal_gas_polynomial,
    load_model_parameters,
)
from torch_flash.exceptions import ParameterDatabaseError
from torch_flash.standard_state import IdealGasPolynomial

DTYPE = torch.float64


def test_ideal_gas_polynomial_integrals_and_validation():
    coefficients = torch.tensor([[10.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    zeros = torch.zeros(1, dtype=torch.float64)
    model = IdealGasPolynomial(
        coefficients,
        zeros,
        zeros,
        reference_temperature=300.0,
        trainable=True,
    )
    temperature = torch.tensor(330.0, dtype=torch.float64)
    torch.testing.assert_close(model.heat_capacity(temperature), temperature.new_tensor([10.0]))
    torch.testing.assert_close(model.enthalpy(temperature), temperature.new_tensor([300.0]))
    torch.testing.assert_close(
        model.entropy(temperature),
        torch.tensor([10.0 * torch.log(torch.tensor(1.1, dtype=torch.float64))]),
    )
    torch.testing.assert_close(
        model.chemical_potential(temperature),
        model.enthalpy(temperature) - temperature * model.entropy(temperature),
    )
    assert isinstance(model.heat_capacity_coefficients, nn.Parameter)
    with pytest.raises(ValueError, match="nonempty matrix"):
        IdealGasPolynomial(torch.zeros((1, 0)), zeros, zeros)
    with pytest.raises(ValueError, match="one reference"):
        IdealGasPolynomial(torch.zeros((2, 4)), zeros, zeros)
    with pytest.raises(ValueError, match="positive"):
        IdealGasPolynomial(coefficients, zeros, zeros, reference_temperature=0.0)


def test_standard_state_database_and_custom_reference_values():
    assert load_model_parameters("poling").identifier == "standard-state.poling-2001"
    transport = load_model_parameters("pedersen-transport")
    assert transport.identifier == "transport.pedersen-2024"
    assert transport.model_kind == "transport"
    model = ideal_gas_polynomial(("co2",), "poling")
    torch.testing.assert_close(
        model.heat_capacity(torch.tensor(300.0, dtype=DTYPE)),
        torch.tensor([37.100429258368185], dtype=DTYPE),
        rtol=2.0e-8,
        atol=1.0e-8,
    )
    custom = ModelParameterSet(
        "standard.custom",
        "standard_state",
        "ideal-gas-cp-polynomial",
        "1",
        {
            "default_reference_temperature": 300.0,
            "components": {
                "water": {
                    "coefficients": [3.5, 1.0e-3],
                    "reference_enthalpy": 100.0,
                    "reference_entropy": 2.0,
                }
            },
        },
    )
    fitted = ideal_gas_polynomial(("water",), custom, trainable=True)
    assert fitted.reference_temperature == 300.0
    assert fitted.heat_capacity_coefficients.requires_grad
    torch.testing.assert_close(
        fitted.reference_enthalpy,
        torch.tensor([100.0], dtype=DTYPE),
    )
    with pytest.raises(ParameterDatabaseError, match="not 'standard_state'"):
        ideal_gas_polynomial(("water",), ModelParameterSet("test.kind", "cubic", "test", "1", {}))


def test_standard_state_payload_error_branches():
    with pytest.raises(ParameterDatabaseError, match="components mapping"):
        ideal_gas_polynomial(
            ("water",),
            ModelParameterSet("standard.empty", "standard_state", "ideal", "1", {}),
        )
    with pytest.raises(KeyError, match="no standard"):
        ideal_gas_polynomial(("methanol",), "poling")

    base = load_model_parameters("poling").as_dict()
    base["components"]["water"]["coefficients"] = []
    with pytest.raises(ParameterDatabaseError, match="must be numeric"):
        ideal_gas_polynomial(
            ("water",),
            ModelParameterSet("standard.bad-coeff", "standard_state", "ideal", "1", base),
        )
    base = load_model_parameters("poling").as_dict()
    base["components"]["water"]["reference_enthalpy"] = "bad"
    with pytest.raises(ParameterDatabaseError, match="reference properties"):
        ideal_gas_polynomial(
            ("water",),
            ModelParameterSet("standard.bad-ref", "standard_state", "ideal", "1", base),
        )
    base = load_model_parameters("poling").as_dict()
    base["components"]["water"]["coefficients"] = [1.0]
    with pytest.raises(ParameterDatabaseError, match="orders must match"):
        ideal_gas_polynomial(
            ("water", "methane"),
            ModelParameterSet("standard.orders", "standard_state", "ideal", "1", base),
        )
    base = load_model_parameters("poling").as_dict()
    base.pop("default_reference_temperature")
    with pytest.raises(ParameterDatabaseError, match="default_reference_temperature"):
        ideal_gas_polynomial(
            ("water",),
            ModelParameterSet("standard.no-temp", "standard_state", "ideal", "1", base),
        )
