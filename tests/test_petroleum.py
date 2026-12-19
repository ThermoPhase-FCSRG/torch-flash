"""Petroleum binary interaction parameters and database selection."""

from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from torch_flash import (
    ComponentSet,
    ModelParameterSet,
    binary_interaction,
    component_set,
    load_model_parameters,
    pedersen_binary_interaction,
    whitson_binary_interaction,
)
from torch_flash.exceptions import ParameterDatabaseError


def test_whitson_and_pedersen_binary_interaction_tables():
    components = component_set(("nitrogen", "co2", "h2s", "methane", "n_decane"))
    whitson_pr = whitson_binary_interaction(components, "PR")
    whitson_srk = whitson_binary_interaction(components, "SRK")
    pedersen_pr = pedersen_binary_interaction(components, "PR")
    pedersen_srk = pedersen_binary_interaction(components, "SRK")

    assert whitson_pr[0, 2] == pytest.approx(0.130)
    assert whitson_srk[1, 3] == pytest.approx(0.120)
    assert pedersen_pr[0, 1] == pytest.approx(0.0170)
    assert pedersen_pr[1, 4] == pytest.approx(0.0100)
    assert pedersen_srk[0, 1] == pytest.approx(-0.0315)
    assert torch.equal(torch.diagonal(whitson_pr), torch.zeros(5, dtype=torch.float64))
    torch.testing.assert_close(pedersen_pr, pedersen_pr.mT)


def test_pedersen_binary_interaction_accepts_explicit_characterized_cuts():
    light = component_set(("nitrogen", "carbon_dioxide", "methane"))
    components = ComponentSet(
        (*light.names, "C7-C20"),
        torch.cat((light.critical_temperature, torch.tensor([700.0]))),
        torch.cat((light.critical_pressure, torch.tensor([1.5e6]))),
        torch.cat((light.acentric_factor, torch.tensor([0.8]))),
        torch.cat((light.molar_mass, torch.tensor([0.25]))),
    )
    matrix = pedersen_binary_interaction(
        components,
        "PR",
        aggregate_hydrocarbons=("C7-C20",),
    )
    assert matrix[0, 3] == pytest.approx(0.0800)
    assert matrix[1, 3] == pytest.approx(0.0100)
    assert matrix[2, 3] == 0.0
    with pytest.raises(KeyError, match="absent"):
        pedersen_binary_interaction(
            components,
            aggregate_hydrocarbons=("missing",),
        )
    with pytest.raises(ValueError, match="nonhydrocarbons"):
        pedersen_binary_interaction(
            components,
            aggregate_hydrocarbons=("nitrogen",),
        )
    with pytest.raises(ValueError, match="not a string"):
        pedersen_binary_interaction(
            components,
            aggregate_hydrocarbons="C7-C20",
        )
    with pytest.raises(ValueError, match="only strings"):
        pedersen_binary_interaction(
            components,
            aggregate_hydrocarbons=("C7-C20", 7),
        )


@pytest.mark.parametrize("function", [whitson_binary_interaction, pedersen_binary_interaction])
def test_petroleum_binary_interaction_validation(function):
    with pytest.raises(ValueError, match=r"PR.*SRK"):
        function(component_set(("methane",)), "CPA")
    with pytest.raises(KeyError, match="no parameters"):
        function(component_set(("hydrogen", "methane")))


def test_binary_interaction_generic_database_factory():
    components = component_set(("nitrogen", "co2", "methane", "n_decane"))
    matrix = binary_interaction(components, "whitson-bip", "PR")
    assert matrix[0, 2] == pytest.approx(0.025)
    assert matrix[1, 3] == pytest.approx(0.115)
    torch.testing.assert_close(matrix, matrix.mT)
    with pytest.raises(ParameterDatabaseError, match="not 'binary_interaction'"):
        binary_interaction(components, ModelParameterSet("test.kind", "cubic", "test", "1", {}))


def _binary_parameter_set(data, identifier="binary.custom"):
    return ModelParameterSet(
        identifier,
        "binary_interaction",
        "petroleum-cubic-kij",
        "1",
        data,
    )


def test_binary_interaction_payload_error_branches():
    components = component_set(("nitrogen", "carbon_dioxide", "methane"))
    base = load_model_parameters("whitson-bip").as_dict()
    cases = []
    invalid_hydrocarbons = deepcopy(base)
    invalid_hydrocarbons["hydrocarbons"] = "methane"
    cases.append((invalid_hydrocarbons, "string list"))
    invalid_names = deepcopy(base)
    invalid_names["hydrocarbons"] = [1]
    cases.append((invalid_names, "string list"))
    invalid_aggregate = deepcopy(base)
    invalid_aggregate["aggregate_from"] = "unknown"
    cases.append((invalid_aggregate, "aggregate_from"))
    invalid_eos = deepcopy(base)
    invalid_eos["eos"] = []
    cases.append((invalid_eos, "eos mapping"))
    missing_table = deepcopy(base)
    missing_table["eos"].pop("PR")
    cases.append((missing_table, "no PR table"))
    incomplete = deepcopy(base)
    incomplete["eos"]["PR"].pop("hydrocarbon_rows")
    cases.append((incomplete, "incomplete"))
    for index, (data, match) in enumerate(cases):
        with pytest.raises(ParameterDatabaseError, match=match):
            binary_interaction(
                components,
                _binary_parameter_set(data, f"binary.case-{index}"),
            )

    missing_pair = deepcopy(base)
    missing_pair["eos"]["PR"]["nonhydrocarbon_pairs"].clear()
    with pytest.raises(ParameterDatabaseError, match="lacks pair"):
        binary_interaction(
            component_set(("nitrogen", "carbon_dioxide")),
            _binary_parameter_set(missing_pair, "binary.no-pair"),
        )
    missing_row = deepcopy(base)
    missing_row["eos"]["PR"]["hydrocarbon_rows"].pop("nitrogen")
    with pytest.raises(ParameterDatabaseError, match="lacks row"):
        binary_interaction(
            component_set(("nitrogen", "methane")),
            _binary_parameter_set(missing_row, "binary.no-row"),
        )
    bad_value = deepcopy(base)
    bad_value["eos"]["PR"]["hydrocarbon_rows"]["nitrogen"][0] = "bad"
    with pytest.raises(ParameterDatabaseError, match="must be numeric"):
        binary_interaction(
            component_set(("nitrogen", "methane")),
            _binary_parameter_set(bad_value, "binary.bad-value"),
        )
