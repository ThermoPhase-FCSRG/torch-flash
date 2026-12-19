"""Component lookup, aliases, tensor conversion and component database validation."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from torch_flash import (
    Component,
    ComponentDatabase,
    canonical_component_name,
    component,
    component_set,
    load_component_database,
)
from torch_flash.components import ComponentSet, clear_component_caches
from torch_flash.exceptions import ParameterDatabaseError

DTYPE = torch.float64


def test_component_alias_lookup_and_set_conversion():
    methane = component(" CH4 ")
    assert methane.name == "methane"
    assert component("n-butane").name == "n_butane"
    components = component_set(("C1", "co2"), dtype=torch.float32)
    assert components.names == ("methane", "carbon_dioxide")
    assert components.ncomponents == 2
    converted = components.to(dtype=torch.float64, device="cpu")
    assert converted.critical_temperature.dtype == torch.float64
    assert converted.molar_mass.device.type == "cpu"
    assert converted.critical_volume is not None
    assert converted.critical_volume.dtype == torch.float64
    assert component("methane").critical_volume == pytest.approx(9.93e-5)
    assert isinstance(converted, ComponentSet)

    without_volume = ComponentSet(
        ("test",),
        torch.ones(1),
        torch.ones(1),
        torch.zeros(1),
        torch.ones(1),
    ).to(dtype=torch.float64)
    assert without_volume.critical_volume is None


def test_component_errors():
    with pytest.raises(KeyError, match="unknown component"):
        component("unobtainium")
    with pytest.raises(ValueError, match="at least one"):
        component_set(())


def _component_document(**updates):
    document = {
        "format": "torch-flash-component-database",
        "schema_version": 1,
        "id": "components.test",
        "revision": "1",
        "description": "test",
        "unit_system": "SI",
        "units": {
            "critical_temperature": "K",
            "critical_pressure": "Pa",
            "acentric_factor": "dimensionless",
            "molar_mass": "kg mol^-1",
            "critical_volume": "m^3 mol^-1",
            "critical_density": "mol m^-3",
        },
        "references": [{"citation": "test reference"}],
        "components": {
            "test_fluid": {
                "aliases": ["tf"],
                "critical_temperature": 400.0,
                "critical_pressure": 5.0e6,
                "acentric_factor": 0.2,
                "molar_mass": 0.05,
                "critical_volume": 2.0e-4,
                "critical_density": 5000.0,
            }
        },
    }
    document.update(updates)
    return document


def _write_yaml(path: Path, document) -> Path:
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return path


def _component_units():
    return _component_document()["units"]


def test_default_and_custom_component_databases(tmp_path):
    database = load_component_database()
    assert database is load_component_database("default")
    assert database.identifier == "components.default"
    assert database.units["critical_pressure"] == "Pa"
    assert canonical_component_name(" CO2 ") == "carbon_dioxide"
    assert canonical_component_name("unknown-fluid", strict=False) == "unknown_fluid"
    with pytest.raises(KeyError, match="unknown component"):
        canonical_component_name("unknown-fluid")

    ammonia = component("NH3")
    assert ammonia.name == "ammonia"
    assert ammonia.acentric_factor is None
    with pytest.raises(ParameterDatabaseError, match="acentric"):
        component_set(("ammonia",))

    path = _write_yaml(tmp_path / "components.yaml", _component_document())
    custom = load_component_database(path)
    assert custom is load_component_database(str(path))
    assert custom.lookup("TF").name == "test_fluid"
    components = component_set(("tf",), database=custom)
    assert components.names == ("test_fluid",)
    torch.testing.assert_close(
        components.critical_density,
        torch.tensor([5000.0], dtype=DTYPE),
    )
    moved = components.to(dtype=torch.float32)
    assert moved.critical_volume is not None
    assert moved.critical_volume.dtype == torch.float32
    assert moved.critical_density is not None
    assert moved.critical_density.dtype == torch.float32
    clear_component_caches()
    assert load_component_database(path) is not custom


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (lambda doc: doc.update(format="wrong"), "component database"),
        (lambda doc: doc.update(schema_version=2), "schema_version"),
        (lambda doc: doc.update(unit_system="field"), "unit_system"),
        (lambda doc: doc.update(units=[]), "units"),
        (
            lambda doc: doc["units"].update(critical_pressure="bar"),
            "critical_pressure",
        ),
        (lambda doc: doc.update(components=[]), "components"),
        (lambda doc: doc.update(references=["bad"]), "references"),
        (lambda doc: doc.update(id=3), "id and revision"),
    ],
)
def test_component_database_document_validation(tmp_path, mutator, match):
    document = _component_document()
    mutator(document)
    path = _write_yaml(tmp_path / "invalid-components.yaml", document)
    with pytest.raises(ParameterDatabaseError, match=match):
        load_component_database(path)


def test_component_database_record_validation(tmp_path):
    cases = []
    noncanonical = _component_document()
    noncanonical["components"] = {"Test Fluid": noncanonical["components"]["test_fluid"]}
    cases.append((noncanonical, "not canonical"))
    duplicate = _component_document()
    duplicate["components"]["second"] = {
        **duplicate["components"]["test_fluid"],
        "aliases": ["tf"],
    }
    cases.append((duplicate, "duplicate"))
    bad_alias = _component_document()
    bad_alias["components"]["test_fluid"]["aliases"] = "tf"
    cases.append((bad_alias, "aliases"))
    bad_numeric = _component_document()
    bad_numeric["components"]["test_fluid"]["critical_pressure"] = "5 MPa"
    cases.append((bad_numeric, "numeric"))
    nonpositive = _component_document()
    nonpositive["components"]["test_fluid"]["molar_mass"] = 0.0
    cases.append((nonpositive, "positive"))
    for index, (document, match) in enumerate(cases):
        path = _write_yaml(tmp_path / f"record-{index}.yaml", document)
        with pytest.raises(ParameterDatabaseError, match=match):
            load_component_database(path)


def test_explicit_component_database_validation_and_api():
    record = Component(
        "test_fluid",
        400.0,
        5.0e6,
        0.2,
        0.05,
        2.0e-4,
        ("tf",),
        5000.0,
    )
    database = ComponentDatabase(
        "components.api",
        "1",
        (record,),
        _component_units(),
    )
    assert load_component_database(database) is database
    assert component_set(("tf",), database=database).names == ("test_fluid",)

    cases = [
        ({"identifier": ""}, "id and revision"),
        ({"components": ()}, "at least one"),
        ({"units": {}}, "unit"),
        (
            {"components": (Component("Test Fluid", 400.0, 5.0e6, 0.2, 0.05),)},
            "canonical",
        ),
        (
            {
                "components": (
                    record,
                    Component("second", 410.0, 5.1e6, 0.1, 0.06, aliases=("tf",)),
                )
            },
            "duplicate",
        ),
        (
            {"components": (Component("bad", 0.0, 5.0e6, 0.1, 0.05),)},
            "finite positive",
        ),
        (
            {"components": (Component("bad", 400.0, 5.0e6, 0.1, 0.05, -1.0),)},
            "volume/density",
        ),
        (
            {"components": (Component("bad", 400.0, 5.0e6, math.nan, 0.05),)},
            "acentric",
        ),
    ]
    for update, match in cases:
        values = {
            "identifier": "components.test",
            "revision": "1",
            "components": (record,),
            "units": _component_units(),
        }
        values.update(update)
        with pytest.raises(ParameterDatabaseError, match=match):
            ComponentDatabase(**values)


def test_component_yaml_low_level_errors(tmp_path):
    malformed = tmp_path / "malformed-components.yaml"
    malformed.write_text("components: [", encoding="utf-8")
    with pytest.raises(ParameterDatabaseError, match="invalid YAML"):
        load_component_database(malformed)
    sequence = tmp_path / "component-sequence.yaml"
    sequence.write_text("- component", encoding="utf-8")
    with pytest.raises(ParameterDatabaseError, match="mapping"):
        load_component_database(sequence)
    invalid_record = _component_document()
    invalid_record["components"]["test_fluid"] = []
    with pytest.raises(ParameterDatabaseError, match="invalid component record"):
        load_component_database(_write_yaml(tmp_path / "invalid-record.yaml", invalid_record))
    with pytest.raises(FileNotFoundError):
        load_component_database(tmp_path / "missing-components.yaml")


def test_name_index_belongs_to_the_database():
    default = load_component_database()
    aliases = ["local-name"]
    methane = replace(default.lookup("CH4"), aliases=aliases)
    records = [methane]
    local = replace(default, components=records)
    aliases.clear()
    records.clear()
    assert local.names == ("methane",)
    assert local.lookup(" LOCAL NAME ") is methane
    assert methane.aliases == ("local-name",)
    with pytest.raises(KeyError):
        local.lookup("CH4")
    with pytest.raises(KeyError):
        default.lookup("local-name")
