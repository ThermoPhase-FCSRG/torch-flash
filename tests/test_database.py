"""Parameter registry, YAML parsing and model factory integration."""

from __future__ import annotations

import math
from copy import deepcopy
from importlib.resources import files
from pathlib import Path

import pytest
import torch
import yaml

import torch_flash
import torch_flash.database as database_module
import torch_flash.eos.named as named_module
from torch_flash import (
    ModelParameterSet,
    activity_model,
    available_parameter_sets,
    clear_parameter_caches,
    load_model_parameters,
    multiparameter_eos,
)
from torch_flash.activity import NRTL, HuronVidalNRTL, Wilson
from torch_flash.database import _parse_yaml
from torch_flash.eos import (
    MultiparameterEOS,
    MultiparameterMetadata,
)
from torch_flash.eos.named import eoscg2021, gerg2008
from torch_flash.exceptions import ParameterDatabaseError

DTYPE = torch.float64


def _model_document(**updates):
    document = {
        "format": "torch-flash-model-parameters",
        "schema_version": 1,
        "id": "test.parameters",
        "model_kind": "activity",
        "model": "NRTL",
        "version": "1",
        "description": "test",
        "units": {"interaction": "J mol^-1"},
        "references": [{"citation": "test reference"}],
        "parameters": {
            "components": ["water", "methanol"],
            "interaction": [[0.0, 100.0], [200.0, 0.0]],
            "nonrandomness": [[0.0, 0.3], [0.3, 0.0]],
        },
    }
    document.update(updates)
    return document


def _write_yaml(path: Path, document) -> Path:
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return path


def test_bundled_registry_caching_metadata_and_immutability():
    identifiers = available_parameter_sets()
    assert identifiers == tuple(sorted(identifiers))
    assert set(available_parameter_sets(model_kind="cubic")) == {
        "cubic.pr-1976",
        "cubic.pr-1978",
        "cubic.srk-1972",
    }
    first = load_model_parameters("gerg2008")
    second = load_model_parameters("multiparameter.gerg-2008")
    assert first is second
    assert first.model == "GERG-2008"
    assert first.units["critical_temperature"] == "K"
    assert first.references[0]["doi"] == "10.1021/je300655b"
    unifac = load_model_parameters("unifac")
    assert unifac.identifier == "activity.unifac-original-public-2026"
    assert len(unifac.parameters["subgroups"]) == 113
    assert len(unifac.parameters["interactions"]) == 1270
    assert unifac.parameters["subgroups"]["sg_018"]["relative_surface_area"] == pytest.approx(1.488)
    assert unifac.parameters["provenance_notes"][1].startswith("Missing directed pairs")
    with pytest.raises(TypeError):
        first.parameters["gas_constant"] = 1.0
    copied = first.as_dict()
    copied["gas_constant"] = 1.0
    assert first.parameters["gas_constant"] == pytest.approx(8.314472)
    clear_parameter_caches()
    assert load_model_parameters("gerg2008") is not first


@pytest.mark.parametrize(
    ("identifier", "names", "expected_tau_01_at_350_k"),
    [
        (
            "jaubert-hv-n-butane-water",
            ("n_butane", "water"),
            4032.109951499353 / 350.0 - 3.8583578360824635,
        ),
        (
            "jaubert-hv-ethanol-n-heptane",
            ("ethanol", "n_heptane"),
            234.4139461863396 / 350.0 - 0.3714375290648538,
        ),
        (
            "jaubert-hv-methanol-benzene",
            ("methanol", "benzene"),
            512.3267983829446 / 350.0 - 1.4666938931099835,
        ),
    ],
)
def test_bundled_jaubert_hv_parameter_sets(
    identifier,
    names,
    expected_tau_01_at_350_k,
):
    model = activity_model(identifier, names)
    assert isinstance(model, HuronVidalNRTL)
    tau = model.tau_matrix(torch.tensor(350.0, dtype=DTYPE))
    assert float(tau[0, 1]) == pytest.approx(expected_tau_01_at_350_k)
    assert float(tau[0, 0]) == 0.0
    loaded = load_model_parameters(identifier)
    assert loaded.references[0]["doi"] == "10.1021/acs.iecr.0c01734"
    assert loaded.parameters["fit_metadata"]["objective"] == (
        "measured-phase log-fugacity residual"
    )
    if identifier == "jaubert-hv-ethanol-n-heptane":
        assert loaded.parameters["fit_metadata"]["excluded_source_rows"] == 23


def test_custom_model_yaml_and_explicit_parameter_object(tmp_path):
    path = _write_yaml(tmp_path / "nrtl.yaml", _model_document())
    first = load_model_parameters(path)
    second = load_model_parameters(str(path))
    assert first is second
    assert first.source == str(path.resolve())
    path.unlink()
    assert load_model_parameters(path) is first
    model = activity_model(path, ("methanol", "water"), trainable=True)
    assert isinstance(model, NRTL)
    assert model.interaction.requires_grad
    torch.testing.assert_close(
        model.interaction,
        torch.tensor([[0.0, 200.0], [100.0, 0.0]], dtype=DTYPE),
    )

    explicit = ModelParameterSet(
        "api.wilson",
        "activity",
        "Wilson",
        "fit-1",
        {
            "components": ["water", "methanol"],
            "interaction": [[0.0, 50.0], [75.0, 0.0]],
            "molar_volumes": [1.8e-5, 4.1e-5],
        },
    )
    wilson = activity_model(explicit)
    assert isinstance(wilson, Wilson)
    assert wilson.molar_volumes.shape == (2,)


def test_model_document_validation(tmp_path, subtests):
    document = _model_document()
    invalid_fields = (
        ("format", "wrong", "format"),
        ("schema_version", 2, "schema_version"),
        ("id", "", "non-empty"),
        ("parameters", [], "parameters"),
        ("units", [], "units"),
        ("references", {}, "references"),
        ("description", [], "description"),
    )
    for field, value, message in invalid_fields:
        with subtests.test(field=field):
            path = _write_yaml(tmp_path / f"{field}.yaml", {**document, field: value})
            with pytest.raises(ParameterDatabaseError, match=message):
                load_model_parameters(path)


def test_model_database_lookup_and_yaml_errors(tmp_path):
    with pytest.raises(KeyError, match="unknown model parameter"):
        load_model_parameters("not-a-model")
    with pytest.raises(FileNotFoundError):
        load_model_parameters(tmp_path / "missing.yaml")
    malformed = tmp_path / "malformed.yaml"
    malformed.write_text("x: [", encoding="utf-8")
    with pytest.raises(ParameterDatabaseError, match="invalid YAML"):
        load_model_parameters(malformed)
    with pytest.raises(ParameterDatabaseError, match="mapping"):
        _parse_yaml("- one\n- two\n", "inline")
    with pytest.raises(ParameterDatabaseError, match="parameters"):
        ModelParameterSet("x", "cubic", "x", "1", [])
    with pytest.raises(ParameterDatabaseError, match="reference"):
        ModelParameterSet("x", "cubic", "x", "1", {}, references=("bad",))


def test_activity_database_factory_hv_and_error_paths():
    model = activity_model(
        "pedersen-hv-propane-water",
        ("propane", "water"),
        trainable=True,
    )
    assert isinstance(model, HuronVidalNRTL)
    assert model.energy_over_r.requires_grad
    torch.testing.assert_close(
        model.energy_over_r,
        torch.tensor([[0.0, 6065.0], [-2026.0, 0.0]], dtype=DTYPE),
    )
    explicit_covolumes = torch.tensor([8.0e-5, 2.0e-5], dtype=DTYPE)
    explicit = activity_model(
        "pedersen-hv-propane-water",
        ("propane", "water"),
        covolumes=explicit_covolumes,
    )
    torch.testing.assert_close(explicit.covolumes, explicit_covolumes)

    with pytest.raises(ParameterDatabaseError, match="not 'activity'"):
        activity_model(ModelParameterSet("test.kind", "cubic", "test", "1", {}))
    with pytest.raises(ValueError, match="non-empty and unique"):
        activity_model("pedersen-hv-propane-water", ())
    with pytest.raises(KeyError, match="no activity parameters"):
        activity_model("pedersen-hv-propane-water", ("water", "methane"))
    with pytest.raises(ValueError, match="one activity-model covolume"):
        activity_model(
            "pedersen-hv-propane-water",
            covolumes=torch.ones(3, dtype=DTYPE),
        )


def test_activity_custom_nrtl_wilson_and_invalid_models():
    nrtl = activity_model(ModelParameterSet.from_document(_model_document()))
    assert isinstance(nrtl, NRTL)
    wilson_document = _model_document(
        id="test.wilson",
        model="Wilson",
        parameters={
            "components": ["water", "methanol"],
            "interaction": [[0.0, 1.0], [2.0, 0.0]],
            "molar_volumes": [1.0e-5, 2.0e-5],
        },
    )
    assert isinstance(
        activity_model(ModelParameterSet.from_document(wilson_document)),
        Wilson,
    )
    unsupported = _model_document(model="UNIQUAC")
    with pytest.raises(ParameterDatabaseError, match="unsupported activity"):
        activity_model(ModelParameterSet.from_document(unsupported))
    missing_components = _model_document(parameters={"components": "water"})
    with pytest.raises(ParameterDatabaseError, match="components list"):
        activity_model(ModelParameterSet.from_document(missing_components))
    bad_matrix = _model_document()
    bad_matrix["parameters"]["interaction"] = ["bad"]
    with pytest.raises(ParameterDatabaseError, match="numeric matrix"):
        activity_model(ModelParameterSet.from_document(bad_matrix))


def test_generic_multiparameter_database_factory_and_model_guards():
    direct = multiparameter_eos("gerg2008", ("h2", "ch4"))
    named = gerg2008(("hydrogen", "methane"))
    torch.testing.assert_close(direct.pure_n, named.pure_n)
    eoscg = multiparameter_eos(load_model_parameters("eoscg2021"), ("co2", "h2"))
    torch.testing.assert_close(
        eoscg.pure_n,
        eoscg2021(("carbon_dioxide", "hydrogen")).pure_n,
    )
    with pytest.raises(ParameterDatabaseError, match="not 'multiparameter'"):
        multiparameter_eos(ModelParameterSet("test.kind", "cubic", "test", "1", {}))
    with pytest.raises(ParameterDatabaseError, match="unsupported multiparameter"):
        multiparameter_eos(ModelParameterSet("custom", "multiparameter", "unknown", "1", {}))

    gerg_data = load_model_parameters("gerg2008").as_dict()
    gerg2004 = ModelParameterSet(
        "multiparameter.custom-gerg-2004",
        "multiparameter",
        "GERG-2004",
        "2004",
        gerg_data,
    )
    assert multiparameter_eos(gerg2004, ("methane",)).metadata.version == "2004"
    with pytest.raises(ParameterDatabaseError, match="requires a GERG-2008"):
        gerg2008(("methane",), parameter_set=gerg2004)
    with pytest.raises(ParameterDatabaseError, match="requires an EOS-CG-2021"):
        eoscg2021(("carbon_dioxide",), parameter_set=gerg2004)


def test_legacy_multifluid_api_and_parameter_ids_redirect_to_multiparameter():
    assert torch_flash.MultiFluidEOS is MultiparameterEOS
    assert torch_flash.MultifluidMetadata is MultiparameterMetadata

    with pytest.warns(DeprecationWarning, match="multiparameter_eos"):
        legacy_factory_model = torch_flash.multifluid_eos(
            "multiparameter.gerg-2008",
            ("methane",),
        )
    assert isinstance(legacy_factory_model, MultiparameterEOS)
    with pytest.warns(DeprecationWarning, match="'multifluid.' parameter prefix"):
        assert (
            load_model_parameters("multifluid.gerg-2008").identifier == "multiparameter.gerg-2008"
        )
    with pytest.warns(DeprecationWarning, match="model_kind='multifluid'"):
        assert available_parameter_sets(model_kind="multifluid") == (
            "multiparameter.eos-cg-2021",
            "multiparameter.gerg-2008",
            "multiparameter.gerg-2008-hydrogen-2021",
            "multiparameter.gerg-2008-iso",
        )

    canonical = load_model_parameters("multiparameter.gerg-2008")
    legacy_kind = ModelParameterSet(
        "multifluid.custom-gerg-2008",
        "multifluid",
        canonical.model,
        canonical.version,
        canonical.parameters,
        canonical.units,
        canonical.references,
    )
    with pytest.warns(DeprecationWarning, match="model_kind='multifluid'"):
        legacy_kind_model = multiparameter_eos(legacy_kind, ("methane",))
    assert isinstance(legacy_kind_model, MultiparameterEOS)


def test_explicit_model_parameter_set_validation(subtests):
    valid = {
        "identifier": "test.valid",
        "model_kind": "cubic",
        "model": "test",
        "version": "1",
        "parameters": {},
    }
    invalid_fields = [
        ({"identifier": ""}, "non-empty"),
        ({"identifier": "Bad ID"}, "lowercase"),
        ({"model_kind": "unknown"}, "model_kind"),
        ({"units": {"pressure": 1}}, "unit names"),
        ({"references": "citation"}, "references"),
        ({"references": ({"doi": 1},)}, "reference names"),
        ({"description": 1}, "description"),
    ]
    for change, message in invalid_fields:
        with subtests.test(msg=message), pytest.raises(ParameterDatabaseError, match=message):
            ModelParameterSet(**(valid | change))


def test_custom_parameter_index_validation(tmp_path, monkeypatch):
    index_path = tmp_path / "index.yaml"
    monkeypatch.setattr(database_module, "_model_root", lambda: tmp_path)

    invalid_documents = [
        {
            "format": "torch-flash-parameter-index",
            "schema_version": 1,
            "parameter_sets": {},
        },
        {
            "format": "torch-flash-parameter-index",
            "schema_version": 1,
            "parameter_sets": {"x": []},
        },
        {
            "format": "torch-flash-parameter-index",
            "schema_version": 1,
            "parameter_sets": {"x": {"path": "x.json", "aliases": []}},
        },
        {
            "format": "torch-flash-parameter-index",
            "schema_version": 1,
            "parameter_sets": {"x": {"path": "x.yaml", "aliases": [1]}},
        },
        {
            "format": "torch-flash-parameter-index",
            "schema_version": 1,
            "parameter_sets": {
                "x": {"path": "x.yaml", "aliases": ["same"]},
                "y": {"path": "y.yaml", "aliases": ["same"]},
            },
        },
    ]
    matches = ["non-empty", "invalid", "YAML path", "aliases", "duplicate"]
    for document, match in zip(invalid_documents, matches, strict=True):
        _write_yaml(index_path, document)
        database_module._index.cache_clear()
        with pytest.raises(ParameterDatabaseError, match=match):
            database_module._index()

    _write_yaml(
        index_path,
        {
            "format": "torch-flash-parameter-index",
            "schema_version": 1,
            "parameter_sets": {"expected": {"path": "actual.yaml", "aliases": []}},
        },
    )
    _write_yaml(tmp_path / "actual.yaml", _model_document(id="actual"))
    database_module._index.cache_clear()
    database_module._load_builtin.cache_clear()
    with pytest.raises(ParameterDatabaseError, match="declares id"):
        database_module._load_builtin("expected")
    database_module.clear_parameter_caches()


def test_activity_parameter_payload_error_branches():
    nrtl_nonmatrix = _model_document()
    nrtl_nonmatrix["parameters"]["interaction"] = 1.0
    with pytest.raises(ParameterDatabaseError, match="must be a matrix"):
        activity_model(ModelParameterSet.from_document(nrtl_nonmatrix))

    wilson_nonvector = _model_document(
        id="test.wilson",
        model="Wilson",
        parameters={
            "components": ["water"],
            "interaction": [[0.0]],
            "molar_volumes": 1.0,
        },
    )
    with pytest.raises(ParameterDatabaseError, match="must be a vector"):
        activity_model(ModelParameterSet.from_document(wilson_nonvector))
    wilson_bad_vector = deepcopy(wilson_nonvector)
    wilson_bad_vector["parameters"]["molar_volumes"] = [["bad"]]
    with pytest.raises(ParameterDatabaseError, match="not numeric"):
        activity_model(ModelParameterSet.from_document(wilson_bad_vector))

    hv_base = load_model_parameters("pedersen-hv-propane-water").as_dict()
    hv_base["covolumes"] = [1.8e-5, 5.7e-5]
    hv = ModelParameterSet("activity.hv-explicit", "activity", "HV-NRTL", "1", hv_base)
    assert isinstance(activity_model(hv), HuronVidalNRTL)

    missing_source = deepcopy(hv_base)
    missing_source.pop("covolumes")
    missing_source.pop("covolume_cubic_parameter_set")
    with pytest.raises(ParameterDatabaseError, match="requires covolumes"):
        activity_model(
            ModelParameterSet(
                "activity.hv-missing",
                "activity",
                "HV-NRTL",
                "1",
                missing_source,
            )
        )
    bad_source = deepcopy(missing_source)
    bad_source["covolume_cubic_parameter_set"] = "poling"
    with pytest.raises(ParameterDatabaseError, match="cannot provide"):
        activity_model(ModelParameterSet("activity.hv-bad", "activity", "HV-NRTL", "1", bad_source))


def _custom_multiparameter(identifier, model, data, references=()):
    return ModelParameterSet(
        identifier,
        "multiparameter",
        model,
        "test",
        data,
        references=references,
    )


def test_multiparameter_parameter_payload_error_and_fallback_branches():
    gerg = load_model_parameters("gerg2008").as_dict()
    no_order = deepcopy(gerg)
    no_order.pop("component_order")
    with pytest.raises(ParameterDatabaseError, match="component_order"):
        multiparameter_eos(_custom_multiparameter("multiparameter.no-order", "GERG-test", no_order))
    duplicate_order = deepcopy(gerg)
    duplicate_order["component_order"][1] = duplicate_order["component_order"][0]
    with pytest.raises(ParameterDatabaseError, match="must be unique"):
        multiparameter_eos(
            _custom_multiparameter("multiparameter.duplicate", "GERG-test", duplicate_order)
        )
    no_components = deepcopy(gerg)
    no_components["components"] = []
    with pytest.raises(ParameterDatabaseError, match="components and pairs"):
        multiparameter_eos(
            _custom_multiparameter("multiparameter.no-components", "GERG-test", no_components)
        )
    no_gas = deepcopy(gerg)
    no_gas.pop("gas_constant")
    with pytest.raises(ParameterDatabaseError, match="gas_constant"):
        multiparameter_eos(
            _custom_multiparameter("multiparameter.no-gas", "GERG-test", no_gas),
            ("methane",),
        )
    no_reference = deepcopy(gerg)
    no_reference.pop("reference")
    fallback = multiparameter_eos(
        _custom_multiparameter(
            "multiparameter.reference",
            "GERG-test",
            no_reference,
            ({"doi": "10.test/gerg"},),
        ),
        ("methane",),
    )
    assert fallback.metadata.reference == "10.test/gerg"

    eoscg = load_model_parameters("eoscg2021").as_dict()
    no_components = deepcopy(eoscg)
    no_components["pairs"] = []
    with pytest.raises(ParameterDatabaseError, match="components and pairs"):
        multiparameter_eos(
            _custom_multiparameter("multiparameter.eoscg-no-pairs", "EOS-CG-test", no_components)
        )
    no_gas = deepcopy(eoscg)
    no_gas.pop("gas_constant")
    with pytest.raises(ParameterDatabaseError, match="gas_constant"):
        multiparameter_eos(
            _custom_multiparameter("multiparameter.eoscg-no-gas", "EOS-CG-test", no_gas),
            ("carbon_dioxide",),
        )
    no_reference = deepcopy(eoscg)
    no_reference.pop("reference")
    fallback = multiparameter_eos(
        _custom_multiparameter(
            "multiparameter.eoscg-reference",
            "EOS-CG-test",
            no_reference,
            ({"citation": "EOS-CG test"},),
        ),
        ("carbon_dioxide",),
    )
    assert fallback.metadata.reference == "EOS-CG test"

    pressure, acentric = named_module._initialization_tensors(
        ("not_in_database",),
        torch.tensor([math.nan], dtype=DTYPE),
    )
    assert torch.isnan(pressure).all() and torch.isnan(acentric).all()


@pytest.mark.parametrize("departure", [1.0, ["not-a-mapping"]])
def test_multiparameter_departure_payload_validation(departure):
    data = {
        "pairs": {
            "a|b": {
                "first": "a",
                "second": "b",
                "beta_temperature": 1.0,
                "gamma_temperature": 1.0,
                "beta_volume": 1.0,
                "gamma_volume": 1.0,
                "departure_scale": 0.0,
                "departure": departure,
            }
        }
    }
    with pytest.raises(ParameterDatabaseError, match="departure"):
        named_module._mixture_tables(
            data,
            ("a", "b"),
            dtype=DTYPE,
            device=None,
        )


@pytest.mark.parametrize(
    "filename", ["gerg-2008", "gerg-2008-iso", "eos-cg-2021", "gerg-2008-hydrogen-2021"]
)
def test_bundled_yaml_equals_portable_safe_loader(filename):
    name = f"{filename}.yaml"
    source = files("torch_flash").joinpath("data", "models", "multiparameter", name)
    text = source.read_text(encoding="utf-8")
    assert _parse_yaml(text, name, bundled=True) == yaml.safe_load(text)


def test_bundled_yaml_rejects_python_objects():
    with pytest.raises(ParameterDatabaseError, match="invalid YAML"):
        _parse_yaml("x: !!python/tuple [1, 2]", "inline", bundled=True)
