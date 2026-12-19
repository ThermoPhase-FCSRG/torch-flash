"""Verify named-model table packing and per-instance ownership."""

from dataclasses import replace
from importlib.resources import files

import pytest
import torch
import yaml

from torch_flash.components import load_component_database
from torch_flash.database import _parse_yaml, load_model_parameters
from torch_flash.eos import eoscg2021, gerg2008, gerg2008_hydrogen_2021
from torch_flash.exceptions import ParameterDatabaseError

FACTORIES = (gerg2008, eoscg2021, gerg2008_hydrogen_2021)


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


@pytest.mark.parametrize("factory", FACTORIES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_independent_parameters_buffers_and_gradients(factory, dtype):
    names = ("CO2", "CH4")
    fixed = factory(names, dtype=dtype, device="cpu")
    trained = factory(names, dtype=dtype, device="cpu", trainable=True)
    expected = fixed.state_dict()
    for key, value in trained.state_dict().items():
        assert value.dtype == dtype and value.data_ptr() != expected[key].data_ptr()
        torch.testing.assert_close(value, expected[key], atol=0, rtol=0, equal_nan=True)
    z = torch.tensor([0.4, 0.6], dtype=dtype)
    pressure = trained.pressure(z.new_tensor(320.0), z.new_tensor(1e-3), z)
    pressure.backward()
    for parameter in (trained.pure_n, trained.beta_temperature):
        assert torch.isfinite(parameter.grad).all() and torch.count_nonzero(parameter.grad)
    with torch.no_grad():
        trained.pure_n.zero_()
        trained.departure_n.zero_()
        trained.beta_temperature.zero_()
        trained.critical_temperature.zero_()
    fresh = factory(names, dtype=dtype, device="cpu")
    torch.testing.assert_close(fresh.state_dict(), expected, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("factory", FACTORIES)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_full_pair_tables_match_source_in_both_orders(factory, dtype):
    model = factory(dtype=dtype, device="cpu")
    for order in (model.names, model.names[::-1]):
        current = factory(order, dtype=dtype, device="cpu")
        for beta in (current.beta_temperature, current.beta_volume):
            i, j = torch.triu_indices(len(order), len(order), offset=1)
            torch.testing.assert_close(beta[j, i], 1.0 / beta[i, j], rtol=0, atol=0)
        for matrix in (current.gamma_temperature, current.gamma_volume, current.departure_scale):
            torch.testing.assert_close(matrix, matrix.T, rtol=0, atol=0)
        if order != model.names:
            for key in ("departure_n", "gamma_temperature", "gamma_volume", "departure_scale"):
                original = getattr(model, key)
                torch.testing.assert_close(
                    getattr(current, key), original.flip(0, 1), rtol=0, atol=0
                )


def test_custom_pair_values_are_read_even_with_the_same_identifier():
    parameters = load_model_parameters("multiparameter.gerg-2008")
    data = parameters.as_dict()
    pair = data["pairs"]["methane|nitrogen"]
    pair["beta_temperature"] = 1.25
    custom = replace(parameters, parameters=data)
    names = ("N2", "CH4")
    changed = gerg2008(names, parameter_set=custom, dtype=torch.float64)
    assert changed.beta_temperature[0, 1] == 1 / 1.25
    assert changed.beta_temperature[1, 0] == 1.25
    assert gerg2008(names).beta_temperature[0, 1] != 1 / 1.25
    pair["second"] = "methane"
    with pytest.raises(ParameterDatabaseError, match="distinct"):
        gerg2008(names, parameter_set=replace(parameters, parameters=data))
    pair["second"] = "unknown"
    with pytest.raises(ParameterDatabaseError, match="missing"):
        gerg2008(names, parameter_set=replace(parameters, parameters=data))


def test_packed_coefficient_bank(num_regression):
    # Each column contains the same directional binary selection in all three
    # models. These are input coefficients, independent of the EOS solver.
    columns = {}
    for factory in FACTORIES:
        model = factory(("CO2", "CH4"), dtype=torch.float64, device="cpu")
        for key in ("beta_temperature", "gamma_temperature", "beta_volume", "gamma_volume"):
            columns[f"{factory.__name__}_{key}"] = getattr(model, key).flatten().numpy()
        for key in ("pure_n", "pure_d", "pure_t", "pure_decay"):
            columns[f"{factory.__name__}_{key}"] = getattr(model, key)[:, :2].flatten().numpy()
    num_regression.check(columns, default_tolerance={"rtol": 1e-15, "atol": 0.0})
