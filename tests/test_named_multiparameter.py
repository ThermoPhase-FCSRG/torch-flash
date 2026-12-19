"""Verify EOS constructors in eos.named and the published GERG and EOS-CG parameter sets."""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import pytest
import torch

import torch_flash.eos.named as named
from torch_flash.database import ModelParameterSet, load_model_parameters
from torch_flash.eos import (
    EOSCG2021_COMPONENTS,
    GERG2008_COMPONENTS,
    GERG2008_HYDROGEN_2021_COMPONENTS,
    eoscg2021,
    gerg2008,
    gerg2008_hydrogen_2021,
)
from torch_flash.exceptions import ParameterDatabaseError

DATA = Path(__file__).parent / "data"
DTYPE = torch.float64
FACTORIES = (gerg2008, eoscg2021, gerg2008_hydrogen_2021)


@pytest.mark.parametrize(
    "factory, components, size, count",
    [
        (gerg2008, GERG2008_COMPONENTS, 21, 15),
        (gerg2008_hydrogen_2021, GERG2008_HYDROGEN_2021_COMPONENTS, 5, 7),
        (eoscg2021, EOSCG2021_COMPONENTS, 16, 21),
    ],
    ids=["gerg2008-15", "gerg2008_hydrogen_2021-7", "eoscg2021-21"],
)
def test_packed_departures_match_the_full_upper_triangle(factory, components, size, count):
    model = factory()
    assert model.names == components
    assert model.metadata.validated_components == components
    assert model.pure_n.shape[0] == size
    assert model.beta_temperature.shape == (size, size)
    assert torch.count_nonzero(torch.triu(model.departure_scale, diagonal=1)) == count
    assert model.has_ideal_terms
    assert model.ideal_lead_constant.shape == (size,)
    if factory is eoscg2021:
        assert torch.isfinite(model.critical_pressure).all()
    else:
        torch.testing.assert_close(model.gas_constant, torch.tensor(8.314472, dtype=DTYPE))
    if factory is gerg2008_hydrogen_2021:
        torch.testing.assert_close(model.pure_n[-1, 11], torch.tensor(0.032187, dtype=DTYPE))

    i, j = model._departure_rows()
    assert i.numel() == count and bool((i < j).all())
    t = torch.tensor([315.0, 325.0], dtype=DTYPE)
    v = t.new_tensor([2e-3, 4e-4])
    weights = torch.arange(1, len(model.names) + 1, dtype=DTYPE)
    x = torch.stack([weights, weights.flip(0)])

    def values(t, v, x):
        return torch.stack((model.alpha_residual(t, v.reciprocal(), x), model.pressure(t, v, x)))

    packed = values(t, v, x)
    packed_gradient = torch.func.grad(lambda z: values(t, v, z).sum())(x)
    # Compilation uses all upper-triangular pairs, including padded rows.
    full = torch.compile(values, backend="eager", fullgraph=True)(t, v, x)
    torch.testing.assert_close(packed, full, rtol=3e-14, atol=1e-15)
    model.departure_n.requires_grad_()
    assert model._departure_rows()[0].numel() == len(model.names) * (len(model.names) - 1) // 2
    torch.testing.assert_close(packed, values(t, v, x), rtol=3e-14, atol=1e-15)
    full_gradient = torch.func.grad(lambda z: values(t, v, z).sum())(x)
    torch.testing.assert_close(packed_gradient, full_gradient, rtol=2e-12, atol=1e-9)


def test_named_models_aliases_order_device_and_trainability():
    model = gerg2008(("H2", "CH4"), dtype=torch.float32, device="cpu", trainable=True)
    assert model.names == ("hydrogen", "methane")
    assert model.pure_n.dtype == torch.float32
    assert model.pure_n.requires_grad
    assert model.departure_n.requires_grad
    assert model.ideal_lead_constant.requires_grad
    assert model.ideal_planck_n.requires_grad
    torch.testing.assert_close(
        model.beta_temperature[0, 1] * model.beta_temperature[1, 0],
        torch.tensor(1.0),
    )
    assert eoscg2021(("CO2", "H2O", "NH3")).names == (
        "carbon_dioxide",
        "water",
        "ammonia",
    )
    assert gerg2008_hydrogen_2021(("H2", "CO2")).names == (
        "hydrogen",
        "carbon_dioxide",
    )


@pytest.mark.parametrize(
    ("constructor", "names", "message"),
    [
        (gerg2008, (), "at least one"),
        (gerg2008, ("methane", "methane"), "unique"),
        (eoscg2021, ("ethane",), "unsupported"),
    ],
)
def test_named_model_name_validation(constructor, names, message):
    with pytest.raises(ValueError, match=message):
        constructor(names)


def test_bundled_inventory_guards(monkeypatch):
    broken_gerg = load_model_parameters("multiparameter.gerg-2008").as_dict()
    broken_gerg["pairs"].pop(next(iter(broken_gerg["pairs"])))
    monkeypatch.setattr(named, "_read_data", lambda filename: broken_gerg)
    with pytest.raises(RuntimeError, match="GERG-2008"):
        gerg2008(("methane",))

    broken_eoscg = load_model_parameters("multiparameter.eos-cg-2021").as_dict()
    broken_eoscg["components"].pop("mdea")
    monkeypatch.setattr(named, "_read_data", lambda filename: broken_eoscg)
    with pytest.raises(RuntimeError, match="EOS-CG-2021"):
        eoscg2021(("carbon_dioxide",))

    with pytest.raises(named.ParameterDatabaseError, match="H2-tailored GERG"):
        gerg2008_hydrogen_2021(parameter_set="multiparameter.gerg-2008")


def test_named_rejects_unsupported_helmholtz_terms():
    with pytest.raises(ValueError, match="unsupported regular"):
        named._append_regular_terms([], {"type": "unknown", "n": [1], "d": [1], "t": [1]})
    with pytest.raises(ValueError, match="unsupported ideal"):
        named._canonical_ideal_blocks([{"type": "unknown"}], 300.0)
    with pytest.raises(named.ParameterDatabaseError, match="unsupported ideal Helmholtz"):
        named._ideal_terms_gerg(
            {
                "gas_constant": 8.314,
                "components": {
                    "unsupported": {
                        "critical_temperature": 300.0,
                        "ideal": 3.14,
                    }
                },
            },
            ("unsupported",),
            dtype=DTYPE,
            device=None,
        )


def test_ideal_cp0_parser_covers_all_exponents():
    lead, power, planck = named._canonical_ideal_blocks(
        [
            {"type": "IdealGasHelmholtzLead", "a1": 1.0, "a2": 2.0},
            {"type": "IdealGasHelmholtzLogTau", "a": 3.0},
            {
                "type": "IdealGasHelmholtzCP0PolyT",
                "T0": 300.0,
                "Tc": 600.0,
                "c": [4.0, 5.0, 6.0],
                "t": [0.0, -1.0, 2.0],
            },
            {"type": "IdealGasHelmholtzPower", "n": [7.0], "t": [0.5]},
            {
                "type": "IdealGasHelmholtzPlanckEinstein",
                "n": [8.0],
                "t": [9.0],
            },
            {
                "type": "IdealGasHelmholtzPlanckEinsteinFunctionT",
                "Tcrit": 600.0,
                "n": [10.0],
                "v": [1200.0],
            },
            {
                "type": "IdealGasHelmholtzEnthalpyEntropyOffset",
                "a1": 11.0,
                "a2": 12.0,
            },
        ],
        600.0,
    )
    assert lead["lead_constant"] != 0.0
    assert lead["lead_tau"] != 0.0
    assert lead["log_tau"] == pytest.approx(7.0)
    assert lead["tau_log_tau"] == pytest.approx(-5.0 / 600.0)
    assert len(power) == 2
    assert planck == [{"n": 8.0, "theta": 9.0}, {"n": 10.0, "theta": 2.0}]


@pytest.mark.parametrize("factory", FACTORIES)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_full_pair_tables_match_source_in_both_orders(factory, dtype):
    model = factory(dtype=dtype, device="cpu")
    i, j = torch.triu_indices(len(model.names), len(model.names), offset=1)
    for order in (model.names, model.names[::-1]):
        current = factory(order, dtype=dtype, device="cpu")
        for beta in (current.beta_temperature, current.beta_volume):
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


def _check_independent_parameters(factory, dtype):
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
    return fixed


def test_packed_coefficient_bank(num_regression, subtests):
    """Check buffer ownership, trainable gradients and the unmodified coefficients."""
    # Each column contains the same directional binary selection in all three
    # models. These are input coefficients, independent of the EOS solver.
    columns = {}
    for factory in FACTORIES:
        with subtests.test(model=factory.__name__, dtype="float32"):
            _check_independent_parameters(factory, torch.float32)
        # Use the unmodified float64 instance as the source of the snapshot.
        with subtests.test(model=factory.__name__, dtype="float64"):
            model = _check_independent_parameters(factory, torch.float64)
            for key in ("beta_temperature", "gamma_temperature", "beta_volume", "gamma_volume"):
                columns[f"{factory.__name__}_{key}"] = getattr(model, key).flatten().numpy()
            for key in ("pure_n", "pure_d", "pure_t", "pure_decay"):
                columns[f"{factory.__name__}_{key}"] = getattr(model, key)[:, :2].flatten().numpy()
    assert len(columns) == 8 * len(FACTORIES)
    num_regression.check(columns, default_tolerance={"rtol": 1e-15, "atol": 0.0})


def test_gerg_accepts_custom_co2_water_departure_database_and_gradients():
    payload = load_model_parameters("multiparameter.gerg-2008").as_dict()
    pair = payload["pairs"]["carbondioxide|water"]
    fitted_amplitudes = [
        0.015750,
        0.002791,
        0.000159,
        0.009612,
        -0.014064,
        -0.005002,
        -0.008033,
        -0.004769,
        -0.003736,
        -0.000308,
    ]
    pair["departure_scale"] = 1.0
    pair["departure"] = {
        "type": "ResidualHelmholtzGERG2008",
        "n": fitted_amplitudes,
        "d": [1.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 4.0],
        "t": [1.0, 1.55, 1.7, 0.25, 1.35, 0.0, 1.25, 0.0, 0.7, 5.4],
        "eta": [0.0] * 10,
        "epsilon": [0.0] * 10,
        "beta": [0.0] * 10,
        "gamma": [0.0] * 10,
    }
    parameter_set = ModelParameterSet(
        "multiparameter.gerg-form-co2-water-test",
        "multiparameter",
        "GERG-2008-form CO2-H2O custom departure test",
        "notebook-20-regression",
        payload,
    )
    fitted = gerg2008(
        ("carbon_dioxide", "water"),
        parameter_set=parameter_set,
        trainable=True,
    )
    published = gerg2008(("carbon_dioxide", "water"))

    torch.testing.assert_close(
        fitted.departure_n[0, 1],
        torch.tensor(fitted_amplitudes, dtype=DTYPE),
    )
    torch.testing.assert_close(
        fitted.departure_scale[0, 1],
        torch.tensor(1.0, dtype=DTYPE),
    )
    temperature = torch.tensor(323.15, dtype=DTYPE)
    density = torch.tensor(45_000.0, dtype=DTYPE)
    composition = torch.tensor([0.02, 0.98], dtype=DTYPE)
    fitted_alpha = fitted.alpha_residual(temperature, density, composition)
    published_alpha = published.alpha_residual(temperature, density, composition)
    assert not torch.isclose(fitted_alpha, published_alpha, rtol=1.0e-5, atol=1.0e-7)

    departure_gradient = torch.autograd.grad(
        fitted_alpha,
        fitted.departure_n,
    )[0][0, 1]
    assert torch.isfinite(departure_gradient).all()
    assert torch.count_nonzero(departure_gradient.abs() > 1.0e-12) == 10


@pytest.mark.parametrize(
    ("component", "temperature", "density", "pressure_mpa"),
    [
        ("methane", 250.0, 20_000.0, 54.33554554),
        ("nitrogen", 250.0, 20_000.0, 65.60743718),
        ("carbon_monoxide", 250.0, 20_000.0, 62.38126662),
        ("carbon_dioxide", 350.0, 20_000.0, 69.13317365),
    ],
)
def test_hydrogen_tailored_gerg_matches_paper_table12_pressure_checks(
    component,
    temperature,
    density,
    pressure_mpa,
):
    """Check the four Table 12 states also embedded in the authors' supplement."""
    model = gerg2008_hydrogen_2021((component, "hydrogen"))
    composition = torch.tensor([0.6, 0.4], dtype=DTYPE)
    predicted = model.pressure(
        torch.tensor(temperature, dtype=DTYPE),
        torch.tensor(density, dtype=DTYPE).reciprocal(),
        composition,
    )
    torch.testing.assert_close(
        predicted,
        torch.tensor(pressure_mpa * 1.0e6, dtype=DTYPE),
        rtol=3.0e-10,
        atol=3.0e-2,
    )


def test_hydrogen_tailored_gerg_co2_pair_parameters_and_autodiff():
    model = gerg2008_hydrogen_2021(("carbon_dioxide", "hydrogen"), trainable=True)
    torch.testing.assert_close(model.beta_temperature[0, 1], torch.tensor(0.964, dtype=DTYPE))
    torch.testing.assert_close(model.gamma_temperature[0, 1], torch.tensor(2.014, dtype=DTYPE))
    torch.testing.assert_close(model.beta_volume[0, 1], torch.tensor(1.200, dtype=DTYPE))
    torch.testing.assert_close(model.gamma_volume[0, 1], torch.tensor(0.825, dtype=DTYPE))
    temperature = torch.tensor(350.0, dtype=DTYPE)
    density = torch.tensor(20_000.0, dtype=DTYPE)
    composition = torch.tensor([0.6, 0.4], dtype=DTYPE)
    pressure = model.pressure(temperature, density.reciprocal(), composition)
    pressure.backward()
    assert model.departure_n.grad is not None
    assert torch.isfinite(model.departure_n.grad).all()


def test_hydrogen_tailored_gerg_caloric_reference(not_cleared_data: Path):
    """Check the complete Beckmüller et al. (2021) Table 12 without any fitted shift."""
    with (not_cleared_data / "beckmuller_2021_h2_gerg_table12.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 16
    for name in ("methane", "nitrogen", "carbon_monoxide", "carbon_dioxide"):
        model = gerg2008_hydrogen_2021((name, "hydrogen"), dtype=DTYPE, device="cpu")
        tensor = model.gas_constant.new_tensor
        states = [row for row in rows if row["component"] == name]
        assert len(states) == 4
        for row in states:
            state = model.molar_helmholtz_properties(
                tensor(float(row["temperature_K"])),
                tensor(float(row["molar_density_mol_m3"])),
                tensor([0.6, 0.4]),
            )
            values = {
                "pressure_MPa": state.pressure / 1e6,
                "cp_J_mol_K": state.molar_heat_capacity_cp,
                "speed_of_sound_m_s": state.speed_of_sound,
                "enthalpy_J_mol": state.molar_enthalpy,
                "entropy_J_mol_K": state.molar_entropy,
                "helmholtz_energy_J_mol": state.molar_helmholtz_energy,
            }
            for column, predicted in values.items():
                # The table uses different numbers of decimal places. Check
                # each result to one unit in its own last printed place.
                decimals = len(row[column].partition(".")[2])
                torch.testing.assert_close(
                    predicted, tensor(float(row[column])), rtol=0, atol=10.0 ** (-decimals)
                )


def test_gerg_matches_independent_teqp_regression_values():
    model = gerg2008(("carbon_dioxide", "nitrogen", "methane"))
    composition = torch.tensor([0.7, 0.1, 0.2], dtype=DTYPE)
    temperature = torch.tensor(280.0, dtype=DTYPE)
    density = torch.tensor(5000.0, dtype=DTYPE)
    alpha = model.alpha_residual(temperature, density, composition)
    pressure = model.pressure(temperature, density.reciprocal(), composition)
    torch.testing.assert_close(
        alpha,
        torch.tensor(-0.4537589230201591, dtype=DTYPE),
        rtol=2.0e-14,
        atol=1.0e-15,
    )
    torch.testing.assert_close(
        pressure,
        torch.tensor(6_999_416.730999984, dtype=DTYPE),
        rtol=2.0e-14,
        atol=1.0e-7,
    )


def test_gerg_co2_water_hou_states_match_teqp_and_thermopack_baseline():
    model = gerg2008(("carbon_dioxide", "water"))
    with (DATA / "gerg2008_co2_water_hou_teqp_thermopack.csv").open() as stream:
        rows = list(csv.DictReader(stream))

    assert len(rows) == 12
    for row in rows:
        temperature = torch.tensor(float(row["temperature_K"]), dtype=DTYPE)
        pressure = torch.tensor(float(row["pressure_Pa"]), dtype=DTYPE)
        x_co2 = float(row["x_co2"])
        composition = torch.tensor([x_co2, 1.0 - x_co2], dtype=DTYPE)
        phase = row["phase"]
        density = model.molar_volume(
            temperature,
            pressure,
            composition,
            phase,
        ).reciprocal()
        log_phi = model.log_fugacity_coefficients(
            temperature,
            pressure,
            composition,
            phase,
        )

        torch.testing.assert_close(
            density,
            torch.tensor(float(row["molar_density_mol_m3"]), dtype=DTYPE),
            rtol=5.0e-10,
            atol=2.0e-7,
        )
        torch.testing.assert_close(
            log_phi,
            torch.tensor(
                [float(row["ln_phi_co2"]), float(row["ln_phi_water"])],
                dtype=DTYPE,
            ),
            rtol=3.0e-10,
            atol=8.0e-11,
        )
        assert float(row["thermopack_max_abs_ln_fugacity_difference"]) < 6.0e-12


def test_gerg_hydrogen_methane_paper_bank_subset():
    model = gerg2008(("hydrogen", "methane"))
    density_errors = []
    heat_capacity_errors = []
    with (DATA / "gerg2008_h2_ch4_reference.csv").open() as stream:
        rows = list(csv.DictReader(stream))[::50]
    for row in rows:
        hydrogen = float(row["hydrogen_mole_fraction"])
        composition = torch.tensor([hydrogen, 1.0 - hydrogen], dtype=DTYPE)
        temperature = torch.tensor(float(row["temperature_K"]), dtype=DTYPE)
        pressure = torch.tensor(float(row["pressure_Pa"]), dtype=DTYPE)
        volume = model.molar_volume(temperature, pressure, composition, "vapor")
        molar_density = volume.reciprocal()
        molar_mass = torch.dot(composition, model.molar_mass)
        predicted_density = molar_mass * molar_density
        reference_density = torch.tensor(float(row["density_kg_m3"]), dtype=DTYPE)
        density_errors.append(
            float(100.0 * (predicted_density - reference_density).abs() / reference_density)
        )
        predicted_cp = (
            model.molar_heat_capacity_cp(temperature, molar_density, composition) / molar_mass
        )
        reference_cp = torch.tensor(float(row["heat_capacity_cp_J_kg_K"]), dtype=DTYPE)
        heat_capacity_errors.append(
            float(100.0 * (predicted_cp - reference_cp).abs() / reference_cp)
        )
    assert len(density_errors) == len(heat_capacity_errors) == 21
    assert max(density_errors) < 0.003
    assert max(heat_capacity_errors) < 0.003


def test_mdea_ideal_table_from_source_paper():
    model = eoscg2021(("MDEA",))
    temperature = torch.tensor(350.0, dtype=DTYPE)
    density = torch.tensor(8500.0, dtype=DTYPE)
    x = torch.ones(1, dtype=DTYPE)
    torch.testing.assert_close(
        model.alpha_ideal(temperature, density, x),
        torch.tensor(30.61891174980149, dtype=DTYPE),
        rtol=2.0e-14,
        atol=1.0e-14,
    )
    assert model.molar_heat_capacity_cv(temperature, density, x) > 0.0
    assert model.molar_heat_capacity_cp(temperature, density, x) > 0.0
    assert model.speed_of_sound(temperature, density, x) > 0.0


def test_eoscg_co2_h2_dense_teqp_regression():
    model = eoscg2021(("carbon_dioxide", "hydrogen"))
    with (DATA / "eoscg2021_co2_h2_teqp_reference.csv").open() as stream:
        for row in csv.DictReader(stream):
            composition = torch.tensor(
                [float(row["co2_mole_fraction"]), 1.0 - float(row["co2_mole_fraction"])],
                dtype=DTYPE,
            )
            temperature = torch.tensor(float(row["temperature_K"]), dtype=DTYPE)
            density = torch.tensor(float(row["molar_density_mol_m3"]), dtype=DTYPE)
            torch.testing.assert_close(
                model.alpha_residual(temperature, density, composition),
                torch.tensor(float(row["alpha_residual"]), dtype=DTYPE),
                rtol=3.0e-14,
                atol=2.0e-15,
            )
            torch.testing.assert_close(
                model.pressure(temperature, density.reciprocal(), composition),
                torch.tensor(float(row["pressure_Pa"]), dtype=DTYPE),
                rtol=3.0e-14,
                atol=2.0e-7,
            )


@pytest.mark.parametrize(
    ("component", "temperature", "density", "expected"),
    [
        ("carbon_dioxide", 300.0, 1000.0, -0.11891319042065522),
        ("hydrogen", 300.0, 1000.0, 0.014722085995914617),
        ("water", 500.0, 1000.0, -0.178464537439297),
        ("ammonia", 300.0, 1000.0, -0.2503326235646698),
    ],
)
def test_eoscg_pure_residual_terms_match_coolprop(component, temperature, density, expected):
    model = eoscg2021((component,))
    actual = model.alpha_residual(
        torch.tensor(temperature, dtype=DTYPE),
        torch.tensor(density, dtype=DTYPE),
        torch.ones(1, dtype=DTYPE),
    )
    torch.testing.assert_close(
        actual,
        torch.tensor(expected, dtype=DTYPE),
        rtol=2.0e-14,
        atol=1e-15,
    )


@pytest.mark.serial
@pytest.mark.parametrize(
    "property_name, column, count, mean_limit, max_limit",
    [
        ("density", "density_kg_m3", 35, 0.06, 0.13),
        ("speed_of_sound", "speed_of_sound_m_s", 44, 0.031, 0.07),
    ],
    ids=["density", "speed_of_sound"],
)
def test_eoscg_mdea_experimental_points(property_name, column, count, mean_limit, max_limit):
    model = eoscg2021(("mdea",))
    composition = torch.ones(1, dtype=DTYPE)
    errors = []
    with (DATA / f"eoscg2021_mdea_{property_name}_experimental.csv").open() as stream:
        for row in csv.DictReader(stream):
            temperature = torch.tensor(float(row["temperature_K"]), dtype=DTYPE)
            pressure = torch.tensor(float(row["pressure_Pa"]), dtype=DTYPE)
            volume = model.molar_volume(temperature, pressure, composition, "liquid")
            if property_name == "density":
                predicted = model.molar_mass[0] / volume
            else:
                predicted = model.speed_of_sound(temperature, volume.reciprocal(), composition)
            reference = torch.tensor(float(row[column]), dtype=DTYPE)
            errors.append(float(100.0 * (predicted - reference).abs() / reference))
    assert len(errors) == count
    assert sum(errors) / len(errors) < mean_limit
    assert max(errors) < max_limit
