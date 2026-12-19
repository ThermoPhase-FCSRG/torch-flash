from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import pytest
import torch

import torch_flash.transport.viscosity as viscosity_module
from torch_flash import (
    ComponentSet,
    component_set,
    corresponding_states_viscosity,
    evaluate_muzny_normal_hydrogen_viscosity,
    friction_theory_viscosity,
    lbc_pseudocomponent_critical_volume,
    lbc_viscosity,
    leachman_normal_hydrogen,
    lee_gas_viscosity,
    load_model_parameters,
    peng_robinson_1976,
    peng_robinson_1978,
    soave_redlich_kwong,
)
from torch_flash.exceptions import InvalidStateError, ParameterDatabaseError
from torch_flash.transport.viscosity import (
    methane_bwr_density,
    methane_bwr_pressure,
    methane_viscosity,
)

DTYPE = torch.float64


def test_lee_gas_rejects_overflowed_result():
    with pytest.raises(InvalidStateError, match="non-positive viscosity"):
        lee_gas_viscosity(
            torch.tensor(300.0, dtype=DTYPE),
            torch.tensor(1.0e100, dtype=DTYPE),
            torch.tensor(0.02, dtype=DTYPE),
        )


def test_lbc_batch_matches_independent_scalar_calls():
    components = component_set(("methane", "carbon_dioxide"), dtype=DTYPE)
    temperature = torch.tensor([240.0, 300.0], dtype=DTYPE)
    density = torch.tensor([1000.0, 5000.0], dtype=DTYPE)
    composition = torch.tensor([[0.8, 0.2], [0.4, 0.6]], dtype=DTYPE)
    batched = lbc_viscosity(temperature, density, composition, components)
    scalar = torch.stack(
        [
            lbc_viscosity(temperature[index], density[index], composition[index], components)
            for index in range(2)
        ]
    )
    torch.testing.assert_close(batched, scalar, rtol=2.0e-15, atol=0.0)


@pytest.mark.parametrize(
    ("factory", "expected"),
    [
        (
            soave_redlich_kwong,
            [1.9705717124290543e-4, 1.5302749238149430e-4, 1.2842530285274306e-4],
        ),
        (
            peng_robinson_1976,
            [1.9490625802224252e-4, 1.5218919371664494e-4, 1.2849885260946106e-4],
        ),
    ],
)
def test_one_parameter_friction_theory_published_families(factory, expected):
    eos = factory(component_set(("n_hexane",), dtype=DTYPE))
    temperature = torch.tensor([350.0, 400.0, 450.0], dtype=DTYPE, requires_grad=True)
    viscosity = friction_theory_viscosity(
        temperature,
        torch.tensor([1.0e6, 1.0e7, 2.0e7], dtype=DTYPE),
        torch.ones((3, 1), dtype=DTYPE),
        eos,
        phase="liquid",
    )
    torch.testing.assert_close(
        viscosity,
        torch.tensor(expected, dtype=DTYPE),
        rtol=3.0e-14,
        atol=0.0,
    )
    gradient = torch.autograd.grad(viscosity.sum(), temperature)[0]
    assert torch.isfinite(gradient).all()


def test_friction_theory_custom_critical_viscosity_preserves_gradient():
    eos = soave_redlich_kwong(component_set(("n_hexane",), dtype=DTYPE))
    critical_viscosity = torch.tensor([2.0e-5], dtype=DTYPE, requires_grad=True)
    value = friction_theory_viscosity(
        torch.tensor(400.0, dtype=DTYPE),
        torch.tensor(1.0e7, dtype=DTYPE),
        torch.tensor([1.0], dtype=DTYPE),
        eos,
        phase="liquid",
        critical_viscosity=critical_viscosity,
        critical_volume=eos.critical_volume,
    )
    gradient = torch.autograd.grad(value, critical_viscosity)[0]
    assert torch.isfinite(value)
    assert torch.isfinite(gradient).all()


def test_friction_theory_validation_paths(monkeypatch):
    components = component_set(("n_hexane",), dtype=DTYPE)
    srk = soave_redlich_kwong(components)
    with pytest.raises(ValueError, match="SRK and PR76"):
        friction_theory_viscosity(
            torch.tensor(400.0, dtype=DTYPE),
            torch.tensor(1.0e7, dtype=DTYPE),
            torch.tensor([1.0], dtype=DTYPE),
            peng_robinson_1978(components),
        )
    with pytest.raises(ValueError, match="component sizes"):
        friction_theory_viscosity(
            torch.tensor(400.0, dtype=DTYPE),
            torch.tensor(1.0e7, dtype=DTYPE),
            torch.tensor([0.5, 0.5], dtype=DTYPE),
            srk,
        )
    with pytest.raises(InvalidStateError, match="finite and positive"):
        friction_theory_viscosity(
            torch.tensor(400.0, dtype=DTYPE),
            torch.tensor(-1.0, dtype=DTYPE),
            torch.tensor([1.0], dtype=DTYPE),
            srk,
        )
    with pytest.raises(ValueError, match="one critical volume"):
        friction_theory_viscosity(
            torch.tensor(400.0, dtype=DTYPE),
            torch.tensor(1.0e7, dtype=DTYPE),
            torch.tensor([1.0], dtype=DTYPE),
            srk,
            critical_volume=torch.ones(2, dtype=DTYPE),
        )
    with pytest.raises(ValueError, match="finite and positive"):
        friction_theory_viscosity(
            torch.tensor(400.0, dtype=DTYPE),
            torch.tensor(1.0e7, dtype=DTYPE),
            torch.tensor([1.0], dtype=DTYPE),
            srk,
            critical_volume=torch.tensor([float("nan")], dtype=DTYPE),
        )
    with pytest.raises(ValueError, match="one value per component"):
        friction_theory_viscosity(
            torch.tensor(400.0, dtype=DTYPE),
            torch.tensor(1.0e7, dtype=DTYPE),
            torch.tensor([1.0], dtype=DTYPE),
            srk,
            critical_viscosity=torch.ones(2, dtype=DTYPE),
        )
    with pytest.raises(ValueError, match="finite and positive"):
        friction_theory_viscosity(
            torch.tensor(400.0, dtype=DTYPE),
            torch.tensor(1.0e7, dtype=DTYPE),
            torch.tensor([1.0], dtype=DTYPE),
            srk,
            critical_viscosity=torch.tensor([0.0], dtype=DTYPE),
        )

    no_volume_components = ComponentSet(
        components.names,
        components.critical_temperature,
        components.critical_pressure,
        components.acentric_factor,
        components.molar_mass,
    )
    with pytest.raises(ValueError, match="one critical volume"):
        friction_theory_viscosity(
            torch.tensor(400.0, dtype=DTYPE),
            torch.tensor(1.0e7, dtype=DTYPE),
            torch.tensor([1.0], dtype=DTYPE),
            soave_redlich_kwong(no_volume_components),
        )

    monkeypatch.setattr(
        viscosity_module,
        "_chung_dilute_viscosity",
        lambda temperature, eos, volume: (
            -torch.ones(
                (*temperature.shape, eos.ncomponents),
                dtype=temperature.dtype,
                device=temperature.device,
            )
        ),
    )
    with pytest.raises(InvalidStateError, match="non-positive viscosity"):
        friction_theory_viscosity(
            torch.tensor(400.0, dtype=DTYPE),
            torch.tensor(1.0e7, dtype=DTYPE),
            torch.tensor([1.0], dtype=DTYPE),
            srk,
        )


def test_methane_reference_against_frozen_independent_values():
    # One batched density scan across four T,P states. Each row must recover
    # its own pressure and independent reference viscosity.
    temperature, pressure, expected = torch.tensor(
        [
            (300.0, 1.0e5, 1.1257424092147265e-5),
            (300.0, 1.0e7, 1.3985981420095590e-5),
            (200.0, 5.0e6, 1.0817631902125182e-5),
            (400.0, 2.0e7, 1.8367241007012082e-5),
        ],
        dtype=DTYPE,
    ).unbind(dim=1)
    density = methane_bwr_density(temperature, pressure)
    torch.testing.assert_close(
        methane_bwr_pressure(temperature, density),
        pressure / 101_325.0,
        rtol=2.0e-11,
        atol=1.0e-10,
    )
    viscosity = methane_viscosity(temperature, density)
    assert viscosity.tolist() == pytest.approx(expected.tolist(), rel=2.0e-12)


def test_methane_density_liquid_branch_autodiff_and_early_stop(monkeypatch):
    temperature = torch.tensor(150.0, dtype=DTYPE, requires_grad=True)
    pressure = torch.tensor(5.0e6, dtype=DTYPE, requires_grad=True)
    calls = 0
    original_pressure = viscosity_module.methane_bwr_pressure

    def counting_pressure(current_temperature, density):
        nonlocal calls
        calls += 1
        return original_pressure(current_temperature, density)

    monkeypatch.setattr(viscosity_module, "methane_bwr_pressure", counting_pressure)
    density = methane_bwr_density(temperature, pressure, phase="liquid")
    assert density > 10.0
    assert calls < 86
    viscosity = methane_viscosity(temperature, density)
    temperature_gradient, pressure_gradient = torch.autograd.grad(
        viscosity,
        (temperature, pressure),
    )
    assert torch.isfinite(temperature_gradient)
    assert torch.isfinite(pressure_gradient)


def test_corresponding_states_pure_methane_identity_and_mixture():
    temperature = torch.tensor(300.0, dtype=DTYPE)
    pressure = torch.tensor(1.0e7, dtype=DTYPE)
    methane = component_set(("methane",), dtype=DTYPE)
    mixture_value = corresponding_states_viscosity(
        temperature,
        pressure,
        torch.tensor([1.0], dtype=DTYPE),
        methane,
    )
    direct = methane_viscosity(
        temperature,
        methane_bwr_density(temperature, pressure),
    )
    torch.testing.assert_close(mixture_value, direct, rtol=5.0e-14, atol=0.0)

    components = component_set(("methane", "n_decane"), dtype=DTYPE)
    heavy = corresponding_states_viscosity(
        temperature,
        pressure,
        torch.tensor([0.7, 0.3], dtype=DTYPE),
        components,
        phase="liquid",
    )
    assert torch.isfinite(heavy)
    assert heavy > 0.0


def test_transport_validation(monkeypatch):
    with pytest.raises(InvalidStateError, match="positive"):
        methane_bwr_density(torch.tensor(0.0), torch.tensor(1.0e5))
    with pytest.raises(ValueError, match="unknown viscosity"):
        methane_bwr_density(
            torch.tensor(300.0),
            torch.tensor(1.0e5),
            phase="solid",
        )
    with pytest.raises(ValueError, match="final component axis"):
        corresponding_states_viscosity(
            torch.tensor(300.0),
            torch.tensor(1.0e5),
            torch.tensor(1.0),
            component_set(("methane",)),
        )
    with pytest.raises(ValueError, match="sizes"):
        corresponding_states_viscosity(
            torch.tensor(300.0),
            torch.tensor(1.0e5),
            torch.tensor([0.5, 0.5]),
            component_set(("methane",)),
        )
    monkeypatch.setattr(
        viscosity_module,
        "methane_bwr_pressure",
        lambda temperature, density: density.new_tensor(0.0),
    )
    with pytest.raises(InvalidStateError, match="no pressure root"):
        methane_bwr_density(torch.tensor(300.0), torch.tensor(1.0e5))


def test_lbc_against_whitson_appendix_b_problem_7_and_autodiff():
    names = (
        "methane",
        "ethane",
        "propane",
        "isobutane",
        "n_butane",
        "isopentane",
        "n_pentane",
        "n_hexane",
        "n_octane",
    )
    composition = torch.tensor(
        [0.875, 0.083, 0.021, 0.006, 0.008, 0.003, 0.002, 0.001, 0.001],
        dtype=DTYPE,
    )
    conversion = 0.028316846592 / 453.59237
    critical_volume = (
        torch.tensor(
            [1.590, 2.370, 3.250, 4.208, 4.080, 4.899, 4.870, 5.929, 7.882],
            dtype=DTYPE,
        )
        * conversion
    )
    density = torch.tensor(0.627 / (1.752 * conversion), dtype=DTYPE)
    coefficients = torch.tensor(
        [0.10230, 0.023364, 0.058533, -0.040758, 0.0093324],
        dtype=DTYPE,
        requires_grad=True,
    )
    viscosity = lbc_viscosity(
        torch.tensor(620.0 / 1.8, dtype=DTYPE),
        density,
        composition,
        component_set(names, dtype=DTYPE),
        critical_volume=critical_volume,
        coefficients=coefficients,
    )
    # Whitson Table B-12 reports 0.0166 cP; intermediate values are rounded.
    assert float((1000.0 * viscosity).detach()) == pytest.approx(0.0166, abs=2.5e-4)
    gradient = torch.autograd.grad(viscosity, coefficients)[0]
    assert torch.isfinite(gradient).all()


def test_lbc_pseudocomponent_volume_and_validation():
    conversion = 0.028316846592 / 453.59237
    volume = lbc_pseudocomponent_critical_volume(
        torch.tensor(0.114, dtype=DTYPE),
        torch.tensor(780.0, dtype=DTYPE),
    )
    assert float(volume / conversion) == pytest.approx(8.0043138, rel=2.0e-7)
    with pytest.raises(ValueError, match="finite and positive"):
        lbc_pseudocomponent_critical_volume(torch.tensor(-1.0), torch.tensor(800.0))


def test_lbc_validation_paths():
    methane = component_set(("methane",))
    temperature = torch.tensor(300.0)
    density = torch.tensor(10.0)
    with pytest.raises(ValueError, match="final component axis"):
        lbc_viscosity(temperature, density, torch.tensor(1.0), methane)
    with pytest.raises(ValueError, match="sizes"):
        lbc_viscosity(temperature, density, torch.tensor([0.5, 0.5]), methane)
    with pytest.raises(InvalidStateError, match="temperature"):
        lbc_viscosity(torch.tensor(0.0), density, torch.tensor([1.0]), methane)
    no_volumes = type(methane)(
        methane.names,
        methane.critical_temperature,
        methane.critical_pressure,
        methane.acentric_factor,
        methane.molar_mass,
    )
    with pytest.raises(ValueError, match="required"):
        lbc_viscosity(temperature, density, torch.tensor([1.0]), no_volumes)
    with pytest.raises(ValueError, match="one value"):
        lbc_viscosity(
            torch.tensor(1.0),
            density,
            torch.tensor([1.0]),
            methane,
            critical_volume=torch.ones(2),
        )
    with pytest.raises(ValueError, match="finite and positive"):
        lbc_viscosity(
            temperature,
            density,
            torch.tensor([1.0]),
            methane,
            critical_volume=torch.tensor([float("nan")]),
        )
    with pytest.raises(ValueError, match="five-element"):
        lbc_viscosity(
            temperature,
            density,
            torch.tensor([1.0]),
            methane,
            coefficients=torch.ones(4),
        )
    with pytest.raises(InvalidStateError, match="non-positive"):
        lbc_viscosity(
            torch.tensor(1.0),
            density,
            torch.tensor([1.0]),
            methane,
            coefficients=torch.zeros(5),
        )


def test_viscosity_regression(num_regression):
    hexane = component_set(("n_hexane",), dtype=DTYPE)
    temperature = torch.tensor([350.0, 400.0, 450.0], dtype=DTYPE)
    pressure = torch.tensor([1.0e6, 1.0e7, 2.0e7], dtype=DTYPE)
    composition = torch.ones((3, 1), dtype=DTYPE)
    pr = peng_robinson_1976(hexane)
    friction = friction_theory_viscosity(
        temperature,
        pressure,
        composition,
        pr,
        phase="liquid",
    )
    corresponding_states = corresponding_states_viscosity(
        temperature,
        pressure,
        composition,
        hexane,
        phase="liquid",
    )
    lbc = lbc_viscosity(
        temperature,
        torch.tensor([4000.0, 5000.0, 6000.0], dtype=DTYPE),
        composition,
        hexane,
    )
    lee = lee_gas_viscosity(
        temperature,
        torch.tensor([10.0, 100.0, 300.0], dtype=DTYPE),
        torch.full((3,), hexane.molar_mass[0], dtype=DTYPE),
    )
    num_regression.check(
        {
            "friction_theory_Pa_s": friction.detach().numpy(),
            "corresponding_states_Pa_s": corresponding_states.detach().numpy(),
            "lbc_Pa_s": lbc.detach().numpy(),
            "lee_gas_Pa_s": lee.detach().numpy(),
        },
        basename="transport_viscosity_outputs",
        default_tolerance={"rtol": 1.0e-5, "atol": 0.0},
    )


def test_muzny_erratum_and_dilute_limit(subtests):
    """Check every published control value in the authors' units."""
    density = torch.tensor([0.0, 50.0, 100.0], dtype=DTYPE, requires_grad=True)
    viscosity = evaluate_muzny_normal_hydrogen_viscosity(density.new_tensor(40.0), density)
    with subtests.test("Muzny et al. (2022), p. 2855"):
        # Half of the last printed digit in each viscosity (microPa s).
        expected = density.new_tensor([1.9772, 5.9905, 49.034])
        rounding = density.new_tensor([5e-5, 5e-5, 5e-4])
        assert torch.all((1e6 * viscosity - expected).abs() <= rounding)
    with subtests.test("initial slope at zero density"):
        # Independent decimal evaluation of Eqs. 3-7, including N_A sigma³/M.
        slope = torch.autograd.grad(viscosity[0], density)[0][0]
        assert slope.item() == pytest.approx(1.7654339379066923e-8, rel=2e-14, abs=0)
    with subtests.test("zero-density calibration at 25 °C, Muzny et al. (2013), p. 975"):
        dilute = evaluate_muzny_normal_hydrogen_viscosity(density.new_tensor(298.15), density[0])
        assert (1e6 * dilute).item() == pytest.approx(8.8997, abs=5e-5)


@pytest.mark.parametrize(("dtype", "rtol"), [(torch.float32, 4e-6), (DTYPE, 3e-14)])
def test_muzny_broadcast_and_negative_liquid_virial_term(dtype, rtol):
    t = torch.tensor([[20.0], [40.0]], dtype=dtype)
    rho = torch.tensor([0.0, 75.0], dtype=dtype)
    values = evaluate_muzny_normal_hydrogen_viscosity(t, rho, parameter_set="muzny")
    assert values.shape == (2, 2)
    assert values.device == t.device
    # At 20 K the initial-density term is negative. Clipping it alters the liquid.
    # Direct summation with 70-digit decimal arithmetic, in microPa s.
    expected = t.new_tensor(
        [[1.0018903448824712, 17.38727754121595], [1.9772121139241344, 13.560864526098506]]
    )
    torch.testing.assert_close(1e6 * values, expected, rtol=rtol, atol=0.0)


def test_muzny_batched_state_derivatives():
    t = torch.tensor([20.0, 33.2, 300.0, 1000.0], dtype=DTYPE, requires_grad=True)
    rho = torch.tensor([75.0, 31.0, 10.0, 20.0], dtype=DTYPE, requires_grad=True)
    # Scale Pa s to microPa s so gradcheck's absolute tolerance resolves the slopes.
    assert torch.autograd.gradcheck(
        lambda t, rho: 1e6 * evaluate_muzny_normal_hydrogen_viscosity(t, rho),
        (t, rho),
        eps=1e-4,
        atol=1e-9,
        rtol=1e-7,
    )


@pytest.mark.parametrize(
    ("temperature", "density"),
    [
        (0.0, 1.0),
        (float("nan"), 1.0),
        (300.0, -1.0),
        (300.0, float("inf")),
        (14.0, 27.0),  # A two-phase bulk density gives a nonphysical homogeneous value.
        (300.0, 1.0e6),  # Overflow in the dense term.
    ],
)
def test_muzny_rejects_invalid_states(temperature, density):
    with pytest.raises(InvalidStateError):
        evaluate_muzny_normal_hydrogen_viscosity(
            torch.tensor([300.0, temperature], dtype=DTYPE),
            torch.tensor([1.0, density], dtype=DTYPE),
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"component": "methane"},
        {"sigma": None},
        {"density_scale": 0.0},
        {"b": [1.0]},
        {"a": [float("nan")] * 5},
    ],
)
def test_muzny_checks_custom_parameter_identity_and_shape(changes):
    source = load_model_parameters("muzny")
    custom = replace(
        source, identifier="transport.test", parameters={**source.as_dict(), **changes}
    )
    with pytest.raises(ParameterDatabaseError, match="Muzny"):
        evaluate_muzny_normal_hydrogen_viscosity(
            torch.tensor(40.0), torch.tensor(50.0), parameter_set=custom
        )


def test_muzny_common_density_bank(num_regression, subtests):
    """Isolate viscosity conventions from the Leachman pressure inversion."""
    path = Path(__file__).with_name("data") / "muzny_hydrogen_viscosity.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 276
    assert {(row["coolprop_version"], row["neqsim_version"]) for row in rows} == {
        ("8.0.0", "3.16.0")
    }

    def series(key):
        return torch.tensor([float(row[key]) for row in rows], dtype=DTYPE)

    t, rho = series("temperature_K"), series("mass_density_kg_m3")
    cp, ns = series("coolprop_viscosity_Pa_s"), series("neqsim_viscosity_Pa_s")
    eta = evaluate_muzny_normal_hydrogen_viscosity(t, rho)
    with subtests.test("published parameters and raw CoolProp values"):
        # N_A differs by 0.71 ppm in the linear term, at most 0.188 ppm in the total.
        torch.testing.assert_close(eta, cp, rtol=2e-7, atol=0.0)

    source = load_model_parameters("muzny")
    with subtests.test("replay CoolProp constants without modifying the published set"):
        parameters = source.as_dict()
        parameters.update(avogadro_constant=6.02214129e23, density_scale=1.0 / 0.011)
        replay = replace(source, identifier="transport.coolprop-replay", parameters=parameters)
        matched = evaluate_muzny_normal_hydrogen_viscosity(t, rho, parameter_set=replay)
        torch.testing.assert_close(matched, cp, rtol=3e-14, atol=0.0)

    with subtests.test("NeqSim difference due to the density-linear term"):
        # Compare the observed shift with the independently returned CoolProp term.
        # The two factors convert the numeric nm³ and kg/m³ convention and the
        # erratum's SI convention to CoolProp's normalization, respectively.
        ratio = (0.00201588 / 1e-27 - 6.022137e23) / 6.02214129e23
        shift = ratio * series("coolprop_initial_density_Pa_s")
        torch.testing.assert_close(eta + shift, ns, rtol=3e-14, atol=0.0)

    with subtests.test("Leachman pressure, density and viscosity closure"):
        eos = leachman_normal_hydrogen(dtype=DTYPE)
        pressure = series("pressure_Pa")
        volume = eos.molar_volume(t, pressure, phase="stable")
        density = eos.molar_mass / volume
        assert torch.all(series("pressure_residual_Pa").abs() <= 1e-10 * pressure)
        torch.testing.assert_close(eos.pressure(t, volume), pressure, rtol=1e-10, atol=0)
        torch.testing.assert_close(density, rho, rtol=1e-10, atol=0)
        from_pressure = evaluate_muzny_normal_hydrogen_viscosity(t, density)
        torch.testing.assert_close(from_pressure, eta, rtol=1e-10, atol=0)

    # One entry per isotherm at 0.1 MPa, plus near-critical and dense states.
    sample = torch.isin(series("pressure_Pa"), t.new_tensor([1e5, 1.3e6, 2e8]))
    num_regression.check(
        {
            "temperature_K": t[sample].numpy(),
            "mass_density_kg_m3": rho[sample].numpy(),
            "muzny_Pa_s": eta[sample].numpy(),
            "coolprop_Pa_s": cp[sample].numpy(),
            "neqsim_Pa_s": ns[sample].numpy(),
        },
        default_tolerance={"rtol": 1e-5, "atol": 0.0},
    )


def test_muzny_hydrogen_experimental_tables(num_regression):
    """Predict from measured T and P only, including every published repeat."""
    data = Path(__file__).with_name("data")
    measurements = []
    for name in ("hydrogen_viscosity_experiments.csv", "nist_thermoml_hydrogen_viscosity.csv"):
        with (data / name).open(encoding="utf-8", newline="") as stream:
            measurements.extend(csv.DictReader(stream))
    with (data / "muzny_experimental_states.csv").open(encoding="utf-8", newline="") as stream:
        software = list(csv.DictReader(stream))
    assert len(software) == len(measurements) == 195

    def column(rows, key):
        return torch.tensor([float(row[key]) for row in rows], dtype=DTYPE)

    t = column(measurements, "temperature_K")
    p = column(measurements, "pressure_Pa")
    observed = column(measurements, "viscosity_Pa_s")
    uncertainty = column(measurements, "expanded_uncertainty_Pa_s")
    # Betken (2024), Table 10, first row in MPa and microPa s. The last
    # ThermoML pressure is in kPa, while viscosity is already in Pa s.
    assert (p[0], observed[0], uncertainty[0]) == (2984180.0, 8.922e-6, 6.2e-8)
    assert (p[-1], observed[-1]) == (701600.0, 1.425e-5)
    assert torch.equal(t, column(software, "temperature_K"))
    assert torch.equal(p, column(software, "pressure_Pa"))
    assert torch.all((observed > 0) & (uncertainty > 0))

    eos = leachman_normal_hydrogen(dtype=DTYPE)
    volume = eos.molar_volume(t, p, phase="stable")
    torch.testing.assert_close(eos.pressure(t, volume), p, rtol=1e-10, atol=0)
    rho = eos.molar_mass / volume
    torch.testing.assert_close(rho, column(software, "mass_density_kg_m3"), rtol=1e-10, atol=0)
    eta = evaluate_muzny_normal_hydrogen_viscosity(t, rho)
    absolute = (eta - observed).abs()
    # All four exceedances belong to Sakoda et al. (2015), using their
    # stated 1.4% expanded uncertainty rather than the archive assessment.
    assert [
        row["point_number"]
        for row, outside in zip(measurements, absolute > uncertainty, strict=True)
        if outside
    ] == ["11", "15", "16", "20"]
    # The generic component entry has no critical volume. Use the physical
    # value from Leachman (2009), Table 7, without fitting transport data.
    components = component_set(("hydrogen",), dtype=DTYPE)
    z = torch.ones_like(t)[:, None]
    vc = eos.critical_density.reciprocal().reshape(1)
    assert vc.item() == 1.0 / 15508.0
    results = {}
    predictions = {
        "muzny": eta,
        "lee": lee_gas_viscosity(t, rho, eos.molar_mass),
        "lbc": lbc_viscosity(t, volume.reciprocal(), z, components, critical_volume=vc),
        "pedersen": corresponding_states_viscosity(t, p, z, components, phase="vapor"),
    }
    for family, factory in (("pr76", peng_robinson_1976), ("srk", soave_redlich_kwong)):
        cubic = factory(components)
        v = cubic.molar_volume(t, p, z, phase="stable")
        torch.testing.assert_close(cubic.pressure(t, v, z), p, rtol=1e-10, atol=0)
        predictions[family] = friction_theory_viscosity(
            t, p, z, cubic, phase="stable", critical_volume=vc
        )
    for name, predicted in (
        *predictions.items(),
        ("coolprop", column(software, "coolprop_viscosity_Pa_s")),
        ("neqsim", column(software, "neqsim_viscosity_Pa_s")),
    ):
        assert predicted.shape == observed.shape
        assert torch.all(torch.isfinite(predicted) & (predicted > 0))
        error = 100.0 * (predicted / observed - 1.0)
        for source in ("betken2024", "betken2025", "owuna2024", "sakoda2015"):
            mask = torch.tensor([row["source"] == source for row in measurements])
            selected = error[mask]
            results[f"{name}_{source}"] = torch.stack(
                [selected.mean(), selected.abs().mean(), selected.abs().max()]
            ).numpy()
    num_regression.check(
        results,
        data_index=["bias_percent", "mean_absolute_percent", "max_absolute_percent"],
        default_tolerance={"rtol": 1e-5, "atol": 0.0},
    )
