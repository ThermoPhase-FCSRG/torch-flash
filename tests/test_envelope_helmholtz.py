"""Check Helmholtz coexistence and phase-envelope continuation.

The GERG and EOS-CG integrations follow binary branches through
composition folds and near critical conditions. Controlled scan results
exercise the continuation safeguards without repeating a phase trace.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

import torch_flash.envelope as envelope
from torch_flash.envelope import (
    BinaryBubblePointWithVolumes,
    BinaryVLEPointWithVolumes,
    binary_bubble_point,
    binary_helmholtz_bubble_point,
    binary_helmholtz_vle_point,
    binary_vle_point,
    phase_envelope,
    trace_binary_helmholtz_fixed_composition_boundary,
    trace_binary_helmholtz_pxy_isotherm,
)
from torch_flash.eos import (
    eoscg2021,
    gerg2008,
    gerg2008_hydrogen_2021,
)

DTYPE = torch.float64


@pytest.fixture(scope="module")
def nitrogen_hydrogen():
    return gerg2008_hydrogen_2021(("nitrogen", "hydrogen"))


@pytest.fixture(scope="module")
def methane_hydrogen():
    return gerg2008_hydrogen_2021(("methane", "hydrogen"))


@pytest.mark.parametrize(
    "factory, names, temperature_k, start, end, rtol, pressure_atol, vapor_atol",
    [
        (
            gerg2008_hydrogen_2021,
            ("nitrogen", "hydrogen"),
            90.8,
            [0.79, 0.21],
            [0.75, 0.25],
            3.0e-10,
            2.0e-3,
            2.0e-11,
        ),
        (
            eoscg2021,
            ("carbon_dioxide", "hydrogen"),
            260.0,
            [0.98, 0.02],
            [0.94, 0.06],
            3.0e-8,
            2.0e-2,
            2.0e-9,
        ),
    ],
    ids=["hydrogen_gerg", "eoscg"],
)
def test_volume_bubble_continuation_matches_pressure_form(
    factory, names, temperature_k, start, end, rtol, pressure_atol, vapor_atol
):
    model = factory(names)
    temperature = torch.tensor(temperature_k, dtype=DTYPE)
    initial_liquid = temperature.new_tensor(start)
    continued_liquid = temperature.new_tensor(end)
    bounds = {"minimum_pressure": 1.0e3, "maximum_pressure": 3.0e8}
    initial = binary_helmholtz_bubble_point(model, temperature, initial_liquid, **bounds)
    assert initial.converged
    volume_result = binary_helmholtz_bubble_point(
        model, temperature, continued_liquid, initial_point=initial, **bounds
    )
    pressure_result = binary_bubble_point(
        model,
        temperature,
        continued_liquid,
        initial_pressure=initial.pressure,
        initial_vapor_composition=initial.vapor_composition,
        **bounds,
    )
    assert volume_result.converged and pressure_result.converged
    torch.testing.assert_close(
        volume_result.pressure, pressure_result.pressure, rtol=rtol, atol=pressure_atol
    )
    torch.testing.assert_close(
        volume_result.vapor_composition,
        pressure_result.vapor_composition,
        rtol=rtol,
        atol=vapor_atol,
    )
    temperature_step = torch.tensor(1.0e-4, dtype=DTYPE)

    def continued_pressure(current_temperature):
        return binary_helmholtz_bubble_point(
            model,
            current_temperature,
            continued_liquid,
            initial_point=initial,
            tolerance=1.0e-10,
        ).pressure

    # The eager solve can use the fused chemical potentials. A torch.func
    # transform evaluates the tensor equations at the same Newton tolerance.
    autodiff = torch.func.grad(continued_pressure)(temperature)
    tracked_temperature = temperature.clone().requires_grad_()
    (eager_gradient,) = torch.autograd.grad(
        continued_pressure(tracked_temperature), tracked_temperature
    )
    torch.testing.assert_close(eager_gradient, autodiff, rtol=1.0e-10, atol=0.0)
    finite_difference = (
        continued_pressure(temperature + temperature_step)
        - continued_pressure(temperature - temperature_step)
    ) / (2.0 * temperature_step)
    torch.testing.assert_close(
        autodiff,
        finite_difference,
        rtol=3.0e-8,
        atol=2.0e-3,
    )


def test_hydrogen_tailored_gerg_high_level_pxy_isotherm_and_autodiff(nitrogen_hydrogen):
    fractions = torch.linspace(0.002, 0.47, 5, dtype=DTYPE, requires_grad=True)
    liquid = torch.stack((1.0 - fractions, fractions), dim=-1)
    result = trace_binary_helmholtz_pxy_isotherm(
        nitrogen_hydrogen,
        torch.tensor(90.8, dtype=DTYPE),
        liquid,
        minimum_pressure=1.0e3,
        maximum_pressure=1.05e8,
        max_iterations=25,
    )
    assert result.pressure.shape == (5,)
    assert result.liquid_composition.shape == (5, 2)
    assert result.vapor_composition.shape == (5, 2)
    assert result.iterations.dtype == torch.int64
    assert result.converged.tolist() == [True] * 5
    assert torch.all(result.residual_norm <= 1.0e-8)
    assert torch.all(result.phase_separation > 1.0e-5)
    torch.testing.assert_close(
        result.pressure,
        torch.tensor(
            [
                473604.53876677965,
                4860041.687633225,
                9005470.309133109,
                12691482.24207196,
                15030260.898923744,
            ],
            dtype=DTYPE,
        ),
        rtol=2.0e-10,
        atol=2.0e-3,
    )
    gradient = torch.autograd.grad(result.pressure.sum(), fractions)[0]
    assert torch.isfinite(gradient).all()
    assert torch.all(gradient > 0.0)


def test_nitrogen_hydrogen_trace_rejects_collapse_and_phase_swaps(nitrogen_hydrogen):
    # Beckmüller et al. (2021), Fig. 7. A coarse step can give a root with
    # x ≈ y and small equilibrium residuals before the critical endpoint.
    liquid_hydrogen = 0.002 + 0.978 * torch.linspace(0.0, 1.0, 31, dtype=DTYPE).pow(2.5)
    result = trace_binary_helmholtz_pxy_isotherm(
        nitrogen_hydrogen,
        torch.tensor(70.4, dtype=DTYPE),
        torch.stack((1.0 - liquid_hydrogen, liquid_hydrogen), dim=-1),
        minimum_pressure=1.0e3,
        maximum_pressure=105.0e6,
        max_iterations=40,
        composition_failure_refinement_steps=8,
        continue_in_pressure_on_failure=True,
        pressure_continuation_points=4,
        pressure_failure_refinement_steps=14,
    )
    accepted = result.converged
    pressure = result.pressure[accepted]
    gap = result.vapor_composition[accepted, 1] - result.liquid_composition[accepted, 1]
    assert torch.all(result.residual_norm[accepted] <= 1.0e-8)
    assert torch.all(torch.diff(pressure) > 0.0)
    assert torch.all(gap > 1.0e-5)
    assert torch.all(gap[1:] >= 0.1 * gap[:-1])
    # Solving for a zero eigenvalue of the Helmholtz density Hessian and
    # zero third derivative in its null direction gives Pc = 31.754335 MPa.
    # Allow 2 kPa for the finite continuation steps near the singularity.
    torch.testing.assert_close(
        pressure[-1], torch.tensor(31.754335e6, dtype=DTYPE), rtol=0.0, atol=2.0e3
    )


def test_gerg2008_open_pxy_branch_continues_through_liquid_composition_fold(num_regression):
    parameter = torch.linspace(0.0, 1.0, 61, dtype=DTYPE)
    liquid_hydrogen = 0.002 + (0.98 - 0.002) * parameter.pow(2.5)
    result = trace_binary_helmholtz_pxy_isotherm(
        gerg2008(("nitrogen", "hydrogen")),
        torch.tensor(70.4, dtype=DTYPE),
        torch.stack((1.0 - liquid_hydrogen, liquid_hydrogen), dim=-1),
        minimum_pressure=1.0e3,
        maximum_pressure=105.0e6,
        max_iterations=40,
        composition_failure_refinement_steps=8,
        continue_in_pressure_on_failure=True,
        pressure_continuation_points=10,
    )
    accepted = result.converged
    assert int(accepted.sum()) >= 20
    torch.testing.assert_close(
        result.pressure[accepted][-1],
        torch.tensor(105.0e6, dtype=DTYPE),
        rtol=2.0e-10,
        atol=2.0e-2,
    )
    assert torch.all(result.residual_norm[accepted] <= 1.0e-8)
    accepted_liquid = result.liquid_composition[accepted, 1]
    assert accepted_liquid[-1] < accepted_liquid.max()
    assert result.vapor_composition[accepted, 1][-1] > result.vapor_composition[accepted, 1][-10]
    num_regression.check(
        {
            "pressure_Pa": result.pressure[accepted].numpy(),
            "x_hydrogen": accepted_liquid.numpy(),
            "y_hydrogen": result.vapor_composition[accepted, 1].numpy(),
        },
        default_tolerance={"rtol": 1e-5, "atol": 0},
    )


@pytest.mark.serial
def test_hydrogen_tailored_gerg_pxy_closes_and_resolves_low_pressure_vapor_branch():
    parameter = torch.linspace(0.0, 1.0, 31, dtype=DTYPE)
    liquid_hydrogen = 0.002 + (0.98 - 0.002) * parameter.pow(2.5)
    result = trace_binary_helmholtz_pxy_isotherm(
        gerg2008_hydrogen_2021(("carbon_dioxide", "hydrogen")),
        torch.tensor(235.0, dtype=DTYPE),
        torch.stack((1.0 - liquid_hydrogen, liquid_hydrogen), dim=-1),
        minimum_pressure=1.0e3,
        maximum_pressure=315.0e6,
        max_iterations=40,
        composition_failure_refinement_steps=8,
        continue_in_pressure_on_failure=True,
        pressure_continuation_points=4,
        pressure_failure_refinement_steps=20,
    )
    accepted = result.converged
    liquid = result.liquid_composition[accepted, 1]
    vapor = result.vapor_composition[accepted, 1]
    pressure_MPa = result.pressure[accepted] / 1.0e6
    accepted_separation = result.phase_separation[accepted]
    assert 1.0e-5 < accepted_separation[-1] <= 2.0e-3
    assert torch.all(result.residual_norm[accepted] <= 1.0e-8)
    near_critical = accepted & (result.pressure > 180.0e6)
    near_critical_pressure = result.pressure[near_critical]
    near_critical_separation = result.phase_separation[near_critical]
    assert torch.all(torch.diff(near_critical_pressure) > 0.0)
    assert torch.all(near_critical_separation[1:] >= 0.1 * near_critical_separation[:-1])

    critical_fit = (
        accepted
        & (result.pressure > 180.0e6)
        & (result.phase_separation >= 4.0e-3)
        & (result.phase_separation <= 4.0e-2)
    )
    fit_pressure = result.pressure[critical_fit] / 1.0e6
    squared_separation = result.phase_separation[critical_fit].square()
    assert fit_pressure.numel() >= 4
    design = torch.stack((fit_pressure, torch.ones_like(fit_pressure)), dim=-1)
    slope, intercept = torch.linalg.lstsq(design, squared_separation).solution
    extrapolated_critical_pressure = -intercept / slope * 1.0e6
    torch.testing.assert_close(
        extrapolated_critical_pressure,
        torch.tensor(182.35045e6, dtype=DTYPE),
        rtol=0.0,
        atol=500.0,
    )
    assert torch.abs(result.pressure[accepted][-1] - extrapolated_critical_pressure) <= 2.0e3
    torch.testing.assert_close(liquid[-1], vapor[-1], rtol=0.0, atol=2.0e-3)
    low_pressure_vapor = vapor[pressure_MPa <= 30.0]
    assert torch.abs(torch.diff(low_pressure_vapor)).max() <= 0.15


@pytest.fixture(scope="module")
def hydrogen_tailored_gerg_near_critical_initial():
    model = gerg2008_hydrogen_2021(("carbon_dioxide", "hydrogen"))
    temperature = torch.tensor(235.0, dtype=DTYPE)
    base_pressure = torch.tensor(182.102477069e6, dtype=DTYPE)
    liquid = torch.tensor([0.3804500250285683, 0.6195499749714317], dtype=DTYPE)
    vapor = torch.tensor([0.34463638514213485, 0.6553636148578652], dtype=DTYPE)
    initial = BinaryVLEPointWithVolumes(
        temperature,
        base_pressure,
        liquid,
        vapor,
        0,
        True,
        torch.tensor(0.0, dtype=DTYPE),
        torch.tensor(2.8010879336186383e-5, dtype=DTYPE),
        torch.tensor(2.794423012530755e-5, dtype=DTYPE),
    )
    return model, temperature, initial


@settings(max_examples=8, deadline=None, derandomize=True)
@given(
    pressure_mpa=st.floats(
        min_value=181.98,
        max_value=182.25,
        allow_nan=False,
        allow_infinity=False,
    ),
    liquid_shift=st.floats(
        min_value=-2.0e-4,
        max_value=2.0e-4,
        allow_nan=False,
        allow_infinity=False,
    ),
    vapor_shift=st.floats(
        min_value=-2.0e-4,
        max_value=2.0e-4,
        allow_nan=False,
        allow_infinity=False,
    ),
    liquid_volume_scale=st.floats(
        min_value=0.995,
        max_value=1.005,
        allow_nan=False,
        allow_infinity=False,
    ),
    vapor_volume_scale=st.floats(
        min_value=0.995,
        max_value=1.005,
        allow_nan=False,
        allow_infinity=False,
    ),
)
def test_hydrogen_tailored_gerg_vle_retains_near_critical_branch_under_perturbations(
    hydrogen_tailored_gerg_near_critical_initial,
    pressure_mpa,
    liquid_shift,
    vapor_shift,
    liquid_volume_scale,
    vapor_volume_scale,
):
    model, temperature, base = hydrogen_tailored_gerg_near_critical_initial
    liquid_hydrogen = base.liquid_composition[1] + liquid_shift
    vapor_hydrogen = base.vapor_composition[1] + vapor_shift
    liquid = torch.stack((1.0 - liquid_hydrogen, liquid_hydrogen))
    vapor = torch.stack((1.0 - vapor_hydrogen, vapor_hydrogen))
    initial = replace(
        base,
        liquid_composition=liquid,
        vapor_composition=vapor,
        liquid_molar_volume=base.liquid_molar_volume * liquid_volume_scale,
        vapor_molar_volume=base.vapor_molar_volume * vapor_volume_scale,
    )
    pressure = torch.tensor(pressure_mpa * 1.0e6, dtype=DTYPE)
    result = binary_helmholtz_vle_point(
        model,
        temperature,
        pressure,
        initial,
        max_iterations=40,
        minimum_phase_separation=1.0e-4,
    )
    assert result.converged
    assert result.residual_norm <= 1.0e-8
    assert result.vapor_composition[1] > result.liquid_composition[1]
    assert result.vapor_composition[1] - result.liquid_composition[1] > 1.0e-2
    torch.testing.assert_close(result.liquid_composition.sum(), torch.tensor(1.0, dtype=DTYPE))
    torch.testing.assert_close(result.vapor_composition.sum(), torch.tensor(1.0, dtype=DTYPE))


@pytest.fixture(scope="module")
def nitrogen_hydrogen_bubble():
    """Read-only starting point for the nitrogen-hydrogen VLE checks."""
    model = gerg2008(("nitrogen", "hydrogen"))
    temperature = torch.tensor(70.4, dtype=DTYPE)
    initial = binary_helmholtz_bubble_point(
        model,
        temperature,
        torch.tensor([0.942, 0.058], dtype=DTYPE),
        minimum_pressure=1.0e3,
        maximum_pressure=105.0e6,
    )
    assert initial.converged
    return model, temperature, initial


def test_helmholtz_volume_jacobians_match_residual_autodiff(nitrogen_hydrogen_bubble, monkeypatch):
    _, temperature, initial = nitrogen_hydrogen_bubble
    model = gerg2008(("nitrogen", "hydrogen"), trainable=True)
    temperature = temperature.clone().requires_grad_()
    pressure = temperature.new_tensor(40.0e6)
    solve = envelope.damped_newton
    sizes = []

    def check_jacobian(residual, variables, **options):
        # Isolate the partials of this Newton system from earlier pressure matches.
        state = variables.detach().requires_grad_()
        sizes.append(state.numel())
        actual = options["jacobian_function"](state)
        expected = torch.func.jacrev(residual)(state)
        torch.testing.assert_close(actual, expected, rtol=1.0e-10, atol=1.0e-11)
        inputs = (state, temperature, model.gamma_temperature)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), inputs),
            torch.autograd.grad(expected.sum(), inputs),
            rtol=1.0e-10,
            atol=1.0e-11,
        )
        return solve(residual, variables, **options)

    monkeypatch.setattr(envelope, "damped_newton", check_jacobian)
    assert binary_helmholtz_vle_point(model, temperature, pressure, initial).converged
    assert binary_helmholtz_bubble_point(
        model, temperature, initial.liquid_composition, initial_point=initial
    ).converged
    assert sizes == [1, 1, 4, 3]
    initialized = binary_bubble_point(
        model,
        temperature,
        initial.liquid_composition,
        initial_pressure=initial.pressure,
        initial_vapor_composition=initial.vapor_composition,
    )
    assert initialized.converged
    assert sizes[-1] == 2

    # User-supplied equations must keep the Jacobian of the actual residual.
    for name in ("pressure", "residual_helmholtz_rt"):
        with monkeypatch.context() as patch:
            patch.setattr(model, name, getattr(model, name))
            assert envelope._helmholtz_volume_jacobian(model, temperature, pressure) is None
            assert (
                envelope._helmholtz_bubble_jacobian(model, temperature, initial.liquid_composition)
                is None
            )


def test_bubble_residual_keeps_fitted_tables_and_retries_unavailable_kernel(
    nitrogen_hydrogen_bubble, monkeypatch
):
    model, temperature, initial = nitrogen_hydrogen_bubble
    liquid = temperature.new_tensor([0.944, 0.056])
    fitted = gerg2008(model.names, trainable=True)
    tracked = binary_helmholtz_bubble_point(fitted, temperature, liquid, initial_point=initial)
    assert tracked.converged
    (gradient,) = torch.autograd.grad(tracked.pressure, fitted.gamma_temperature)
    assert torch.isfinite(gradient).all() and gradient.abs().max() > 0

    # A singular trial can make the scalar evaluator decline the state.
    # Retry the same iterate with tensor equations, keeping both volumes.
    unavailable = SimpleNamespace(evaluate=lambda *args: None)
    monkeypatch.setattr(envelope._helmholtz_cpu, "_kernel", lambda *args, **kwargs: unavailable)
    plain = binary_helmholtz_bubble_point(model, temperature, liquid, initial_point=initial)
    assert plain.converged
    torch.testing.assert_close(plain.pressure, tracked.pressure, rtol=1e-10, atol=0)
    torch.testing.assert_close(
        plain.liquid_molar_volume, tracked.liquid_molar_volume, rtol=1e-10, atol=0
    )
    torch.testing.assert_close(
        plain.vapor_molar_volume, tracked.vapor_molar_volume, rtol=1e-10, atol=0
    )


def test_helmholtz_volume_vle_point_matches_pressure_form(nitrogen_hydrogen_bubble):
    model, temperature, initial = nitrogen_hydrogen_bubble
    pressure = torch.tensor(40.0e6, dtype=DTYPE, requires_grad=True)
    volume_result = binary_helmholtz_vle_point(
        model,
        temperature,
        pressure,
        initial,
        max_iterations=40,
    )
    pressure_result = binary_vle_point(
        model,
        temperature,
        pressure,
        initial.liquid_composition,
        initial.vapor_composition,
        max_iterations=40,
    )
    assert volume_result.converged and pressure_result.converged
    assert volume_result.liquid_molar_volume > 0.0
    assert volume_result.vapor_molar_volume > 0.0
    torch.testing.assert_close(
        volume_result.liquid_composition,
        pressure_result.liquid_composition,
        rtol=3.0e-8,
        atol=2.0e-9,
    )
    torch.testing.assert_close(
        volume_result.vapor_composition,
        pressure_result.vapor_composition,
        rtol=3.0e-8,
        atol=2.0e-9,
    )
    assert volume_result.residual_norm <= 1.0e-8
    pressure_gradient = torch.autograd.grad(
        volume_result.vapor_composition[0],
        pressure,
    )[0]
    assert torch.isfinite(pressure_gradient)
    assert pressure_gradient != 0.0


def test_helmholtz_volume_vle_point_validates_inputs(nitrogen_hydrogen_bubble):
    model, temperature, initial = nitrogen_hydrogen_bubble
    pressure = torch.tensor(40.0e6, dtype=DTYPE)
    with pytest.raises(TypeError, match="Helmholtz pressure method"):
        binary_helmholtz_vle_point(object(), temperature, pressure, initial)
    with pytest.raises(ValueError, match="temperature"):
        binary_helmholtz_vle_point(model, temperature.reshape(1), pressure, initial)
    with pytest.raises(ValueError, match="pressure"):
        binary_helmholtz_vle_point(model, temperature, pressure.reshape(1), initial)
    invalid_liquid = replace(
        initial,
        liquid_composition=torch.tensor([0.2, 0.3, 0.5], dtype=DTYPE),
    )
    with pytest.raises(ValueError, match="compositions"):
        binary_helmholtz_vle_point(model, temperature, pressure, invalid_liquid)
    invalid_vapor = replace(
        initial,
        vapor_composition=torch.tensor([1.0, 0.0], dtype=DTYPE),
    )
    with pytest.raises(ValueError, match="compositions"):
        binary_helmholtz_vle_point(model, temperature, pressure, invalid_vapor)
    invalid_volume = replace(
        initial,
        liquid_molar_volume=torch.tensor(torch.nan, dtype=DTYPE),
    )
    with pytest.raises(ValueError, match="molar volumes"):
        binary_helmholtz_vle_point(model, temperature, pressure, invalid_volume)
    with pytest.raises(ValueError, match="tolerance"):
        binary_helmholtz_vle_point(model, temperature, pressure, initial, tolerance=0.0)
    with pytest.raises(ValueError, match="max_iterations"):
        binary_helmholtz_vle_point(model, temperature, pressure, initial, max_iterations=0)
    with pytest.raises(ValueError, match="phase separation"):
        binary_helmholtz_vle_point(
            model,
            temperature,
            pressure,
            initial,
            minimum_phase_separation=-1.0,
        )


def test_helmholtz_volume_vle_pressure_matching_rejects_worse_density_step(
    monkeypatch,
    hydrogen_tailored_gerg_near_critical_initial,
):
    model, temperature, initial = hydrogen_tailored_gerg_near_critical_initial
    pressure = torch.tensor(182.0e6, dtype=DTYPE)
    density_correction_calls = 0

    def rejected_density_correction(residual_function, variables, **options):
        del options
        nonlocal density_correction_calls
        residual = residual_function(variables)
        if variables.numel() == 1:
            density_correction_calls += 1
            residual_norm = residual.abs().max() + 1.0
        else:
            residual_norm = residual.abs().max()
        return SimpleNamespace(
            solution=variables,
            residual=residual,
            residual_norm=residual_norm,
            iterations=1,
            converged=False,
        )

    monkeypatch.setattr(envelope, "damped_newton", rejected_density_correction)
    result = binary_helmholtz_vle_point(
        model,
        temperature,
        pressure,
        initial,
    )
    assert density_correction_calls == 2
    assert not result.converged


def test_helmholtz_volume_bubble_point_validates_inputs(
    hydrogen_tailored_gerg_near_critical_initial,
):
    model, temperature, initial = hydrogen_tailored_gerg_near_critical_initial
    liquid = initial.liquid_composition
    with pytest.raises(TypeError, match="Helmholtz pressure method"):
        binary_helmholtz_bubble_point(object(), temperature, liquid)
    with pytest.raises(ValueError, match="two-component"):
        binary_helmholtz_bubble_point(model, temperature, torch.tensor([0.2, 0.3, 0.5]))
    with pytest.raises(ValueError, match="finite and positive"):
        binary_helmholtz_bubble_point(model, temperature, torch.tensor([1.0, 0.0]))
    with pytest.raises(ValueError, match="minimum binary bubble pressure"):
        binary_helmholtz_bubble_point(
            model,
            temperature,
            liquid,
            minimum_pressure=torch.tensor([1.0e3], dtype=DTYPE),
        )
    with pytest.raises(ValueError, match="below maximum"):
        binary_helmholtz_bubble_point(
            model,
            temperature,
            liquid,
            minimum_pressure=2.0e6,
            maximum_pressure=1.0e6,
        )
    invalid_vapor = replace(
        initial,
        vapor_composition=torch.tensor([0.2, 0.3, 0.5], dtype=DTYPE),
    )
    with pytest.raises(ValueError, match="vapor composition"):
        binary_helmholtz_bubble_point(
            model,
            temperature,
            liquid,
            initial_point=invalid_vapor,
        )
    invalid_volume = replace(
        initial,
        vapor_molar_volume=torch.tensor(torch.nan, dtype=DTYPE),
    )
    with pytest.raises(ValueError, match="molar volumes"):
        binary_helmholtz_bubble_point(
            model,
            temperature,
            liquid,
            initial_point=invalid_volume,
        )


@pytest.mark.serial
def test_gerg_ch4_co2_envelope_continuation_rejects_trivial_branch():
    model = gerg2008(("methane", "carbon_dioxide"))
    temperatures = torch.tensor([230.0, 225.0, 220.0], dtype=DTYPE)
    branches = phase_envelope(
        model,
        temperatures,
        torch.tensor([0.5, 0.5], dtype=DTYPE),
    )

    assert all(point.converged for points in branches.values() for point in points)
    for points in branches.values():
        assert all(float(torch.max(torch.abs(torch.log(point.k_values)))) > 0.1 for point in points)
        assert all(float(point.residual_norm) <= 1.0e-8 for point in points)

    torch.testing.assert_close(
        torch.stack(tuple(point.pressure for point in branches["bubble"])),
        torch.tensor(
            [6_882_489.569132089, 6_394_564.015031207, 5_909_357.895729891],
            dtype=DTYPE,
        ),
        rtol=2.0e-10,
        atol=2.0e-4,
    )
    torch.testing.assert_close(
        torch.stack(tuple(point.pressure for point in branches["dew"])),
        torch.tensor(
            [1_983_899.6943067016, 1_606_977.01573233, 1_291_635.255207501],
            dtype=DTYPE,
        ),
        rtol=2.0e-10,
        atol=2.0e-4,
    )


def _bubble_point(temperature, pressure, liquid, vapor, *, converged=True, iterations=1):
    """Construct a controlled scan result for the continuation and limit checks."""
    return BinaryBubblePointWithVolumes(
        temperature,
        pressure,
        liquid,
        vapor,
        iterations,
        converged,
        liquid.new_tensor(1.0e-10 if converged else 1.0),
        liquid.new_tensor(1.0e-4),
        liquid.new_tensor(1.0e-3),
    )


@pytest.mark.parametrize("accepted_bubble_points", [1, 2])
def test_pressure_continuation_predictor_handles_short_or_repeated_history(
    monkeypatch,
    accepted_bubble_points,
):
    bubble_calls = 0
    predicted_initials = []

    def fake_bubble_point(model, temperature, liquid, **options):
        del model, options
        nonlocal bubble_calls
        bubble_calls += 1
        vapor = torch.stack((liquid[0] - 0.1, liquid[1] + 0.1))
        converged = bubble_calls <= accepted_bubble_points
        return _bubble_point(
            temperature, liquid.new_tensor(1.0e6), liquid, vapor, converged=converged
        )

    def fake_vle_point(model, temperature, pressure, initial_point, **options):
        del model, options
        predicted_initials.append(initial_point)
        return replace(
            initial_point,
            temperature=temperature,
            pressure=pressure,
            converged=False,
            residual_norm=pressure.new_tensor(1.0),
        )

    monkeypatch.setattr(envelope, "binary_helmholtz_bubble_point", fake_bubble_point)
    monkeypatch.setattr(envelope, "binary_helmholtz_vle_point", fake_vle_point)
    liquid_fraction = torch.linspace(0.2, 0.4, accepted_bubble_points + 1, dtype=DTYPE)
    liquid = torch.stack((1.0 - liquid_fraction, liquid_fraction), dim=-1)
    result = trace_binary_helmholtz_pxy_isotherm(
        object(),
        torch.tensor(100.0, dtype=DTYPE),
        liquid,
        maximum_pressure=2.0e6,
        continue_in_pressure_on_failure=True,
        pressure_continuation_points=1,
    )
    assert len(predicted_initials) == 1
    assert result.converged.tolist() == [True] * accepted_bubble_points + [False, False]


def test_high_level_pxy_isotherm_stops_on_failure_and_pressure_limit(monkeypatch):
    calls = 0

    def fake_bubble_point(model, temperature, liquid, **options):
        del model, options
        nonlocal calls
        calls += 1
        converged = calls != 2
        pressure = liquid.new_tensor(1.0e6 * calls)
        vapor = torch.stack((liquid[0] - 0.1, liquid[1] + 0.1))
        return _bubble_point(
            temperature, pressure, liquid, vapor, converged=converged, iterations=2
        )

    monkeypatch.setattr(envelope, "binary_helmholtz_bubble_point", fake_bubble_point)
    liquid = torch.tensor([[0.8, 0.2], [0.7, 0.3], [0.6, 0.4]], dtype=DTYPE)
    failed = trace_binary_helmholtz_pxy_isotherm(
        object(),
        torch.tensor(100.0, dtype=DTYPE),
        liquid,
    )
    assert failed.converged.tolist() == [True, False]

    calls = 0

    def pressure_limited_point(model, temperature, composition, **options):
        del model, options
        nonlocal calls
        calls += 1
        vapor = torch.stack((composition[0] - 0.1, composition[1] + 0.1))
        return _bubble_point(temperature, composition.new_tensor(9.96e6), composition, vapor)

    monkeypatch.setattr(envelope, "binary_helmholtz_bubble_point", pressure_limited_point)
    limited = trace_binary_helmholtz_pxy_isotherm(
        object(),
        torch.tensor(100.0, dtype=DTYPE),
        liquid,
        maximum_pressure=1.0e7,
    )
    assert calls == 1
    assert limited.converged.tolist() == [True]


def test_hydrogen_tailored_gerg_high_level_fixed_composition_boundary(methane_hydrogen):
    result = trace_binary_helmholtz_fixed_composition_boundary(
        methane_hydrogen,
        torch.linspace(155.0, 60.0, 7, dtype=DTYPE),
        torch.tensor([0.5, 0.5], dtype=DTYPE),
        reporting_pressure_limit=70.0e6,
        maximum_pressure=75.0e6,
    )
    assert result.bubble_converged.tolist() == [
        False,
        True,
        True,
        True,
        False,
        False,
        False,
    ]
    assert result.bubble_above_reporting_limit.tolist() == [
        False,
        False,
        False,
        False,
        True,
        True,
        True,
    ]
    assert result.dew_converged.tolist() == [
        True,
        True,
        True,
        True,
        True,
        False,
        False,
    ]
    assert result.dew_below_scan.tolist() == [
        False,
        False,
        False,
        False,
        False,
        True,
        True,
    ]
    torch.testing.assert_close(
        result.bubble_pressure[1:4],
        torch.tensor(
            [31128040.37708861, 41983556.14551598, 63452327.12045838],
            dtype=DTYPE,
        ),
        rtol=3.0e-9,
        atol=3.0e-2,
    )
    torch.testing.assert_close(
        result.dew_pressure[:5],
        torch.tensor(
            [
                3353956.8690104545,
                1398163.4914000928,
                513559.3041102533,
                147002.6978222458,
                26947.28598205394,
            ],
            dtype=DTYPE,
        ),
        rtol=3.0e-9,
        atol=3.0e-3,
    )
    assert torch.all(result.bubble_separation[result.bubble_converged] > 1.0e-5)
    finite_residuals = torch.cat(
        (
            result.bubble_residual[result.bubble_converged],
            result.dew_residual[result.dew_converged],
        )
    )
    assert torch.all(finite_residuals <= 1.0e-8)


def test_fixed_composition_boundary_interpolates_return_crossing(monkeypatch):
    def fake_bubble_point(model, temperature, liquid, **options):
        del model, options
        fraction = float(liquid[1])
        if fraction < 0.01:
            vapor_fraction = 0.3
        elif fraction < 0.1:
            vapor_fraction = 0.7
        else:
            vapor_fraction = 0.3
        vapor = torch.stack(
            (liquid.new_tensor(1.0 - vapor_fraction), liquid.new_tensor(vapor_fraction))
        )
        pressure = liquid.new_tensor(1.0e6 * (1.0 + 5.0 * fraction))
        return _bubble_point(temperature, pressure, liquid, vapor)

    monkeypatch.setattr(envelope, "binary_helmholtz_bubble_point", fake_bubble_point)
    result = trace_binary_helmholtz_fixed_composition_boundary(
        object(),
        torch.tensor([100.0], dtype=DTYPE),
        torch.tensor([0.5, 0.5], dtype=DTYPE),
        reporting_pressure_limit=10.0e6,
        maximum_pressure=11.0e6,
        lean_scan_points=2,
        rich_scan_points=4,
    )
    assert result.dew_converged.tolist() == [True]
    assert result.bubble_converged.tolist() == [True]
    assert 0.0 < float(result.bubble_pressure[0]) < 10.0e6
    assert float(result.bubble_separation[0]) > 0.0


def test_fixed_composition_boundary_retries_failed_initializations(monkeypatch):
    calls_by_state = {}

    def fake_bubble_point(model, temperature, liquid, **options):
        del model
        fraction = round(float(liquid[1]), 8)
        key = (float(temperature), fraction)
        calls_by_state[key] = calls_by_state.get(key, 0) + 1
        initial_point = options.get("initial_point")
        first_state_call = calls_by_state[key] == 1
        first_temperature_start = float(temperature) == 100.0 and fraction < 1.1e-5
        stale_temperature_guess = (
            float(temperature) == 99.0
            and initial_point is not None
            and float(initial_point.temperature) == 100.0
            and fraction > 1.1e-5
        )
        converged = not (
            (first_temperature_start and first_state_call)
            or (stale_temperature_guess and first_state_call)
        )
        vapor_fraction = min(fraction + 0.01, 0.99)
        vapor = torch.stack(
            (liquid.new_tensor(1.0 - vapor_fraction), liquid.new_tensor(vapor_fraction))
        )
        return _bubble_point(
            temperature,
            liquid.new_tensor(2.0e6 + 1.0e5 * fraction),
            liquid,
            vapor,
            converged=converged,
        )

    monkeypatch.setattr(envelope, "binary_helmholtz_bubble_point", fake_bubble_point)
    result = trace_binary_helmholtz_fixed_composition_boundary(
        object(),
        torch.tensor([100.0, 99.0], dtype=DTYPE),
        torch.tensor([0.98, 0.02], dtype=DTYPE),
        reporting_pressure_limit=10.0e6,
        maximum_pressure=11.0e6,
        lean_scan_points=3,
        rich_scan_points=3,
    )
    assert calls_by_state[(100.0, 1.0e-5)] == 2
    assert any(
        count == 2 for (temperature, _), count in calls_by_state.items() if temperature == 99.0
    )
    assert result.bubble_converged.tolist() == [True, True]
    assert result.dew_converged.tolist() == [True, True]


@pytest.mark.parametrize(
    "converged, rich_scan_points",
    [(True, 3), (False, 2)],
    ids=["midscan", "rejected_target"],
)
def test_fixed_composition_boundary_clips_pressure(monkeypatch, converged, rich_scan_points):
    def fake_bubble_point(model, temperature, liquid, **options):
        del model, options
        if converged:
            vapor_fraction = min(float(liquid[1]) + 0.4, 0.99)
            vapor = liquid.new_tensor([1.0 - vapor_fraction, vapor_fraction])
        else:
            vapor = torch.stack((liquid[0] - 0.1, liquid[1] + 0.1))
        return _bubble_point(
            temperature, liquid.new_tensor(12.0e6), liquid, vapor, converged=converged
        )

    monkeypatch.setattr(envelope, "binary_helmholtz_bubble_point", fake_bubble_point)
    result = trace_binary_helmholtz_fixed_composition_boundary(
        object(),
        torch.tensor([100.0], dtype=DTYPE),
        torch.tensor([0.5, 0.5], dtype=DTYPE),
        reporting_pressure_limit=10.0e6,
        maximum_pressure=15.0e6,
        lean_scan_points=2,
        rich_scan_points=rich_scan_points,
    )
    torch.testing.assert_close(result.bubble_pressure, torch.tensor([10.0e6], dtype=DTYPE))
    assert result.bubble_above_reporting_limit.tolist() == [True]
    assert result.bubble_converged.tolist() == [False]


def test_trace_binary_helmholtz_pxy_isotherm_validates_high_level_inputs(
    nitrogen_hydrogen, subtests
):
    temperature = torch.tensor(90.8, dtype=DTYPE)
    valid = {
        "temperature": temperature,
        "liquid_compositions": temperature.new_tensor([[0.8, 0.2]]),
    }
    for invalid, message in (
        ({"temperature": temperature[None]}, "one finite positive temperature"),
        ({"liquid_compositions": torch.tensor([[8, 2]])}, "floating dtype"),
        ({"liquid_compositions": temperature.new_empty((0, 2))}, r"shape \(points, 2\)"),
        ({"liquid_compositions": temperature.new_tensor([[1.0, 0.0]])}, "finite and positive"),
        ({"tolerance": 0.0}, "tolerance"),
        ({"max_iterations": 0}, "max_iterations"),
        ({"minimum_phase_separation": -1.0}, "phase separation"),
        ({"minimum_pressure_step_separation_ratio": 0.0}, "pressure-step separation ratio"),
        ({"minimum_pressure_step_separation_ratio": 1.01}, "pressure-step separation ratio"),
        ({"composition_failure_refinement_steps": -1}, "refinement steps"),
        ({"pressure_continuation_points": 0}, "continuation points"),
        ({"pressure_failure_refinement_steps": -1}, "pressure failure refinement steps"),
        ({"continue_in_pressure_on_failure": True}, "requires maximum_pressure"),
        (
            {
                "continue_in_pressure_on_failure": True,
                "maximum_pressure": 1.0e8,
                "stop_on_failure": False,
            },
            "requires stop_on_failure",
        ),
    ):
        with subtests.test(**invalid), pytest.raises(ValueError, match=message):
            trace_binary_helmholtz_pxy_isotherm(nitrogen_hydrogen, **(valid | invalid))


def test_trace_binary_helmholtz_fixed_composition_boundary_validates_high_level_inputs(
    methane_hydrogen, subtests
):
    temperatures = torch.tensor([100.0], dtype=DTYPE)
    valid = {
        "temperatures": temperatures,
        "overall_composition": temperatures.new_tensor([0.5, 0.5]),
        "reporting_pressure_limit": 70.0e6,
        "maximum_pressure": 75.0e6,
    }
    for invalid, message in (
        ({"temperatures": temperatures.long()}, "nonempty float vector"),
        ({"temperatures": temperatures[None]}, "nonempty float vector"),
        ({"temperatures": temperatures.new_tensor([torch.nan])}, "finite and positive"),
        ({"overall_composition": torch.tensor([1, 1])}, "floating dtype"),
        ({"overall_composition": temperatures.new_tensor([1.0, 0.0])}, "two finite positive"),
        ({"volatile_component_index": 2}, "must be 0 or 1"),
        ({"lean_scan_points": 1}, "at least two"),
        ({"max_iterations": 0}, "max_iterations"),
        ({"minimum_phase_separation": 0.0}, "minimum_phase_separation"),
        ({"reporting_pressure_limit": temperatures.new_tensor([70.0e6])}, "pressure limits"),
        ({"maximum_pressure": 60.0e6}, "minimum < reporting <= maximum"),
        (
            {"overall_composition": temperatures.new_tensor([0.999995, 0.000005])},
            "minimum volatile liquid fraction",
        ),
    ):
        with subtests.test(**invalid), pytest.raises(ValueError, match=message):
            trace_binary_helmholtz_fixed_composition_boundary(methane_hydrogen, **(valid | invalid))
