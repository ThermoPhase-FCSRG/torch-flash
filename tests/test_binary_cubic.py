"""Binary cubic flash, stability and derivatives on fixed equilibrium branches."""

from __future__ import annotations

import math
from dataclasses import fields

import pytest
import torch

from torch_flash import (
    ChemicalState,
    component_set,
    peng_robinson_1978,
    phase_properties,
    tangent_plane_stability,
    two_phase_flash,
)
from torch_flash.constants import R
from torch_flash.eos.cubic import PR78
from torch_flash.flash import _binary_cubic as binary
from torch_flash.flash._scalar_cubic import scalar_equilibrium


def test_binary_split_and_minimum_across_phase_boundary(
    binary_model, two_phase_state, num_regression
):
    rows = []
    for pressure in (1.0e6, 3.0e6, 8.168e6, 8.2e6, 14e6):
        state = ChemicalState(
            two_phase_state.temperature,
            two_phase_state.pressure.new_tensor(pressure),
            two_phase_state.composition,
        )
        minimum = tangent_plane_stability(binary_model, state)
        flash = two_phase_flash(binary_model, state, raise_on_failure=True)
        assert minimum.converged and flash.converged
        assert flash.diagnostics["solver"] == "binary-pr78"
        assert flash.nphases == (2 if pressure <= 8.168e6 else 1)
        assert minimum.stable == (flash.nphases == 1)
        assert flash.residual_norm <= 1e-12
        fractions = flash.phase_fractions
        compositions = torch.stack([phase.composition for phase in flash.phases])
        assert bool((fractions > 0).all()) and bool((compositions > 0).all())
        torch.testing.assert_close(fractions @ compositions, state.composition, rtol=0, atol=2e-15)
        for phase in flash.phases:
            supplied = ChemicalState(state.temperature, state.pressure, phase.composition)
            expected = phase_properties(binary_model, supplied, phase.kind, caloric=minimum.stable)
            # At 1 MPa, cancellation in the one-root expression is amplified
            # by the steep pressure slope on the liquid branch.
            recovered = binary_model.pressure(
                state.temperature, expected.molar_volume, phase.composition
            )
            torch.testing.assert_close(recovered, state.pressure, rtol=1e-12, atol=0)
            for field in fields(phase):
                if field.name == "phase_identification":
                    assert phase.phase_identification.kind == expected.phase_identification.kind
                    torch.testing.assert_close(
                        phase.phase_identification.criterion_value,
                        expected.phase_identification.criterion_value,
                        rtol=1e-12,
                        atol=0,
                    )
                elif field.name == "kind":
                    assert phase.kind == expected.kind
                else:
                    torch.testing.assert_close(
                        getattr(phase, field.name),
                        getattr(expected, field.name),
                        rtol=1e-11,
                        atol=2e-13,
                    )
        if not minimum.stable:
            liquid, vapor = flash.phases
            assert vapor.composition[0] - liquid.composition[0] > 0.4
            torch.testing.assert_close(
                liquid.log_fugacities, vapor.log_fugacities, rtol=0, atol=1e-12
            )
        rows.append(
            [
                pressure,
                flash.nphases,
                float(minimum.minimum_tpd),
                float(minimum.trial_composition[0]),
                float(fractions[0]),
                float(compositions[0, 0]),
                float(compositions[-1, 0]),
            ]
        )
    names = ("P_Pa", "phase_count", "tpd", "trial_x1", "fraction_0", "first_x1", "last_x1")
    num_regression.check(
        dict(zip(names, torch.tensor(rows, dtype=torch.float64).T.numpy(), strict=True)),
        default_tolerance={"rtol": 1e-10, "atol": 1e-14},
    )


def test_dense_liquid_gibbs_with_adjacent_log_roundings(binary_model, monkeypatch, subtests):
    # PR78 methane/n-butane, 270 K, 1 MPa, x_CH4 fixed at the liquid endpoint.
    # Adjacent float64 results for log1p at this point reproduce the variation
    # across math libraries without relying on the host's rounding choice.
    x = 0.06530495194637731
    eos = binary._parameters(
        270.0,
        1.0e6,
        binary_model.critical_temperature,
        binary_model.critical_pressure,
        binary_model.acentric_factor,
        binary_model.mixing.raw_kij,
        torch.empty(0, dtype=torch.float64),
        binary.coefficients(PR78),
    )

    def gibbs(log_ratio):
        def rounded_log_ratio(argument):
            assert argument == pytest.approx(3.2788653996202393, rel=2e-15, abs=0)
            return log_ratio

        monkeypatch.setattr(binary, "log1p", rounded_log_ratio)
        _, first, second = eos.phase(x, "liquid")
        g_rt = x * (math.log(x) + first + math.log(10.0)) + (1 - x) * (
            math.log(1 - x) + second + math.log(10.0)
        )
        return R * 270.0 * g_rt

    # Independent 70-digit evaluation with the model's float64 constants.
    # Sum Peng and Robinson (1976), Eq. (19), analytically before evaluation:
    # g^R/(RT) = Z - 1 - ln(Z-B) - A ln[(Z+d1 B)/(Z+d2 B)] / [B(d1-d2)].
    # Add sum x_i ln(x_i P/P0) with P0 = 100 kPa. Absolute error in J/mol.
    lower, upper = 1.453687880903527, 1.4536878809035272
    assert math.nextafter(lower, math.inf) == upper
    for log_ratio in (lower, upper):
        with subtests.test(log_ratio=log_ratio):
            assert gibbs(log_ratio) == pytest.approx(0.5173313386362383, rel=0, abs=5e-12)


def test_binary_component_order_and_no_grad(binary_model, two_phase_state):
    reverse = peng_robinson_1978(component_set(("n_butane", "methane")))
    state = ChemicalState(
        two_phase_state.temperature,
        two_phase_state.pressure,
        two_phase_state.composition.new_tensor([0.4, 0.6]),
    )
    normal = two_phase_flash(binary_model, state)
    permuted = ChemicalState(state.temperature, state.pressure, state.composition.flip(0))
    with torch.no_grad():
        other = two_phase_flash(reverse, permuted)
    assert normal.nphases == other.nphases == 2
    assert other.diagnostics["solver"] == "binary-pr78"
    torch.testing.assert_close(normal.phase_fractions, other.phase_fractions, rtol=1e-12, atol=0)
    for first, second in zip(normal.phases, other.phases, strict=True):
        torch.testing.assert_close(
            first.composition, second.composition.flip(0), rtol=1e-12, atol=0
        )


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (0.0, 0.0),  # multiple root
        (PR78.omega_a, PR78.omega_b),  # critical, nearly singular slope
        (PR78.omega_a + 1e-16, PR78.omega_b),
        (0.2281633548325772, 0.03),  # equal residual Gibbs energies at fixed B
        (-1.0, 0.0),  # inadmissible liquid
        (0.5, 0.0),  # no free volume
    ],
)
def test_ambiguous_or_nonphysical_roots_require_general_solver(a, b):
    with pytest.raises(binary._UnresolvedError):
        binary._root(a, b, "stable", PR78.delta1, PR78.delta2)


def test_binary_dispatch_rejects_unsupported_and_unresolved_states(binary_model, two_phase_state):
    t, p, z = two_phase_state.temperature, two_phase_state.pressure, two_phase_state.composition
    for state in (
        ChemicalState(t, p, z.new_tensor([0.0, 1.0])),
        ChemicalState(t.float(), p, z),
        ChemicalState(t, p, z.new_tensor([0.01, 0.99])),
        ChemicalState(t, p.new_tensor(30e6), z),
    ):
        assert scalar_equilibrium(binary_model, state, "split", 1e-8, 100) is None
    for mode in ("stability", "split"):
        assert scalar_equilibrium(binary_model, two_phase_state, mode, 1e-8, 1) is None
    # Explicit starts and iteration budgets retain the tensor solver.
    split = two_phase_flash(
        binary_model,
        two_phase_state,
        check_stability=False,
        initial_k_values=z.new_tensor([4.0, 0.1]),
    )
    assert split.converged and split.nphases == 2 and "solver" not in split.diagnostics


def test_trace_component_retains_its_log_fugacity(binary_model, two_phase_state):
    trace = 1.1e-10
    state = ChemicalState(
        two_phase_state.temperature,
        two_phase_state.pressure.new_tensor(14e6),
        two_phase_state.composition.new_tensor([1 - trace, trace]),
    )
    result = two_phase_flash(binary_model, state, raise_on_failure=True)
    assert result.converged and result.nphases == 1
    phase = result.phases[0]
    expected = phase_properties(binary_model, state, "stable")
    torch.testing.assert_close(phase.composition, state.composition, rtol=1e-14, atol=0)
    torch.testing.assert_close(phase.log_fugacities, expected.log_fugacities, rtol=0, atol=1e-12)


def test_solver_rejects_collapsed_or_inconsistent_output(
    binary_model, two_phase_state, monkeypatch
):
    monkeypatch.setattr(binary._Isotherm, "split", lambda *args: (0.5, 0.5, 1))
    assert scalar_equilibrium(binary_model, two_phase_state, "flash", 1e-8, 100) is None
    monkeypatch.setattr(binary._Isotherm, "split", lambda *args: (0.2, 0.9, 1))
    assert scalar_equilibrium(binary_model, two_phase_state, "flash", 1e-8, 100) is None


def _observables(model, coordinates, calculation, *, tight=False):
    # Scale T and P to make each perturbation meaningful in float64. Both
    # amounts vary independently before ChemicalState normalizes the feed.
    state = ChemicalState(300 * coordinates[0], 1e6 * coordinates[1], coordinates[2:4])
    options = {"tolerance": 1e-12} if tight else {}
    if calculation == "tpd":
        minimum = tangent_plane_stability(model, state, **options)
        assert minimum.converged and not minimum.stable
        assert minimum.minimum_tpd < 0 and 0 < minimum.trial_composition[0] < 1
        return torch.stack((minimum.minimum_tpd, minimum.trial_composition[0]))

    split = two_phase_flash(model, state, check_stability=True, **options)
    assert split.converged and split.nphases == 2
    liquid, vapor = split.phases
    assert 0 < split.phase_fractions[1] < 1 and liquid.composition[0] < vapor.composition[0]
    return torch.stack(
        (
            split.phase_fractions[1],
            liquid.composition[0],
            vapor.composition[0],
            liquid.compressibility_factor,
            1e3 * vapor.molar_volume,
            liquid.log_fugacity_coefficients[0],
            vapor.reduced_gibbs_energy,
        )
    )


@pytest.mark.parametrize("calculation", ["flash", "tpd"])
def test_binary_state_and_interaction_derivatives(binary_components, calculation):
    point = torch.tensor([0.9, 3.0, 1.0, 1.0, 0.0133], dtype=torch.float64)
    off_diagonal = point.new_tensor([[0.0, 1.0], [1.0, 0.0]])

    def values(coordinates, *, tight=False):
        model = peng_robinson_1978(binary_components, kij=coordinates[4] * off_diagonal)
        return _observables(model, coordinates, calculation, tight=tight)

    def objective(coordinates):
        return values(coordinates).sum()

    jacobian = torch.func.jacrev(values)(point)
    torch.testing.assert_close(jacobian, torch.func.jacfwd(values)(point), rtol=1e-10, atol=1e-11)
    # The phase compositions of a binary split at fixed T and P cannot
    # depend on the feed. All outputs are invariant to rescaling both amounts.
    if calculation == "flash":
        torch.testing.assert_close(
            jacobian[1:, 2:4], torch.zeros_like(jacobian[1:, 2:4]), rtol=0, atol=1e-11
        )
    torch.testing.assert_close(jacobian[:, 2], -jacobian[:, 3], rtol=1e-10, atol=1e-11)
    step = 1e-5
    changes = step * torch.eye(point.numel(), dtype=point.dtype)
    centered = torch.stack(
        [
            (values(point + delta, tight=True) - values(point - delta, tight=True)) / (2 * step)
            for delta in changes
        ],
        dim=1,
    )
    torch.testing.assert_close(jacobian, centered, rtol=2e-6, atol=1e-8)

    hessian = torch.func.hessian(objective)(point)
    torch.testing.assert_close(hessian, hessian.T, rtol=1e-9, atol=1e-10)
    direction = point.new_tensor([0.2, -0.4, 0.1, -0.3, 0.5])
    gradient = torch.func.grad(objective)
    product = (gradient(point + step * direction) - gradient(point - step * direction)) / (2 * step)
    torch.testing.assert_close(hessian @ direction, product, rtol=2e-6, atol=1e-8)

    # A shared scalar k12 perturbs both raw entries. Each raw off-diagonal
    # should receive half the scalar gradient, and both diagonal entries zero.
    model = peng_robinson_1978(binary_components, kij=point[4] * off_diagonal, trainable=True)
    loss = _observables(model, point, calculation).sum()
    parameter = model.mixing.raw_kij
    derivative = torch.autograd.grad(loss, parameter, create_graph=True)[0]
    curvature = torch.autograd.grad((derivative * off_diagonal).sum(), parameter)[0]
    torch.testing.assert_close(
        derivative, off_diagonal * jacobian[:, 4].sum() / 2, rtol=1e-10, atol=1e-11
    )
    torch.testing.assert_close(curvature, off_diagonal * hessian[4, 4] / 2, rtol=1e-9, atol=1e-10)


def test_stable_binary_gibbs_derivatives(binary_model):
    temperature = torch.tensor(270.0, dtype=torch.float64, requires_grad=True)
    pressure = torch.tensor(14e6, dtype=torch.float64, requires_grad=True)
    state = ChemicalState(temperature, pressure, temperature.new_tensor([0.5, 0.5]))
    minimum = tangent_plane_stability(binary_model, state)
    assert minimum.converged and minimum.stable
    torch.testing.assert_close(minimum.trial_composition, state.composition, rtol=0, atol=1e-13)
    torch.testing.assert_close(minimum.minimum_tpd, temperature.new_zeros(()), rtol=0, atol=1e-13)
    result = two_phase_flash(binary_model, state, check_stability=True)
    assert result.converged and result.nphases == 1
    phase = result.phases[0]
    gibbs = phase.molar_gibbs_energy
    dg_dt, dg_dp = torch.autograd.grad(gibbs, (temperature, pressure))
    torch.testing.assert_close(dg_dp, phase.molar_volume, rtol=1e-12, atol=0)
    # With the default zero ideal-gas reference enthalpy, h = h^R.
    torch.testing.assert_close(
        gibbs - temperature * dg_dt, phase.residual_enthalpy, rtol=1e-12, atol=0
    )


def test_zero_volume_translation_preserves_forward_tangent(binary_components, two_phase_state):
    def liquid_volume(shift):
        model = peng_robinson_1978(binary_components, volume_translation=shift)
        split = two_phase_flash(model, two_phase_state, check_stability=True, tolerance=1e-12)
        assert split.converged and split.nphases == 2
        return split.phases[0].molar_volume

    # The same P*c_i/(RT) shift cancels from both fugacity equations.
    # Thus the split stays fixed and the liquid volume gains x·c.
    zero = torch.zeros_like(two_phase_state.composition)
    model = peng_robinson_1978(binary_components)
    liquid = two_phase_flash(model, two_phase_state, tolerance=1e-12).phases[0]
    torch.testing.assert_close(
        torch.func.jacfwd(liquid_volume)(zero), liquid.composition, rtol=1e-12, atol=0
    )
