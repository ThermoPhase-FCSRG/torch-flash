"""Physical, numerical and dispatch invariants of the CPU binary PR78 solver."""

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


@pytest.mark.parametrize("log_ratio", [1.453687880903527, 1.4536878809035272])
def test_dense_liquid_gibbs_with_adjacent_log_roundings(binary_model, monkeypatch, log_ratio):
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

    def rounded_log_ratio(argument):
        assert argument == pytest.approx(3.2788653996202393, rel=2e-15, abs=0)
        return log_ratio

    monkeypatch.setattr(binary, "log1p", rounded_log_ratio)
    _, first, second = eos.phase(x, "liquid")
    g_rt = x * (math.log(x) + first + math.log(10.0)) + (1 - x) * (
        math.log(1 - x) + second + math.log(10.0)
    )
    # Independent 70-digit evaluation with the model's float64 constants.
    # Sum Peng and Robinson (1976), Eq. (19), analytically before evaluation:
    # g^R/(RT) = Z - 1 - ln(Z-B) - A ln[(Z+d1 B)/(Z+d2 B)] / [B(d1-d2)].
    # Add sum x_i ln(x_i P/P0) with P0 = 100 kPa. Absolute error in J/mol.
    assert R * 270.0 * g_rt == pytest.approx(0.5173313386362383, rel=0, abs=5e-12)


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
