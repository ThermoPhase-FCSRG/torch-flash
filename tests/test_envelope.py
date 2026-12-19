"""Saturation points, phase-transition solvers and envelope continuation."""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import pytest
import torch

import torch_flash.envelope as envelope
from torch_flash import (
    BinaryThreePhaseInvariantBatch,
    binary_bubble_point,
    binary_bubble_temperature,
    binary_phase_equilibrium_point,
    binary_vle_point,
    component_set,
    continue_phase_transition_branch,
    evaluate_phase_transition_state,
    evaluate_phase_transition_states,
    fixed_vapor_ratio_vle_point,
    peng_robinson_1978,
    phase_transition_pressure,
    predictive_peng_robinson_1978,
    saturation_point,
    solve_batched_phase_transition_pressures,
    trace_binary_pxy_isotherm,
    trace_binary_txy_isobar,
    trace_phase_envelope_set,
    two_phase_flash,
)
from torch_flash.envelope import phase_envelope
from torch_flash.flash.grid import BinaryThreePhaseInvariant
from torch_flash.flash.multiphase import _default_multiphase_k

DATA = Path(__file__).parent / "data"
DTYPE = torch.float64


def test_fixed_vapor_ratio_vle_matches_binary_equilibrium():
    model = peng_robinson_1978(component_set(("hydrogen", "water"), dtype=torch.float64))
    temperature = torch.tensor(323.15, dtype=torch.float64)
    pressure = torch.tensor(10.0e6, dtype=torch.float64)
    result = fixed_vapor_ratio_vle_point(
        model,
        temperature,
        pressure,
        torch.tensor([2.0, 0.0], dtype=torch.float64),
        1,
    )
    reference = binary_phase_equilibrium_point(
        model,
        temperature,
        pressure,
        result.liquid_composition,
        result.vapor_composition,
        phase_kinds=("liquid", "vapor"),
    )
    assert result.converged
    assert result.variable_vapor_component == 1
    assert result.phase_separation > 0.99
    assert result.residual_norm <= 1.0e-8
    torch.testing.assert_close(result.liquid_composition, reference.phase1_composition)
    torch.testing.assert_close(result.vapor_composition, reference.phase2_composition)
    with pytest.raises(ValueError, match="phase kinds"):
        binary_phase_equilibrium_point(
            model,
            temperature,
            pressure,
            result.liquid_composition,
            result.vapor_composition,
            phase_kinds=("liquid", "invalid"),
        )


def test_fixed_vapor_ratio_vle_preserves_ternary_dry_gas_ratio():
    model = peng_robinson_1978(
        component_set(("hydrogen", "nitrogen", "water"), dtype=torch.float64)
    )
    dry_composition = torch.tensor([0.746, 0.254, 0.0], dtype=torch.float64)
    result = fixed_vapor_ratio_vle_point(
        model,
        torch.tensor(298.15, dtype=torch.float64),
        torch.tensor(10.1325e6, dtype=torch.float64),
        dry_composition,
        2,
        initial_liquid_composition=torch.tensor(
            [7.46e-4, 2.54e-4, 0.999],
            dtype=torch.float64,
        ),
        initial_variable_vapor_fraction=torch.tensor(3.85e-4, dtype=torch.float64),
        phase_kinds=("stable", "stable"),
    )
    predicted_dry = result.vapor_composition[:2] / result.vapor_composition[:2].sum()
    assert result.converged
    torch.testing.assert_close(predicted_dry, dry_composition[:2])
    torch.testing.assert_close(
        result.liquid_composition.sum(),
        torch.tensor(1.0, dtype=torch.float64),
    )
    torch.testing.assert_close(
        result.vapor_composition.sum(),
        torch.tensor(1.0, dtype=torch.float64),
    )


@pytest.mark.parametrize(
    ("temperature", "pressure", "dry_composition", "variable_component", "options", "match"),
    [
        (
            torch.tensor([298.15], dtype=torch.float64),
            torch.tensor(1.0e6, dtype=torch.float64),
            torch.tensor([1.0, 0.0], dtype=torch.float64),
            1,
            {},
            "temperature",
        ),
        (
            torch.tensor(298.15, dtype=torch.float64),
            torch.tensor(-1.0e6, dtype=torch.float64),
            torch.tensor([1.0, 0.0], dtype=torch.float64),
            1,
            {},
            "pressure",
        ),
        (
            torch.tensor(298.15, dtype=torch.float64),
            torch.tensor(1.0e6, dtype=torch.float64),
            torch.tensor([1.0, 0.0], dtype=torch.float64),
            1,
            {"tolerance": 0.0},
            "solver controls",
        ),
        (
            torch.tensor(298.15, dtype=torch.float64),
            torch.tensor(1.0e6, dtype=torch.float64),
            torch.tensor([1.0, 0.0], dtype=torch.float64),
            1,
            {"minimum_phase_separation": -1.0},
            "phase separation",
        ),
        (
            torch.tensor(298.15, dtype=torch.float64),
            torch.tensor(1.0e6, dtype=torch.float64),
            torch.tensor([1.0, 0.0], dtype=torch.float64),
            1,
            {"phase_kinds": ("invalid", "vapor")},
            "phase kinds",
        ),
        (
            torch.tensor(298.15, dtype=torch.float64),
            torch.tensor(1.0e6, dtype=torch.float64),
            torch.tensor([1, 0]),
            1,
            {},
            "floating tensor",
        ),
        (
            torch.tensor(298.15, dtype=torch.float64),
            torch.tensor(1.0e6, dtype=torch.float64),
            torch.tensor([1.0, 0.0], dtype=torch.float64),
            2,
            {},
            "outside",
        ),
        (
            torch.tensor(298.15, dtype=torch.float64),
            torch.tensor(1.0e6, dtype=torch.float64),
            torch.tensor([float("nan"), 0.0], dtype=torch.float64),
            1,
            {},
            "finite and nonnegative",
        ),
        (
            torch.tensor(298.15, dtype=torch.float64),
            torch.tensor(1.0e6, dtype=torch.float64),
            torch.tensor([0.9, 0.1], dtype=torch.float64),
            1,
            {},
            "must be zero",
        ),
        (
            torch.tensor(298.15, dtype=torch.float64),
            torch.tensor(1.0e6, dtype=torch.float64),
            torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64),
            2,
            {},
            "positive ratio",
        ),
        (
            torch.tensor(298.15, dtype=torch.float64),
            torch.tensor(1.0e6, dtype=torch.float64),
            torch.tensor([1.0, 0.0], dtype=torch.float64),
            1,
            {
                "initial_liquid_composition": torch.tensor(
                    [1.0, 0.0],
                    dtype=torch.float64,
                )
            },
            "finite positive vector",
        ),
        (
            torch.tensor(298.15, dtype=torch.float64),
            torch.tensor(1.0e6, dtype=torch.float64),
            torch.tensor([1.0, 0.0], dtype=torch.float64),
            1,
            {"initial_variable_vapor_fraction": torch.tensor(1.0)},
            "inside",
        ),
    ],
)
def test_fixed_vapor_ratio_vle_validates_inputs(
    binary_model,
    temperature,
    pressure,
    dry_composition,
    variable_component,
    options,
    match,
):
    with pytest.raises(ValueError, match=match):
        fixed_vapor_ratio_vle_point(
            binary_model,
            temperature,
            pressure,
            dry_composition,
            variable_component,
            **options,
        )


def test_saturation_points_and_envelope(binary_model):
    composition = torch.tensor([0.5, 0.5], dtype=torch.float64)
    temperature = torch.tensor(270.0, dtype=torch.float64)
    bubble = saturation_point(binary_model, temperature, composition, "bubble")
    dew = saturation_point(binary_model, temperature, composition, "dew")
    assert bubble.converged and dew.converged
    assert bubble.pressure > dew.pressure
    branches = phase_envelope(
        binary_model,
        torch.tensor([265.0, 270.0], dtype=torch.float64),
        composition,
    )
    assert set(branches) == {"bubble", "dew"}
    assert len(branches["bubble"]) == 2
    with pytest.raises(ValueError, match="unknown saturation"):
        saturation_point(binary_model, temperature, composition, "solid")
    with pytest.raises(ValueError, match="match composition"):
        saturation_point(
            binary_model,
            temperature,
            composition,
            "bubble",
            initial_pressure=torch.tensor(1.0e6, dtype=torch.float64),
            initial_k_values=torch.tensor([2.0], dtype=torch.float64),
        )
    with pytest.raises(ValueError, match="finite and positive"):
        saturation_point(
            binary_model,
            temperature,
            composition,
            "bubble",
            initial_pressure=torch.tensor(1.0e6, dtype=torch.float64),
            initial_k_values=torch.tensor([2.0, -0.5], dtype=torch.float64),
        )
    with pytest.raises(ValueError, match="pressure must be finite and positive"):
        saturation_point(
            binary_model,
            temperature,
            composition,
            "bubble",
            initial_pressure=torch.tensor(-1.0, dtype=torch.float64),
        )


def test_phase_transition_pressure_matches_binary_bubble_point(binary_model, binary_bubble_270_k):
    composition = torch.tensor([0.5, 0.5], dtype=torch.float64)
    temperature = torch.tensor(270.0, dtype=torch.float64)
    result = phase_transition_pressure(
        binary_model,
        temperature,
        composition,
        initial_pressure=binary_bubble_270_k.pressure * 0.9,
        initial_incipient_composition=binary_bubble_270_k.vapor_composition,
        minimum_pressure=binary_bubble_270_k.pressure * 0.5,
        maximum_pressure=binary_bubble_270_k.pressure * 1.5,
    )

    assert result.converged
    assert result.phase_kinds == ("liquid", "vapor")
    assert result.phase_separation > 0.4
    assert result.residual_norm <= 1.0e-8
    torch.testing.assert_close(result.pressure, binary_bubble_270_k.pressure, rtol=2.0e-9, atol=0.0)
    torch.testing.assert_close(
        result.incipient_composition,
        binary_bubble_270_k.vapor_composition,
        rtol=1.0e-8,
        atol=1.0e-10,
    )


def test_batched_phase_transition_pressures_match_scalar_and_preserve_gradients(
    binary_components,
):
    interaction = torch.tensor(0.02, dtype=torch.float64, requires_grad=True)
    kij = interaction * torch.tensor(
        [[0.0, 1.0], [1.0, 0.0]],
        dtype=torch.float64,
    )
    model = peng_robinson_1978(binary_components, kij=kij)
    composition = torch.tensor([0.5, 0.5], dtype=torch.float64)
    temperatures = torch.tensor([265.0, 270.0], dtype=torch.float64)
    references = tuple(
        binary_bubble_point(model, temperature, composition) for temperature in temperatures
    )
    reference_pressures = torch.stack(tuple(reference.pressure for reference in references))
    reference_compositions = torch.stack(
        tuple(reference.vapor_composition for reference in references)
    )

    result = solve_batched_phase_transition_pressures(
        model,
        temperatures,
        composition.expand(2, -1),
        phase_kinds=("liquid", "vapor"),
        initial_pressure=0.9 * reference_pressures,
        initial_incipient_composition=reference_compositions,
        minimum_pressure=0.5 * reference_pressures,
        maximum_pressure=1.5 * reference_pressures,
    )

    assert result.converged.tolist() == [True, True]
    assert bool(result.solver_converged.all())
    torch.testing.assert_close(
        result.pressure,
        reference_pressures,
        rtol=3.0e-9,
        atol=0.0,
    )
    assert torch.isfinite(torch.autograd.grad(result.pressure.sum(), interaction)[0])


def test_batched_phase_transition_pressures_validate_batch_contract(
    binary_model, binary_bubble_270_k
):
    temperature = torch.tensor([270.0], dtype=torch.float64)
    parent = torch.tensor([[0.5, 0.5]], dtype=torch.float64)
    pressure = binary_bubble_270_k.pressure.reshape(1)
    incipient = binary_bubble_270_k.vapor_composition.reshape(1, 2)

    def solve(**overrides):
        arguments = {
            "phase_kinds": ("liquid", "vapor"),
            "initial_pressure": pressure,
            "initial_incipient_composition": incipient,
        }
        arguments.update(overrides)
        return solve_batched_phase_transition_pressures(
            binary_model,
            temperature,
            parent,
            **arguments,
        )

    with pytest.raises(ValueError, match="temperature"):
        solve_batched_phase_transition_pressures(
            binary_model,
            temperature[0],
            parent,
            phase_kinds=("liquid", "vapor"),
            initial_pressure=pressure,
            initial_incipient_composition=incipient,
        )
    with pytest.raises(ValueError, match="parent composition"):
        solve_batched_phase_transition_pressures(
            binary_model,
            temperature,
            parent[0],
            phase_kinds=("liquid", "vapor"),
            initial_pressure=pressure,
            initial_incipient_composition=incipient,
        )
    with pytest.raises(ValueError, match="at least two"):
        solve_batched_phase_transition_pressures(
            binary_model,
            temperature,
            parent[:, :1],
            phase_kinds=("liquid", "vapor"),
            initial_pressure=pressure,
            initial_incipient_composition=parent[:, :1],
        )
    with pytest.raises(ValueError, match="phase kinds"):
        solve(phase_kinds=("liquid", "invalid"))
    with pytest.raises(ValueError, match="controls"):
        solve(tolerance=0.0)
    with pytest.raises(ValueError, match="finite and positive"):
        solve(initial_pressure=torch.tensor([torch.nan], dtype=torch.float64))
    with pytest.raises(ValueError, match="not broadcastable"):
        solve(minimum_pressure=torch.ones(2, dtype=torch.float64))
    with pytest.raises(ValueError, match="finite and positive"):
        solve(minimum_pressure=-1.0)
    with pytest.raises(ValueError, match="below maximum"):
        solve(minimum_pressure=3.0e6, maximum_pressure=2.0e6)

    result = solve()
    assert result.converged.tolist() == [True]


def test_phase_transition_pressure_rejects_homogeneous_same_root(binary_model):
    composition = torch.tensor([0.4, 0.6], dtype=torch.float64)
    result = phase_transition_pressure(
        binary_model,
        torch.tensor(270.0, dtype=torch.float64),
        composition,
        phase_kinds=("liquid", "liquid"),
        initial_pressure=torch.tensor(3.0e6, dtype=torch.float64),
        initial_incipient_composition=composition,
        minimum_pressure=2.0e6,
        maximum_pressure=4.0e6,
    )

    assert not result.converged
    assert result.residual_norm <= 1.0e-8
    assert result.phase_separation <= 1.0e-6


def test_continue_phase_transition_branch_matches_phase_envelope(binary_model):
    composition = torch.tensor([0.5, 0.5], dtype=torch.float64)
    temperatures = torch.tensor([270.0, 271.0], dtype=torch.float64)
    reference = phase_envelope(
        binary_model,
        temperatures,
        composition,
        kinds=("bubble",),
        accelerated=False,
    )["bubble"]
    initial = phase_transition_pressure(
        binary_model,
        temperatures[0],
        composition,
        initial_pressure=reference[0].pressure,
        initial_incipient_composition=reference[0].incipient_composition,
    )

    continued = continue_phase_transition_branch(
        binary_model,
        temperatures,
        initial,
    )

    assert all(point.converged for point in continued)
    assert all(point.phase_kinds == ("liquid", "vapor") for point in continued)
    torch.testing.assert_close(
        torch.stack(tuple(point.pressure for point in continued)),
        torch.stack(tuple(point.pressure for point in reference)),
        rtol=2.0e-8,
        atol=0.0,
    )


@pytest.fixture
def bubble_seed(binary_bubble_270_k):
    point = binary_bubble_270_k
    return envelope.PhaseTransitionPoint(
        point.temperature,
        point.pressure,
        point.liquid_composition,
        point.vapor_composition,
        ("liquid", "vapor"),
        point.iterations,
        point.converged,
        point.residual_norm,
        torch.max(torch.abs(point.liquid_composition - point.vapor_composition)),
    )


@pytest.mark.parametrize(
    ("temperatures", "converged", "match"),
    [
        (torch.tensor([], dtype=torch.float64), True, "nonempty vector"),
        (torch.tensor([-1.0], dtype=torch.float64), True, "finite and positive"),
        (torch.tensor([270.0], dtype=torch.float64), False, "converged and separated"),
    ],
)
def test_continue_phase_transition_branch_validates_seed_and_grid(
    binary_model, temperatures, converged, match, bubble_seed
):
    initial = replace(bubble_seed, converged=converged)

    with pytest.raises(ValueError, match=match):
        continue_phase_transition_branch(binary_model, temperatures, initial)


def test_continue_phase_transition_branch_records_model_failure(
    binary_model, monkeypatch, bubble_seed
):
    initial = bubble_seed

    def fail_transition(*args, **kwargs):
        raise RuntimeError("trial state failed")

    monkeypatch.setattr(envelope, "phase_transition_pressure", fail_transition)
    result = continue_phase_transition_branch(
        binary_model,
        torch.tensor([271.0], dtype=torch.float64),
        initial,
    )

    assert len(result) == 1
    assert not result[0].converged
    assert torch.isnan(result[0].pressure)
    assert torch.isinf(result[0].residual_norm)


def test_phase_transition_state_evaluation_and_envelope_set(binary_model, binary_bubble_270_k):
    composition = torch.tensor([0.5, 0.5], dtype=torch.float64)
    temperature = torch.tensor(270.0, dtype=torch.float64)
    state = envelope.PhaseTransitionState(
        temperature,
        binary_bubble_270_k.pressure,
        composition,
        "liquid-vapor",
    )

    evaluation = evaluate_phase_transition_state(binary_model, state)
    evaluations = evaluate_phase_transition_states(binary_model, (state, state))
    phase_boundaries = trace_phase_envelope_set(
        binary_model,
        composition,
        torch.tensor([269.0, 270.0], dtype=torch.float64),
    )

    assert evaluation.converged
    assert evaluation.phase_compositions.shape == (1, 2)
    assert len(evaluations) == 2
    assert set(phase_boundaries.vapor_liquid) == {"bubble", "dew"}
    assert not phase_boundaries.liquid_liquid
    torch.testing.assert_close(
        evaluation.pressure, binary_bubble_270_k.pressure, rtol=2.0e-9, atol=0.0
    )


@pytest.mark.parametrize(
    ("state_updates", "options", "match"),
    [
        ({"boundary_kind": "solid-liquid"}, {}, "unknown phase-boundary"),
        ({}, {"tolerance": 0.0}, "controls"),
        ({"temperature": torch.tensor([-1.0], dtype=torch.float64)}, {}, "temperature"),
        ({"reference_pressure": torch.tensor(-1.0, dtype=torch.float64)}, {}, "pressure"),
        (
            {"parent_composition": torch.tensor([1.0, 0.0], dtype=torch.float64)},
            {},
            "composition",
        ),
    ],
)
def test_phase_transition_state_evaluation_validates_inputs(
    binary_model,
    state_updates,
    options,
    match,
):
    values = {
        "temperature": torch.tensor(270.0, dtype=torch.float64),
        "reference_pressure": torch.tensor(2.0e6, dtype=torch.float64),
        "parent_composition": torch.tensor([0.5, 0.5], dtype=torch.float64),
        "boundary_kind": "liquid-vapor",
    }
    values.update(state_updates)
    state = envelope.PhaseTransitionState(**values)

    with pytest.raises(ValueError, match=match):
        evaluate_phase_transition_state(binary_model, state, **options)


def test_phase_transition_state_evaluation_handles_three_phase_and_solver_failures(
    binary_model,
    monkeypatch,
):
    composition = torch.tensor([0.5, 0.5], dtype=torch.float64)
    temperature = torch.tensor(270.0, dtype=torch.float64)
    pressure = torch.tensor(2.0e6, dtype=torch.float64)
    starts = (
        torch.tensor([[0.02, 0.98], [0.70, 0.30], [0.99, 0.01]], dtype=torch.float64),
        torch.tensor([[0.10, 0.90], [0.80, 0.20], [0.995, 0.005]], dtype=torch.float64),
    )
    state = envelope.PhaseTransitionState(
        temperature,
        pressure,
        composition,
        "liquid-liquid-vapor",
        initial_three_phase_compositions=starts,
    )
    calls = 0

    def invariant_result(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("trial state failed")
        return BinaryThreePhaseInvariant(
            temperature,
            pressure * 1.1,
            starts[1],
            pressure.new_tensor(1.0e-10),
            3,
            True,
        )

    monkeypatch.setattr(envelope, "solve_binary_three_phase_invariant", invariant_result)
    result = evaluate_phase_transition_state(binary_model, state)

    assert result.converged
    assert result.phase_compositions.shape == (3, 2)
    assert result.phase_separation > 0.1
    trust_result = evaluate_phase_transition_state(
        binary_model,
        state,
        three_phase_solver="newton-trust-region",
    )
    assert trust_result.converged
    assert trust_result.solver == "trust-region"

    ternary_state = envelope.PhaseTransitionState(
        temperature,
        pressure,
        torch.tensor([0.3, 0.3, 0.4], dtype=torch.float64),
        "liquid-liquid-vapor",
    )
    with pytest.raises(ValueError, match="binary"):
        evaluate_phase_transition_state(binary_model, ternary_state)

    two_phase_state = envelope.PhaseTransitionState(
        temperature,
        pressure,
        composition,
        "liquid-liquid",
        initial_incipient_compositions=(torch.tensor([0.1, 0.9], dtype=torch.float64),),
    )
    monkeypatch.setattr(
        envelope,
        "phase_transition_pressure",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("trial state failed")),
    )
    failed = evaluate_phase_transition_state(binary_model, two_phase_state)
    assert not failed.converged
    assert torch.isnan(failed.pressure)


def test_phase_transition_state_batch_validates_and_reports_failed_candidates(
    binary_model,
    monkeypatch,
):
    temperature = torch.tensor(270.0, dtype=torch.float64)
    pressure = torch.tensor(2.0e6, dtype=torch.float64)
    composition = torch.tensor([0.5, 0.5], dtype=torch.float64)
    liquid_state = envelope.PhaseTransitionState(
        temperature,
        pressure,
        composition,
        "liquid-liquid",
    )
    starts = envelope._default_two_phase_starts(liquid_state)
    assert len(starts) == 5
    torch.testing.assert_close(starts[0], torch.tensor([0.01, 0.99], dtype=torch.float64))
    torch.testing.assert_close(starts[-1], torch.tensor([0.99, 0.01], dtype=torch.float64))

    with pytest.raises(ValueError, match="controls"):
        evaluate_phase_transition_states(binary_model, (liquid_state,), tolerance=0.0)
    with pytest.raises(ValueError, match="three-phase"):
        evaluate_phase_transition_states(
            binary_model,
            (liquid_state,),
            three_phase_solver="invalid",
        )

    ternary_state = envelope.PhaseTransitionState(
        temperature,
        pressure,
        torch.tensor([0.3, 0.3, 0.4], dtype=torch.float64),
        "liquid-liquid-vapor",
    )
    with pytest.raises(ValueError, match="binary"):
        evaluate_phase_transition_states(binary_model, (ternary_state,))

    unknown_state = envelope.PhaseTransitionState(
        temperature,
        pressure,
        composition,
        "solid-liquid",
    )
    with pytest.raises(ValueError, match="unknown"):
        evaluate_phase_transition_states(binary_model, (unknown_state,))

    vapor_state = envelope.PhaseTransitionState(
        temperature,
        pressure,
        composition,
        "liquid-vapor",
        initial_incipient_compositions=(torch.tensor([0.1, 0.9], dtype=torch.float64),),
    )
    monkeypatch.setattr(
        envelope,
        "solve_batched_phase_transition_pressures",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("trial state failed")),
    )
    failed = evaluate_phase_transition_states(binary_model, (vapor_state,))
    assert len(failed) == 1
    assert not failed[0].converged
    assert torch.isnan(failed[0].pressure)


def test_batched_three_phase_trust_region_recovers_remaining_starts(
    binary_model,
    monkeypatch,
):
    temperature = torch.tensor(270.0, dtype=torch.float64)
    pressure = torch.tensor(2.0e6, dtype=torch.float64)
    composition = torch.tensor([0.5, 0.5], dtype=torch.float64)
    states = tuple(
        envelope.PhaseTransitionState(
            temperature + index,
            pressure,
            composition,
            "liquid-liquid-vapor",
        )
        for index in range(2)
    )
    separated = torch.tensor(
        [[0.10, 0.90], [0.80, 0.20], [0.99, 0.01]],
        dtype=torch.float64,
    )
    newton_candidate = envelope.PhaseTransitionEvaluation(
        states[0],
        pressure,
        separated,
        pressure.new_tensor(1.0e-10),
        pressure.new_tensor(0.19),
        3,
        True,
        True,
    )
    candidate_groups = [[newton_candidate], []]
    calls = 0

    def batched_invariant(
        model,
        temperatures,
        initial_pressures,
        initial_compositions,
        **kwargs,
    ):
        nonlocal calls
        del model, initial_compositions, kwargs
        calls += 1
        count = temperatures.shape[0]
        phase_compositions = separated.expand(count, -1, -1).clone()
        converged = torch.ones(count, dtype=torch.bool)
        if calls == 1:
            phase_compositions[1] = torch.tensor(
                [[0.50, 0.50], [0.50, 0.50], [0.50, 0.50]],
                dtype=torch.float64,
            )
            converged[1] = False
        return BinaryThreePhaseInvariantBatch(
            temperatures,
            initial_pressures,
            phase_compositions,
            temperatures.new_full((count,), 1.0e-10),
            torch.ones(count, dtype=torch.int64),
            converged,
        )

    monkeypatch.setattr(
        envelope,
        "solve_batched_binary_three_phase_invariants",
        batched_invariant,
    )
    envelope._batched_trust_region_three_phase_candidates(
        binary_model,
        states,
        (0, 1),
        candidate_groups,
        tolerance=1.0e-8,
        max_iterations=20,
        minimum_phase_separation=2.0e-3,
    )

    assert calls == 2
    assert candidate_groups[0][-1].solver == "trust-region"
    assert candidate_groups[0][-1].converged
    assert not candidate_groups[1][0].converged
    assert candidate_groups[1][-1].converged


def test_scalar_three_phase_trust_region_reports_recovery_failure(
    binary_model,
    monkeypatch,
):
    state = envelope.PhaseTransitionState(
        torch.tensor(270.0, dtype=torch.float64),
        torch.tensor(2.0e6, dtype=torch.float64),
        torch.tensor([0.5, 0.5], dtype=torch.float64),
        "liquid-liquid-vapor",
    )
    monkeypatch.setattr(
        envelope,
        "solve_binary_three_phase_invariant",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("failed")),
    )
    assert (
        envelope._trust_region_three_phase_candidates(
            binary_model,
            state,
            (),
            tolerance=1.0e-8,
            max_iterations=20,
            minimum_phase_separation=2.0e-3,
        )
        == ()
    )


def test_phase_transition_state_evaluation_uses_lazy_vapor_fallback(
    binary_model,
    monkeypatch,
):
    composition = torch.tensor([0.5, 0.5], dtype=torch.float64)
    pressure = torch.tensor(2.0e6, dtype=torch.float64)
    starts = (
        torch.tensor([0.1, 0.9], dtype=torch.float64),
        torch.tensor([0.2, 0.8], dtype=torch.float64),
    )
    state = envelope.PhaseTransitionState(
        torch.tensor(270.0, dtype=torch.float64),
        pressure,
        composition,
        "liquid-vapor",
        initial_incipient_compositions=starts,
    )
    calls = 0

    def transition(*args, **kwargs):
        nonlocal calls
        index = calls
        calls += 1
        return envelope.PhaseTransitionPoint(
            state.temperature,
            pressure * (1.5 if index == 0 else 1.05),
            composition,
            starts[index],
            ("liquid", "vapor"),
            2,
            True,
            pressure.new_tensor(1.0e-10),
            pressure.new_tensor(0.4),
        )

    monkeypatch.setattr(envelope, "phase_transition_pressure", transition)
    lazy = evaluate_phase_transition_state(binary_model, state)
    assert calls == 1
    torch.testing.assert_close(lazy.pressure, pressure * 1.5)

    calls = 0
    exhaustive = evaluate_phase_transition_state(
        binary_model,
        state,
        exhaustive_two_phase_starts=True,
    )
    assert calls == 2
    torch.testing.assert_close(exhaustive.pressure, pressure * 1.05)


def test_trace_phase_envelope_set_orchestrates_distinct_liquid_branches(
    binary_model,
    monkeypatch,
):
    composition = torch.tensor([0.5, 0.5], dtype=torch.float64)
    temperatures = torch.tensor([269.0, 270.0, 271.0], dtype=torch.float64)
    state = envelope.PhaseTransitionState(
        temperatures[1],
        torch.tensor(2.0e6, dtype=torch.float64),
        composition,
        "liquid-liquid",
    )

    def evaluation(pressure):
        return envelope.PhaseTransitionEvaluation(
            state,
            torch.tensor(pressure, dtype=torch.float64),
            torch.tensor([[0.1, 0.9]], dtype=torch.float64),
            torch.tensor(1.0e-10, dtype=torch.float64),
            torch.tensor(0.4, dtype=torch.float64),
            3,
            True,
            True,
        )

    low_seed = evaluation(2.0e6)
    high_seed = evaluation(3.0e6)
    fake_vle = {"bubble": (), "dew": ()}
    monkeypatch.setattr(envelope, "phase_envelope", lambda *args, **kwargs: fake_vle)

    def continuation(model, requested_temperatures, initial_point, **kwargs):
        return tuple(
            envelope.PhaseTransitionPoint(
                temperature,
                initial_point.pressure,
                initial_point.parent_composition,
                initial_point.incipient_composition,
                initial_point.phase_kinds,
                1,
                True,
                initial_point.residual_norm,
                initial_point.phase_separation,
            )
            for temperature in requested_temperatures
        )

    monkeypatch.setattr(envelope, "continue_phase_transition_branch", continuation)
    result = trace_phase_envelope_set(
        binary_model,
        composition,
        temperatures,
        liquid_liquid_seeds=(high_seed, low_seed),
        liquid_liquid_temperatures=temperatures,
    )

    assert result.vapor_liquid == fake_vle
    assert len(result.liquid_liquid) == 2
    assert all(len(branch) == 3 for branch in result.liquid_liquid)

    with pytest.raises(ValueError, match="temperatures"):
        trace_phase_envelope_set(
            binary_model,
            composition,
            temperatures,
            liquid_liquid_seeds=(low_seed,),
        )

    mismatched_state = envelope.PhaseTransitionState(
        temperatures[1],
        torch.tensor(2.0e6, dtype=torch.float64),
        torch.tensor([0.4, 0.6], dtype=torch.float64),
        "liquid-liquid",
    )
    mismatched = envelope.PhaseTransitionEvaluation(
        mismatched_state,
        low_seed.pressure,
        low_seed.phase_compositions,
        low_seed.residual_norm,
        low_seed.phase_separation,
        3,
        True,
        True,
    )
    with pytest.raises(ValueError, match="must match"):
        trace_phase_envelope_set(
            binary_model,
            composition,
            temperatures,
            liquid_liquid_seeds=(mismatched,),
            liquid_liquid_temperatures=temperatures,
        )


def test_trace_phase_envelope_set_closes_vapor_liquid_branches(
    binary_model,
    monkeypatch,
):
    composition = torch.tensor([0.5, 0.5], dtype=torch.float64)
    temperature = torch.tensor(270.0, dtype=torch.float64)
    bubble = saturation_point(binary_model, temperature, composition, "bubble")
    dew = saturation_point(binary_model, temperature, composition, "dew")
    monkeypatch.setattr(
        envelope,
        "phase_envelope",
        lambda *args, **kwargs: {"bubble": (bubble,), "dew": (dew,)},
    )
    calls = []

    def closure(model, parent, seed, targets, **kwargs):
        calls.append((seed.kind, targets))
        return (
            envelope.SaturationPoint(
                seed.temperature + 1.0,
                seed.pressure,
                seed.incipient_composition,
                seed.k_values,
                seed.kind,
                1,
                True,
                seed.residual_norm,
            ),
        )

    monkeypatch.setattr(envelope, "continue_saturation_branch", closure)
    result = trace_phase_envelope_set(
        binary_model,
        composition,
        torch.tensor([270.0], dtype=torch.float64),
        vapor_liquid_closure_points=3,
    )

    assert len(calls) == 2
    assert all(targets.numel() == 3 for _, targets in calls)
    assert all(len(points) == 2 for points in result.vapor_liquid.values())

    with pytest.raises(ValueError, match="closure controls"):
        trace_phase_envelope_set(
            binary_model,
            composition,
            torch.tensor([270.0], dtype=torch.float64),
            vapor_liquid_closure_points=0,
        )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"phase_kinds": ("liquid", "solid")}, "phase kinds"),
        (
            {
                "phase_kinds": ("liquid", "liquid"),
                "initial_pressure": torch.tensor(1.0e6, dtype=torch.float64),
            },
            "initial incipient composition",
        ),
        (
            {"phase_kinds": ("liquid", "liquid")},
            "initial pressure",
        ),
        (
            {
                "minimum_pressure": 2.0e6,
                "maximum_pressure": 1.0e6,
            },
            "minimum phase-transition pressure",
        ),
        ({"minimum_phase_separation": -1.0}, "minimum phase separation"),
        ({"temperature": torch.tensor([-1.0], dtype=torch.float64)}, "temperature"),
        ({"tolerance": 0.0}, "tolerance"),
        (
            {"parent_composition": torch.tensor([1.0], dtype=torch.float64)},
            "multicomponent",
        ),
        (
            {"parent_composition": torch.tensor([1.0, 0.0], dtype=torch.float64)},
            "strictly positive",
        ),
        (
            {"initial_pressure": torch.tensor(-1.0, dtype=torch.float64)},
            "initial phase-transition pressure",
        ),
        (
            {"initial_incipient_composition": torch.tensor([1.0], dtype=torch.float64)},
            "initial incipient composition",
        ),
        ({"minimum_pressure": -1.0}, "minimum phase-transition pressure"),
    ],
)
def test_phase_transition_pressure_validates_inputs(
    binary_model,
    kwargs,
    match,
):
    temperature = kwargs.pop(
        "temperature",
        torch.tensor(270.0, dtype=torch.float64),
    )
    parent_composition = kwargs.pop(
        "parent_composition",
        torch.tensor([0.5, 0.5], dtype=torch.float64),
    )
    with pytest.raises(ValueError, match=match):
        phase_transition_pressure(
            binary_model,
            temperature,
            parent_composition,
            **kwargs,
        )


def test_phase_transition_pressure_requires_explicit_guesses_without_constants(
    binary_model,
    monkeypatch,
):
    monkeypatch.setattr(
        binary_model,
        "critical_temperature",
        torch.full_like(binary_model.critical_temperature, torch.nan),
    )
    with pytest.raises(ValueError, match="critical constants"):
        phase_transition_pressure(
            binary_model,
            torch.tensor(270.0, dtype=torch.float64),
            torch.tensor([0.5, 0.5], dtype=torch.float64),
        )


def test_binary_bubble_temperature_recovers_isothermal_bubble_point(
    binary_model, binary_bubble_270_k
):
    composition = torch.tensor([0.5, 0.5], dtype=torch.float64)
    expected_temperature = torch.tensor(270.0, dtype=torch.float64)

    recovered = binary_bubble_temperature(
        binary_model,
        binary_bubble_270_k.pressure,
        composition,
    )
    bounded = binary_bubble_temperature(
        binary_model,
        binary_bubble_270_k.pressure,
        composition,
        initial_temperature=torch.tensor(260.0, dtype=torch.float64),
        initial_vapor_composition=binary_bubble_270_k.vapor_composition,
        minimum_temperature=240.0,
        maximum_temperature=torch.tensor(300.0, dtype=torch.float64),
    )

    assert recovered.converged and bounded.converged
    assert recovered.phase_separation > 0.4
    torch.testing.assert_close(recovered.temperature, expected_temperature, rtol=2.0e-9, atol=0.0)
    torch.testing.assert_close(
        recovered.vapor_composition,
        binary_bubble_270_k.vapor_composition,
        rtol=2.0e-8,
        atol=2.0e-10,
    )
    torch.testing.assert_close(bounded.temperature, expected_temperature)

    rejected = binary_bubble_temperature(
        binary_model,
        binary_bubble_270_k.pressure,
        composition,
        initial_temperature=expected_temperature,
        initial_vapor_composition=binary_bubble_270_k.vapor_composition,
        minimum_phase_separation=1.0,
    )
    assert not rejected.converged
    assert rejected.residual_norm < 1.0e-8


def test_binary_bubble_temperature_uses_critical_weighted_wilson_fallback(
    binary_model, monkeypatch, binary_bubble_270_k
):
    composition = torch.tensor([0.5, 0.5], dtype=torch.float64)
    monkeypatch.setattr(
        envelope,
        "wilson_k_values",
        lambda components, temperature, pressure: torch.full_like(
            components.critical_temperature,
            2.0,
        ),
    )
    result = binary_bubble_temperature(
        binary_model,
        binary_bubble_270_k.pressure,
        composition,
        max_iterations=1,
    )
    assert torch.isfinite(result.temperature)


@pytest.mark.parametrize(
    ("pressure", "composition", "options", "match"),
    [
        (
            torch.tensor(-1.0, dtype=torch.float64),
            torch.tensor([0.5, 0.5], dtype=torch.float64),
            {},
            "pressure",
        ),
        (
            torch.tensor(1.0e6, dtype=torch.float64),
            torch.tensor([0.5, 0.5, 0.0], dtype=torch.float64),
            {},
            "composition",
        ),
        (
            torch.tensor(1.0e6, dtype=torch.float64),
            torch.tensor([1.0, 0.0], dtype=torch.float64),
            {},
            "composition",
        ),
        (
            torch.tensor(1.0e6, dtype=torch.float64),
            torch.tensor([0.5, 0.5], dtype=torch.float64),
            {"tolerance": 0.0},
            "solver controls",
        ),
        (
            torch.tensor(1.0e6, dtype=torch.float64),
            torch.tensor([0.5, 0.5], dtype=torch.float64),
            {"minimum_phase_separation": -1.0},
            "phase separation",
        ),
        (
            torch.tensor(1.0e6, dtype=torch.float64),
            torch.tensor([0.5, 0.5], dtype=torch.float64),
            {"initial_temperature": torch.tensor(-1.0, dtype=torch.float64)},
            "initial.*temperature",
        ),
        (
            torch.tensor(1.0e6, dtype=torch.float64),
            torch.tensor([0.5, 0.5], dtype=torch.float64),
            {"initial_vapor_composition": torch.tensor([1.0, 0.0], dtype=torch.float64)},
            "vapor composition",
        ),
        (
            torch.tensor(1.0e6, dtype=torch.float64),
            torch.tensor([0.5, 0.5], dtype=torch.float64),
            {"minimum_temperature": -1.0},
            "minimum.*temperature",
        ),
        (
            torch.tensor(1.0e6, dtype=torch.float64),
            torch.tensor([0.5, 0.5], dtype=torch.float64),
            {"maximum_temperature": torch.tensor([300.0], dtype=torch.float64)},
            "maximum.*temperature",
        ),
        (
            torch.tensor(1.0e6, dtype=torch.float64),
            torch.tensor([0.5, 0.5], dtype=torch.float64),
            {"minimum_temperature": 300.0, "maximum_temperature": 200.0},
            "below maximum",
        ),
    ],
)
def test_binary_bubble_temperature_rejects_invalid_inputs(
    binary_model,
    pressure,
    composition,
    options,
    match,
):
    with pytest.raises(ValueError, match=match):
        binary_bubble_temperature(binary_model, pressure, composition, **options)


def test_generic_binary_pxy_and_txy_traces_use_physical_continuation(
    binary_model, binary_bubble_270_k
):
    temperature = torch.tensor(270.0, dtype=torch.float64)
    fractions = torch.tensor([0.45, 0.50, 0.55], dtype=torch.float64)

    pxy = trace_binary_pxy_isotherm(binary_model, temperature, fractions)
    txy = trace_binary_txy_isobar(binary_model, binary_bubble_270_k.pressure, fractions)

    assert bool(pxy.converged.all()) and bool(txy.converged.all())
    assert pxy.pressure.shape == fractions.shape
    assert txy.temperature.shape == fractions.shape
    assert pxy.liquid_composition.shape == (3, 2)
    assert txy.vapor_composition.shape == (3, 2)
    assert pxy.iterations.dtype == torch.int64
    assert txy.converged.dtype == torch.bool
    torch.testing.assert_close(pxy.temperature, temperature)
    torch.testing.assert_close(txy.pressure, binary_bubble_270_k.pressure)
    torch.testing.assert_close(txy.temperature[1], temperature, rtol=2.0e-9, atol=0.0)

    rejected_pxy = trace_binary_pxy_isotherm(
        binary_model,
        temperature,
        fractions[:1],
        initial_pressure=binary_bubble_270_k.pressure,
        initial_vapor_composition=binary_bubble_270_k.vapor_composition,
        minimum_phase_separation=1.0,
    )
    rejected_txy = trace_binary_txy_isobar(
        binary_model,
        binary_bubble_270_k.pressure,
        fractions[:1],
        initial_temperature=temperature,
        initial_vapor_composition=binary_bubble_270_k.vapor_composition,
        minimum_phase_separation=1.0,
    )
    assert not bool(rejected_pxy.converged.any())
    assert not bool(rejected_txy.converged.any())


@pytest.mark.parametrize(
    ("function", "fixed_value", "fractions", "options", "match"),
    [
        (
            trace_binary_pxy_isotherm,
            torch.tensor(-1.0, dtype=torch.float64),
            torch.tensor([0.5], dtype=torch.float64),
            {},
            "temperature",
        ),
        (
            trace_binary_pxy_isotherm,
            torch.tensor(270.0, dtype=torch.float64),
            torch.tensor([], dtype=torch.float64),
            {},
            "fractions",
        ),
        (
            trace_binary_pxy_isotherm,
            torch.tensor(270.0, dtype=torch.float64),
            torch.tensor([0.5], dtype=torch.float64),
            {"minimum_phase_separation": -1.0},
            "phase separation",
        ),
        (
            trace_binary_txy_isobar,
            torch.tensor(-1.0, dtype=torch.float64),
            torch.tensor([0.5], dtype=torch.float64),
            {},
            "pressure",
        ),
        (
            trace_binary_txy_isobar,
            torch.tensor(1.0e6, dtype=torch.float64),
            torch.tensor([0.0], dtype=torch.float64),
            {},
            "fractions",
        ),
        (
            trace_binary_txy_isobar,
            torch.tensor(1.0e6, dtype=torch.float64),
            torch.tensor([0.5], dtype=torch.float64),
            {"minimum_phase_separation": -1.0},
            "phase separation",
        ),
    ],
)
def test_generic_binary_composition_traces_reject_invalid_inputs(
    binary_model,
    function,
    fixed_value,
    fractions,
    options,
    match,
):
    with pytest.raises(ValueError, match=match):
        function(binary_model, fixed_value, fractions, **options)


def test_full_phase_envelope_against_thermopack_baseline(binary_model):
    with (DATA / "thermopack_pr_phase_envelope.csv").open() as stream:
        rows = tuple(csv.DictReader(stream))
    temperatures = torch.tensor(
        [float(row["temperature_K"]) for row in rows],
        dtype=torch.float64,
    )
    result = phase_envelope(
        binary_model,
        temperatures,
        torch.tensor([0.5, 0.5], dtype=torch.float64),
    )
    predicted_pressure = torch.stack(
        tuple(point.pressure for kind in ("bubble", "dew") for point in result[kind])
    )
    reference_pressure = torch.tensor(
        [
            *[float(row["bubble_pressure_Pa"]) for row in rows],
            *[float(row["dew_pressure_Pa"]) for row in rows],
        ],
        dtype=torch.float64,
    )
    predicted_composition = torch.stack(
        tuple(
            point.incipient_composition[0] for kind in ("bubble", "dew") for point in result[kind]
        )
    )
    reference_composition = torch.tensor(
        [
            *[float(row["bubble_y_methane"]) for row in rows],
            *[float(row["dew_x_methane"]) for row in rows],
        ],
        dtype=torch.float64,
    )
    # Independent component databases account for the systematic offset.
    torch.testing.assert_close(
        predicted_pressure,
        reference_pressure,
        rtol=5.0e-2,
        atol=0.0,
    )
    torch.testing.assert_close(
        predicted_composition,
        reference_composition,
        rtol=3.2e-2,
        atol=1.0e-5,
    )


def test_models_without_initialization_constants(two_phase_state, ideal_gas_model):
    model = ideal_gas_model
    with pytest.raises(ValueError, match="critical constants"):
        saturation_point(
            model,
            two_phase_state.temperature,
            two_phase_state.composition,
            "bubble",
        )
    with pytest.raises(ValueError, match="initial K values"):
        two_phase_flash(model, two_phase_state, check_stability=False, max_iterations=1)
    with pytest.raises(ValueError, match="initial K values"):
        _default_multiphase_k(model, two_phase_state)


@pytest.mark.parametrize("fixed_pressure", [True, False])
def test_envelope_reuses_interactions_at_each_trial_state(
    binary_components, fixed_pressure, monkeypatch
):
    model = predictive_peng_robinson_1978(binary_components, trainable=True)
    temperature = torch.tensor(270.0, dtype=torch.float64, requires_grad=True)
    pressure = temperature.new_tensor(3.0e6, requires_grad=True)
    liquid = temperature.new_tensor([0.2, 0.8])
    vapor = temperature.new_tensor([0.95, 0.05])
    cross_a = model.mixing.cross_a
    calls = 0

    def counted(*args):
        nonlocal calls
        calls += 1
        return cross_a(*args)

    def solve():
        if fixed_pressure:
            point = binary_phase_equilibrium_point(
                model, temperature, pressure, liquid, vapor, phase_kinds=("liquid", "vapor")
            )
            value = point.phase1_composition[0] + point.phase2_composition[0]
        else:
            point = binary_bubble_point(model, temperature, temperature.new_tensor([0.5, 0.5]))
            value = point.pressure / 1.0e6
        assert point.converged and point.residual_norm < 1.0e-8
        slope = torch.autograd.grad(value, temperature, create_graph=True)[0]
        curvature = torch.autograd.grad(slope, temperature)[0]
        return value, slope, curvature

    monkeypatch.setattr(model.mixing, "cross_a", counted)
    actual = solve()
    shared_calls = calls
    # An override must keep calling the user-supplied method, separately per phase.
    monkeypatch.setattr(model, "log_fugacity_coefficients", model.log_fugacity_coefficients)
    calls = 0
    expected = solve()
    if fixed_pressure:
        assert shared_calls == 1 and calls > 2
    else:
        assert shared_calls > 1 and calls == 2 * shared_calls
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=5e-14)


def test_saturation_nonfinite_constants_and_exact_initial_k(fixed_k_model):
    temperature = torch.tensor(300.0, dtype=torch.float64)
    model = fixed_k_model
    with pytest.MonkeyPatch.context() as patch:
        invalid = temperature.new_tensor([float("nan"), 400.0])
        patch.setattr(model, "critical_temperature", invalid)
        with pytest.raises(ValueError, match="finite critical constants"):
            saturation_point(model, temperature, temperature.new_tensor([0.5, 0.5]), "bubble")

    point = saturation_point(
        model,
        temperature,
        torch.tensor([1.0 / 3.0, 2.0 / 3.0], dtype=torch.float64),
        "bubble",
        initial_pressure=torch.tensor(1.0e5, dtype=torch.float64),
        initial_k_values=torch.exp(model.log_k),
    )
    assert point.converged
    assert point.residual_norm < 1.0e-12


def test_saturation_substitution_is_projected_to_newton_bounds(fixed_k_model, monkeypatch):
    model = fixed_k_model
    model.log_k = torch.tensor([100.0, -100.0], dtype=torch.float64)
    maximum_pressure = 50.0 * float(torch.max(model.critical_pressure))
    maximum_evaluated_pressure = 0.0
    original = model.log_fugacity_coefficients

    def bounded_fugacity(temperature, pressure, composition, phase="stable"):
        nonlocal maximum_evaluated_pressure
        pressure_value = float(pressure.detach())
        maximum_evaluated_pressure = max(maximum_evaluated_pressure, pressure_value)
        if pressure_value > maximum_pressure * (1.0 + 1.0e-12):
            raise RuntimeError("saturation initializer escaped its pressure bounds")
        return original(temperature, pressure, composition, phase)

    monkeypatch.setattr(model, "log_fugacity_coefficients", bounded_fugacity)
    point = saturation_point(
        model,
        torch.tensor(300.0, dtype=torch.float64),
        torch.tensor([0.5, 0.5], dtype=torch.float64),
        "bubble",
        initial_pressure=torch.tensor(1.0e5, dtype=torch.float64),
        initial_k_values=torch.ones(2, dtype=torch.float64),
        substitution_iterations=2,
        max_iterations=2,
    )
    assert torch.isfinite(point.pressure)
    assert torch.isfinite(point.incipient_composition).all()
    assert maximum_evaluated_pressure <= maximum_pressure * (1.0 + 1.0e-12)


def test_binary_vle_rejects_nonbinary_compositions(binary_model):
    with pytest.raises(ValueError, match="two-component"):
        binary_vle_point(
            binary_model,
            torch.tensor(300.0, dtype=DTYPE),
            torch.tensor(1.0e6, dtype=DTYPE),
            torch.tensor([0.2, 0.3, 0.5], dtype=DTYPE),
            torch.tensor([0.4, 0.6], dtype=DTYPE),
        )


def test_binary_bubble_point_matches_general_saturation_solver(binary_model):
    temperature = torch.tensor(270.0, dtype=torch.float64)
    liquid = torch.tensor([0.2, 0.8], dtype=torch.float64)
    reference = saturation_point(
        binary_model,
        temperature,
        liquid,
        "bubble",
    )
    point = binary_bubble_point(
        binary_model,
        temperature,
        liquid,
        initial_pressure=reference.pressure,
        initial_vapor_composition=reference.incipient_composition,
    )

    assert point.converged
    torch.testing.assert_close(point.pressure, reference.pressure)
    torch.testing.assert_close(point.vapor_composition, reference.incipient_composition)
    torch.testing.assert_close(point.liquid_composition, liquid)


def test_binary_bubble_point_validates_inputs(binary_model):
    temperature = torch.tensor(270.0, dtype=torch.float64)
    liquid = torch.tensor([0.2, 0.8], dtype=torch.float64)
    with pytest.raises(ValueError, match="two-component"):
        binary_bubble_point(
            binary_model,
            temperature,
            torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64),
        )
    with pytest.raises(ValueError, match="liquid composition"):
        binary_bubble_point(
            binary_model,
            temperature,
            torch.tensor([0.0, 1.0], dtype=torch.float64),
        )
    with pytest.raises(ValueError, match="pressure"):
        binary_bubble_point(
            binary_model,
            temperature,
            liquid,
            initial_pressure=torch.tensor(-1.0, dtype=torch.float64),
        )
    with pytest.raises(ValueError, match="vapor composition"):
        binary_bubble_point(
            binary_model,
            temperature,
            liquid,
            initial_vapor_composition=torch.tensor([0.0, 1.0], dtype=torch.float64),
        )
    with pytest.raises(ValueError, match="minimum binary bubble pressure"):
        binary_bubble_point(
            binary_model,
            temperature,
            liquid,
            minimum_pressure=-1.0,
        )
    with pytest.raises(ValueError, match="below maximum"):
        binary_bubble_point(
            binary_model,
            temperature,
            liquid,
            minimum_pressure=2.0e6,
            maximum_pressure=1.0e6,
        )


def test_binary_vle_reports_unfinished_newton_polish(binary_model):
    point = binary_vle_point(
        binary_model,
        torch.tensor(270.0, dtype=DTYPE),
        torch.tensor(3.0e6, dtype=DTYPE),
        torch.tensor([0.2, 0.8], dtype=DTYPE),
        torch.tensor([0.8, 0.2], dtype=DTYPE),
        tolerance=0.0,
        max_iterations=1,
    )
    assert point.iterations == 1
    assert not point.converged
    assert point.residual_norm >= 0.0


def test_binary_vle_rejects_trivial_single_phase_root(binary_model):
    composition = torch.tensor([0.4, 0.6], dtype=DTYPE)
    point = binary_vle_point(
        binary_model,
        torch.tensor(500.0, dtype=DTYPE),
        torch.tensor(1.0e5, dtype=DTYPE),
        composition,
        composition,
    )
    assert point.residual_norm < 1.0e-8
    assert torch.allclose(point.liquid_composition, point.vapor_composition)
    assert not point.converged


def test_binary_vle_rejects_negative_phase_separation(binary_model):
    with pytest.raises(ValueError, match="phase separation"):
        binary_vle_point(
            binary_model,
            torch.tensor(300.0, dtype=DTYPE),
            torch.tensor(1.0e6, dtype=DTYPE),
            torch.tensor([0.2, 0.8], dtype=DTYPE),
            torch.tensor([0.8, 0.2], dtype=DTYPE),
            minimum_phase_separation=-1.0,
        )


class _IdealFugacityModel:
    def log_fugacity_coefficients(self, temperature, pressure, composition, phase="stable"):
        return torch.zeros_like(composition)


class _NoBinaryClosureModel(_IdealFugacityModel):
    def log_fugacity_coefficients(self, temperature, pressure, composition, phase="stable"):
        if phase == "liquid":
            return torch.log(composition.new_tensor([2.0, 3.0]))
        return torch.zeros_like(composition)


@pytest.mark.parametrize("model", [_IdealFugacityModel(), _NoBinaryClosureModel()])
def test_binary_vle_substitution_fallbacks(model):
    point = binary_vle_point(
        model,
        torch.tensor(300.0, dtype=DTYPE),
        torch.tensor(1.0e6, dtype=DTYPE),
        torch.tensor([0.2, 0.8], dtype=DTYPE),
        torch.tensor([0.8, 0.2], dtype=DTYPE),
        max_iterations=1,
    )
    assert not point.converged
