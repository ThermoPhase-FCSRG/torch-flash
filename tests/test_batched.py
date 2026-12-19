"""Batched stability, two-phase flash, input checks and gradient propagation."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch

import torch_flash.flash.batched as batched
from torch_flash import (
    ChemicalState,
    batched_tangent_plane_stability,
    batched_two_phase_flash,
    component_set,
    peng_robinson_1976,
    peng_robinson_1978,
    predictive_peng_robinson_1978,
    soave_redlich_kwong,
    two_phase_flash,
)
from torch_flash.activity import Wilson
from torch_flash.eos.cubic import PR78
from torch_flash.mixing import HuronVidalMixing


@pytest.fixture
def single_state_batch(two_phase_state):
    return ChemicalState(
        two_phase_state.temperature[None],
        two_phase_state.pressure[None],
        two_phase_state.composition,
    )


def test_batched_tangent_plane_stability_matches_scalar_classification(
    binary_model,
    two_phase_state,
):
    temperatures = torch.stack(
        (two_phase_state.temperature, torch.tensor(450.0, dtype=torch.float64))
    )
    pressures = torch.stack((two_phase_state.pressure, torch.tensor(1.0e5, dtype=torch.float64)))
    state = ChemicalState(temperatures, pressures, two_phase_state.composition)
    result = batched_tangent_plane_stability(
        binary_model,
        state,
        max_iterations=80,
    )
    assert result.stable.tolist() == [False, True]
    assert bool(result.converged.all())
    assert result.minimum_tpd[0] < 0.0
    assert result.minimum_tpd[1] >= -1.0e-6
    torch.testing.assert_close(
        result.trial_composition.sum(dim=-1),
        torch.ones(2, dtype=torch.float64),
    )
    assert result.iterations <= 80
    assert bool((result.residual_norm <= 1.0e-7).all())

    common_trials = torch.stack(
        (
            two_phase_state.composition,
            torch.tensor([0.95, 0.05], dtype=torch.float64),
        )
    )
    custom = batched_tangent_plane_stability(
        binary_model,
        state,
        initial_compositions=common_trials,
        max_iterations=80,
    )
    assert custom.minimum_tpd.shape == (2,)
    batched_trials = common_trials[None, :, :].expand(2, -1, -1)
    batched_custom = batched_tangent_plane_stability(
        binary_model,
        state,
        initial_compositions=batched_trials,
        max_iterations=1,
    )
    assert batched_custom.minimum_tpd.shape == (2,)
    assert batched_custom.iterations == 1


@pytest.mark.parametrize(
    ("trials", "match"),
    [
        (torch.ones((2, 3), dtype=torch.float64), "component count"),
        (torch.ones((1, 2, 2), dtype=torch.float64), "shape"),
        (torch.ones(2, dtype=torch.float64), "shape"),
        (torch.tensor([[0.5, -0.5]], dtype=torch.float64), "nonnegative"),
        (torch.zeros((1, 2), dtype=torch.float64), "positive sum"),
    ],
)
def test_batched_tangent_plane_stability_rejects_invalid_trials(
    binary_model,
    two_phase_state,
    trials,
    match,
):
    state = ChemicalState(
        two_phase_state.temperature.repeat(2),
        two_phase_state.pressure.repeat(2),
        two_phase_state.composition,
    )
    with pytest.raises(ValueError, match=match):
        batched_tangent_plane_stability(
            binary_model,
            state,
            initial_compositions=trials,
        )


@pytest.mark.parametrize(
    ("keyword", "value", "match"),
    [
        ("tolerance", 0.0, "tolerance"),
        ("max_iterations", 0, "max_iterations"),
    ],
)
def test_batched_tangent_plane_stability_rejects_invalid_controls(
    binary_model,
    single_state_batch,
    keyword,
    value,
    match,
):
    with pytest.raises(ValueError, match=match):
        batched_tangent_plane_stability(binary_model, single_state_batch, **{keyword: value})


def _model(components, rule):
    interactions = torch.tensor([[0.0, 0.0133], [0.0133, 0.0]], dtype=torch.float64)
    if rule == "quadratic":
        return soave_redlich_kwong(components, kij=interactions, trainable=True)
    if rule == "temperature":
        return peng_robinson_1976(
            components,
            kij_a=interactions,
            kij_b=10.0 * interactions,
            trainable=True,
            trainable_lij=True,
            volume_translation=interactions.new_tensor([2.0e-6, -1.0e-6]),
        )
    if rule == "predictive":
        return predictive_peng_robinson_1978(components, trainable=True)
    activity = Wilson(interactions * 1000.0, interactions.new_ones(2), trainable=True)
    mixing = HuronVidalMixing(activity, delta1=PR78.delta1, delta2=PR78.delta2)
    return peng_robinson_1978(components, mixing=mixing)


@pytest.mark.parametrize("rule", ["quadratic", "temperature", "predictive", "activity"])
@pytest.mark.parametrize("operation", ["stability", "substitution", "newton"])
def test_batch_matches_separate_phases_and_gradients(
    binary_components, monkeypatch, rule, operation
):
    model = _model(binary_components, rule)
    temperature = torch.tensor([264.0, 270.0, 279.0], dtype=torch.float64, requires_grad=True)
    pressure = temperature.new_tensor([2.5e6, 3.0e6, 3.1e6], requires_grad=True)
    feed = temperature.new_tensor([[0.45, 0.55], [0.5, 0.5], [0.55, 0.45]], requires_grad=True)

    def solve():
        state = ChemicalState(temperature, pressure, feed)
        if operation == "stability":
            result = batched_tangent_plane_stability(model, state, max_iterations=5)
            value = result.minimum_tpd
        elif operation == "substitution":
            result = batched_two_phase_flash(
                model,
                state,
                phase_roots=("stable", "stable"),
                substitution_iterations=4,
                newton_iterations=0,
            )
            value = result.vapor_fraction
        else:
            result = batched_two_phase_flash(model, state, substitution_iterations=0)
            assert result.iterations > 1 and bool(result.converged.all())
            value = result.residual_norm
        inputs = (temperature, pressure, feed, *model.parameters())
        return vars(result), torch.autograd.grad(value.sum(), inputs)

    actual, actual_grad = solve()
    # An instance override must still receive individual phase requests.
    calls = []
    original = model.log_fugacity_coefficients

    def separate(t, p, x, phase):
        calls.append((t.shape, p.shape, x.shape))
        return original(t, p, x, phase)

    monkeypatch.setattr(model, "log_fugacity_coefficients", separate)
    expected, expected_grad = solve()
    assert len(calls) > 2
    if operation == "stability":
        assert calls[0] == ((3,), (3,), (3, 2))
        assert calls[1] == ((3, 1), (3, 1), (3, 5, 2))
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-11, atol=2e-13)


def test_predictive_cross_terms_are_local_to_one_solve(binary_components, monkeypatch):
    model = _model(binary_components, "predictive")
    state = ChemicalState(
        torch.tensor([267.0, 270.0], dtype=torch.float64),
        torch.tensor([2.7e6, 3.0e6], dtype=torch.float64),
        torch.tensor([0.5, 0.5], dtype=torch.float64),
    )
    cross_a = Mock(wraps=model.mixing.cross_a)
    monkeypatch.setattr(model.mixing, "cross_a", cross_a)
    result = batched_two_phase_flash(model, state)
    assert result.iterations > 1 and cross_a.call_count == 1
    stability = batched_tangent_plane_stability(model, state)
    assert (
        stability.iterations > 1 and cross_a.call_count == 2
    )  # feed and trials share one evaluation
    with torch.no_grad():
        model.mixing.raw_group_a.mul_(1.01)
    fitted = batched_two_phase_flash(model, state)
    assert cross_a.call_count == 3 and not torch.equal(fitted.k_values, result.k_values)


def test_predictive_ternary_stability_and_split_bank(num_regression):
    components = component_set(("methane", "ethane", "n_butane"))
    model = predictive_peng_robinson_1978(components)
    temperature = torch.linspace(260.0, 280.0, 5, dtype=torch.float64)
    pressure = torch.linspace(2.75e6, 3.2e6, 5, dtype=torch.float64)
    state = ChemicalState(temperature, pressure, temperature.new_tensor([0.45, 0.2, 0.35]))
    stability = batched_tangent_plane_stability(model, state)
    split = batched_two_phase_flash(model, state)
    assert bool((stability.converged & ~stability.stable & split.converged).all())
    beta = split.vapor_fraction[:, None]
    feed = (1 - beta) * split.liquid_composition + beta * split.vapor_composition
    torch.testing.assert_close(feed, state.composition.expand_as(feed), atol=2e-14, rtol=0.0)
    num_regression.check(
        {
            "temperature_K": temperature.numpy(),
            "pressure_Pa": pressure.numpy(),
            "minimum_tpd": stability.minimum_tpd.numpy(),
            "beta": split.vapor_fraction.numpy(),
            "liquid_methane": split.liquid_composition[:, 0].numpy(),
            "vapor_methane": split.vapor_composition[:, 0].numpy(),
        },
        default_tolerance={"rtol": 1e-10, "atol": 0.0},
    )


def test_flash_defaults_regression(binary_components, two_phase_state, num_regression):
    # Compare three batched flashes and one scalar split per mixing rule.
    t = two_phase_state.temperature
    p = two_phase_state.pressure
    z = two_phase_state.composition
    state = ChemicalState(t.new_tensor([264.0, 270.0, 279.0]), p.new_tensor([2.5e6, 3e6, 3.1e6]), z)
    activity = Wilson(t.new_tensor([[0.0, 13.3], [13.3, 0.0]]), t.new_ones(2))
    hv = HuronVidalMixing(activity, delta1=PR78.delta1, delta2=PR78.delta2)
    models = (
        soave_redlich_kwong(binary_components),
        predictive_peng_robinson_1978(binary_components),
        peng_robinson_1978(binary_components, mixing=hv),
    )
    rows = []
    for model in models:
        batch = batched_two_phase_flash(model, state)
        assert bool(batch.converged.all()) and bool((batch.residual_norm <= 1e-8).all())
        beta, x, y = batch.vapor_fraction, batch.liquid_composition, batch.vapor_composition
        balance = (1 - beta[:, None]) * x + beta[:, None] * y
        torch.testing.assert_close(balance, z.expand_as(balance), rtol=0, atol=4e-16)
        assert bool(((beta > 0) & (beta < 1) & (y[:, 0] - x[:, 0] > 0.5)).all())
        rows.append(torch.stack((beta, x[:, 0], y[:, 0]), dim=1))
        scalar = two_phase_flash(
            model,
            two_phase_state,
            initial_k_values=t.new_tensor([3.0, 0.15]),
            raise_on_failure=True,
        )
        assert scalar.converged and scalar.nphases == 2 and scalar.residual_norm <= 1e-8
        rows.append(
            torch.stack(
                (scalar.phase_fractions[1], *(phase.composition[0] for phase in scalar.phases))
            )[None]
        )
    num_regression.check(
        dict(zip(("beta", "x1", "y1"), torch.cat(rows).T.numpy(), strict=True)),
        default_tolerance={"rtol": 1e-11, "atol": 1e-14},
    )


def test_terminal_newton_check_needs_no_jacobian(binary_model, two_phase_state, monkeypatch):
    t, p, z = two_phase_state.temperature, two_phase_state.pressure, two_phase_state.composition
    state = ChemicalState(t.expand(3), p * p.new_tensor([0.85, 1.0, 1.1]), z)
    blocks = Mock(wraps=batched._blocks)
    monkeypatch.setattr(batched, "_blocks", blocks)
    result = batched_two_phase_flash(binary_model, state)
    assert bool(result.converged.all())
    assert 0 < blocks.call_count == result.iterations - 12 - 1
    blocks.reset_mock()
    warm = batched_two_phase_flash(binary_model, state, initial_k_values=result.k_values)
    assert bool(warm.converged.all()) and warm.iterations == 2 and blocks.call_count == 0
    torch.testing.assert_close(warm.vapor_fraction, result.vapor_fraction, rtol=0, atol=3e-16)


def test_batched_stability_uses_final_evaluation_once(
    binary_model, single_state_batch, monkeypatch
):
    log_phi = Mock(wraps=binary_model.log_fugacity_coefficients)
    monkeypatch.setattr(binary_model, "log_fugacity_coefficients", log_phi)
    result = batched_tangent_plane_stability(binary_model, single_state_batch, max_iterations=80)
    assert bool(result.converged.all())
    assert result.iterations < 80
    assert (
        log_phi.call_count == 1 + result.iterations
    )  # one feed evaluation and one per trial batch


def test_batched_newton_counts_each_pass_once(binary_model, single_state_batch, monkeypatch):
    solve = Mock(wraps=torch.linalg.solve)
    monkeypatch.setattr(torch.linalg, "solve", solve)
    result = batched_two_phase_flash(binary_model, single_state_batch, substitution_iterations=0)
    assert bool(result.converged.all())
    assert solve.call_count > 1
    assert result.iterations == solve.call_count + 1  # final convergence check


def test_batched_newton_under_no_grad(binary_model, two_phase_state):
    state = ChemicalState(
        two_phase_state.temperature.new_tensor([267.0, 270.0], requires_grad=True),
        two_phase_state.pressure.new_tensor([2.7e6, 3.0e6]),
        two_phase_state.composition,
    )
    expected = batched_two_phase_flash(binary_model, state, substitution_iterations=0)
    assert expected.iterations > 1  # at least one Jacobian evaluation
    with torch.no_grad():
        actual = batched_two_phase_flash(binary_model, state, substitution_iterations=0)
        assert not torch.is_grad_enabled()
    assert bool(actual.converged.all())
    assert actual.iterations == expected.iterations
    for field in (
        "vapor_fraction",
        "liquid_fraction",
        "liquid_composition",
        "vapor_composition",
        "k_values",
        "residual_norm",
    ):
        value = getattr(actual, field)
        assert not value.requires_grad
        torch.testing.assert_close(value, getattr(expected, field), rtol=0.0, atol=0.0)
