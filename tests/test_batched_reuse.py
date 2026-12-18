"""Compare joint cubic evaluations with independent public phase calls."""

import pytest
import torch

from torch_flash import (
    ChemicalState,
    batched_tangent_plane_stability,
    batched_two_phase_flash,
    component_set,
    peng_robinson_1976,
    peng_robinson_1978,
    predictive_peng_robinson_1978,
    soave_redlich_kwong,
)
from torch_flash.activity import Wilson
from torch_flash.eos.cubic import PR78
from torch_flash.mixing import HuronVidalMixing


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
        calls.append(phase)
        return original(t, p, x, phase)

    monkeypatch.setattr(model, "log_fugacity_coefficients", separate)
    expected, expected_grad = solve()
    assert len(calls) > 2
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-11, atol=2e-13)


def test_predictive_cross_terms_are_local_to_one_solve(binary_components, monkeypatch):
    model = _model(binary_components, "predictive")
    state = ChemicalState(
        torch.tensor([267.0, 270.0], dtype=torch.float64),
        torch.tensor([2.7e6, 3.0e6], dtype=torch.float64),
        torch.tensor([0.5, 0.5], dtype=torch.float64),
    )
    original = model.mixing.cross_a
    calls = 0

    def counted(*args):
        nonlocal calls
        calls += 1
        return original(*args)

    monkeypatch.setattr(model.mixing, "cross_a", counted)
    result = batched_two_phase_flash(model, state)
    assert result.iterations > 1 and calls == 1
    stability = batched_tangent_plane_stability(model, state)
    assert stability.iterations > 1 and calls == 3  # feed and all trials
    with torch.no_grad():
        model.mixing.raw_group_a.mul_(1.01)
    fitted = batched_two_phase_flash(model, state)
    assert calls == 4 and not torch.equal(fitted.k_values, result.k_values)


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
