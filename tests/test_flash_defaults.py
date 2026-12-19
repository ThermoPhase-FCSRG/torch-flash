"""Fixed-state reuse in the generic scalar and batched equilibrium solvers."""

import pytest
import torch

import torch_flash as tf
import torch_flash.flash.batched as batched
from torch_flash.activity import Wilson
from torch_flash.eos.cubic import PR78
from torch_flash.mixing import HuronVidalMixing


def test_terminal_newton_check_needs_no_jacobian(binary_model, two_phase_state, monkeypatch):
    t, p, z = two_phase_state.temperature, two_phase_state.pressure, two_phase_state.composition
    state = tf.ChemicalState(t.expand(3), p * p.new_tensor([0.85, 1.0, 1.1]), z)
    original = batched._blocks
    calls = 0

    def counted(*args):
        nonlocal calls
        calls += 1
        return original(*args)

    monkeypatch.setattr(batched, "_blocks", counted)
    result = tf.batched_two_phase_flash(binary_model, state)
    assert bool(result.converged.all())
    assert 0 < calls == result.iterations - 12 - 1
    calls = 0
    warm = tf.batched_two_phase_flash(binary_model, state, initial_k_values=result.k_values)
    assert bool(warm.converged.all()) and warm.iterations == 2 and calls == 0
    torch.testing.assert_close(warm.vapor_fraction, result.vapor_fraction, rtol=0, atol=3e-16)


@pytest.mark.parametrize("operation", ["stability", "flash", "trust-region"])
def test_fixed_interactions_preserve_overrides_and_gradients(
    binary_components, two_phase_state, operation, monkeypatch
):
    model = tf.predictive_peng_robinson_1978(binary_components, trainable=True)
    temperature = two_phase_state.temperature.clone().requires_grad_()
    state = tf.ChemicalState(temperature, two_phase_state.pressure, two_phase_state.composition)

    def solve():
        if operation == "stability":
            result = tf.tangent_plane_stability(
                model, state, initial_compositions=(temperature.new_tensor([0.95, 0.05]),)
            )
            value = result.minimum_tpd
        else:
            flash = tf.two_phase_flash if operation == "flash" else tf.two_phase_trust_region_flash
            result = flash(
                model,
                state,
                initial_k_values=temperature.new_tensor([3.0, 0.15]),
                check_stability=False,
                raise_on_failure=True,
            )
            value = result.phase_fractions[1]
        assert result.converged
        derivatives = torch.autograd.grad(value, (temperature, *model.parameters()))
        return value, derivatives

    actual, derivatives = solve()
    original = model.log_fugacity_coefficients
    phases = []

    def overridden(t, p, x, phase):
        phases.append(phase)
        return original(t, p, x, phase)

    monkeypatch.setattr(model, "log_fugacity_coefficients", overridden)
    expected, reference = solve()
    assert len(phases) > 2
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(derivatives, reference, atol=2e-13, rtol=1e-11)


def test_flash_defaults_regression(binary_components, two_phase_state, num_regression):
    # Reference bank from the unmodified study 43 solvers.
    t = two_phase_state.temperature
    p = two_phase_state.pressure
    z = two_phase_state.composition
    state = tf.ChemicalState(
        t.new_tensor([264.0, 270.0, 279.0]), p.new_tensor([2.5e6, 3e6, 3.1e6]), z
    )
    activity = Wilson(t.new_tensor([[0.0, 13.3], [13.3, 0.0]]), t.new_ones(2))
    hv = HuronVidalMixing(activity, delta1=PR78.delta1, delta2=PR78.delta2)
    models = (
        tf.soave_redlich_kwong(binary_components),
        tf.predictive_peng_robinson_1978(binary_components),
        tf.peng_robinson_1978(binary_components, mixing=hv),
    )
    rows = []
    for model in models:
        batch = tf.batched_two_phase_flash(model, state)
        assert bool(batch.converged.all()) and bool((batch.residual_norm <= 1e-8).all())
        beta, x, y = batch.vapor_fraction, batch.liquid_composition, batch.vapor_composition
        balance = (1 - beta[:, None]) * x + beta[:, None] * y
        torch.testing.assert_close(balance, z.expand_as(balance), rtol=0, atol=4e-16)
        assert bool(((beta > 0) & (beta < 1) & (y[:, 0] - x[:, 0] > 0.5)).all())
        rows.append(torch.stack((beta, x[:, 0], y[:, 0]), dim=1))
        scalar = tf.two_phase_flash(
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
