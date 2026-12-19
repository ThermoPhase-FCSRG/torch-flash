"""Newton needs an internal Jacobian even when the caller requests no gradients."""

import torch

from torch_flash import ChemicalState, batched_two_phase_flash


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
