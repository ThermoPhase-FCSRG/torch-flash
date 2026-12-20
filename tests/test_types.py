"""Composition normalization, state and result types."""

from __future__ import annotations

import pytest
import torch

from torch_flash.types import (
    ChemicalState,
    FlashResult,
    PhaseProperties,
    RachfordRiceResult,
    StabilityResult,
    normalize_composition,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ([2, 3], [0.4, 0.6]),
        ([0.2, -1.0e-16, 0.8], [0.2, 0.0, 0.8]),
    ],
)
def test_normalize_composition(value, expected):
    actual = normalize_composition(torch.tensor(value))
    torch.testing.assert_close(actual, torch.tensor(expected, dtype=actual.dtype))


def test_normalize_composition_preserves_the_right_derivative_at_zero():
    amounts = torch.tensor([2.0, 0.0, -1e-16], dtype=torch.float64)
    # Adding the absent component gives (2, h, 0) / (2 + h) for h > 0.
    # The clipped negative amount has zero derivative until it reaches zero.
    expected = amounts.new_tensor([[0, -0.5, 0], [0, 0.5, 0], [0, 0, 0]])
    for jacobian in (torch.func.jacfwd, torch.func.jacrev):
        actual = jacobian(normalize_composition)(amounts)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (torch.tensor(1.0), "at least one dimension"),
        (torch.tensor([float("nan"), 1.0]), "finite"),
        (torch.tensor([-0.1, 1.1]), "negative"),
        (torch.tensor([0.0, 0.0]), "positive sum"),
        # Each amount is finite, but the second row overflows on summation.
        (torch.tensor([[1.0, 2.0], [1e308, 1e308]], dtype=torch.float64), "positive sum"),
    ],
)
def test_normalize_composition_errors(value, message):
    with pytest.raises(ValueError, match=message):
        normalize_composition(value)


def test_normalize_composition_compiler_numerical_path(monkeypatch):
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    actual = normalize_composition(torch.tensor([2, 3]))
    torch.testing.assert_close(actual, torch.tensor([0.4, 0.6]))


def test_state_and_result_properties():
    with pytest.raises(ValueError, match="temperature"):
        ChemicalState(torch.tensor(0.0), torch.tensor(1.0), torch.tensor([1.0]))
    with pytest.raises(ValueError, match="pressure"):
        ChemicalState(torch.tensor(1.0), torch.tensor(0.0), torch.tensor([1.0]))

    phase = PhaseProperties(
        kind="vapor",
        composition=torch.tensor([1.0]),
        compressibility_factor=torch.tensor(1.0),
        molar_volume=torch.tensor(1.0),
        log_fugacity_coefficients=torch.tensor([0.2]),
        fugacities=torch.tensor([1.0e5]),
        log_fugacities=torch.tensor([0.0]),
        chemical_potentials=torch.tensor([0.0]),
        reduced_chemical_potentials=torch.tensor([0.0]),
        molar_gibbs_energy=torch.tensor(0.0),
        molar_helmholtz_energy=torch.tensor(-1.0),
        reduced_gibbs_energy=torch.tensor(0.0),
        reduced_helmholtz_energy=torch.tensor(-1.0),
        reduced_residual_gibbs_energy=torch.tensor(0.2),
        reduced_residual_helmholtz_energy=torch.tensor(0.2),
    )
    torch.testing.assert_close(phase.fugacity_coefficients, torch.exp(torch.tensor([0.2])))
    torch.testing.assert_close(phase.fugacities, torch.tensor([1.0e5]))
    rr = RachfordRiceResult(
        torch.tensor(0.5),
        torch.tensor(0.5),
        torch.tensor([1.0]),
        torch.tensor([1.0]),
        2,
        torch.tensor(True),
        torch.tensor(0.0),
    )
    stability = StabilityResult(True, torch.tensor(0.0), torch.tensor([1.0]), 1, True)
    result = FlashResult(
        torch.tensor([1.0]),
        (phase,),
        True,
        1,
        torch.tensor(0.0),
        stability.stable,
        {"rr": rr.iterations},
    )
    assert result.nphases == 1
