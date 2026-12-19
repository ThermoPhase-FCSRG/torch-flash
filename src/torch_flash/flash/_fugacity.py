"""Fugacity evaluations shared by scalar and batched isothermal solves."""

from collections.abc import Callable
from functools import partial
from typing import TypeGuard

import torch
from torch import Tensor

from torch_flash.eos.cubic import CubicEOS
from torch_flash.material_balance import rachford_rice
from torch_flash.mixing import PPR78Mixing, QuadraticMixing, TemperatureDependentQuadraticMixing
from torch_flash.properties.state import StateModel
from torch_flash.types import PhaseKind, RachfordRiceResult


def _uses_cubic_fugacity(model: StateModel) -> TypeGuard[CubicEOS]:
    """Only the built-in implementation accepts the shared cubic intermediates."""
    return type(model) is CubicEOS and "log_fugacity_coefficients" not in vars(model)


def _uses_standard_cubic_phases(model: StateModel) -> TypeGuard[CubicEOS]:
    """Restrict phase batching and thermodynamic shortcuts to built-in mixing rules."""
    return _uses_cubic_fugacity(model) and type(model.mixing) in (
        QuadraticMixing,
        TemperatureDependentQuadraticMixing,
        PPR78Mixing,
    )


def _fixed_tp_log_phi(
    model: StateModel, temperature: Tensor, pressure: Tensor
) -> Callable[[Tensor, PhaseKind], Tensor]:
    """Keep the fixed-state terms in this solve's graph and respect overrides."""
    if _uses_cubic_fugacity(model):
        return model._fixed_tp_log_phi(temperature, pressure)
    return partial(model.log_fugacity_coefficients, temperature, pressure)


_PhaseEvaluator = Callable[[Tensor, tuple[Tensor, ...]], tuple[Tensor, ...]]


def _isothermal_phases(
    model: StateModel,
    temperature: Tensor,
    phase_kinds: tuple[PhaseKind, ...],
) -> _PhaseEvaluator:
    """Reuse temperature terms across pressure trials and retain each phase's root."""
    if _uses_standard_cubic_phases(model):
        # A singleton phase axis broadcasts T and P across compositions.
        evaluate = model._isothermal_log_phi(temperature[..., None])
        roots = tuple(phase_kinds)

        def together(pressure: Tensor, compositions: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
            values = evaluate(pressure[..., None], torch.stack(compositions, dim=-2), roots)
            return values.unbind(dim=-2)

        return together

    def separate(pressure: Tensor, compositions: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        log_phi = _fixed_tp_log_phi(model, temperature, pressure)
        return tuple(log_phi(x, kind) for x, kind in zip(compositions, phase_kinds, strict=True))

    return separate


def _log_fugacity_residual(
    log_phi: _PhaseEvaluator, pressure: Tensor, first: Tensor, second: Tensor
) -> Tensor:
    """Return the component log fugacity differences between two phases at fixed T and P."""
    first_phi, second_phi = log_phi(pressure, (first, second))
    return torch.log(first) + first_phi - torch.log(second) - second_phi


def _equilibrium_residual(
    log_phi: Callable[[Tensor, PhaseKind], Tensor],
    composition: Tensor,
    roots: tuple[PhaseKind, PhaseKind],
    log_k: Tensor,
    split: RachfordRiceResult | None = None,
) -> Tensor:
    """Evaluate the split equations, reusing an available material balance."""
    if split is None:
        split = rachford_rice(composition, torch.exp(log_k), tolerance=1.0e-13)
    first = log_phi(split.liquid_composition, roots[0])
    second = log_phi(split.vapor_composition, roots[1])
    # Michelsen (1982), Part II, Eq. (5), doi:10.1016/0378-3812(82)85002-4.
    return log_k - (first - second)
