"""Fugacity evaluations shared by scalar and batched isothermal solves."""

from collections.abc import Callable
from functools import partial

import torch
from torch import Tensor

from torch_flash.eos.cubic import CubicEOS
from torch_flash.material_balance import rachford_rice
from torch_flash.properties.state import StateModel
from torch_flash.types import PhaseKind, RachfordRiceResult


def _fixed_tp_log_phi(
    model: StateModel, temperature: Tensor, pressure: Tensor
) -> Callable[[Tensor, PhaseKind], Tensor]:
    """Keep the fixed-state terms in this solve's graph and respect overrides."""
    if type(model) is CubicEOS and "log_fugacity_coefficients" not in vars(model):
        return model._fixed_tp_log_phi(temperature, pressure)
    return partial(model.log_fugacity_coefficients, temperature, pressure)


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
