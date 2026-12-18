"""Numerical callbacks for scalar binary multiparameter equilibrium searches."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import torch
from torch import Tensor

from torch_flash.eos.multiparameter import MultiparameterEOS
from torch_flash.exceptions import ConvergenceError
from torch_flash.types import ChemicalState, PhaseKind, StabilityResult

from ._binary_tpd import minimize_tpd


def binary_model(model: object, state: ChemicalState) -> MultiparameterEOS | None:
    """Reserve the scalar search for native double-precision binary states."""
    z = state.composition
    if (
        type(model) is not MultiparameterEOS
        or len(model.names) != 2
        or z.shape != (2,)
        or state.temperature.ndim
        or state.pressure.ndim
        or torch.compiler.is_compiling()
        or {"pressure", "molar_volume", "log_fugacity_coefficients", "_phase_values"}.intersection(
            vars(model)
        )
    ):
        return None
    inputs = (state.temperature, state.pressure, z, model.pure_n)
    if any(t.dtype != torch.float64 or t.device.type != "cpu" for t in inputs):
        return None
    # Reconstructing the second fraction from the first loses relative
    # accuracy at the dilute limit. Preserve the tensor path there.
    first, second = float(z[0].detach()), float(z[1].detach())
    if not 1e-10 < first < 1 - 1e-10 or abs((1 - first) - second) > 1e-12 * second:
        return None
    return model


def phase_evaluator(
    model: MultiparameterEOS, state: ChemicalState
) -> Callable[[float, str], tuple[float, float, float]]:
    """Evaluate Z and log fugacity coefficients on the requested branch."""

    @torch.no_grad()
    def evaluate(first: float, phase: str) -> tuple[float, float, float]:
        x = state.composition.new_tensor([first, 1.0 - first])
        z, _, log_phi = model._phase_values(
            state.temperature, state.pressure, x, cast(PhaseKind, phase)
        )
        return float(z), float(log_phi[0]), float(log_phi[1])

    return evaluate


def binary_stability(
    model: MultiparameterEOS,
    state: ChemicalState,
    starts: tuple[Tensor, ...],
    tolerance: float,
    limit: int,
) -> StabilityResult | None:
    """Search in log ratios, then differentiate the selected interior minimum."""
    z = state.composition
    trials = tuple(float((trial[0] / trial.sum()).detach()) for trial in starts)
    search_state = ChemicalState(state.temperature.detach(), state.pressure.detach(), z.detach())
    try:
        best = minimize_tpd(
            phase_evaluator(model, search_state), float(z[0].detach()), trials, tolerance, limit
        )
    except ConvergenceError:
        return None
    if best is None:
        return None
    minimum, first, iterations = best
    distance, trial = z.new_tensor(minimum), z.new_tensor([first, 1.0 - first])
    inputs = (state.temperature, state.pressure, z, *model.parameters())
    if any(
        t.requires_grad or torch.autograd.forward_ad.unpack_dual(t).tangent is not None
        for t in inputs
    ):

        def potentials(x: Tensor) -> Tensor:
            return x.log() + model.log_fugacity_coefficients(
                state.temperature, state.pressure, x, "stable"
            )

        reference = potentials(z)

        def stationarity(fraction: Tensor) -> Tensor:
            # Michelsen (1982), Part I, Eqs. (11)-(12), at fixed T and P.
            # Gibbs-Duhem reduces d(TPD)/dx to the potential difference.
            x = torch.stack((fraction, 1.0 - fraction))
            difference = potentials(x) - reference
            return difference[0] - difference[1]

        # At a stationary point, the update with a fixed local curvature
        # recovers one additional derivative per pass without a higher-order
        # graph for the curvature itself.
        fraction = trial[0]
        curvature, gradient = torch.func.grad_and_value(stationarity)(fraction)
        if not bool(torch.isfinite(curvature) & (curvature > 0)):
            return None
        fraction = fraction - gradient / curvature.detach()
        if not bool((fraction > 0) & (fraction < 1)):
            return None
        fraction = fraction - stationarity(fraction) / curvature.detach()
        if not bool((fraction > 0) & (fraction < 1)):
            return None
        trial = torch.stack((fraction, 1.0 - fraction))
        distance = torch.dot(trial, potentials(trial) - reference)
    return StabilityResult(bool(distance >= -10 * tolerance), distance, trial, iterations, True)
