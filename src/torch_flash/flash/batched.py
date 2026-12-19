"""Vectorized fixed-two-phase flash calculations.

This solver is intended for grids whose two-phase region has already been
identified, for example from bubble/dew branches. It deliberately omits a
per-state stability test; use :func:`torch_flash.two_phase_flash` when phase
discovery is required.
"""

from __future__ import annotations

from functools import partial
from typing import cast

import torch
from torch import Tensor

from torch_flash.components import ComponentSet
from torch_flash.initialization import wilson_k_values
from torch_flash.material_balance import rachford_rice
from torch_flash.mixing import QuadraticMixing
from torch_flash.properties.state import StateModel
from torch_flash.types import (
    BatchedStabilityResult,
    BatchedTwoPhaseFlashResult,
    ChemicalState,
    PhaseKind,
    RachfordRiceResult,
)

from ._fugacity import (
    _equilibrium_residual,
    _fixed_tp_log_phi,
    _uses_cubic_fugacity,
    _uses_standard_cubic_phases,
)
from ._implicit import _attach_roots, _blocks, _tracked


def _model_components(model: StateModel) -> ComponentSet:
    required = (
        "critical_temperature",
        "critical_pressure",
        "acentric_factor",
    )
    if not all(hasattr(model, item) for item in required):
        raise ValueError("initial K values are required for a model without critical constants")
    return cast(ComponentSet, model)


def _batch_inputs(state: ChemicalState) -> tuple[Tensor, Tensor, Tensor]:
    if state.temperature.ndim != 1 or state.pressure.ndim != 1:
        raise ValueError("batched_two_phase_flash requires one-dimensional T and P batches")
    if state.temperature.shape != state.pressure.shape:
        raise ValueError("temperature and pressure batches must have the same shape")
    batch_size = state.temperature.numel()
    if state.composition.ndim == 1:
        composition = state.composition.expand(batch_size, -1)
    elif state.composition.ndim == 2 and state.composition.shape[0] == batch_size:
        composition = state.composition
    else:
        raise ValueError("composition must be one vector or one vector per T-P state")
    return state.temperature, state.pressure, composition


def _straddles_unity(log_k: Tensor) -> Tensor:
    # Inputs are already bounded. Test K itself since exp(log K) can round to 1.
    k_values = torch.exp(log_k)
    return (k_values.amin(dim=-1) < 1.0) & (k_values.amax(dim=-1) > 1.0)


def _bounded_log_k(log_k: Tensor) -> Tensor:
    """Keep K ratios positive and finite in double-precision trial states."""
    return torch.clamp(log_k, -80.0, 80.0)


def _admissible_update(current: Tensor, target: Tensor) -> Tensor:
    """Backtrack only rows that would lose their finite RR root."""
    update = target - current
    factor = torch.ones(current.shape[:-1], dtype=current.dtype, device=current.device)
    for _ in range(16):
        candidate = _bounded_log_k(current + factor[..., None] * update)
        valid = _straddles_unity(candidate)
        if bool(valid.all()):
            return candidate
        factor = torch.where(valid, factor, 0.5 * factor)
    candidate = _bounded_log_k(current + factor[..., None] * update)
    valid = _straddles_unity(candidate)
    return torch.where(valid[..., None], candidate, current)


def batched_tangent_plane_stability(
    model: StateModel,
    state: ChemicalState,
    *,
    initial_compositions: Tensor | None = None,
    tolerance: float = 1.0e-7,
    max_iterations: int = 40,
) -> BatchedStabilityResult:
    """Screen independent states with vectorized tangent-plane iterations.

    Michelsen's stationary-point substitution is applied to all states and
    trial compositions in tensor batches. This routine is intended as the
    inexpensive first stage of a grid flash: clearly unstable cells seed a
    phase-split calculation, while non-converged or near-zero TPD cells remain
    explicit candidates for a stricter stability fallback.

    Parameters
    ----------
    model
        Homogeneous-state model supporting batched stable-root fugacity
        coefficients.
    state
        One-dimensional temperature and pressure batches. Composition may be
        common to the batch or contain one row per state.
    initial_compositions
        Optional trial compositions with shape ``(starts, ncomponents)`` or
        ``(batch, starts, ncomponents)``. By default the feed, Wilson vapor-
        and liquid-like trials, and one component-rich trial per component
        are evaluated.
    tolerance
        Maximum absolute stationary-point log-mole update.
    max_iterations
        Maximum vectorized successive-substitution passes.

    Returns
    -------
    BatchedStabilityResult
        Per-state TPD minima, trial compositions, convergence diagnostics,
        and stability decisions.

    Notes
    -----
    The normalized TPD at a stationary point is ``-log(sum(W))``. A
    non-converged nonnegative result is not a global stability proof; callers
    performing automatic phase discovery should send those cells to a strict
    fallback or retain an ambiguity flag.
    """
    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")
    temperature, pressure, composition = _batch_inputs(state)
    batch_size, ncomponents = composition.shape
    log_composition = torch.log(torch.clamp_min(composition, 1.0e-30))
    log_phi = _fixed_tp_log_phi(model, temperature[:, None], pressure[:, None])
    if _uses_cubic_fugacity(model):
        # A singleton trial axis lets the feed share the same pure and pair terms.
        feed_log_phi = log_phi(composition[:, None, :], "stable")[:, 0, :]
    else:
        # Preserve the original batch rank for user-defined models and overrides.
        feed_log_phi = model.log_fugacity_coefficients(temperature, pressure, composition, "stable")
    reference = log_composition + feed_log_phi

    if initial_compositions is None:
        k_values = wilson_k_values(
            _model_components(model),
            temperature,
            pressure,
        )
        identity = torch.eye(
            ncomponents,
            dtype=composition.dtype,
            device=composition.device,
        )
        component_rich = 0.95 * identity[None, :, :] + 0.05 * composition[:, None, :]
        trials = torch.cat(
            (
                composition[:, None, :],
                (composition * k_values)[:, None, :],
                (composition / k_values)[:, None, :],
                component_rich,
            ),
            dim=1,
        )
    else:
        if initial_compositions.ndim == 2:
            if initial_compositions.shape[-1] != ncomponents:
                raise ValueError("trial compositions must use the model component count")
            trials = initial_compositions[None, :, :].expand(batch_size, -1, -1)
        elif (
            initial_compositions.ndim == 3
            and initial_compositions.shape[0] == batch_size
            and initial_compositions.shape[-1] == ncomponents
        ):
            trials = initial_compositions
        else:
            raise ValueError(
                "trial compositions must have shape (starts, components) "
                "or (batch, starts, components)"
            )
        if bool((~torch.isfinite(trials)).any() | (trials < 0.0).any()):
            raise ValueError("trial compositions must be finite and nonnegative")
        if bool((trials.sum(dim=-1) <= 0.0).any()):
            raise ValueError("every trial composition must have a positive sum")
        trials = trials.to(dtype=composition.dtype, device=composition.device)

    def trial_properties(log_moles: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        composition = torch.softmax(log_moles, dim=-1)
        # Michelsen (1982), Part I, Eq. (13), doi:10.1016/0378-3812(82)85001-2.
        target = reference[:, None, :] - log_phi(composition, "stable")
        residual = (target - log_moles).abs().amax(dim=-1)
        return composition, target, residual

    # Shrinking the trial batch pays off on CPU once dense evaluation
    # dominates the gather/scatter cost. Rebuilding temperature-dependent
    # pair matrices for each remaining start would forfeit their reuse.
    compact = (
        composition.is_cpu
        and trials.numel() >= 4096
        and _uses_cubic_fugacity(model)
        and type(model.mixing) is QuadraticMixing
        and not _tracked(reference, trials)
    )

    def search() -> tuple[Tensor, Tensor, Tensor, Tensor, int]:
        log_trial_moles = torch.log(torch.clamp_min(trials, 1.0e-30))
        trial_composition, target, residual_norm = trial_properties(log_trial_moles)
        for _iteration in range(1, max_iterations + 1):
            active = residual_norm > tolerance
            if not bool(active.any()):
                break
            if compact and int(active.sum()) < active.numel() // 2:
                # Preserve converged starts in place for the final minimum.
                # Only the remaining (state, start) pairs need another EoS call.
                rows, starts = torch.where(active)
                pair = rows, starts
                current = _bounded_log_k(target[pair])
                trial = torch.softmax(current, dim=-1)
                active_phi = _fixed_tp_log_phi(model, temperature[rows], pressure[rows])
                updated = reference[rows] - active_phi(trial, "stable")
                log_trial_moles[pair] = current
                trial_composition[pair] = trial
                target[pair] = updated
                residual_norm[pair] = (updated - current).abs().amax(dim=-1)
                continue
            log_trial_moles = torch.where(
                active[..., None],
                _bounded_log_k(target),
                log_trial_moles,
            )
            trial_composition, target, residual_norm = trial_properties(log_trial_moles)

        candidate_tpd = -torch.logsumexp(target, dim=-1)
        best_start = candidate_tpd.argmin(dim=-1)
        batch_index = torch.arange(batch_size, device=composition.device)
        minimum_tpd = candidate_tpd[batch_index, best_start]
        best_composition = trial_composition[batch_index, best_start]
        best_residual = residual_norm[batch_index, best_start]
        return (
            log_trial_moles[batch_index, best_start],
            minimum_tpd,
            best_composition,
            best_residual,
            _iteration,
        )

    with torch.no_grad():
        selected, minimum_tpd, best_composition, best_residual, _iteration = search()
    if _tracked(reference, trials):
        converged = best_residual <= tolerance
        if bool(converged.all()):
            # Keep the trial axis to reuse the same T,P-dependent quantities.
            def stationary(current: Tensor) -> Tensor:
                return current - trial_properties(current[:, None, :])[1][:, 0, :]

            selected = _attach_roots(stationary, selected, converged)
            if initial_compositions is not None:
                selected = selected + 0.0 * trials[:, 0, :]
            trial, target, residual = trial_properties(selected[:, None, :])
            best_composition = trial[:, 0, :]
            minimum_tpd = -torch.logsumexp(target[:, 0, :], dim=-1)
            best_residual = residual[:, 0]
        else:
            # A truncated search describes the finite iteration, not an implicit root.
            _, minimum_tpd, best_composition, best_residual, _iteration = search()
    return BatchedStabilityResult(
        minimum_tpd >= -10.0 * tolerance,
        minimum_tpd,
        best_composition,
        _iteration,
        best_residual <= tolerance,
        best_residual,
    )


def batched_two_phase_flash(
    model: StateModel,
    state: ChemicalState,
    *,
    initial_k_values: Tensor | None = None,
    phase_roots: tuple[PhaseKind, PhaseKind] = ("liquid", "vapor"),
    tolerance: float = 1.0e-8,
    substitution_iterations: int = 12,
    newton_iterations: int = 16,
) -> BatchedTwoPhaseFlashResult:
    """Solve independent known-two-phase TP states in one tensor batch.

    The hybrid algorithm performs vectorized successive substitution followed
    by block-diagonal Newton updates obtained with PyTorch autodiff. Inputs
    must have ``Kmin < 1 < Kmax`` for every state.

    Parameters
    ----------
    model
        Homogeneous-state model supporting batched log fugacity coefficients.
    state
        Temperatures in K and pressures in Pa as one-dimensional tensors of
        shape ``(batch,)``. Composition may have shape ``(ncomponents,)`` for
        a common feed or ``(batch, ncomponents)`` for state-specific feeds.
    initial_k_values
        Optional positive vapor-to-liquid ratios of shape
        ``(batch, ncomponents)``. Wilson estimates are used when omitted.
    phase_roots
        Cubic-root requests for the denominator and numerator phases,
        respectively. The default ``("liquid", "vapor")`` solves a known
        vapor-liquid branch. ``("stable", "stable")`` is useful when a
        preceding stability calculation supplies a generic phase-split seed.
    tolerance
        Per-state convergence threshold for the maximum absolute
        log-fugacity residual.
    substitution_iterations
        Maximum vectorized successive-substitution passes.
    newton_iterations
        Maximum block-diagonal Newton passes after substitution.

    Returns
    -------
    BatchedTwoPhaseFlashResult
        Per-state phase fractions, compositions, K values, convergence flags,
        residuals, and the shared number of executed iteration passes,
        including the pass that first detects convergence.

    Raises
    ------
    ValueError
        If batch shapes are inconsistent, iteration controls are invalid,
        initial K values are invalid, or a state does not satisfy
        ``Kmin < 1 < Kmax``.

    Notes
    -----
    ``converged`` is reported per state and additionally requires a physical
    vapor fraction in ``[0, 1]``.

    This routine does not perform tangent-plane stability analysis. That
    separation is intentional: an envelope or another phase classifier can
    cheaply select thousands of known two-phase grid cells, while ambiguous
    cells can be sent to the full scalar stability-tested flash.
    """
    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")
    if substitution_iterations < 0 or newton_iterations < 0:
        raise ValueError("iteration counts must be nonnegative")
    if len(phase_roots) != 2 or any(
        phase not in ("liquid", "vapor", "stable") for phase in phase_roots
    ):
        raise ValueError("phase_roots must contain two valid phase-root requests")
    temperature, pressure, composition = _batch_inputs(state)
    if initial_k_values is None:
        k_values = wilson_k_values(
            _model_components(model),
            temperature,
            pressure,
        )
    else:
        if initial_k_values.shape != composition.shape:
            raise ValueError("initial K values must have one row per state and component")
        if bool((~torch.isfinite(initial_k_values)).any() | (initial_k_values <= 0.0).any()):
            raise ValueError("initial K values must be finite and strictly positive")
        k_values = initial_k_values.to(
            dtype=composition.dtype,
            device=composition.device,
        )
    log_k = _bounded_log_k(torch.log(k_values))
    if not bool(_straddles_unity(log_k).all()):
        raise ValueError("every batched state requires Kmin < 1 < Kmax")

    log_phi = _fixed_tp_log_phi(model, temperature, pressure)

    # The grid checks both compositions on the stable root. Put the phase
    # axis before the states to broadcast the existing fixed T,P terms.
    # Keep separate reductions in differentiated solves. Vector math
    # across a new leading axis can change low bits of the iterates.
    shared_root = (
        phase_roots[0] == phase_roots[1]
        and _uses_standard_cubic_phases(model)
        and not _tracked(temperature, pressure, composition, k_values, *model.parameters())
    )

    def coefficients(phases: tuple[Tensor, ...]) -> tuple[Tensor, Tensor]:
        if shared_root:
            values = log_phi(torch.stack(phases), phase_roots[0])
            return values[0], values[1]
        first, second = phases
        return log_phi(first, phase_roots[0]), log_phi(second, phase_roots[1])

    equilibrium_residual = partial(_equilibrium_residual, coefficients, composition)

    def substitute(log_k: Tensor) -> tuple[Tensor, int, bool]:
        for index in range(substitution_iterations):
            residual = equilibrium_residual(log_k)
            norm = residual.abs().amax(dim=-1)
            active = norm > tolerance
            if not bool(active.any()):
                return log_k, index + 1, True
            damping = 0.8 if index < 4 else 0.5
            target = log_k - damping * residual
            updated = _admissible_update(log_k, target)
            log_k = torch.where(active[..., None], updated, log_k)
        return log_k, substitution_iterations, False

    initial = log_k
    with torch.no_grad():
        log_k, completed_iterations, finished = substitute(initial)
    ncomponents = composition.shape[-1]
    eye = torch.eye(
        ncomponents,
        dtype=composition.dtype,
        device=composition.device,
    )
    for _ in range(newton_iterations):
        completed_iterations += 1
        # A previous residual evaluation can already establish convergence.
        # Count this final check without building an unused Jacobian.
        if finished:
            break
        with torch.no_grad():
            jacobian, residual = _blocks(equilibrium_residual, log_k.detach())
            norm = residual.abs().amax(dim=-1)
            active = norm > tolerance
            if not bool(active.any()):
                break
        current = log_k.detach()
        try:
            step = torch.linalg.solve(
                jacobian + 1.0e-10 * eye,
                -residual[..., None],
            ).squeeze(-1)
        except torch.linalg.LinAlgError:
            step = -0.25 * residual
        step = torch.clamp(step, -3.0, 3.0)

        factor = torch.ones_like(norm)
        accepted = ~active
        next_log_k = current
        for _ in range(12):
            trial = _bounded_log_k(current + factor[..., None] * step.detach())
            straddles = _straddles_unity(trial)
            safe_trial = torch.where(straddles[..., None], trial, current)
            with torch.no_grad():
                trial_norm = equilibrium_residual(safe_trial).abs().amax(dim=-1)
            improved = active & ~accepted & straddles & (trial_norm < norm)
            next_log_k = torch.where(improved[..., None], trial, next_log_k)
            # Keep each row's own residual when other rows backtrack.
            norm = torch.where(improved, trial_norm, norm)
            accepted = accepted | improved
            if bool(accepted.all()):
                break
            factor = torch.where(accepted, factor, 0.5 * factor)
        log_k = next_log_k
        finished = bool((norm <= tolerance).all())

    def evaluate(log_k: Tensor) -> tuple[Tensor, RachfordRiceResult, Tensor]:
        k_values = torch.exp(log_k)
        split = rachford_rice(composition, k_values, tolerance=1.0e-13)
        return k_values, split, equilibrium_residual(log_k, split)

    k_values, split, final_residual = evaluate(log_k.detach())
    if _tracked(final_residual, initial, composition):
        resolved = final_residual.abs().amax(dim=-1) <= tolerance
        if not newton_iterations and not bool(resolved.all()):
            log_k, _, _ = substitute(initial)
        else:
            log_k = _attach_roots(equilibrium_residual, log_k, resolved)
            if initial_k_values is not None:
                log_k = log_k + 0.0 * initial
        k_values, split, final_residual = evaluate(log_k)
    residual_norm = final_residual.abs().amax(dim=-1)
    physical_fraction = (split.vapor_fraction >= -10.0 * tolerance) & (
        split.vapor_fraction <= 1.0 + 10.0 * tolerance
    )
    converged = (residual_norm <= tolerance) & physical_fraction
    return BatchedTwoPhaseFlashResult(
        torch.clamp(split.vapor_fraction, 0.0, 1.0),
        torch.clamp(split.liquid_fraction, 0.0, 1.0),
        split.liquid_composition,
        split.vapor_composition,
        k_values,
        completed_iterations,
        converged,
        residual_norm,
    )
