"""Michelsen tangent-plane-distance stability analysis.

Reference
---------
M. L. Michelsen, "The isothermal flash problem. Part I. Stability",
*Fluid Phase Equilibria* 9 (1982), 1-19,
doi:10.1016/0378-3812(82)85001-2.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal, cast

import torch
from torch import Tensor

from torch_flash.components import ComponentSet
from torch_flash.eos.multiparameter import MultiparameterEOS
from torch_flash.initialization import wilson_k_values
from torch_flash.properties.state import StateModel
from torch_flash.solvers import minimize_dense_trust_region
from torch_flash.types import ChemicalState, PhaseKind, StabilityResult

from ._fugacity import _fixed_tp_log_phi
from ._implicit import _attach_roots, _tracked
from ._multifluid import binary_model, binary_stability, multicomponent_equilibrium
from ._scalar_cubic import scalar_equilibrium

_DEFAULT_TOLERANCE = 1.0e-9


def _independent_softmax(coordinates: Tensor) -> Tensor:
    # Bounding log-ratios prevents trial states from reaching exact zero during
    # a globalization step while retaining more than enough dynamic range for
    # double-precision phase-stability calculations.
    bounded = torch.clamp(coordinates, -80.0, 80.0)
    augmented = torch.cat((bounded, coordinates.new_zeros(1)))
    return torch.softmax(augmented, dim=0)


def _newton_minimize(
    objective: Callable[[Tensor], Tensor],
    initial: Tensor,
    *,
    tolerance: float,
    max_iterations: int,
) -> tuple[Tensor, Tensor, int, bool]:
    coordinates = initial.clone()
    converged = False
    value = objective(coordinates)
    gradient_at = torch.func.grad(objective)
    identity = torch.eye(coordinates.numel(), dtype=coordinates.dtype, device=coordinates.device)
    for _iteration in range(1, max_iterations + 1):
        # Reuse the derivative graph for both the stopping test and Newton
        # step. Each pullback of a basis vector yields one Hessian row.
        gradient, pullback = torch.func.vjp(gradient_at, coordinates)[:2]
        if bool(gradient.abs().max() <= tolerance):
            converged = True
            break
        if coordinates.numel() == 1:
            hessian = pullback(identity[0])[0].unsqueeze(0)
        else:
            hessian = torch.vmap(pullback)(identity)[0]
        regularization = 1.0e-9
        try:
            direction = torch.linalg.solve(hessian + regularization * identity, -gradient)
        except torch.linalg.LinAlgError:
            direction = -gradient
        if not bool(torch.isfinite(direction).all()) or bool(torch.dot(direction, gradient) >= 0.0):
            direction = -gradient
        # A trust-region bound is important near pure-component trial states,
        # where the log-composition Hessian may be extremely ill-conditioned.
        direction_norm = torch.linalg.vector_norm(direction)
        direction = direction * torch.clamp_max(10.0 / torch.clamp_min(direction_norm, 1.0), 1.0)
        accepted = False
        step = 1.0
        for _ in range(20):
            candidate = torch.clamp(coordinates + step * direction, -80.0, 80.0)
            candidate_value = objective(candidate)
            sufficient_decrease = value + 1.0e-4 * step * torch.dot(gradient, direction)
            descent = torch.isfinite(candidate_value) & (candidate_value < sufficient_decrease)
            if step == 1.0 and not bool(descent):
                # Near a minimum the predicted decrease is quadratic and
                # can fall below the rounding error of the TPD itself.
                # Accept an indistinguishable full step only if it at least
                # halves the stationarity residual. Test convergence as usual.
                rounding = 16 * torch.finfo(value.dtype).eps * value.abs().clamp_min(1.0)
                if bool((candidate_value - value).abs() <= rounding):
                    descent = gradient_at(candidate).abs().max() < 0.5 * gradient.abs().max()
            if bool(descent):
                coordinates = candidate
                value = candidate_value
                accepted = True
                break
            step *= 0.5
        if not accepted:
            finite_gradient = torch.nan_to_num(gradient, nan=0.0, posinf=1.0, neginf=-1.0)
            coordinates = torch.clamp(coordinates - 0.05 * finite_gradient, -80.0, 80.0)
            value = objective(coordinates)
    return coordinates, value, _iteration, converged


def _default_trials(model: StateModel, state: ChemicalState) -> tuple[Tensor, ...]:
    """Start from the feed, Wilson estimates when available and component-rich trials."""
    z = state.composition
    candidates: list[Tensor] = [z]
    if all(
        hasattr(model, attribute)
        for attribute in (
            "critical_temperature",
            "critical_pressure",
            "acentric_factor",
            "molar_mass",
            "names",
        )
    ):
        components = cast(ComponentSet, model)
        k = wilson_k_values(components, state.temperature, state.pressure)
        candidates.extend((z * k, z / k))
    eye = torch.eye(z.numel(), dtype=z.dtype, device=z.device)
    candidates.extend(0.95 * eye[i] + 0.05 * z for i in range(z.numel()))
    return tuple(candidates)


def _reduced_potentials(
    log_phi: Callable[[Tensor, PhaseKind], Tensor],
    composition: Tensor,
    phase: PhaseKind,
) -> Tensor:
    """Return the composition-dependent part of each chemical potential divided by RT."""
    # Michelsen (1982), Part I, Eq. (11), h_i for the reference composition z.
    log_x = torch.log(torch.clamp_min(composition, torch.finfo(composition.dtype).tiny))
    return log_x + log_phi(composition, phase)


def _trial_tpd(
    log_phi: Callable[[Tensor, PhaseKind], Tensor], trial: Tensor, reference: Tensor
) -> Tensor:
    """Evaluate the normalized tangent-plane distance at a trial mole-fraction vector."""
    potentials = _reduced_potentials(log_phi, trial, "stable")
    # Michelsen (1982), Part I, Eq. (11), g(y) = F(y) / (RT).
    return torch.sum(trial * (potentials - reference))


def _trial_proves_instability(model: StateModel, state: ChemicalState) -> bool:
    """Test a sufficient condition for splitting without estimating a minimum."""
    feed = state.composition
    # The sign margin is smaller than float32 roundoff.
    if feed.dtype != torch.float64 or not bool((feed > 0.0).all()):
        return False
    log_phi = _fixed_tp_log_phi(model, state.temperature, state.pressure)
    reference = _reduced_potentials(log_phi, feed, "stable")
    # Michelsen (1982), Part I, Eqs. (5), (11). One negative g(y) suffices.
    # Exclude the feed itself, where g(z) = 0. Retain the full minimization
    # near zero and for feeds containing absent components.
    for trial in _default_trials(model, state)[1:]:
        normalized = trial / trial.sum()
        if not bool((normalized > 0.0).all()):
            continue
        difference = _reduced_potentials(log_phi, normalized, "stable") - reference
        distance = torch.dot(normalized, difference)
        if not bool(torch.isfinite(distance)):
            continue
        if bool(distance < -10.0 * _DEFAULT_TOLERANCE):
            return True
        # Eq. (13) gives a second trial by one successive substitution.
        # Test Eq. (11) again at the new composition. A nonnegative result
        # at either trial never suffices to establish stability.
        updated = torch.softmax(torch.log(normalized) - difference, dim=-1)
        distance = _trial_tpd(log_phi, updated, reference)
        if bool(torch.isfinite(distance) & (distance < -10.0 * _DEFAULT_TOLERANCE)):
            return True
    return False


def is_stable_tp(model: StateModel, state: ChemicalState) -> bool:
    """Test a single feed for stability at fixed temperature and pressure.

    Parameters
    ----------
    model
        Equation of state providing log fugacity coefficients.
    state
        Temperature in K, pressure in Pa and one mole-fraction vector.

    Returns
    -------
    bool
        False when a trial has normalized tangent-plane distance below
        -1e-8. True when the default multistart search finds no such trial.

    Raises
    ------
    RuntimeError
        If the stability search does not converge.
    ValueError
        If supplied a batched composition.

    Notes
    -----
    A negative trial proves instability by Michelsen (1982), The isothermal
    flash problem, Part I, Eqs. (5) and (11), doi:10.1016/0378-3812(82)85001-2.
    Both cubic and general models can stop at this witness. A nonnegative
    local minimum cannot certify global stability. For a differentiable
    minimum and trial composition use :func:`tangent_plane_stability`.
    The native and general Helmholtz searches use the same default outer
    density branches as that minimization for the feed and each trial.
    """
    decision = scalar_equilibrium(model, state, "decision", _DEFAULT_TOLERANCE, 40)
    if decision is None:
        decision = multicomponent_equilibrium(model, state, "decision", _DEFAULT_TOLERANCE, 40)
    if isinstance(decision, bool):
        return decision
    if state.composition.ndim == 1 and _trial_proves_instability(model, state):
        return False
    result = tangent_plane_stability(model, state)
    if not result.converged:
        raise RuntimeError("TP stability search did not converge")
    return result.stable


def tangent_plane_stability(
    model: StateModel,
    state: ChemicalState,
    *,
    reference_phase: PhaseKind = "stable",
    initial_compositions: tuple[Tensor, ...] | None = None,
    tolerance: float = _DEFAULT_TOLERANCE,
    max_iterations: int = 40,
    minimizer: Literal["line-search-newton", "trust-region"] = "line-search-newton",
) -> StabilityResult:
    """Assess local phase stability by minimizing tangent-plane distance.

    The feed composition is evaluated as the reference state, and each trial
    composition is optimized in independent log-ratio coordinates. A negative
    normalized tangent-plane distance (TPD) identifies a composition that can
    lower the Gibbs energy. Multiple starting points are therefore important:
    the optimization is local and a single stationary point is not a global
    stability proof.

    Parameters
    ----------
    model
        Homogeneous-state model providing log fugacity coefficients.
    state
        Feed state. Temperature is in K, pressure is in Pa, and
        ``state.composition`` must be a one-dimensional mole-fraction vector.
    reference_phase
        Root requested when evaluating the feed fugacity coefficients.
        Trial phases are evaluated with the model's ``"stable"`` root.
    initial_compositions
        Optional trial mole-fraction vectors. Values are made positive and
        normalized before optimization. When omitted, the feed, Wilson-based
        vapor/liquid trials when available, and component-rich trials are used.
    tolerance
        Maximum absolute gradient component used by each local minimization.
        The stability decision allows a numerical margin of ``10 * tolerance``.
    max_iterations
        Maximum Newton/globalization iterations for each starting point.
    minimizer
        Local TPD minimizer. The default ``"line-search-newton"`` uses a
        safeguarded secant approximation to the Newton step for eligible
        binary cubic and multiparameter states and the dense Hessian in the general solver.
        ``"trust-region"`` uses the exact dense
        More-Sorensen restricted step of Petitfrere and Nichita (2014),
        sections 3.1-3.4, doi:10.1016/j.fluid.2013.08.039.

    Returns
    -------
    StabilityResult
        Lowest TPD found, its trial composition, local-solver diagnostics, and
        the resulting stability classification.

    Raises
    ------
    ValueError
        If the feed composition is batched rather than one-dimensional.

    Notes
    -----
    With default starts and stable roots, PR76, PR78 and SRK on CPU
    in float64 can use a scalar search for quadratic mixing, including
    temperature-dependent interactions, predictive groups, quadratic
    covolume and additive volume translations. For three or more components
    it combines normalized substitution
    and constrained Newton steps, then checks the curvature of the selected
    minimum. The converged interior minimum is differentiated implicitly.
    For fixed multiparameter tables with ideal terms the native solver
    supports binary and larger mixtures. For the feed and each trial the
    default policy compares
    Gibbs energies only on admissible outer branches, following Gernert,
    Jäger and Span (2014), Sec. 5, Eqs. (46)-(52),
    doi:10.1016/j.fluid.2014.05.012. It eliminates molar volume from the
    Helmholtz Hessian at fixed pressure and retains the feed and trial
    roots for implicit differentiation. Explicit starts and unresolved
    searches use the general minimizer with the same density policy.
    A different start can reach another local minimum. Setting the model's
    ``density_root_policy`` to ``"homogeneous-gibbs"`` also admits interior
    roots in the homogeneous Gibbs comparison.
    See Michelsen (1982), Part I, Eqs. (11)-(13) and (19),
    doi:10.1016/0378-3812(82)85001-2. A change of minimum or phase root
    can make the derivative discontinuous.

    ``StabilityResult.converged`` describes the local minimization associated
    with the reported minimum. Callers should not interpret a non-converged
    nonnegative TPD as conclusive evidence of stability. On a positive
    feed, the log-ratio search also checks potential differences when a
    trial fraction falls below the gradient tolerance.
    """
    if state.composition.ndim != 1:
        raise ValueError("stability analysis currently accepts one composition vector")
    if minimizer not in ("line-search-newton", "trust-region"):
        raise ValueError("unknown tangent-plane local minimizer")
    z = state.composition
    if (
        initial_compositions is None
        and reference_phase == "stable"
        and minimizer == "line-search-newton"
    ):
        result = scalar_equilibrium(model, state, "stability", tolerance, max_iterations)
        if result is None:
            result = multicomponent_equilibrium(
                model, state, "stability", tolerance, max_iterations
            )
        if isinstance(result, StabilityResult):
            return result
        multifluid = binary_model(model, state)
        if multifluid is not None:
            initial_compositions = _default_trials(model, state)
            minimum = binary_stability(
                multifluid, state, initial_compositions, tolerance, max_iterations
            )
            if minimum is not None:
                return minimum
    log_phi = _fixed_tp_log_phi(model, state.temperature, state.pressure)
    reference = _reduced_potentials(log_phi, z, reference_phase)
    if initial_compositions is None:
        initial_compositions = _default_trials(model, state)

    best_value = torch.tensor(torch.inf, dtype=z.dtype, device=z.device)
    best_composition = z
    best_iterations = 0
    best_converged = False
    for initial_composition in initial_compositions:
        trial = torch.clamp_min(initial_composition, 1.0e-16)

        if minimizer == "trust-region":
            # Petitfrere and Nichita equations (1)-(5) use positive formal
            # mole numbers directly. Their scale is part of the modified TPD
            # objective and must not be normalized before minimization.
            def formal_objective(formal_moles: Tensor) -> Tensor:
                total = formal_moles.sum()
                w = formal_moles / total
                # Michelsen (1982), Part I, Eq. (14), g*(Y).
                return (
                    1.0
                    - total
                    + torch.sum(
                        formal_moles * (torch.log(formal_moles) + log_phi(w, "stable") - reference)
                    )
                )

            coordinates = trial
            initial_radius = torch.clamp(
                torch.linalg.vector_norm(coordinates.detach()) / 10.0,
                min=1.0e-3,
                max=0.1,
            )
            trust_result = minimize_dense_trust_region(
                formal_objective,
                coordinates,
                is_feasible=lambda formal_moles: bool(
                    (
                        torch.isfinite(formal_moles)
                        & (formal_moles > torch.finfo(formal_moles.dtype).tiny)
                    )
                    .detach()
                    .all()
                ),
                initial_radius=initial_radius,
                maximum_radius=torch.maximum(
                    10.0 * initial_radius,
                    initial_radius.new_tensor(1.0),
                ),
                gradient_tolerance=tolerance,
                max_iterations=max_iterations,
            )
            q = trust_result.solution
            value = trust_result.objective
            iterations = trust_result.iterations
            converged = trust_result.converged
            composition = q / q.sum()
        else:
            trial = trial / trial.sum()
            coordinates = torch.log(trial[:-1]) - torch.log(trial[-1])

            def composition_objective(q: Tensor) -> Tensor:
                return _trial_tpd(log_phi, _independent_softmax(q), reference)

            q, value, iterations, converged = _newton_minimize(
                composition_objective,
                coordinates,
                tolerance=tolerance,
                max_iterations=max_iterations,
            )
            composition = _independent_softmax(q)
        if bool(value < best_value):
            best_value = value
            best_composition = composition
            best_iterations = iterations
            best_converged = converged

    # For trace fractions the log-ratio gradient contains a tiny factor
    # x_i. It can pass the stopping test even when the physical stationarity
    # equations fail. A negative trial still proves instability in this case.
    if (
        best_converged
        and minimizer == "line-search-newton"
        and bool((best_composition <= tolerance).any())
        and bool((z > 0).all())
    ):
        # Michelsen (1982), Part I, Eqs. (11)-(12), on the interior simplex.
        difference = _reduced_potentials(log_phi, best_composition, "stable") - reference
        best_converged = bool(difference.max() - difference.min() <= 10 * tolerance)

    if (
        best_converged
        and _tracked(best_value, best_composition)
        and bool((best_composition > 1e-14).all())
    ):
        # Michelsen (1982), Part I, Eqs. (11)-(13). The independent
        # potential differences vanish at an interior stationary point.
        def stationary(ratios: Tensor) -> Tensor:
            trial_x = _independent_softmax(ratios)
            diff = _reduced_potentials(log_phi, trial_x, "stable") - reference
            return diff[:-1] - diff[-1]

        ratios = best_composition[:-1].log() - best_composition[-1].log()
        # A small coordinate gradient can mask a large potential mismatch
        # close to a simplex face. Preserve the iteration derivative there.
        mismatch = stationary(ratios).abs().max()
        if bool(mismatch <= 10.0 * tolerance):
            ratios = _attach_roots(
                stationary,
                ratios,
                mismatch <= 10.0 * tolerance,
                order=3 if isinstance(model, MultiparameterEOS) else 2,
            )
            corrected = _independent_softmax(ratios)
            best_composition = best_composition.detach() + (corrected - corrected.detach())
            objective = _trial_tpd(log_phi, best_composition, reference)
            if minimizer == "trust-region":
                # At stationarity g* = 1 - exp(-TPD), Michelsen Part I, Eq. (14).
                objective = -torch.expm1(-objective)
            best_value = best_value.detach() + (objective - objective.detach())

    stability_tolerance = 10.0 * tolerance
    return StabilityResult(
        float(best_value.detach()) >= -stability_tolerance,
        best_value,
        best_composition,
        best_iterations,
        best_converged,
    )
