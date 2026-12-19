"""Stability-tested isothermal two-phase flash.

The phase-split strategy follows M. L. Michelsen, "The isothermal flash
problem. Part II. Phase-split calculation", *Fluid Phase Equilibria* 9
(1982), 21-40, doi:10.1016/0378-3812(82)85002-4. Preliminary stability uses
Michelsen Part I, doi:10.1016/0378-3812(82)85001-2.
"""

from __future__ import annotations

import warnings
from functools import partial
from typing import cast

import torch
from torch import Tensor

from torch_flash.components import ComponentSet
from torch_flash.eos.multiparameter import MultiparameterEOS
from torch_flash.exceptions import ConvergenceError, ConvergenceWarning
from torch_flash.initialization import wilson_k_values
from torch_flash.material_balance import rachford_rice
from torch_flash.properties import identify_flash_phases, phase_properties
from torch_flash.properties.state import StateModel
from torch_flash.solvers import minimize_dense_trust_region
from torch_flash.types import ChemicalState, FlashResult, PhaseKind

from ._binary_split import binary_split
from ._fugacity import _equilibrium_residual, _isothermal_phases
from ._implicit import _attach_roots, _tracked
from ._multifluid import (
    binary_model,
    density_root_conflicts,
    multicomponent_equilibrium,
    phase_evaluator,
)
from ._scalar_cubic import scalar_equilibrium
from .stability import _trial_proves_instability, tangent_plane_stability


def _model_components(model: StateModel) -> ComponentSet:
    required = (
        "critical_temperature",
        "critical_pressure",
        "acentric_factor",
        "molar_mass",
        "names",
    )
    if not all(hasattr(model, item) for item in required):
        raise ValueError("initial K values are required for a model without critical constants")
    return cast(ComponentSet, model)


def _multifluid_split(
    model: MultiparameterEOS, state: ChemicalState, wilson: Tensor, tolerance: float
) -> FlashResult | None:
    """Solve a binary tie line on the same liquid and vapor branches as the tensor flash."""
    t, p, z = state.temperature, state.pressure, state.composition
    track = any(
        v.requires_grad or torch.autograd.forward_ad.unpack_dual(v).tangent is not None
        for v in (t, p, z, *model.parameters())
    )
    # Search in scalar coordinates. Only the converged equations enter AD.
    search_state = ChemicalState(t.detach(), p.detach(), z.detach()) if track else state
    phase = phase_evaluator(model, search_state)
    try:
        # Limit the work spent on an uncertain branch before tensor fallback.
        x, y, iterations = binary_split(
            phase,
            float(z[0].detach()),
            float(wilson[0].detach()),
            float(wilson[1].detach()),
            tolerance,
            14,
        )
        ends = z.new_tensor([x, y])
        if track:

            def conditions(current: Tensor) -> tuple[Tensor, Tensor]:
                liquid, vapor = torch.stack((current, 1 - current), dim=1).unbind()
                left = liquid.log() + model.log_fugacity_coefficients(t, p, liquid, "liquid")
                right = vapor.log() + model.log_fugacity_coefficients(t, p, vapor, "vapor")
                # Michelsen (1982), Part II, Eq. (5), in logarithmic form.
                residual = left - right
                return residual, residual

            # At a simple root the fixed-Jacobian update has zero derivative
            # in the two endpoints. Each correction restores one derivative.
            matrix, value = torch.func.jacrev(conditions, has_aux=True)(ends)
            matrix = matrix.detach()
            ends = ends - torch.linalg.solve(matrix, value)
            for _ in range(2):
                ends = ends - torch.linalg.solve(matrix, conditions(ends)[0])

        if not bool(
            ((ends > 1e-10) & (ends < 1 - 1e-10)).all() & ((ends[1] - ends[0]).abs() > 1e-6)
        ):
            return None
        # Rachford and Rice (1952), Eq. (6), reduced to the binary lever rule.
        beta = (z[0] - ends[0]) / (ends[1] - ends[0])
        if not bool((beta > 0) & (beta < 1)):
            return None
        fractions = torch.stack((1 - beta, beta))
        liquid_x, vapor_y = torch.stack((ends, 1 - ends), dim=1).unbind()
        liquid = phase_properties(model, ChemicalState(t, p, liquid_x), "liquid", caloric=False)
        vapor = phase_properties(model, ChemicalState(t, p, vapor_y), "vapor", caloric=False)
    except (ArithmeticError, ConvergenceError, ValueError, torch.linalg.LinAlgError):
        return None
    mismatch = (liquid.log_fugacities - vapor.log_fugacities).abs().max()
    balance = (fractions[0] * liquid.composition + beta * vapor.composition - z).abs().max()
    if not bool(
        (mismatch <= tolerance) & (balance <= 1e-13) & (liquid.molar_volume < vapor.molar_volume)
    ):
        return None
    conflicts = density_root_conflicts(model, state, (liquid, vapor))
    return FlashResult(
        fractions,
        identify_flash_phases((liquid, vapor)),
        True,
        iterations,
        mismatch,
        not conflicts,
        {
            "solver": "binary-multifluid",
            "rachford_rice_iterations": 0,
            "density_root_policy": model.density_root_policy,
            **conflicts,
        },
    )


def two_phase_flash(
    model: StateModel,
    state: ChemicalState,
    *,
    initial_k_values: Tensor | None = None,
    check_stability: bool = True,
    tolerance: float = 1.0e-8,
    max_iterations: int = 100,
    raise_on_failure: bool = False,
) -> FlashResult:
    """Solve a scalar isothermal-isobaric two-phase flash.

    The solver optionally applies Michelsen tangent-plane stability analysis,
    solves the material balance with the safeguarded Rachford--Rice solver,
    and enforces equality of component fugacities. The general solver uses
    successive substitution followed by autodiff-assembled Newton steps.
    Binary cubic and multiparameter solvers solve the two fugacity equations
    directly in the phase mole fractions and apply the lever rule.

    Parameters
    ----------
    model
        Homogeneous-state model providing phase fugacity coefficients and
        properties.
    state
        Feed state with temperature in K, pressure in Pa, and one
        mole-fraction vector of shape ``(ncomponents,)``.
    initial_k_values
        Positive initial vapor-to-liquid equilibrium ratios with shape
        ``(ncomponents,)``. Wilson estimates are used when omitted, which
        requires critical constants and acentric factors on ``model``.
        Explicit ratios select the general solver.
    check_stability
        Test tangent-plane stability before attempting a split. A finite
        trial distance below -1e-8 establishes instability by Michelsen
        (1982), Part I, Eq. (11), doi:10.1016/0378-3812(82)85001-2.
        Otherwise the solver runs the full multistart minimization.
        A stable feed returns a one-phase result.
    tolerance
        Convergence threshold for the maximum absolute log-fugacity residual.
    max_iterations
        Maximum phase-equilibrium iterations after initialization.
    raise_on_failure
        Raise ``RuntimeError`` instead of emitting ``ConvergenceWarning`` when
        the phase-equilibrium iterations do not converge.

    Returns
    -------
    FlashResult
        Phase fractions, identified phase properties, convergence status,
        iteration count, and residual diagnostics. For a two-phase result,
        fractions are ordered liquid then vapor before phase identification.

    Raises
    ------
    ValueError
        If the composition is batched, suitable initial K values cannot be
        constructed, or no finite two-phase material-balance root is found.
    RuntimeError
        If convergence fails and ``raise_on_failure`` is true.

    Warns
    -----
    ConvergenceWarning
        If the requested split does not converge and ``raise_on_failure`` is
        false. The returned result is explicitly marked non-converged.

    Notes
    -----
    The scalar cubic specialization applies to PR76, PR78 and SRK on CPU
    in float64 with quadratic attraction and covolume, Wilson
    initialization and the default iteration budget. It uses binary secant
    steps or multicomponent extrapolated substitution
    for Michelsen (1982), Part II, Eq. (5), doi:10.1016/0378-3812(82)85002-4.
    On a converged, separated branch the implicit derivatives solve the
    linearized equilibrium equations. The phase count is discrete.
    Unresolved roots or splits fall back to the general solver.
    The solver diagnostic combines the size class and model name, e.g.
    ``"binary-srk"`` or ``"multicomponent-pr78"``. Stability testing refers
    to the feed. The multicomponent specialization also checks local
    stability of the split. A minimum projected TPD eigenvalue at or
    below 1e-10 sets ``stable=False`` even for a converged solution.
    Positive curvature cannot exclude a lower minimum far from either phase.
    For three or more components the CPU search uses the prebuilt
    built-in cubic extension when available, otherwise NumPy.
    Set TORCH_FLASH_NUMBA to 0 for NumPy or 1 for the optional Numba
    search before the first solve. All three share implicit derivatives.

    For multiparameter models with two or more components, fixed tables
    and ideal terms, the default CPU float64 search can solve the stability,
    pressure and equilibrium equations together in C++. The solver name is
    ``"binary-multifluid"`` or ``"multicomponent-multifluid"``. Binary states
    can also use a scalar secant search with up to 14 iterations. Explicit
    K values and unresolved splits use the general solver.

    All three searches use the outer density branches by default
    (Gernert, Jäger and Span, 2014, Sec. 5, Eqs. (46)-(52),
    doi:10.1016/j.fluid.2014.05.012). The flash reports the policy in
    ``diagnostics["density_root_policy"]``. For a converged split with
    positive feed fractions and ideal terms the general solver checks each
    phase against the preferred homogeneous root. A conflict or a failed
    comparison sets ``stable=False`` without changing ``converged``. In a
    conflict the diagnostics include the competing density in mol/m³,
    the Gibbs energy difference divided by RT and the two minimum
    projected curvatures. Implicit derivatives through third order apply
    locally to a smooth, isolated split.

    The reported equilibrium residual is
    ``max_i |log(K_i) - (log(phi_i^L) - log(phi_i^V))|``. A converged
    Rachford--Rice solve is necessary but is not by itself evidence of phase
    equilibrium.
    """
    if state.composition.ndim != 1:
        raise ValueError("two_phase_flash currently accepts one composition vector")
    z = state.composition
    if initial_k_values is None and max_iterations == 100:
        mode = "flash" if check_stability else "split"
        result = scalar_equilibrium(model, state, mode, tolerance, max_iterations)
        if result is None:
            result = multicomponent_equilibrium(model, state, mode, tolerance, max_iterations)
        if isinstance(result, FlashResult):
            return result
    diagnostics: dict[str, float | int | bool | str] = {}
    if isinstance(model, MultiparameterEOS):
        diagnostics["density_root_policy"] = model.density_root_policy
    if check_stability and not _trial_proves_instability(model, state):
        stability = tangent_plane_stability(model, state)
        if stability.stable:
            phase = phase_properties(model, state, "stable")
            return FlashResult(
                torch.ones(1, dtype=z.dtype, device=z.device),
                (phase,),
                stability.converged,
                stability.iterations,
                torch.clamp_min(stability.minimum_tpd, 0.0),
                True,
                {**diagnostics, "minimum_tpd": float(stability.minimum_tpd)},
            )

    if initial_k_values is None:
        initial_k_values = wilson_k_values(
            _model_components(model), state.temperature, state.pressure
        )
        if max_iterations == 100 and (multifluid := binary_model(model, state)) is not None:
            result = _multifluid_split(multifluid, state, initial_k_values, tolerance)
            if result is not None:
                return result
    log_k = torch.log(torch.clamp_min(initial_k_values, 1.0e-30))
    converged = False
    residual_norm = torch.tensor(torch.inf, dtype=z.dtype, device=z.device)
    rr = None

    log_phi = _isothermal_phases(model, state.temperature, ("liquid", "vapor"))
    equilibrium_residual = partial(_equilibrium_residual, partial(log_phi, state.pressure), z)

    accepted_residual = None
    for iteration in range(1, max_iterations + 1):
        if accepted_residual is None:
            try:
                rr = rachford_rice(z, torch.exp(log_k), tolerance=1.0e-13)
            except ValueError:
                # Pull non-straddling Wilson estimates toward a neutral split.
                log_k = log_k - torch.sum(z * log_k)
                continue
            residual = equilibrium_residual(log_k, rr)
        else:
            # The line search already computed this split and its residual.
            residual = accepted_residual
            accepted_residual = None
        residual_norm = residual.abs().max()
        if float(residual_norm.detach()) <= tolerance:
            converged = True
            break

        if iteration <= 12:
            damping = 0.8 if iteration < 5 else 0.5
            log_k = log_k - damping * residual
            continue

        jacobian = torch.func.jacrev(equilibrium_residual)(log_k)
        eye = torch.eye(log_k.numel(), dtype=log_k.dtype, device=log_k.device)
        try:
            step = torch.linalg.solve(jacobian + 1.0e-10 * eye, -residual)
        except torch.linalg.LinAlgError:
            step = -0.25 * residual
        factor = 1.0
        for _ in range(12):
            candidate = log_k + factor * step
            try:
                candidate_rr = rachford_rice(z, torch.exp(candidate), tolerance=1.0e-13)
                candidate_residual = equilibrium_residual(candidate, candidate_rr)
            except ValueError:
                factor *= 0.5
                continue
            if bool(candidate_residual.abs().max() < residual_norm):
                log_k = candidate
                rr = candidate_rr
                accepted_residual = candidate_residual
                break
            factor *= 0.5
        if accepted_residual is None:
            log_k = log_k - 0.2 * residual

    if rr is None:
        raise ValueError("could not construct a two-phase material-balance split")
    if not converged:
        # Only an untested final update requires another material balance.
        if accepted_residual is None:
            rr = rachford_rice(z, torch.exp(log_k), tolerance=1.0e-13)
            accepted_residual = equilibrium_residual(log_k, rr)
        residual_norm = accepted_residual.abs().max()
    elif _tracked(residual_norm, log_k):
        # The general solver also handles custom mixing and user-supplied starts.
        log_k = _attach_roots(
            equilibrium_residual,
            log_k,
            residual_norm <= tolerance,
            order=3 if isinstance(model, MultiparameterEOS) else 2,
        )
        log_k = log_k + 0.0 * initial_k_values
        rr = rachford_rice(z, torch.exp(log_k), tolerance=1.0e-13)
        residual_norm = equilibrium_residual(log_k, rr).abs().max()
    liquid_state = ChemicalState(state.temperature, state.pressure, rr.liquid_composition)
    vapor_state = ChemicalState(state.temperature, state.pressure, rr.vapor_composition)
    liquid = phase_properties(model, liquid_state, "liquid", caloric=False)
    vapor = phase_properties(model, vapor_state, "vapor", caloric=False)
    if not converged:
        message = (
            f"two-phase flash did not converge in {max_iterations} iterations "
            f"(log-fugacity residual {float(residual_norm):.3e})"
        )
        if raise_on_failure:
            raise RuntimeError(message)
        warnings.warn(message, ConvergenceWarning, stacklevel=2)
    fractions = torch.stack((rr.liquid_fraction, rr.vapor_fraction))
    identified_phases = identify_flash_phases((liquid, vapor))
    diagnostics["rachford_rice_iterations"] = rr.iterations
    stable = converged
    if (
        converged
        and type(model) is MultiparameterEOS
        and len(model.names) >= 2
        and state.temperature.ndim == state.pressure.ndim == 0
        and model.has_ideal_terms
        and bool((z > 0).all())
    ):
        conflicts = density_root_conflicts(model, state, (liquid, vapor))
        diagnostics.update(conflicts)
        stable = not conflicts
    return FlashResult(
        fractions,
        identified_phases,
        converged,
        iteration,
        residual_norm,
        stable,
        diagnostics,
    )


def two_phase_trust_region_flash(
    model: StateModel,
    state: ChemicalState,
    *,
    initial_k_values: Tensor | None = None,
    phase_roots: tuple[PhaseKind, PhaseKind] = ("liquid", "vapor"),
    check_stability: bool = True,
    tolerance: float = 1.0e-8,
    max_iterations: int = 100,
    raise_on_failure: bool = False,
) -> FlashResult:
    """Minimize two-phase Gibbs energy with an exact dense trust region.

    The formulation follows M. Petitfrere and D. V. Nichita, "Robust and
    efficient Trust-Region based stability analysis and multiphase flash
    calculations", *Fluid Phase Equilibria* 362 (2014), 51-68, equations
    (8)-(15) and sections 3.1-3.4,
    doi:10.1016/j.fluid.2013.08.039. Direct component mole amounts in the
    initially smaller phase are independent variables; the corresponding
    amounts in the reference phase are dependent, so component material
    balance is exact at every accepted step. PyTorch autodiff supplies the
    exact gradient and Hessian.

    Parameters
    ----------
    model
        Homogeneous-state fugacity model.
    state
        Scalar temperature in K, pressure in Pa, and one feed-composition
        vector.
    initial_k_values
        Optional positive vapor-to-liquid ratios. Wilson values are used when
        omitted.
    phase_roots
        Root requests for the two candidate phases.
    check_stability
        Run trust-region tangent-plane stability first. A stable feed returns
        one homogeneous phase without minimizing a split.
    tolerance
        Maximum dimensionless log-fugacity residual and trust-region gradient
        tolerance.
    max_iterations
        Maximum trust-region iterations.
    raise_on_failure
        Raise ``RuntimeError`` rather than emitting ``ConvergenceWarning`` for
        a non-converged or phase-collapsed result.

    Returns
    -------
    FlashResult
        Phase fractions, properties, convergence flag, fugacity residual, and
        trust-region diagnostics.

    Raises
    ------
    ValueError
        If state shapes, phase roots, iteration controls, or initial ratios
        are invalid.
    RuntimeError
        If the split fails and ``raise_on_failure`` is true.

    Warns
    -----
    ConvergenceWarning
        If the trust-region stationary point does not also pass fugacity and
        phase-fraction gates.

    Notes
    -----
    This is a local two-phase minimization. It does not replace multistart
    stability analysis or prove that no third phase has lower Gibbs energy.
    The default :func:`two_phase_flash` remains preferable for ordinary
    well-conditioned vapor-liquid states unless matched benchmarks establish
    a trust-region advantage.
    """
    if state.composition.ndim != 1:
        raise ValueError("two-phase trust-region flash accepts one composition vector")
    if len(phase_roots) != 2 or any(
        phase not in ("liquid", "vapor", "stable") for phase in phase_roots
    ):
        raise ValueError("phase_roots must contain two valid phase-root requests")
    if tolerance <= 0.0 or max_iterations <= 0:
        raise ValueError("two-phase trust-region controls must be positive")
    z = state.composition / state.composition.sum()
    if not bool(torch.isfinite(z).all() & (z > 0.0).all()):
        raise ValueError(
            "two-phase trust-region flash requires finite strictly positive feed fractions"
        )
    diagnostics: dict[str, float | int | bool | str] = {}
    if isinstance(model, MultiparameterEOS):
        diagnostics["density_root_policy"] = model.density_root_policy
    if check_stability:
        stability = tangent_plane_stability(
            model,
            state,
            minimizer="trust-region",
            tolerance=min(tolerance, 1.0e-9),
            max_iterations=max_iterations,
        )
        if stability.stable and stability.converged:
            phase = phase_properties(model, state, "stable")
            return FlashResult(
                torch.ones(1, dtype=z.dtype, device=z.device),
                (phase,),
                True,
                stability.iterations,
                torch.clamp_min(stability.minimum_tpd, 0.0),
                True,
                {
                    "minimum_tpd": float(stability.minimum_tpd),
                    "trust_region_stability": True,
                    **diagnostics,
                },
            )

    if initial_k_values is None:
        initial_k_values = wilson_k_values(
            _model_components(model),
            state.temperature,
            state.pressure,
        )
    if initial_k_values.shape != z.shape or not bool(
        torch.isfinite(initial_k_values).all() & (initial_k_values > 0.0).all()
    ):
        raise ValueError("initial K values must be a finite positive component vector")
    log_k = torch.log(initial_k_values)
    log_k = log_k - torch.sum(z * log_k)
    split = rachford_rice(z, torch.exp(log_k), tolerance=1.0e-13)
    first_initial_moles = split.liquid_fraction * split.liquid_composition
    second_initial_moles = split.vapor_fraction * split.vapor_composition
    independent_is_first = first_initial_moles <= second_initial_moles
    initial = torch.where(
        independent_is_first,
        first_initial_moles,
        second_initial_moles,
    )
    mole_floor = 16.0 * torch.finfo(z.dtype).eps * z
    initial = torch.minimum(
        torch.maximum(initial, mole_floor),
        z - mole_floor,
    )

    log_phi = _isothermal_phases(model, state.temperature, phase_roots)

    def quantities(independent_moles: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        first_moles = torch.where(
            independent_is_first,
            independent_moles,
            z - independent_moles,
        )
        second_moles = z - first_moles
        phase_moles = torch.stack((first_moles, second_moles))
        fractions = phase_moles.sum(dim=-1)
        compositions = phase_moles / fractions[:, None]
        coefficients = torch.stack(log_phi(state.pressure, compositions.unbind(0)))
        chemical_potential = torch.log(compositions) + coefficients
        gibbs = torch.sum(phase_moles * chemical_potential)
        return gibbs, fractions, compositions, chemical_potential

    result = minimize_dense_trust_region(
        lambda independent_moles: quantities(independent_moles)[0],
        initial,
        is_feasible=lambda independent_moles: bool(
            (
                torch.isfinite(independent_moles)
                & (independent_moles > mole_floor)
                & (independent_moles < z - mole_floor)
            )
            .detach()
            .all()
        ),
        gradient_tolerance=tolerance,
        max_iterations=max_iterations,
    )
    _, fractions, compositions, chemical_potential = quantities(result.solution)
    residual_norm = (chemical_potential[1] - chemical_potential[0]).abs().max()
    phase_fraction_tolerance = max(10.0 * tolerance, 1.0e-10)
    physical = bool((fractions.detach() > phase_fraction_tolerance).all())
    converged = result.converged and physical and bool(residual_norm.detach() <= tolerance)
    phases = tuple(
        phase_properties(
            model,
            ChemicalState(state.temperature, state.pressure, composition),
            phase_kind,
            caloric=False,
        )
        for composition, phase_kind in zip(
            compositions,
            phase_roots,
            strict=True,
        )
    )
    if not converged:
        message = (
            "two-phase trust-region flash did not produce a physical "
            f"residual-converged split in {result.iterations} iterations "
            f"(log-fugacity residual {float(residual_norm):.3e})"
        )
        if raise_on_failure:
            raise RuntimeError(message)
        warnings.warn(message, ConvergenceWarning, stacklevel=2)
    conflicts = {}
    if converged and isinstance(model, MultiparameterEOS) and model.has_ideal_terms:
        conflicts = density_root_conflicts(model, state, phases)
    return FlashResult(
        fractions,
        identify_flash_phases(phases),
        converged,
        result.iterations,
        residual_norm,
        converged and not conflicts,
        {
            **diagnostics,
            **conflicts,
            "trust_region_accepted_steps": result.accepted_steps,
            "trust_region_rejected_steps": result.rejected_steps,
            "trust_region_gradient_norm": float(result.gradient_norm),
            "trust_region_minimum_hessian_eigenvalue": float(result.minimum_hessian_eigenvalue),
        },
    )
