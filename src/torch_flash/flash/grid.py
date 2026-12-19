"""Batched stability-tested one-, two-, and three-phase grid flashes.

The fast hierarchy combines tangent-plane stability, vectorized two-phase
flash, sparse Gibbs-allocation minimization, and Newton refinement.
A full multistart Gibbs calculation remains available as a correctness oracle.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal, cast

import torch
from torch import Tensor

from torch_flash.components import ComponentSet
from torch_flash.exceptions import InvalidStateError
from torch_flash.flash._binary_cubic import coefficients
from torch_flash.flash._fugacity import (
    _fixed_tp_log_phi,
    _isothermal_phases,
    _PhaseEvaluator,
    _uses_standard_cubic_phases,
)
from torch_flash.flash._scalar_cubic import _can_use_native_cubic, _interaction_matrices
from torch_flash.flash.batched import (
    batched_tangent_plane_stability,
    batched_two_phase_flash,
)
from torch_flash.initialization import wilson_k_values
from torch_flash.material_balance.rachford_rice import _native
from torch_flash.properties.state import StateModel
from torch_flash.solvers import (
    batched_damped_newton,
    minimize_batched_dense_trust_region,
    minimize_dense_trust_region,
)
from torch_flash.types import (
    BatchedStabilityResult,
    BatchedTwoPhaseFlashResult,
    ChemicalState,
    PhaseIdentificationCriterion,
    PhaseKind,
)

DEFAULT_GRID_PHASE_IDENTIFICATION_METHODS: tuple[PhaseIdentificationCriterion, ...] = (
    "li-pseudo-critical-temperature",
    "pedersen-volume-to-covolume",
    "perschke-negative-flash",
    "pasad-isothermal-compressibility-derivative",
    "bennett-thermal-expansion-derivative",
    "venkatarathnam-oellrich-phase-identification-parameter",
)

GRID_PHASE_REGION_LABELS = ("V", "L", "LV", "LL", "three-phase", "unavailable")


@dataclass(frozen=True)
class GridFlashOptions:
    """Numerical controls for batched phase-count-discovering TP flashes.

    The defaults target float64 reference calculations. Tolerances are applied
    to dimensionless log-fugacity or composition residuals unless stated
    otherwise. Changing a start count, merge tolerance, or Gibbs acceptance
    tolerance can change which basin is selected; these fields are therefore
    part of the scientific configuration rather than hidden performance
    switches.

    Attributes
    ----------
    chunk_size
        Maximum number of independent states passed to one batched stability
        or fixed two-phase kernel. It bounds temporary tensor size; it does not
        subdivide or couple the thermodynamic problem.
    random_allocation_starts
        Number of reproducible random three-phase component-allocation starts
        added to the deterministic Wilson and component-rich starts.
    random_seed
        PyTorch generator seed used only for random allocation starts.
    fallback_workers
        Number of Python threads used for the final sparse scalar refinement.
        The batched search is already vectorized. Values above one may be
        slower when PyTorch intra-operation threading is also enabled.
    debug
        Print fallback candidate counts and Newton acceptance summaries.
        Library results and numerical tolerances are unchanged.
    phase_fraction_tolerance
        Minimum retained molar phase fraction. Smaller phases are treated as
        disappearing and removed after refinement.
    phase_composition_merge_tolerance
        Maximum absolute mole-fraction difference for merging two candidate
        phase compositions.
    gibbs_reduction_tolerance
        Minimum dimensionless reduction in ``G/(R*T)`` required to replace a
        converged lower-phase-count state.
    fugacity_tolerance
        Maximum absolute log-fugacity equality residual accepted for a
        multiphase result.
    material_balance_tolerance
        Maximum absolute component mole-fraction material-balance residual.
    flash_newton_tolerance
        Maximum residual used to terminate each scalar equal-fugacity Newton
        refinement.
    stability_tolerance
        Tangent-plane-distance and stability-iteration tolerance. A state is
        treated as unstable when its minimum TPD is less than the negative of
        this value.
    independent_reflash_starts
        Number of lowest-Gibbs starts independently refined by
        :func:`flash_grid_oracle` for each multicomponent state.
    stability_iterations
        Maximum successive-substitution passes in each batched stability
        calculation.
    two_phase_substitution_iterations
        Maximum fixed-substitution passes before the batched two-phase Newton
        correction.
    two_phase_newton_iterations
        Maximum batched autodiff-Newton corrections for a known two-phase
        state.
    gibbs_fallback_adam_iterations
        Adam iterations applied simultaneously to the sparse difficult-state
        component-allocation problems.
    three_phase_newton_iterations
        Maximum Newton corrections per three-phase candidate.

    Raises
    ------
    ValueError
        If an iteration, chunk, worker, or independent-start count is not
        positive; if ``random_allocation_starts`` is negative; or if a
        tolerance is not positive.
    """

    chunk_size: int = 2048
    random_allocation_starts: int = 8
    random_seed: int = 20260724
    fallback_workers: int = 1
    debug: bool = False
    phase_fraction_tolerance: float = 1.0e-4
    phase_composition_merge_tolerance: float = 2.0e-3
    gibbs_reduction_tolerance: float = 2.0e-7
    fugacity_tolerance: float = 1.0e-8
    material_balance_tolerance: float = 5.0e-11
    flash_newton_tolerance: float = 1.0e-11
    stability_tolerance: float = 1.0e-7
    independent_reflash_starts: int = 4
    stability_iterations: int = 40
    two_phase_substitution_iterations: int = 30
    two_phase_newton_iterations: int = 8
    gibbs_fallback_adam_iterations: int = 80
    three_phase_newton_iterations: int = 48

    def __post_init__(self) -> None:
        positive_integers = (
            self.chunk_size,
            self.fallback_workers,
            self.independent_reflash_starts,
            self.stability_iterations,
            self.two_phase_substitution_iterations,
            self.two_phase_newton_iterations,
            self.gibbs_fallback_adam_iterations,
            self.three_phase_newton_iterations,
        )
        if any(value <= 0 for value in positive_integers):
            raise ValueError(
                "grid-flash iteration, chunk, start, and worker counts must be positive"
            )
        if self.random_allocation_starts < 0:
            raise ValueError("random_allocation_starts must be nonnegative")
        positive_tolerances = (
            self.phase_fraction_tolerance,
            self.phase_composition_merge_tolerance,
            self.gibbs_reduction_tolerance,
            self.fugacity_tolerance,
            self.material_balance_tolerance,
            self.flash_newton_tolerance,
            self.stability_tolerance,
        )
        if any(value <= 0.0 for value in positive_tolerances):
            raise ValueError("grid-flash tolerances must be positive")


@dataclass(frozen=True)
class BinaryThreePhaseInvariant:
    """Solved binary three-phase invariant used by a grid flash.

    Attributes
    ----------
    temperature
        Scalar invariant temperature in K.
    pressure
        Scalar invariant pressure in Pa.
    phase_compositions
        Tensor with shape ``(3, 2)`` containing normalized binary phase mole
        fractions. Rows are sorted by increasing first-component mole
        fraction; root labels are not encoded in this ordering.
    residual_norm
        Maximum absolute dimensionless log-fugacity mismatch among the three
        phases.
    iterations
        Number of damped autodiff-Newton iterations attempted.
    converged
        Whether ``residual_norm`` satisfies the requested solver tolerance.

    Notes
    -----
    A binary three-phase invariant fixes phase compositions and pressure at a
    specified temperature, but it does not uniquely fix all three phase
    fractions. :func:`flash_grid` applies a positive centered lever-rule
    representative only for feeds strictly inside the outer phase-composition
    interval.
    """

    temperature: Tensor
    pressure: Tensor
    phase_compositions: Tensor
    residual_norm: Tensor
    iterations: int
    converged: bool


@dataclass(frozen=True)
class BinaryThreePhaseInvariantBatch:
    """Independent binary three-phase invariants solved in one tensor batch.

    Attributes
    ----------
    temperature, pressure
        State temperatures in K and solved pressures in Pa with shape
        ``(batch,)``.
    phase_compositions
        Sorted binary phase compositions with shape ``(batch, 3, 2)``.
    residual_norm
        Per-state maximum dimensionless log-fugacity mismatch.
    iterations
        Per-state damped-Newton iteration counts.
    converged
        Per-state residual-convergence flags.
    """

    temperature: Tensor
    pressure: Tensor
    phase_compositions: Tensor
    residual_norm: Tensor
    iterations: Tensor
    converged: Tensor


@dataclass(frozen=True)
class GridEquilibrium:
    """Padded phase-equilibrium results over independent TP states.

    State fields are flattened in row-major order. ``grid_shape`` records the
    original temperature/pressure batch shape so callers can reshape any
    per-state tensor without reconstructing axis lengths.

    Attributes
    ----------
    temperatures
        Flattened temperatures in K with shape ``(nstates,)``.
    pressures
        Flattened pressures in Pa with shape ``(nstates,)``.
    feeds
        Normalized overall mole fractions with shape
        ``(nstates, ncomponents)``.
    grid_shape
        Original non-scalar batch shape of the input temperatures and
        pressures.
    phase_fractions
        Molar phase fractions with shape ``(nstates, 3)``. Entries beyond
        ``phase_counts`` are zero.
    phase_compositions
        Equilibrium mole fractions with shape
        ``(nstates, 3, ncomponents)``. Padded phase rows are NaN.
    phase_counts
        Number of retained distinct phases per state, from one through three.
    gibbs_reduction
        Dimensionless reduction in ``G/(R*T)`` relative to the homogeneous
        feed state.
    fugacity_residual
        Maximum absolute log-fugacity mismatch among retained phases.
    material_balance_residual
        Maximum absolute component mole-fraction material-balance residual.
    converged
        Per-state flag requiring both fugacity and material-balance gates.
        Callers must inspect this tensor before interpreting phase counts.
    elapsed_seconds
        Total wall-clock seconds for the grid call.
    batched_search_seconds
        Wall-clock seconds spent in stability, vectorized two-phase work, and
        initial Gibbs candidate discovery.
    refinement_seconds
        Wall-clock seconds spent refining and auditing difficult states.
    difficult_state_count
        Number of states sent to the difficult-state Gibbs fallback. For
        :func:`flash_grid_oracle`, this is the number of multicomponent states
        examined independently.
    topology_audit_count
        Number of distinct additional cells selected by the two-dimensional
        enclosed-cell and three-phase-boundary continuation audits. This is
        zero for :func:`flash_grid_oracle`.
    initial_fallback_replacements
        Number of first-pass grid candidates replaced by a lower-Gibbs,
        converged difficult-state result.
    topology_audit_replacements
        Number of already-installed grid candidates replaced by a lower-Gibbs,
        converged result during the subsequent two-dimensional audits.

    Notes
    -----
    Root selection, physical phase identification, and equilibrium phase count
    are separate. Use :func:`identify_grid_phases` to label the returned
    equilibrium compositions. Grid flashes are solver operations with
    discrete phase-count decisions; returned tensors are diagnostic results,
    not a differentiable end-to-end flash mapping.
    """

    temperatures: Tensor
    pressures: Tensor
    feeds: Tensor
    grid_shape: tuple[int, ...]
    phase_fractions: Tensor
    phase_compositions: Tensor
    phase_counts: Tensor
    gibbs_reduction: Tensor
    fugacity_residual: Tensor
    material_balance_residual: Tensor
    converged: Tensor
    elapsed_seconds: float
    batched_search_seconds: float
    refinement_seconds: float
    difficult_state_count: int
    topology_audit_count: int
    initial_fallback_replacements: int
    topology_audit_replacements: int


@dataclass(frozen=True)
class TrustRegionGridPolishResult:
    """Batched NLVM Trust-Region audit of a phase-discovered grid.

    Attributes
    ----------
    equilibrium
        Copy of the supplied grid with every attempted multiphase state
        replaced by the Trust-Region result. A one-phase state whose
        Trust-Region TPD minimum is negative is promoted to a two-phase
        Trust-Region flash when the instability supplies a physical seed.
    attempted
        Boolean tensor with shape ``(nstates,)`` selecting converged input
        states. One-phase rows receive a Trust-Region stability audit; two-
        and three-phase rows receive an NLVM Trust-Region flash.
    converged
        Per-state Trust-Region convergence flags. Unattempted states are
        false. A true value requires the optimization, fugacity, material
        balance, positive-fraction, and separated-phase gates.
    iterations, accepted_steps, rejected_steps
        Per-state outer iteration and step-decision counts. Unattempted rows
        contain zero.
    gradient_norm
        Final infinity norm of the dimensionless Gibbs objective gradient.
    minimum_hessian_eigenvalue
        Smallest eigenvalue of the final symmetrized exact Hessian.
    minimum_tpd
        Final modified tangent-plane-distance minimum for audited one-phase
        states. Multiphase rows contain NaN.
    maximum_phase_composition_change
        Largest absolute mole-fraction change from the independently
        discovered seed, comparing the preserved phase rows.
    elapsed_seconds
        Wall-clock seconds spent in the Trust-Region audit.

    Notes
    -----
    This result validates a local fixed-phase-count solver against phase
    counts discovered independently. It is not itself a global phase-count
    proof. Inspect ``attempted`` and ``converged`` before using the polished
    equilibrium.
    """

    equilibrium: GridEquilibrium
    attempted: Tensor
    converged: Tensor
    iterations: Tensor
    accepted_steps: Tensor
    rejected_steps: Tensor
    gradient_norm: Tensor
    minimum_hessian_eigenvalue: Tensor
    minimum_tpd: Tensor
    maximum_phase_composition_change: Tensor
    elapsed_seconds: float


@dataclass(frozen=True)
class GridPhaseIdentification:
    """Physical identities evaluated at every equilibrium composition.

    Attributes
    ----------
    methods
        Ordered phase-identification criteria. This is the leading axis of all
        returned tensors.
    phase_identity_codes
        Integer tensor with shape ``(nmethods, nstates, 3)``. Codes are -1 for
        unknown or padded, 0 for liquid, and 1 for vapor.
    criterion_values
        Native scalar criterion values with the same padded shape as
        ``phase_identity_codes``. Units depend on the method: dimensionless
        ``T/Tc``, dimensionless ``V/b``, dimensionless negative-flash
        residual, ``1/(Pa K)``, ``1/K^2``, or the dimensionless
        Venkatarathnam-Oellrich phase-identification parameter.
    thresholds
        Decision threshold in the same units as each criterion value.
    ambiguous
        Boolean ambiguity flags with shape ``(nmethods, nstates, 3)``. Padded,
        unavailable, and non-converged entries are true.
    region_codes
        Integer tensor with shape ``(nmethods, *grid_shape)`` indexing
        :data:`GRID_PHASE_REGION_LABELS`.
    elapsed_seconds
        Wall-clock seconds spent evaluating all requested methods.
    method_elapsed_seconds
        Wall-clock seconds for each complete method pass, in ``methods``
        order. Their sum differs from ``elapsed_seconds`` only by result
        allocation and assembly overhead. Timings are workload diagnostics,
        not deterministic numerical outputs.

    Notes
    -----
    The ``"three-phase"`` region is deliberately identity-neutral. Individual
    phase codes retain whether a criterion returned LLV, LLL, or another
    combination. Scalar diagnostic values are detached to avoid retaining one
    higher-order autodiff graph per grid cell. Call :func:`identify_phase`
    directly when derivatives of a criterion with respect to state or model
    parameters are required.
    """

    methods: tuple[PhaseIdentificationCriterion, ...]
    phase_identity_codes: Tensor
    criterion_values: Tensor
    thresholds: Tensor
    ambiguous: Tensor
    region_codes: Tensor
    elapsed_seconds: float
    method_elapsed_seconds: tuple[float, ...]


@dataclass(frozen=True)
class PhaseRegionBoundaryCurve:
    """One adaptively localized boundary of a classified phase region.

    Attributes
    ----------
    region_code
        Index into :data:`GRID_PHASE_REGION_LABELS` for the region enclosed or
        followed by this curve.
    temperature, pressure
        Ordered one-dimensional curve coordinates in K and Pa. Their lengths
        match and are at least two.
    closed
        Whether graph traversal returned to the first refined grid edge.

    Notes
    -----
    The curve connects equilibrium classifications and is not a coexistence
    continuation solve. Its vertices are localized by re-flashing bisection
    states on grid edges whose endpoint region codes differ.
    """

    region_code: int
    temperature: Tensor
    pressure: Tensor
    closed: bool


@dataclass(frozen=True)
class PhaseRegionBoundarySet:
    """Adaptively refined boundaries and localization diagnostics.

    Attributes
    ----------
    curves
        Connected phase-region boundary curves. Different region codes can
        share a physical interface and therefore have coincident curves.
    refined_edge_count
        Number of unique coarse-grid edges whose endpoint classifications
        differ.
    refinement_state_count
        Total midpoint states submitted to batched flashes.
    failed_midpoint_count
        Number of midpoint flashes that did not pass the flash convergence
        gate. Such classifications remain explicit in the bisection audit.
    ambiguous_cell_count
        Number of checkerboard marching-squares cells resolved with the
        deterministic isolated-corner convention.
    maximum_temperature_bracket, maximum_pressure_bracket
        Largest final edge-bracket widths in K and Pa.
    """

    curves: tuple[PhaseRegionBoundaryCurve, ...]
    refined_edge_count: int
    refinement_state_count: int
    failed_midpoint_count: int
    ambiguous_cell_count: int
    maximum_temperature_bracket: float
    maximum_pressure_bracket: float


MAX_PHASES = 3


def identify_grid_phases(
    model: StateModel,
    equilibrium: GridEquilibrium,
    *,
    methods: tuple[PhaseIdentificationCriterion, ...] = DEFAULT_GRID_PHASE_IDENTIFICATION_METHODS,
    phase: PhaseKind = "stable",
    volume_to_covolume_threshold: float = 1.75,
    pseudo_critical_temperature_factor: float = 1.0,
    ambiguity_relative_tolerance: float = 0.05,
    pip_denominator_relative_tolerance: float | None = None,
    pip_autodiff_chunk_size: int = 4096,
    response_autodiff_chunk_size: int = 2048,
) -> GridPhaseIdentification:
    """Identify each equilibrium phase and summarize paper-style regions.

    Equilibrium phase count and physical identity remain separate: this
    function never changes the flash result. Each method is applied to every
    converged phase at its equilibrium composition.

    Parameters
    ----------
    model
        Homogeneous-state model used to produce ``equilibrium``. It must expose
        the properties required by every requested criterion.
    equilibrium
        Result returned by :func:`flash_grid` or
        :func:`flash_grid_oracle`.
    methods
        Unique ordered criteria to evaluate. The default is the five Bennett
        and Schmidt methods plus the Venkatarathnam-Oellrich
        pressure-derivative parameter.
    phase
        Homogeneous EoS root request used while evaluating each already
        separated equilibrium composition. ``"stable"`` is normally
        appropriate.
    volume_to_covolume_threshold
        Dimensionless Pedersen ``V/b`` separator. Values above the threshold
        are vapor-like.
    pseudo_critical_temperature_factor
        Positive factor multiplying Li's volume-weighted pseudo-critical
        temperature. Bennett and Schmidt use one.
    ambiguity_relative_tolerance
        Nonnegative relative band around each criterion threshold. It changes
        only ``ambiguous`` flags, not the sign-based identity.
    pip_denominator_relative_tolerance
        Optional scaled singularity threshold for the dimensionless
        Venkatarathnam-Oellrich criterion. ``None`` uses the square root of
        machine epsilon. It is ignored by all other methods.
    pip_autodiff_chunk_size
        Positive maximum number of independent equilibrium phases passed to
        one batched evaluation of the
        Venkatarathnam-Oellrich parameter. Smaller chunks reduce temporary
        memory; larger chunks reduce repeated setup and result
        assembly. The default balances throughput with temporary memory for
        multicomponent CPU batches. This setting does not couple states or
        change the defining equations.
    response_autodiff_chunk_size
        Positive maximum number of independent equilibrium phases passed to
        one batched evaluation of either response
        derivative criterion. Each requested method is evaluated
        independently; work is not shared between methods.

    Returns
    -------
    GridPhaseIdentification
        Per-phase identities, native criterion values and thresholds,
        ambiguity flags, paper-style region codes, total elapsed time, and one
        measured elapsed time per requested method.

    Raises
    ------
    ValueError
        If no method is requested, a method is repeated, the equilibrium
        arrays are inconsistent, or a criterion option is invalid.
    TypeError
        If the model lacks a property required by a requested method and that
        method cannot report itself as unavailable.

    Notes
    -----
    A non-converged equilibrium state or an unavailable/unknown phase identity
    maps to the ``"unavailable"`` region. For two phases, any vapor-like phase
    maps to ``"LV"`` and otherwise to ``"LL"``. Three phases share one plotting
    category; inspect ``phase_identity_codes`` for the exact labels.

    The two response-derivative criteria and the
    Venkatarathnam-Oellrich pressure-derivative parameter evaluate first and
    second pressure derivatives at every equilibrium composition. Cubic
    models with classical quadratic mixing use analytical partials. The
    Li pseudo-critical-temperature and Perschke negative-flash algebra is also
    evaluated over one leading phase batch when the required component
    properties are tensors; models without those properties retain the scalar
    unavailable-result behavior. Each requested method is executed as an
    independent complete pass, so ``method_elapsed_seconds`` represents the
    practical single-method workload rather than shared multi-method work. The
    returned grid tensors are detached intentionally; the scalar
    :func:`identify_phase` API retains its autodiff graph.
    """
    from torch_flash.properties.phase_identification import (
        _negative_flash_terms,
        _phase_response_details,
        identify_phase,
        li_pseudo_critical_temperature,
        phase_identification_parameter,
        volume_to_covolume_ratio,
    )

    if not methods:
        raise ValueError("at least one phase-identification method is required")
    if len(set(methods)) != len(methods):
        raise ValueError("phase-identification methods must be unique")
    if not math.isfinite(volume_to_covolume_threshold) or volume_to_covolume_threshold <= 0.0:
        raise ValueError("volume-to-covolume threshold must be finite and positive")
    if (
        not math.isfinite(pseudo_critical_temperature_factor)
        or pseudo_critical_temperature_factor <= 0.0
    ):
        raise ValueError("pseudo-critical-temperature factor must be finite and positive")
    if not math.isfinite(ambiguity_relative_tolerance) or ambiguity_relative_tolerance < 0.0:
        raise ValueError("ambiguity relative tolerance must be finite and non-negative")
    if pip_denominator_relative_tolerance is not None and (
        not math.isfinite(pip_denominator_relative_tolerance)
        or pip_denominator_relative_tolerance < 0.0
    ):
        raise ValueError("PIP denominator relative tolerance must be finite and non-negative")
    if pip_autodiff_chunk_size < 1:
        raise ValueError("pip_autodiff_chunk_size must be positive")
    if response_autodiff_chunk_size < 1:
        raise ValueError("response_autodiff_chunk_size must be positive")
    state_count = equilibrium.temperatures.numel()
    if equilibrium.phase_counts.shape != (state_count,):
        raise ValueError("equilibrium phase counts do not match the state batch")

    result_shape = (len(methods), state_count, MAX_PHASES)
    identities = torch.full(
        result_shape,
        -1,
        dtype=torch.int8,
        device=equilibrium.feeds.device,
    )
    criterion_values = equilibrium.temperatures.new_full(result_shape, torch.nan)
    thresholds = equilibrium.temperatures.new_full(result_shape, torch.nan)
    ambiguous = torch.ones(
        result_shape,
        dtype=torch.bool,
        device=equilibrium.feeds.device,
    )
    region_codes = torch.full(
        (len(methods), state_count),
        GRID_PHASE_REGION_LABELS.index("unavailable"),
        dtype=torch.int8,
        device=equilibrium.feeds.device,
    )
    started = time.perf_counter()
    method_elapsed_seconds = []

    def active_phase_indices() -> tuple[Tensor, Tensor, Tensor]:
        active = equilibrium.converged[:, None] & (
            torch.arange(MAX_PHASES, device=equilibrium.feeds.device)[None, :]
            < equilibrium.phase_counts[:, None]
        )
        state_indices, phase_indices = torch.nonzero(active, as_tuple=True)
        return active, state_indices, phase_indices

    def store_batched_identification(
        method_index: int,
        active: Tensor,
        state_indices: Tensor,
        phase_indices: Tensor,
        criterion: Tensor,
        threshold: Tensor,
        *,
        vapor_if_positive: bool,
        ambiguity_margin: Tensor,
        ambiguity_limit: Tensor,
    ) -> None:
        positive = criterion > threshold
        vapor = positive if vapor_if_positive else ~positive
        identities[method_index, state_indices, phase_indices] = vapor.to(torch.int8)
        criterion_values[method_index, state_indices, phase_indices] = criterion.detach()
        thresholds[method_index, state_indices, phase_indices] = torch.broadcast_to(
            threshold,
            criterion.shape,
        ).detach()
        ambiguous[method_index, state_indices, phase_indices] = (
            ambiguity_margin.abs() <= ambiguity_limit
        ).detach()

        state_identities = identities[method_index]
        batched_has_vapor = ((state_identities == 1) & active).any(dim=-1)
        labels = torch.where(
            equilibrium.phase_counts == 1,
            torch.where(batched_has_vapor, 0, 1),
            torch.where(
                equilibrium.phase_counts == 2,
                torch.where(batched_has_vapor, 2, 3),
                4,
            ),
        )
        region_codes[method_index, equilibrium.converged] = labels[equilibrium.converged].to(
            torch.int8
        )

    for method_index, method in enumerate(methods):
        method_started = time.perf_counter()
        if method == "li-pseudo-critical-temperature" and all(
            isinstance(getattr(model, name, None), Tensor)
            for name in ("critical_temperature", "critical_volume")
        ):
            active, state_indices, phase_indices = active_phase_indices()
            if state_indices.numel() == 0:
                method_elapsed_seconds.append(time.perf_counter() - method_started)
                continue
            pseudo_critical = li_pseudo_critical_temperature(
                model,
                equilibrium.phase_compositions[state_indices, phase_indices],
                factor=pseudo_critical_temperature_factor,
            )
            ratio = equilibrium.temperatures[state_indices] / pseudo_critical
            one = ratio.new_tensor(1.0)
            store_batched_identification(
                method_index,
                active,
                state_indices,
                phase_indices,
                ratio,
                one,
                vapor_if_positive=True,
                ambiguity_margin=torch.log(ratio),
                ambiguity_limit=torch.log1p(
                    ratio.new_tensor(ambiguity_relative_tolerance),
                ),
            )
            method_elapsed_seconds.append(time.perf_counter() - method_started)
            continue

        if method == "perschke-negative-flash" and all(
            isinstance(getattr(model, name, None), Tensor)
            for name in ("critical_temperature", "critical_pressure", "acentric_factor")
        ):
            active, state_indices, phase_indices = active_phase_indices()
            if state_indices.numel() == 0:
                method_elapsed_seconds.append(time.perf_counter() - method_started)
                continue
            state = ChemicalState(
                equilibrium.temperatures[state_indices],
                equilibrium.pressures[state_indices],
                equilibrium.phase_compositions[state_indices, phase_indices],
            )
            terms = _negative_flash_terms(model, state)
            residual = terms.sum(dim=-1)
            scale = terms.abs().sum(dim=-1)
            zero = residual.new_zeros(())
            store_batched_identification(
                method_index,
                active,
                state_indices,
                phase_indices,
                residual,
                zero,
                vapor_if_positive=True,
                ambiguity_margin=residual,
                ambiguity_limit=scale * ambiguity_relative_tolerance,
            )
            method_elapsed_seconds.append(time.perf_counter() - method_started)
            continue

        if (
            method == "pedersen-volume-to-covolume"
            and callable(getattr(model, "select_z", None))
            and callable(getattr(model, "mixture_parameters", None))
        ):
            active, state_indices, phase_indices = active_phase_indices()
            if state_indices.numel() == 0:
                method_elapsed_seconds.append(time.perf_counter() - method_started)
                continue
            batched_succeeded = True
            try:
                ratio = volume_to_covolume_ratio(
                    model,
                    ChemicalState(
                        equilibrium.temperatures[state_indices],
                        equilibrium.pressures[state_indices],
                        equilibrium.phase_compositions[state_indices, phase_indices],
                    ),
                    phase,
                )
            except ValueError:
                batched_succeeded = False
            if batched_succeeded:
                threshold = ratio.new_tensor(volume_to_covolume_threshold)
                store_batched_identification(
                    method_index,
                    active,
                    state_indices,
                    phase_indices,
                    ratio,
                    threshold,
                    vapor_if_positive=True,
                    ambiguity_margin=torch.log(ratio / threshold),
                    ambiguity_limit=torch.log1p(ratio.new_tensor(ambiguity_relative_tolerance)),
                )
                method_elapsed_seconds.append(time.perf_counter() - method_started)
                continue

        if (
            method
            in (
                "pasad-isothermal-compressibility-derivative",
                "bennett-thermal-expansion-derivative",
            )
            and callable(getattr(model, "pressure", None))
            and callable(getattr(model, "molar_volume", None))
        ):
            active, state_indices, phase_indices = active_phase_indices()
            if state_indices.numel() == 0:
                method_elapsed_seconds.append(time.perf_counter() - method_started)
                continue
            criterion_chunks: list[Tensor] = []
            scale_chunks: list[Tensor] = []
            batched_succeeded = True
            try:
                for start in range(0, state_indices.numel(), response_autodiff_chunk_size):
                    stop = min(
                        start + response_autodiff_chunk_size,
                        state_indices.numel(),
                    )
                    current_states = state_indices[start:stop]
                    current_phases = phase_indices[start:stop]
                    response = _phase_response_details(
                        model,
                        ChemicalState(
                            equilibrium.temperatures[current_states],
                            equilibrium.pressures[current_states],
                            equilibrium.phase_compositions[
                                current_states,
                                current_phases,
                            ],
                        ),
                        phase,
                    )
                    if method == "pasad-isothermal-compressibility-derivative":
                        criterion_chunks.append(
                            response.values.isothermal_compressibility_temperature_derivative
                        )
                        scale_chunks.append(response.compressibility_derivative_scale)
                    else:
                        criterion_chunks.append(
                            response.values.thermal_expansion_temperature_derivative
                        )
                        scale_chunks.append(response.expansion_derivative_scale)
            except ValueError:
                batched_succeeded = False
            if batched_succeeded:
                criterion = torch.cat(criterion_chunks)
                scale = torch.cat(scale_chunks)
                zero = criterion.new_zeros(())
                store_batched_identification(
                    method_index,
                    active,
                    state_indices,
                    phase_indices,
                    criterion,
                    zero,
                    vapor_if_positive=False,
                    ambiguity_margin=criterion,
                    ambiguity_limit=scale * ambiguity_relative_tolerance,
                )
                method_elapsed_seconds.append(time.perf_counter() - method_started)
                continue

        if (
            method == "venkatarathnam-oellrich-phase-identification-parameter"
            and callable(getattr(model, "pressure", None))
            and callable(getattr(model, "molar_volume", None))
        ):
            active, state_indices, phase_indices = active_phase_indices()
            if state_indices.numel() == 0:
                method_elapsed_seconds.append(time.perf_counter() - method_started)
                continue
            parameter_chunks: list[Tensor] = []
            batched_succeeded = True
            try:
                for start in range(0, state_indices.numel(), pip_autodiff_chunk_size):
                    stop = min(start + pip_autodiff_chunk_size, state_indices.numel())
                    current_states = state_indices[start:stop]
                    current_phases = phase_indices[start:stop]
                    parameter_chunks.append(
                        phase_identification_parameter(
                            model,
                            ChemicalState(
                                equilibrium.temperatures[current_states],
                                equilibrium.pressures[current_states],
                                equilibrium.phase_compositions[
                                    current_states,
                                    current_phases,
                                ],
                            ),
                            phase,
                            denominator_relative_tolerance=(pip_denominator_relative_tolerance),
                        )
                    )
            except ValueError:
                # Preserve the scalar API's per-state unavailable behavior if
                # one member of a batch fails a physical or singularity gate.
                batched_succeeded = False

            if batched_succeeded:
                parameter = torch.cat(parameter_chunks)
                one = parameter.new_tensor(1.0)
                store_batched_identification(
                    method_index,
                    active,
                    state_indices,
                    phase_indices,
                    parameter,
                    one,
                    vapor_if_positive=False,
                    ambiguity_margin=parameter - one,
                    ambiguity_limit=one * ambiguity_relative_tolerance,
                )
                method_elapsed_seconds.append(time.perf_counter() - method_started)
                continue

        for state_index in range(state_count):
            if not bool(equilibrium.converged[state_index]):
                continue
            phase_count = int(equilibrium.phase_counts[state_index])
            available = True
            for phase_index in range(phase_count):
                state = ChemicalState(
                    equilibrium.temperatures[state_index],
                    equilibrium.pressures[state_index],
                    equilibrium.phase_compositions[state_index, phase_index],
                )
                identification = identify_phase(
                    model,
                    state,
                    phase,
                    method=method,
                    threshold=volume_to_covolume_threshold,
                    pseudo_critical_temperature_factor=(pseudo_critical_temperature_factor),
                    ambiguity_relative_tolerance=ambiguity_relative_tolerance,
                    pip_denominator_relative_tolerance=(pip_denominator_relative_tolerance),
                )
                if identification.kind == "unknown":
                    available = False
                    break
                identities[method_index, state_index, phase_index] = (
                    1 if identification.kind == "vapor" else 0
                )
                ambiguous[method_index, state_index, phase_index] = identification.ambiguous
                if identification.criterion_value is not None:
                    criterion_values[method_index, state_index, phase_index] = (
                        identification.criterion_value.detach()
                    )
                if identification.threshold is not None:
                    thresholds[method_index, state_index, phase_index] = (
                        identification.threshold.detach()
                    )
            if not available:
                continue
            has_vapor = bool((identities[method_index, state_index, :phase_count] == 1).any())
            if phase_count == 1:
                label = "V" if has_vapor else "L"
            elif phase_count == 2:
                label = "LV" if has_vapor else "LL"
            else:
                label = "three-phase"
            region_codes[method_index, state_index] = GRID_PHASE_REGION_LABELS.index(label)
        method_elapsed_seconds.append(time.perf_counter() - method_started)

    return GridPhaseIdentification(
        methods=methods,
        phase_identity_codes=identities,
        criterion_values=criterion_values,
        thresholds=thresholds,
        ambiguous=ambiguous,
        region_codes=region_codes.reshape((len(methods), *equilibrium.grid_shape)),
        elapsed_seconds=time.perf_counter() - started,
        method_elapsed_seconds=tuple(method_elapsed_seconds),
    )


def _batched_stability_in_chunks(
    model: StateModel,
    temperatures: Tensor,
    pressures: Tensor,
    compositions: Tensor,
    options: GridFlashOptions,
) -> BatchedStabilityResult:
    """Run vectorized stability screening with a bounded peak batch size."""
    results = []
    for start in range(0, temperatures.numel(), options.chunk_size):
        stop = min(start + options.chunk_size, temperatures.numel())
        with torch.no_grad():
            results.append(
                batched_tangent_plane_stability(
                    model,
                    ChemicalState(
                        temperatures[start:stop],
                        pressures[start:stop],
                        compositions[start:stop],
                    ),
                    tolerance=options.stability_tolerance,
                    max_iterations=options.stability_iterations,
                )
            )
    return BatchedStabilityResult(
        torch.cat(tuple(result.stable for result in results)),
        torch.cat(tuple(result.minimum_tpd for result in results)),
        torch.cat(tuple(result.trial_composition for result in results)),
        max(result.iterations for result in results),
        torch.cat(tuple(result.converged for result in results)),
        torch.cat(tuple(result.residual_norm for result in results)),
    )


def _batched_two_phase_in_chunks(
    model: StateModel,
    temperatures: Tensor,
    pressures: Tensor,
    compositions: Tensor,
    initial_k_values: Tensor,
    options: GridFlashOptions,
) -> BatchedTwoPhaseFlashResult:
    """Run admissible independent two-phase flashes with a bounded batch.

    A stability-derived K estimate can collapse to one at float32 precision.
    Such a row has no finite Rachford-Rice bracket and cannot enter the known
    two-phase solver. It is returned explicitly as non-converged, with an
    infinite residual, so the grid's existing difficult-state fallback can
    examine it without aborting other independent rows in the same chunk.
    Admissible rows use the original K estimates and convergence gates
    unchanged.
    """
    results = []
    for start in range(0, temperatures.numel(), options.chunk_size):
        stop = min(start + options.chunk_size, temperatures.numel())
        current_compositions = compositions[start:stop]
        current_k = initial_k_values[start:stop]
        admissible = (
            torch.isfinite(current_k).all(dim=-1)
            & (current_k > 0.0).all(dim=-1)
            & (current_k.amin(dim=-1) < 1.0)
            & (current_k.amax(dim=-1) > 1.0)
        )
        state_count = stop - start
        component_count = current_compositions.shape[-1]
        vapor_fraction = temperatures.new_zeros(state_count)
        liquid_fraction = temperatures.new_ones(state_count)
        liquid_composition = current_compositions.clone()
        vapor_composition = current_compositions.clone()
        k_values = temperatures.new_ones((state_count, component_count))
        converged = torch.zeros(
            state_count,
            dtype=torch.bool,
            device=temperatures.device,
        )
        residual_norm = temperatures.new_full((state_count,), torch.inf)
        iterations = 0
        if bool(admissible.any()):
            valid = torch.nonzero(admissible).flatten()
            valid_result = batched_two_phase_flash(
                model,
                ChemicalState(
                    temperatures[start:stop][valid],
                    pressures[start:stop][valid],
                    current_compositions[valid],
                ),
                initial_k_values=current_k[valid],
                phase_roots=("stable", "stable"),
                tolerance=options.fugacity_tolerance,
                substitution_iterations=options.two_phase_substitution_iterations,
                newton_iterations=options.two_phase_newton_iterations,
            )
            vapor_fraction[valid] = valid_result.vapor_fraction
            liquid_fraction[valid] = valid_result.liquid_fraction
            liquid_composition[valid] = valid_result.liquid_composition
            vapor_composition[valid] = valid_result.vapor_composition
            k_values[valid] = valid_result.k_values
            converged[valid] = valid_result.converged
            residual_norm[valid] = valid_result.residual_norm
            iterations = valid_result.iterations
        results.append(
            BatchedTwoPhaseFlashResult(
                vapor_fraction,
                liquid_fraction,
                liquid_composition,
                vapor_composition,
                k_values,
                iterations,
                converged,
                residual_norm,
            )
        )
    return BatchedTwoPhaseFlashResult(
        torch.cat(tuple(result.vapor_fraction for result in results)),
        torch.cat(tuple(result.liquid_fraction for result in results)),
        torch.cat(tuple(result.liquid_composition for result in results)),
        torch.cat(tuple(result.vapor_composition for result in results)),
        torch.cat(tuple(result.k_values for result in results)),
        max(result.iterations for result in results),
        torch.cat(tuple(result.converged for result in results)),
        torch.cat(tuple(result.residual_norm for result in results)),
    )


def _grid_states(state: ChemicalState) -> tuple[Tensor, Tensor, Tensor]:
    """Validate and flatten one independent state per batch row."""
    if state.temperature.shape != state.pressure.shape or state.temperature.ndim == 0:
        raise ValueError("flash_grid requires equal, non-scalar temperature and pressure batches")
    state_count = state.temperature.numel()
    temperatures = state.temperature.reshape(-1)
    pressures = state.pressure.reshape(-1)
    if state.composition.ndim == 1:
        feeds = state.composition.expand(state_count, -1)
    elif state.composition.shape[:-1] == state.temperature.shape:
        feeds = state.composition.reshape(state_count, state.composition.shape[-1])
    else:
        raise ValueError("flash_grid composition batch must match temperature and pressure")
    return temperatures, pressures, feeds


def _allocation_initial_logits(
    model: StateModel,
    temperatures: Tensor,
    pressures: Tensor,
    feeds: Tensor,
    options: GridFlashOptions,
) -> Tensor:
    """Construct volatility, component-rich, and randomized phase partitions."""
    required = ("critical_temperature", "critical_pressure", "acentric_factor")
    if not all(hasattr(model, item) for item in required):
        raise ValueError("grid flash requires model critical constants for Wilson starts")
    components = cast(ComponentSet, model)
    k_values = wilson_k_values(components, temperatures, pressures)
    score = torch.log(k_values)
    score = score - score.mean(dim=-1, keepdim=True)
    score = score / torch.clamp_min(score.abs().amax(dim=-1, keepdim=True), 1.0)

    centers = score.new_tensor([-1.0, 0.0, 1.0])
    starts = []
    for scale in (2.0, 6.0):
        starts.append(-scale * (score[:, None, :] - centers[None, :, None]).square())
    for scale in (2.0, 5.0):
        starts.append(
            torch.stack(
                (
                    -scale * score,
                    scale * score,
                    torch.zeros_like(score),
                ),
                dim=1,
            )
        )

    # Three-phase petroleum states can contain a component-rich liquid that a
    # volatility-only partition misses. Give every component an independent
    # deterministic trial as the third phase; absent/trace feed components are
    # harmless because the component-allocation parameterization preserves
    # their total amounts exactly.
    for component_index in range(feeds.shape[-1]):
        component_rich = torch.stack(
            (
                -1.5 * score,
                1.5 * score,
                torch.full_like(score, -4.0),
            ),
            dim=1,
        )
        component_rich[:, 2, component_index] = 8.0
        starts.append(component_rich)

    generator = torch.Generator(device=score.device)
    generator.manual_seed(options.random_seed)
    for _ in range(options.random_allocation_starts):
        random_partition = 5.0 * torch.randn(
            (MAX_PHASES, score.shape[1]),
            dtype=score.dtype,
            device=score.device,
            generator=generator,
        )
        random_logits = (
            random_partition[None, :, :]
            .expand(
                score.shape[0],
                -1,
                -1,
            )
            .clone()
        )
        starts.append(random_logits)
    return torch.stack(starts, dim=1)


def _allocation_log_phi(
    model: StateModel,
    temperatures: Tensor,
    pressures: Tensor,
    logits: Tensor,
) -> Callable[[Tensor, PhaseKind], Tensor]:
    """Prepare fixed state terms for a set of allocation starts and phases."""
    if _uses_standard_cubic_phases(model):
        return _fixed_tp_log_phi(model, temperatures[:, None, None], pressures[:, None, None])
    shape = logits.shape[:-1]
    return _fixed_tp_log_phi(
        model, temperatures[:, None, None].expand(shape), pressures[:, None, None].expand(shape)
    )


def _allocation_quantities(
    log_phi: Callable[[Tensor, PhaseKind], Tensor],
    feeds: Tensor,
    logits: Tensor,
    *,
    first_order_logits_only: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return the Gibbs objective and phase split, retaining full autodiff by default."""
    bounded_logits = torch.clamp(
        torch.nan_to_num(logits, nan=0.0, posinf=60.0, neginf=-60.0),
        -60.0,
        60.0,
    )
    allocations = torch.softmax(bounded_logits, dim=-2)
    phase_moles = allocations * feeds[:, None, None, :]
    phase_fractions = torch.clamp_min(phase_moles.sum(dim=-1), 1.0e-30)
    phase_compositions = phase_moles / phase_fractions[..., None]
    phase_compositions = torch.clamp_min(phase_compositions, 1.0e-30)
    # Gibbs-Duhem at fixed T, P (Matsoukas, CHE 524, 2019, Eq. 1.54):
    # dG = sum(mu_i dn_i). Adam and L-BFGS need only the first derivative in
    # allocation logits. Differentiate the full objective at any active floor.
    hold_potentials = first_order_logits_only and bool(
        (phase_fractions > 1.0e-30).all() & (phase_compositions > 1.0e-30).all()
    )
    phase_compositions = phase_compositions / phase_compositions.sum(
        dim=-1,
        keepdim=True,
    )
    with torch.set_grad_enabled(torch.is_grad_enabled() and not hold_potentials):
        chemical_potentials = torch.log(phase_compositions) + log_phi(phase_compositions, "stable")
    gibbs = torch.sum(phase_moles * chemical_potentials, dim=(-1, -2))
    return gibbs, phase_fractions, phase_compositions


def _merge_candidate_phases(
    fractions: Tensor,
    compositions: Tensor,
    options: GridFlashOptions,
) -> tuple[Tensor, Tensor]:
    """Remove vanishing phases and merge duplicate optimized phases."""
    groups: list[tuple[Tensor, Tensor]] = []
    for phase_index in torch.argsort(fractions, descending=True):
        fraction = fractions[phase_index]
        if float(fraction) <= options.phase_fraction_tolerance:
            continue
        composition = compositions[phase_index]
        for group_index, (group_fraction, group_composition) in enumerate(groups):
            if (
                float(torch.max(torch.abs(composition - group_composition)))
                <= options.phase_composition_merge_tolerance
            ):
                merged_fraction = group_fraction + fraction
                merged_composition = (
                    group_fraction * group_composition + fraction * composition
                ) / merged_fraction
                groups[group_index] = merged_fraction, merged_composition
                break
        else:
            groups.append((fraction, composition))
    if not groups:
        raise RuntimeError("Gibbs minimization returned no active phase")
    return (
        torch.stack(tuple(item[0] for item in groups)),
        torch.stack(tuple(item[1] for item in groups)),
    )


def _refine_state_allocation(
    model: StateModel,
    temperature: Tensor,
    pressure: Tensor,
    feed: Tensor,
    initial_logits: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Refine one candidate split to a strict autodiff stationarity tolerance."""
    logits = torch.nn.Parameter(initial_logits.clone())
    optimizer = torch.optim.LBFGS(
        (logits,),
        lr=0.5,
        max_iter=220,
        history_size=20,
        tolerance_grad=2.0e-12,
        tolerance_change=2.0e-15,
        line_search_fn="strong_wolfe",
    )

    log_phi = _allocation_log_phi(model, temperature[None], pressure[None], logits[None, None])
    use_gibbs_duhem = _uses_standard_cubic_phases(model)

    def quantities() -> tuple[Tensor, Tensor, Tensor]:
        gibbs, fractions, compositions = _allocation_quantities(
            log_phi, feed[None], logits[None, None], first_order_logits_only=use_gibbs_duhem
        )
        return gibbs[0, 0], fractions[0, 0], compositions[0, 0]

    def closure() -> Tensor:
        optimizer.zero_grad(set_to_none=True)
        gibbs, _, _ = quantities()
        gibbs.backward(inputs=(logits,))
        return gibbs

    optimizer.step(closure)
    with torch.no_grad():
        return quantities()


def _logits_from_phases(
    fractions: Tensor,
    compositions: Tensor,
) -> Tensor:
    component_allocations = fractions[..., None] * compositions
    component_allocations = component_allocations / component_allocations.sum(
        dim=-2,
        keepdim=True,
    )
    return torch.log(torch.clamp_min(component_allocations, 1.0e-12))


def _flash_quantities(
    log_phi: Callable[[Tensor, PhaseKind], Tensor],
    feed: Tensor,
    variables: Tensor,
    phase_count: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Evaluate one or more PT flashes with phase 0 as the reference phase."""
    component_count = feed.shape[-1]
    log_k_size = (phase_count - 1) * component_count
    log_k = variables[..., :log_k_size].unflatten(-1, (phase_count - 1, component_count))
    fraction_coordinates = variables[..., log_k_size:]
    fractions = torch.softmax(
        torch.cat((torch.zeros_like(variables[..., :1]), fraction_coordinates), dim=-1),
        dim=-1,
    )
    ratios = torch.cat((torch.ones_like(log_k[..., :1, :]), torch.exp(log_k)), dim=-2)
    denominator = torch.sum(fractions[..., None] * ratios, dim=-2)
    raw_compositions = ratios * feed[..., None, :] / denominator[..., None, :]
    compositions = raw_compositions / raw_compositions.sum(dim=-1, keepdim=True)
    chemical_potentials = torch.log(compositions) + log_phi(compositions, "stable")
    fugacity_residuals = (
        chemical_potentials[..., 1:, :] - chemical_potentials[..., :1, :]
    ).flatten(-2)
    normalization_residuals = raw_compositions[..., 1:, :].sum(dim=-1) - 1.0
    residual = torch.cat((fugacity_residuals, normalization_residuals), dim=-1)
    phase_moles = fractions[..., None] * compositions
    gibbs = torch.sum(phase_moles * chemical_potentials, dim=(-1, -2))
    return residual, fractions, compositions, gibbs


@torch.no_grad()
def _backtrack_three_phase(
    log_phi: Callable[[Tensor, PhaseKind], Tensor],
    feeds: Tensor,
    current: Tensor,
    direction: Tensor,
    norm: Tensor,
    active: Tensor,
    half_steps: Tensor | None,
) -> Tensor:
    """Choose the first residual decrease for each state, starting at a full step."""
    log_k_size = 2 * feeds.shape[-1]

    def trial(factor: Tensor) -> tuple[Tensor, Tensor]:
        candidate = current + factor[..., None] * direction
        candidate = torch.cat(
            (
                torch.clamp(candidate[..., :log_k_size], -200.0, 200.0),
                torch.clamp(candidate[..., log_k_size:], -50.0, 50.0),
            ),
            dim=-1,
        )
        residual = _flash_quantities(log_phi, feeds, candidate, 3)[0]
        trial_norm = residual.abs().amax(dim=-1)
        return candidate, torch.isfinite(trial_norm) & (trial_norm < norm)

    accepted = ~active
    next_variables = current
    factor = torch.ones_like(norm)
    for step in range(16):
        if step == 1 and half_steps is not None:
            # Evaluate all remaining halvings together. An unused trial can
            # hit an inadmissible cubic root, so retry in order in that case.
            try:
                candidates, improves = trial(half_steps)
            except InvalidStateError:
                pass
            else:
                first = improves.to(torch.long).argmax(dim=0)
                states = torch.arange(feeds.shape[0], device=feeds.device)
                move = ~accepted & improves.any(dim=0)
                return torch.where(move[:, None], candidates[first, states], next_variables)

        candidate, improves = trial(factor)
        move = ~accepted & improves
        next_variables = torch.where(move[:, None], candidate, next_variables)
        accepted = accepted | move
        if bool(accepted.all()):
            break
        factor = torch.where(accepted, factor, 0.5 * factor)
    return next_variables


def _native_three_phase_variables(
    model: StateModel,
    temperatures: Tensor,
    pressures: Tensor,
    feeds: Tensor,
    variables: Tensor,
    options: GridFlashOptions,
) -> Tensor | None:
    """Correct ordinary CPU float64 seeds. Leave all tracked inputs in PyTorch."""
    if not hasattr(_native, "refine_grid") or not _can_use_native_cubic(
        model, temperatures, pressures, feeds, variables
    ):
        return None
    interactions = _interaction_matrices(model, temperatures)
    if interactions is None:
        return None
    # Volume translations cancel in the difference at fixed T,P. The
    # caller evaluates the translated Gibbs energy and all residuals.
    tables = (
        temperatures,
        pressures,
        feeds,
        variables,
        model.critical_temperature,
        model.critical_pressure,
        model.acentric_factor,
        *interactions,
    )
    try:
        corrected = _native.refine_grid(
            *(v.numpy() for v in tables),
            coefficients(model.constants),
            options.flash_newton_tolerance,
            options.three_phase_newton_iterations,
        )
    except ValueError:
        # Coalescing roots and unresolved linear solves use the tensor path.
        return None
    return torch.from_numpy(corrected)


def _batched_refine_three_phase(
    model: StateModel,
    temperatures: Tensor,
    pressures: Tensor,
    feeds: Tensor,
    initial_fractions: Tensor,
    initial_compositions: Tensor,
    options: GridFlashOptions,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Polish independent three-phase seeds, then verify the tensor residuals."""
    log_k = torch.log(
        torch.clamp_min(
            initial_compositions[:, 1:] / initial_compositions[:, :1],
            1.0e-30,
        )
    ).reshape(feeds.shape[0], -1)
    fraction_coordinates = torch.log(
        torch.clamp_min(
            initial_fractions[:, 1:] / initial_fractions[:, :1],
            1.0e-30,
        )
    )
    variables = torch.cat((log_k, fraction_coordinates), dim=-1)
    log_phi = _fixed_tp_log_phi(model, temperatures[:, None], pressures[:, None])
    native = _native_three_phase_variables(
        model, temperatures, pressures, feeds, variables, options
    )
    if native is not None:
        residual, fractions, compositions, gibbs = _flash_quantities(log_phi, feeds, native, 3)
        return fractions, compositions, gibbs, residual.abs().amax(dim=-1)

    variable_count = variables.shape[-1]
    identity = torch.eye(
        variable_count,
        dtype=variables.dtype,
        device=variables.device,
    )

    vectorize = _uses_standard_cubic_phases(model)
    # Bound the simultaneous three-phase trial compositions to 45 * 1024 values.
    half_steps = None
    if vectorize and feeds.numel() <= 1024:
        half_steps = feeds.new_tensor([0.5**i for i in range(1, 16)])[:, None]
    for _ in range(options.three_phase_newton_iterations):
        current = variables.detach().requires_grad_(True)
        residual, _, _, _ = _flash_quantities(log_phi, feeds, current, 3)
        norm = residual.detach().abs().amax(dim=-1)
        active = norm > options.flash_newton_tolerance
        if not bool(active.any()):
            variables = current.detach()
            break
        # State independence makes the gradient of each summed equation
        # a row of every diagonal Jacobian block. Custom backward operators
        # need not support batched vector-Jacobian products.
        equations = residual.sum(dim=0)
        if vectorize:
            (rows,) = torch.autograd.grad(equations, current, identity, is_grads_batched=True)
            jacobian = rows.transpose(0, 1)
        else:
            jacobian = torch.stack(
                tuple(
                    torch.autograd.grad(equation, current, retain_graph=i + 1 < variable_count)[0]
                    for i, equation in enumerate(equations)
                ),
                dim=-2,
            )
        direction, info = torch.linalg.solve_ex(
            jacobian + 1.0e-10 * identity,
            -residual[..., None],
        )
        direction = direction.squeeze(-1)
        direction = torch.where(
            (info == 0)[:, None] & torch.isfinite(direction),
            direction,
            -0.1 * residual,
        )
        direction_norm = torch.linalg.vector_norm(direction, dim=-1)
        direction = (
            direction
            * torch.clamp_max(
                8.0 / torch.clamp_min(direction_norm, 1.0),
                1.0,
            )[:, None]
        )

        variables = _backtrack_three_phase(
            log_phi, feeds, current.detach(), direction.detach(), norm, active, half_steps
        )
        # A rejected line search leaves the same Jacobian, regularization
        # and step on the next pass. Keep the unresolved residual for the
        # independent fallback instead of repeating an identical solve.
        if vectorize and torch.equal(variables, current.detach()):
            break

    residual, fractions, compositions, gibbs = _flash_quantities(log_phi, feeds, variables, 3)
    return (
        fractions,
        compositions,
        gibbs,
        residual.abs().amax(dim=-1),
    )


def _refine_phase_equilibrium(
    model: StateModel,
    temperature: Tensor,
    pressure: Tensor,
    feed: Tensor,
    fractions: Tensor,
    compositions: Tensor,
    options: GridFlashOptions,
) -> tuple[Tensor, Tensor, Tensor]:
    """Solve material balance and equal fugacity from a Gibbs phase seed."""
    phase_count, component_count = compositions.shape
    if phase_count == 1:
        feed_phi = model.log_fugacity_coefficients(temperature, pressure, feed, "stable")
        gibbs = torch.sum(feed * (torch.log(feed) + feed_phi))
        return fractions, compositions, gibbs

    log_k = torch.log(compositions[1:] / compositions[0]).reshape(-1)
    fraction_coordinates = torch.log(fractions[1:] / fractions[0])
    variables = torch.cat((log_k, fraction_coordinates))
    log_k_size = (phase_count - 1) * component_count

    log_phi = _fixed_tp_log_phi(
        model, temperature.expand(phase_count), pressure.expand(phase_count)
    )

    def quantities(current: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return _flash_quantities(log_phi, feed, current, phase_count)

    residual, fractions, compositions, gibbs = quantities(variables)
    for _ in range(80):
        residual_norm = residual.detach().abs().max()
        if float(residual_norm) <= options.flash_newton_tolerance:
            break

        jacobian = torch.func.jacrev(lambda current: quantities(current)[0])(variables)
        try:
            direction = torch.linalg.solve(jacobian, -residual)
        except torch.linalg.LinAlgError:
            regularization = 1.0e-10 * torch.eye(
                variables.numel(),
                dtype=variables.dtype,
                device=variables.device,
            )
            direction = torch.linalg.solve(
                jacobian.mT @ jacobian + regularization,
                -(jacobian.mT @ residual),
            )
        direction_norm = torch.linalg.vector_norm(direction)
        direction = direction * torch.clamp_max(
            direction.new_tensor(8.0) / torch.clamp_min(direction_norm, 1.0),
            1.0,
        )

        accepted = False
        factor = 1.0
        for _ in range(24):
            candidate = variables + factor * direction
            candidate = torch.cat(
                (
                    torch.clamp(candidate[:log_k_size], -200.0, 200.0),
                    torch.clamp(candidate[log_k_size:], -50.0, 50.0),
                )
            )
            trial = quantities(candidate)
            candidate_norm = trial[0].detach().abs().max()
            if bool(torch.isfinite(candidate_norm)) and float(candidate_norm) < float(
                residual_norm
            ):
                variables = candidate
                residual, fractions, compositions, gibbs = trial
                accepted = True
                break
            factor *= 0.5
        if not accepted:
            break

    return fractions, compositions, gibbs


def _refine_and_reduce_candidate(
    model: StateModel,
    temperature: Tensor,
    pressure: Tensor,
    feed: Tensor,
    initial_logits: Tensor,
    options: GridFlashOptions,
) -> tuple[Tensor, Tensor, Tensor]:
    """Newton-refine the globally optimized split and remove duplicate phases."""
    with torch.no_grad():
        logits = initial_logits[None, None]
        log_phi = _allocation_log_phi(model, temperature[None], pressure[None], logits)
        candidate_gibbs, candidate_fractions, candidate_compositions = _allocation_quantities(
            log_phi, feed[None], logits
        )
        gibbs = candidate_gibbs[0, 0]
        fractions = candidate_fractions[0, 0]
        compositions = candidate_compositions[0, 0]

    for _ in range(MAX_PHASES - 1):
        merged_fractions, merged_compositions = _merge_candidate_phases(
            fractions,
            compositions,
            options,
        )
        fractions, compositions, gibbs = _refine_phase_equilibrium(
            model,
            temperature,
            pressure,
            feed,
            merged_fractions,
            merged_compositions,
            options,
        )
        post_fractions, post_compositions = _merge_candidate_phases(
            fractions,
            compositions,
            options,
        )
        if post_fractions.numel() == fractions.numel():
            return gibbs, post_fractions, post_compositions
        fractions, compositions = post_fractions, post_compositions
    return gibbs, fractions, compositions


def _refine_and_reduce_candidate_robust(
    model: StateModel,
    temperature: Tensor,
    pressure: Tensor,
    feed: Tensor,
    initial_logits: Tensor,
    options: GridFlashOptions,
) -> tuple[Tensor, Tensor, Tensor]:
    """Use strict per-state LBFGS when the fast Newton refinement fails."""
    gibbs, fractions, compositions = _refine_state_allocation(
        model,
        temperature,
        pressure,
        feed,
        initial_logits,
    )
    for _ in range(MAX_PHASES - 1):
        merged_fractions, merged_compositions = _merge_candidate_phases(
            fractions,
            compositions,
            options,
        )
        if merged_fractions.numel() == 1:
            return gibbs, merged_fractions, merged_compositions
        fractions, compositions, gibbs = _refine_phase_equilibrium(
            model,
            temperature,
            pressure,
            feed,
            merged_fractions,
            merged_compositions,
            options,
        )
        post_fractions, post_compositions = _merge_candidate_phases(
            fractions,
            compositions,
            options,
        )
        if post_fractions.numel() == fractions.numel():
            return gibbs, post_fractions, post_compositions
        if post_fractions.numel() == 1:
            return gibbs, post_fractions, post_compositions
        gibbs, fractions, compositions = _refine_state_allocation(
            model,
            temperature,
            pressure,
            feed,
            _logits_from_phases(post_fractions, post_compositions),
        )
    return gibbs, fractions, compositions


def _fugacity_residual(
    model: StateModel,
    temperature: Tensor,
    pressure: Tensor,
    compositions: Tensor,
) -> Tensor:
    if compositions.shape[0] == 1:
        return temperature.new_zeros(())
    temperatures = temperature.expand(compositions.shape[0])
    pressures = pressure.expand(compositions.shape[0])
    chemical_potential = torch.log(compositions) + model.log_fugacity_coefficients(
        temperatures,
        pressures,
        compositions,
        "stable",
    )
    return (chemical_potential[1:] - chemical_potential[0]).abs().amax()


def _binary_invariant_residual(log_phi: _PhaseEvaluator, variables: Tensor) -> Tensor:
    """Compare three phases at each trial pressure, with optional leading batch axes."""
    first = torch.sigmoid(variables[..., :MAX_PHASES])
    compositions = torch.stack((first, 1.0 - first), dim=-1)
    pressure = torch.exp(variables[..., MAX_PHASES])
    # The common log-pressure term cancels between coexisting phases.
    coefficients = log_phi(pressure, compositions.unbind(-2))
    potentials = torch.log(compositions) + torch.stack(coefficients, dim=-2)
    reference, second, third = potentials.unbind(-2)
    return torch.cat((second - reference, third - reference), dim=-1)


def solve_binary_three_phase_invariant(
    model: StateModel,
    temperature: Tensor,
    initial_pressure: Tensor,
    initial_phase_compositions: Tensor,
    *,
    phase_roots: tuple[PhaseKind, PhaseKind, PhaseKind] = (
        "liquid",
        "liquid",
        "vapor",
    ),
    tolerance: float = 1.0e-11,
    max_iterations: int = 12,
    method: Literal["newton", "trust-region"] = "newton",
) -> BinaryThreePhaseInvariant:
    """Close a binary three-phase invariant with an autodiff nonlinear solve.

    The unknowns are the first-component mole fraction of each phase and the
    logarithm of pressure. Temperature is fixed. Equal component fugacities
    provide the four residual equations.

    Parameters
    ----------
    model
        Two-component homogeneous-state model supplying differentiable
        log-fugacity coefficients.
    temperature
        Scalar invariant temperature in K.
    initial_pressure
        Positive scalar pressure guess in Pa.
    initial_phase_compositions
        Strictly interior normalized guesses with shape ``(3, 2)``. The rows
        should correspond to ``phase_roots`` and should lie near the desired
        three-phase branch.
    phase_roots
        EoS roots used for the three guessed phases. The default represents
        two liquid roots and one vapor root.
    tolerance
        Maximum absolute dimensionless log-fugacity mismatch required for
        convergence.
    max_iterations
        Maximum damped-Newton or trust-region iterations.
    method
        ``"newton"`` uses the fast local equal-fugacity root solve.
        ``"trust-region"`` minimizes one half of the squared equal-fugacity
        residual with exact PyTorch gradients and Hessians. The latter is a
        recovery path for difficult three-phase branches, not the preferred
        cost for ordinary invariant states.

    Returns
    -------
    BinaryThreePhaseInvariant
        Solved pressure, phase compositions sorted by first-component mole
        fraction, residual, iteration count, and convergence flag. A failed
        solve is returned explicitly with ``converged=False``.

    Raises
    ------
    ValueError
        If temperature or pressure is not scalar, guesses do not have shape
        ``(3, 2)``, a first-component guess is not strictly between zero and
        one, or a numerical control is not positive.
    RuntimeError
        If PyTorch cannot solve the Newton linear system or the model fails at
        a trial state.

    Notes
    -----
    Both methods solve the same four isofugacity equations with respect to
    three composition logits and log pressure. The Newton method uses
    :func:`torch.func.jacrev` and a residual-decreasing backtracking line
    search. The trust-region method follows the exact-Hessian restricted-step
    strategy of M. Petitfrere and D. V. Nichita, *Fluid Phase Equilibria* 362
    (2014), 51-68, sections 3.1-3.4,
    doi:10.1016/j.fluid.2013.08.039.

    Both are local branch solves. A residual-converged result can still be the
    algebraic solution in which two phases coincide; callers must retain a
    phase-separation gate and use physically informed multiple starts.
    """
    if temperature.ndim != 0 or initial_pressure.ndim != 0:
        raise ValueError("binary invariant temperature and pressure must be scalar")
    if initial_phase_compositions.shape != (MAX_PHASES, 2):
        raise ValueError("binary invariant requires three two-component phase guesses")
    if tolerance <= 0.0 or max_iterations <= 0:
        raise ValueError("binary invariant tolerance and max_iterations must be positive")
    if method not in ("newton", "trust-region"):
        raise ValueError("binary invariant method must be 'newton' or 'trust-region'")
    first_fractions = initial_phase_compositions[:, 0]
    if bool(((first_fractions <= 0.0) | (first_fractions >= 1.0)).any()):
        raise ValueError("binary invariant phase guesses must be strictly interior")

    log_phi = _isothermal_phases(model, temperature, phase_roots)

    def residual(variables: Tensor) -> Tensor:
        return _binary_invariant_residual(log_phi, variables)

    variables = torch.cat((torch.logit(first_fractions), torch.log(initial_pressure).reshape(1)))
    if method == "trust-region":

        def objective(current: Tensor) -> Tensor:
            return 0.5 * residual(current).square().sum()

        trust_result = minimize_dense_trust_region(
            objective,
            variables,
            initial_radius=0.5,
            maximum_radius=5.0,
            gradient_tolerance=max(1.0e-12, 0.01 * tolerance),
            max_iterations=max_iterations,
        )
        variables = trust_result.solution
        _iteration = trust_result.iterations
    else:
        for _iteration in range(1, max_iterations + 1):
            current_residual = residual(variables)
            if float(current_residual.detach().abs().max()) <= tolerance:
                break
            step = torch.linalg.solve(
                torch.func.jacrev(residual)(variables),
                -current_residual,
            )
            baseline = float(current_residual.detach().square().sum())
            for line_search in range(14):
                trial = variables + (0.5**line_search) * step
                if float(residual(trial).detach().square().sum()) < baseline:
                    variables = trial
                    break
            else:
                break

    final_residual = residual(variables)
    converged = bool(final_residual.detach().abs().max() <= tolerance)
    first_fractions = torch.sigmoid(variables[:MAX_PHASES])
    order = torch.argsort(first_fractions)
    phase_compositions = torch.stack(
        (first_fractions[order], 1.0 - first_fractions[order]),
        dim=-1,
    )
    return BinaryThreePhaseInvariant(
        temperature=temperature,
        pressure=torch.exp(variables[MAX_PHASES]),
        phase_compositions=phase_compositions,
        residual_norm=final_residual.abs().max(),
        iterations=_iteration,
        converged=converged,
    )


def solve_batched_binary_three_phase_invariants(
    model: StateModel,
    temperature: Tensor,
    initial_pressure: Tensor,
    initial_phase_compositions: Tensor,
    *,
    phase_roots: tuple[PhaseKind, PhaseKind, PhaseKind] = (
        "liquid",
        "liquid",
        "vapor",
    ),
    tolerance: float = 1.0e-11,
    max_iterations: int = 12,
    method: Literal["newton", "trust-region"] = "newton",
) -> BinaryThreePhaseInvariantBatch:
    """Close independent binary three-phase invariants in one PyTorch batch.

    Parameters
    ----------
    model
        Two-component homogeneous-state model shared by every state.
    temperature, initial_pressure
        One-dimensional state temperatures in K and positive branch pressure
        estimates in Pa.
    initial_phase_compositions
        Strictly interior normalized guesses with shape ``(batch, 3, 2)``.
        Rows in the phase axis correspond to ``phase_roots``.
    phase_roots
        Common EoS roots used for the three phases.
    tolerance
        Maximum per-state dimensionless log-fugacity residual.
    max_iterations
        Maximum batched damped-Newton or trust-region iterations.
    method
        ``"newton"`` uses the fast batched equal-fugacity root solve.
        ``"trust-region"`` minimizes the independent squared residuals with
        vectorized exact PyTorch Hessians and per-state trust radii.

    Returns
    -------
    BinaryThreePhaseInvariantBatch
        Solved pressures, sorted compositions, and per-state diagnostics.

    Raises
    ------
    ValueError
        If shapes, guesses, roots, or numerical controls are invalid.

    Notes
    -----
    This function solves the same four isofugacity equations as
    :func:`solve_binary_three_phase_invariant`. States execute jointly as a
    tensor batch but remain mathematically independent. Gradients through the
    model parameters and converged local branches are preserved.
    """
    if (
        temperature.ndim != 1
        or temperature.numel() == 0
        or initial_pressure.shape != temperature.shape
    ):
        raise ValueError("batched binary invariant states must have shape (batch,)")
    if initial_phase_compositions.shape != (temperature.shape[0], MAX_PHASES, 2):
        raise ValueError("batched binary invariant guesses must have shape (batch, 3, 2)")
    if tolerance <= 0.0 or max_iterations <= 0:
        raise ValueError("batched binary invariant controls must be positive")
    if method not in ("newton", "trust-region"):
        raise ValueError("batched binary invariant method must be 'newton' or 'trust-region'")
    if any(root not in ("liquid", "vapor", "stable") for root in phase_roots):
        raise ValueError("binary invariant phase roots are invalid")

    compositions = initial_phase_compositions.to(
        dtype=temperature.dtype,
        device=temperature.device,
    )
    pressure = initial_pressure.to(dtype=temperature.dtype, device=temperature.device)
    first_fractions = compositions[:, :, 0]
    if not bool(
        torch.isfinite(temperature).all()
        & torch.isfinite(pressure).all()
        & (temperature > 0.0).all()
        & (pressure > 0.0).all()
        & torch.isfinite(compositions).all()
        & (first_fractions > 0.0).all()
        & (first_fractions < 1.0).all()
    ):
        raise ValueError("batched binary invariant states must be finite and interior")

    log_phi = _isothermal_phases(model, temperature, phase_roots)

    def residual(variables: Tensor) -> Tensor:
        return _binary_invariant_residual(log_phi, variables)

    variables = torch.cat(
        (
            torch.logit(first_fractions),
            torch.log(pressure).unsqueeze(-1),
        ),
        dim=-1,
    )
    if method == "trust-region":

        def objective(current: Tensor) -> Tensor:
            return 0.5 * residual(current).square().sum(dim=-1)

        trust_result = minimize_batched_dense_trust_region(
            objective,
            variables,
            gradient_tolerance=max(1.0e-12, 0.01 * tolerance),
            max_iterations=max_iterations,
        )
        solved_variables = trust_result.solution
        solved_iterations = trust_result.iterations
    else:
        newton_result = batched_damped_newton(
            residual,
            variables,
            tolerance=tolerance,
            max_iterations=max_iterations,
        )
        solved_variables = newton_result.solution
        solved_iterations = newton_result.iterations
    solved_first_fractions = torch.sigmoid(solved_variables[:, :MAX_PHASES])
    order = torch.argsort(solved_first_fractions, dim=-1)
    sorted_fractions = torch.gather(solved_first_fractions, 1, order)
    solved_compositions = torch.stack(
        (sorted_fractions, 1.0 - sorted_fractions),
        dim=-1,
    )
    final_residual_norm = residual(solved_variables).abs().amax(dim=-1)
    return BinaryThreePhaseInvariantBatch(
        temperature,
        torch.exp(solved_variables[:, MAX_PHASES]),
        solved_compositions,
        final_residual_norm,
        solved_iterations,
        torch.isfinite(final_residual_norm) & (final_residual_norm <= tolerance),
    )


def _invariant_matches(
    invariant: BinaryThreePhaseInvariant, temperature: Tensor, pressure: Tensor
) -> Tensor:
    """Apply identical SI tolerances to scalar and batched invariant checks."""
    return torch.isclose(
        temperature, invariant.temperature, rtol=1.0e-10, atol=1.0e-8
    ) & torch.isclose(pressure, invariant.pressure, rtol=1.0e-10, atol=1.0e-3)


def _binary_invariant_indices(
    invariants: tuple[BinaryThreePhaseInvariant, ...],
    temperatures: Tensor,
    pressures: Tensor,
    feeds: Tensor,
    options: GridFlashOptions,
) -> list[int]:
    """Only matching cells can require a centered lever-rule split."""
    if not invariants or feeds.shape[-1] != 2:
        return []
    matches = torch.zeros_like(temperatures, dtype=torch.bool)
    for invariant in invariants:
        if invariant.converged:
            matches |= _invariant_matches(invariant, temperatures, pressures)
    return [
        i
        for i in torch.nonzero(matches).flatten().tolist()
        if _binary_invariant_split(invariants, temperatures[i], pressures[i], feeds[i], options)
        is not None
    ]


def _binary_invariant_split(
    invariants: tuple[BinaryThreePhaseInvariant, ...],
    temperature: Tensor,
    pressure: Tensor,
    feed: Tensor,
    options: GridFlashOptions,
) -> tuple[Tensor, Tensor] | None:
    """Resolve a supplied binary invariant with a centered positive lever rule."""
    if feed.numel() != 2:
        return None
    for invariant in invariants:
        if not invariant.converged:
            continue
        if not bool(_invariant_matches(invariant, temperature, pressure)):
            continue
        phase_coordinate = invariant.phase_compositions[:, 0]
        feed_coordinate = feed[0]
        tolerance = options.phase_fraction_tolerance
        if not bool(
            (feed_coordinate > phase_coordinate[0] + tolerance)
            & (feed_coordinate < phase_coordinate[2] - tolerance)
        ):
            continue
        middle_maximum = torch.minimum(
            (phase_coordinate[2] - feed_coordinate) / (phase_coordinate[2] - phase_coordinate[1]),
            (feed_coordinate - phase_coordinate[0]) / (phase_coordinate[1] - phase_coordinate[0]),
        )
        middle_fraction = 0.5 * middle_maximum
        first_fraction = (
            phase_coordinate[2]
            - feed_coordinate
            - (phase_coordinate[2] - phase_coordinate[1]) * middle_fraction
        ) / (phase_coordinate[2] - phase_coordinate[0])
        fractions = torch.stack(
            (
                first_fraction,
                middle_fraction,
                1.0 - first_fraction - middle_fraction,
            )
        )
        if bool(torch.all(fractions > tolerance)):
            return fractions, invariant.phase_compositions
    return None


def _candidate_diagnostics(
    model: StateModel,
    temperature: Tensor,
    pressure: Tensor,
    feed: Tensor,
    fractions: Tensor,
    compositions: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Normalize a candidate and return balance and fugacity residuals."""
    normalized_fractions = fractions / fractions.sum()
    balance = torch.sum(normalized_fractions[:, None] * compositions, dim=0)
    balance_residual = torch.max(torch.abs(balance - feed))
    equilibrium_residual = _fugacity_residual(
        model,
        temperature,
        pressure,
        compositions,
    )
    return normalized_fractions, balance_residual, equilibrium_residual


def _candidate_gibbs_energy(
    model: StateModel,
    temperature: Tensor,
    pressure: Tensor,
    fractions: Tensor,
    compositions: Tensor,
) -> Tensor:
    """Evaluate the total reduced Gibbs energy of a normalized split."""
    phase_count = compositions.shape[0]
    log_phi = model.log_fugacity_coefficients(
        temperature.expand(phase_count),
        pressure.expand(phase_count),
        compositions,
        "stable",
    )
    phase_gibbs = torch.sum(
        compositions * (torch.log(compositions) + log_phi),
        dim=-1,
    )
    return torch.sum(fractions * phase_gibbs)


def _bracketed_lower_phase_indices(
    phase_counts: Tensor,
    vertical_count: int,
    horizontal_count: int,
) -> list[int]:
    """Find lower-phase-count cells enclosed by higher-count grid states.

    This is an audit trigger, not a phase-topology assumption. Every proposed
    replacement must still have lower Gibbs energy and pass the independent
    fugacity and material-balance gates. Searching both complete row and
    column rays also catches runs of adjacent missed cells rather than only
    isolated single-pixel holes.
    """
    counts = phase_counts.reshape(vertical_count, horizontal_count)
    # Single-phase holes require immediate neighbors. For a two-phase
    # cell, a prefix count strictly between zero and the line total
    # places at least one three-phase cell on each side of it.
    split = counts > 1
    isolated = torch.zeros_like(split)
    isolated[:, 1:-1] = split[:, :-2] & split[:, 2:]
    isolated[1:-1] |= split[:-2] & split[2:]
    three = counts == MAX_PHASES
    horizontal = three.cumsum(dim=1)
    vertical = three.cumsum(dim=0)
    between = ((horizontal > 0) & (horizontal < horizontal[:, -1:])) | (
        (vertical > 0) & (vertical < vertical[-1:])
    )
    bracketed = ((counts == 1) & isolated) | ((counts == 2) & between)
    return torch.nonzero(bracketed.flatten()).flatten().tolist()


def _three_phase_boundary_indices(
    phase_counts: Tensor,
    vertical_count: int,
    horizontal_count: int,
) -> list[int]:
    """Find two-phase cells sharing a grid edge with a three-phase state.

    The returned cells form a continuation front, not an asserted extension
    of the three-phase region. A caller must independently refine each
    candidate and retain it only when the result has lower Gibbs energy and
    passes the equilibrium residual gates.
    """
    counts = phase_counts.reshape(vertical_count, horizontal_count)
    three_phase = counts == MAX_PHASES
    adjacent_to_three_phase = torch.zeros_like(three_phase)
    adjacent_to_three_phase[1:] |= three_phase[:-1]
    adjacent_to_three_phase[:-1] |= three_phase[1:]
    adjacent_to_three_phase[:, 1:] |= three_phase[:, :-1]
    adjacent_to_three_phase[:, :-1] |= three_phase[:, 1:]
    boundary = (counts == MAX_PHASES - 1) & adjacent_to_three_phase
    return torch.nonzero(boundary.reshape(-1)).flatten().tolist()


def _continuation_seed_logits(
    phase_counts: Tensor,
    phase_fractions: Tensor,
    phase_compositions: Tensor,
    target_indices: list[int],
    vertical_count: int,
    horizontal_count: int,
) -> dict[int, Tensor]:
    """Seed missed lower-count cells from the nearest resolved three-phase state."""
    seed_indices = _continuation_seed_indices(
        phase_counts,
        target_indices,
        vertical_count,
        horizontal_count,
    )
    return {
        target_index: _logits_from_phases(
            phase_fractions[seed_index, :MAX_PHASES],
            phase_compositions[seed_index, :MAX_PHASES],
        )
        for target_index, seed_index in seed_indices.items()
    }


def _continuation_seed_indices(
    phase_counts: Tensor,
    target_indices: list[int],
    vertical_count: int,
    horizontal_count: int,
) -> dict[int, int]:
    """Map two-phase targets to their nearest resolved three-phase grid cells."""
    counts = phase_counts.reshape(vertical_count, horizontal_count)
    three_phase_coordinates = torch.nonzero(counts == MAX_PHASES)
    seed_indices: dict[int, int] = {}
    for target_index in target_indices:
        vertical_index, horizontal_index = divmod(target_index, horizontal_count)
        if int(counts[vertical_index, horizontal_index]) != MAX_PHASES - 1:
            continue
        if three_phase_coordinates.numel() == 0:
            continue
        grid_distance = torch.abs(three_phase_coordinates[:, 0] - vertical_index) + torch.abs(
            three_phase_coordinates[:, 1] - horizontal_index
        )
        nearest = int(torch.argmin(grid_distance))
        seed_vertical = int(three_phase_coordinates[nearest, 0])
        seed_horizontal = int(three_phase_coordinates[nearest, 1])
        seed_index = seed_vertical * horizontal_count + seed_horizontal
        # Multicomponent three-phase compositions can vary with overall feed
        # even at fixed T and P. The neighboring equilibrium is therefore only
        # a local continuation guess; it is never copied into the result.
        seed_indices[target_index] = seed_index
    return seed_indices


def _continuation_grid_states(
    model: StateModel,
    temperatures: Tensor,
    pressures: Tensor,
    feeds: Tensor,
    one_phase_gibbs: Tensor,
    options: GridFlashOptions,
    seed_logits: dict[int, Tensor],
) -> dict[int, tuple[Tensor, Tensor, Tensor]]:
    """Newton-refine neighboring three-phase equilibria at target states.

    Neighbor phase allocations are converted to target-feed allocations before
    refinement, so material balance is satisfied by construction. The
    neighboring compositions are only local initial guesses: equal fugacity is
    solved again at every target temperature, pressure, and feed. This fast
    continuation path returns only distinct positive three-phase candidates
    that pass the same fugacity, material-balance, and homogeneous-state Gibbs
    gates as the independent multistart fallback.
    """
    if not seed_logits:
        return {}
    ordered_indices = sorted(seed_logits)
    results: dict[int, tuple[Tensor, Tensor, Tensor]] = {}
    for start in range(0, len(ordered_indices), options.chunk_size):
        chunk_indices = ordered_indices[start : start + options.chunk_size]
        indices = torch.tensor(
            chunk_indices,
            dtype=torch.long,
            device=feeds.device,
        )
        logits = torch.stack(tuple(seed_logits[index] for index in chunk_indices))
        with torch.no_grad():
            log_phi = _allocation_log_phi(
                model, temperatures[indices], pressures[indices], logits[:, None]
            )
            _, initial_fractions, initial_compositions = _allocation_quantities(
                log_phi, feeds[indices], logits[:, None]
            )
        fractions, compositions, split_gibbs, fugacity_residual = _batched_refine_three_phase(
            model,
            temperatures[indices],
            pressures[indices],
            feeds[indices],
            initial_fractions[:, 0],
            initial_compositions[:, 0],
            options,
        )
        pair_distance = torch.stack(
            (
                torch.abs(compositions[:, 0] - compositions[:, 1]).amax(dim=-1),
                torch.abs(compositions[:, 0] - compositions[:, 2]).amax(dim=-1),
                torch.abs(compositions[:, 1] - compositions[:, 2]).amax(dim=-1),
            ),
            dim=-1,
        )
        balance_residual = torch.abs(
            torch.sum(fractions[..., None] * compositions, dim=1) - feeds[indices]
        ).amax(dim=-1)
        reduction = one_phase_gibbs[indices] - split_gibbs
        valid = (
            (fugacity_residual <= options.fugacity_tolerance)
            & (balance_residual <= options.material_balance_tolerance)
            & (fractions.amin(dim=-1) > options.phase_fraction_tolerance)
            & (pair_distance.amin(dim=-1) > options.phase_composition_merge_tolerance)
            & (reduction > options.gibbs_reduction_tolerance)
            & torch.isfinite(split_gibbs)
            & torch.isfinite(compositions).all(dim=(-1, -2))
        )
        for local_index in torch.nonzero(valid).flatten().tolist():
            results[chunk_indices[local_index]] = (
                fractions[local_index].detach(),
                compositions[local_index].detach(),
                split_gibbs[local_index].detach(),
            )
    return results


def _independent_multistart_reflash(
    model: StateModel,
    temperature: Tensor,
    pressure: Tensor,
    feed: Tensor,
    optimized_logits: Tensor,
    one_phase_gibbs: Tensor,
    options: GridFlashOptions,
) -> tuple[Tensor, Tensor, Tensor] | None:
    """Independently optimize the best starts for a suspicious one-phase cell."""
    with torch.no_grad():
        logits = optimized_logits[None]
        log_phi = _allocation_log_phi(model, temperature[None], pressure[None], logits)
        candidate_gibbs, _, _ = _allocation_quantities(log_phi, feed[None], logits)
        start_order = torch.argsort(candidate_gibbs[0])[: options.independent_reflash_starts]

    best_energy = one_phase_gibbs
    best_result: tuple[Tensor, Tensor, Tensor] | None = None
    for start_index in start_order:
        _, fractions, compositions = _refine_and_reduce_candidate_robust(
            model,
            temperature,
            pressure,
            feed,
            optimized_logits[start_index],
            options,
        )
        fractions, balance_residual, equilibrium_residual = _candidate_diagnostics(
            model,
            temperature,
            pressure,
            feed,
            fractions,
            compositions,
        )
        energy = _candidate_gibbs_energy(
            model,
            temperature,
            pressure,
            fractions,
            compositions,
        )
        valid = bool(
            (equilibrium_residual <= options.fugacity_tolerance)
            & (balance_residual <= options.material_balance_tolerance)
        )
        if (
            valid
            and fractions.numel() > 1
            and bool(energy < best_energy - options.gibbs_reduction_tolerance)
        ):
            best_energy = energy
            best_result = fractions, compositions, energy
    return best_result


def flash_grid_oracle(
    model: StateModel,
    state: ChemicalState,
    *,
    options: GridFlashOptions | None = None,
    binary_invariants: tuple[BinaryThreePhaseInvariant, ...] = (),
) -> GridEquilibrium:
    """Independently apply multistart Gibbs minimization to every TP state.

    This deliberately slower path bypasses stability and two-phase screening.
    It is intended as a small-batch correctness oracle for :func:`flash_grid`.

    Parameters
    ----------
    model
        Homogeneous-state model supplying differentiable log-fugacity
        coefficients and Wilson critical-property initialization data.
    state
        Batched TP states. Temperature is in K, pressure is in Pa, and
        composition contains mole fractions on the final axis. Temperature
        and pressure must share one non-scalar batch shape; composition can be
        common or have matching leading dimensions.
    options
        Numerical controls. ``independent_reflash_starts`` bounds how many
        lowest initial Gibbs allocations are strictly refined per state.
    binary_invariants
        Optional converged binary invariant solutions. A matching temperature
        and pressure uses their fixed phase compositions and a positive
        centered lever rule.

    Returns
    -------
    GridEquilibrium
        Padded one-, two-, or three-phase results with explicit fugacity,
        material-balance, Gibbs-reduction, convergence, and timing diagnostics.

    Raises
    ------
    ValueError
        If batch shapes, compositions, options, or a supplied invariant are
        invalid.
    RuntimeError
        If a model evaluation or strict scalar refinement fails.

    Notes
    -----
    Every multicomponent state is optimized independently from the same
    deterministic and seeded-random start library. The oracle is algorithmic
    verification, not an independent physical model. Compare phase count,
    Gibbs energy, and residuals; agreement alone does not validate the EoS
    parameterization.

    Candidate minimization and equal-fugacity Newton Jacobians use PyTorch
    autodiff. For built-in cubic mixing rules, L-BFGS uses the Gibbs-Duhem
    relation to hold chemical potentials fixed when differentiating Gibbs
    energy with respect to the allocation logits. At active numerical floors
    it differentiates the full objective. See T. Matsoukas, CHE 524, Lecture
    Notes on Statistical Thermodynamics (2019), Eq. (1.54),
    https://bpb-us-e1.wpmucdn.com/sites.psu.edu/dist/6/53685/files/2019/09/che524-fa2019.pdf#page=32.

    Phase selection and padding are discrete, so the returned record
    is not an end-to-end differentiable flash result.
    """
    resolved_options = GridFlashOptions() if options is None else options
    temperatures, pressures, feeds = _grid_states(state)
    grid_shape = tuple(state.temperature.shape)
    state_count, component_count = feeds.shape
    started = time.perf_counter()
    padded_fractions = temperatures.new_zeros((state_count, MAX_PHASES))
    padded_compositions = temperatures.new_full(
        (state_count, MAX_PHASES, component_count),
        torch.nan,
    )
    phase_counts = torch.ones(state_count, dtype=torch.int64, device=feeds.device)
    gibbs_reduction = temperatures.new_zeros(state_count)
    fugacity_residual = temperatures.new_zeros(state_count)
    material_balance_residual = temperatures.new_zeros(state_count)
    converged = torch.ones(state_count, dtype=torch.bool, device=feeds.device)

    if component_count == 1:
        padded_fractions[:, 0] = 1.0
        padded_compositions[:, 0] = feeds
        return GridEquilibrium(
            temperatures,
            pressures,
            feeds,
            grid_shape,
            padded_fractions,
            padded_compositions,
            phase_counts,
            gibbs_reduction,
            fugacity_residual,
            material_balance_residual,
            converged,
            time.perf_counter() - started,
            0.0,
            0.0,
            0,
            0,
            0,
            0,
        )

    with torch.no_grad():
        one_phase_log_phi = model.log_fugacity_coefficients(
            temperatures,
            pressures,
            feeds,
            "stable",
        )
        one_phase_gibbs = torch.sum(
            feeds * (torch.log(feeds) + one_phase_log_phi),
            dim=-1,
        )
        multistart_logits = _allocation_initial_logits(
            model,
            temperatures,
            pressures,
            feeds,
            resolved_options,
        )
    batched_search_seconds = time.perf_counter() - started
    refinement_started = time.perf_counter()
    audited = 0
    replacements = 0
    for state_index in range(state_count):
        invariant_split = _binary_invariant_split(
            binary_invariants,
            temperatures[state_index],
            pressures[state_index],
            feeds[state_index],
            resolved_options,
        )
        if invariant_split is None:
            audited += 1
            replacement = _independent_multistart_reflash(
                model,
                temperatures[state_index],
                pressures[state_index],
                feeds[state_index],
                multistart_logits[state_index],
                one_phase_gibbs[state_index],
                resolved_options,
            )
            if replacement is None:
                fractions = temperatures.new_ones(1)
                compositions = feeds[state_index][None, :]
                split_gibbs = one_phase_gibbs[state_index]
            else:
                fractions, compositions, split_gibbs = replacement
                replacements += 1
        else:
            fractions, compositions = invariant_split
            split_gibbs = _candidate_gibbs_energy(
                model,
                temperatures[state_index],
                pressures[state_index],
                fractions,
                compositions,
            )

        fractions, balance_residual, equilibrium_residual = _candidate_diagnostics(
            model,
            temperatures[state_index],
            pressures[state_index],
            feeds[state_index],
            fractions,
            compositions,
        )
        count = fractions.numel()
        padded_fractions[state_index, :count] = fractions
        padded_compositions[state_index, :count] = compositions
        phase_counts[state_index] = count
        gibbs_reduction[state_index] = torch.clamp_min(
            one_phase_gibbs[state_index] - split_gibbs,
            0.0,
        )
        fugacity_residual[state_index] = equilibrium_residual
        material_balance_residual[state_index] = balance_residual
        converged[state_index] = bool(
            (equilibrium_residual <= resolved_options.fugacity_tolerance)
            & (balance_residual <= resolved_options.material_balance_tolerance)
        )

    refinement_seconds = time.perf_counter() - refinement_started
    return GridEquilibrium(
        temperatures,
        pressures,
        feeds,
        grid_shape,
        padded_fractions,
        padded_compositions,
        phase_counts,
        gibbs_reduction,
        fugacity_residual,
        material_balance_residual,
        converged,
        time.perf_counter() - started,
        batched_search_seconds,
        refinement_seconds,
        0,
        audited,
        replacements,
        0,
    )


def _gibbs_fallback_grid_states(
    model: StateModel,
    temperatures: Tensor,
    pressures: Tensor,
    feeds: Tensor,
    state_indices: list[int],
    one_phase_gibbs: Tensor,
    current_gibbs: Tensor,
    current_converged: Tensor,
    options: GridFlashOptions,
    binary_invariants: tuple[BinaryThreePhaseInvariant, ...],
    seed_logits: dict[int, Tensor] | None = None,
) -> dict[int, tuple[Tensor, Tensor, Tensor]]:
    """Discover up to three phases for a sparse difficult-state subset."""
    if not state_indices:
        return {}
    ordered = sorted(set(state_indices))
    # A prescribed invariant already fixes all three equilibrium compositions.
    # Its lever-rule split is checked by the same installation gates as before.
    invariant_results: dict[int, tuple[Tensor, Tensor, Tensor]] = {}
    if binary_invariants:
        for i in ordered:
            split = _binary_invariant_split(
                binary_invariants, temperatures[i], pressures[i], feeds[i], options
            )
            if split is not None:
                fractions, compositions = split
                gibbs = _candidate_gibbs_energy(
                    model, temperatures[i], pressures[i], fractions, compositions
                )
                invariant_results[i] = fractions, compositions, gibbs
        ordered = [i for i in ordered if i not in invariant_results]
        if not ordered:
            return invariant_results
    indices = torch.tensor(ordered, dtype=torch.long, device=feeds.device)
    subset_temperature = temperatures[indices]
    subset_pressure = pressures[indices]
    subset_feed = feeds[indices]
    initial_logits = _allocation_initial_logits(
        model,
        subset_temperature,
        subset_pressure,
        subset_feed,
        options,
    )
    if seed_logits:
        targeted = initial_logits[:, 0].clone()
        for local_index, global_index in enumerate(ordered):
            if global_index in seed_logits:
                targeted[local_index] = seed_logits[global_index]
        initial_logits = torch.cat((initial_logits, targeted[:, None]), dim=1)
    logits = torch.nn.Parameter(initial_logits)
    optimizer = torch.optim.Adam(
        (logits,),
        lr=0.08,
    )
    log_phi = _allocation_log_phi(model, subset_temperature, subset_pressure, logits)
    use_gibbs_duhem = _uses_standard_cubic_phases(model)
    for _ in range(options.gibbs_fallback_adam_iterations):
        optimizer.zero_grad(set_to_none=True)
        candidate_gibbs, _, _ = _allocation_quantities(
            log_phi, subset_feed, logits, first_order_logits_only=use_gibbs_duhem
        )
        loss = candidate_gibbs.sum()
        loss.backward(inputs=(logits,))
        optimizer.step()
    with torch.no_grad():
        (
            candidate_gibbs,
            candidate_fractions,
            candidate_compositions,
        ) = _allocation_quantities(log_phi, subset_feed, logits)
        best_start = candidate_gibbs.argmin(dim=1)
        subset_index = torch.arange(indices.numel(), device=feeds.device)
        best_candidate_gibbs = candidate_gibbs[subset_index, best_start]
        best_logits = logits.detach()[subset_index, best_start]
        best_fractions = candidate_fractions[subset_index, best_start]
        best_compositions = candidate_compositions[subset_index, best_start]

    (
        batched_fractions,
        batched_compositions,
        batched_gibbs,
        batched_newton_residual,
    ) = _batched_refine_three_phase(
        model,
        subset_temperature,
        subset_pressure,
        subset_feed,
        best_fractions,
        best_compositions,
        options,
    )
    if options.debug:
        merged_seed_counts = [
            int(
                _merge_candidate_phases(
                    best_fractions[index],
                    best_compositions[index],
                    options,
                )[0].numel()
            )
            for index in range(indices.numel())
        ]
        print(
            "Batched three-phase Newton:",
            int((batched_newton_residual <= options.fugacity_tolerance).sum()),
            "/",
            indices.numel(),
            "within the fugacity tolerance",
            "; Adam seed phase counts:",
            {count: merged_seed_counts.count(count) for count in sorted(set(merged_seed_counts))},
            flush=True,
        )

    pair_distance = torch.stack(
        (
            torch.abs(batched_compositions[:, 0] - batched_compositions[:, 1]).amax(dim=-1),
            torch.abs(batched_compositions[:, 0] - batched_compositions[:, 2]).amax(dim=-1),
            torch.abs(batched_compositions[:, 1] - batched_compositions[:, 2]).amax(dim=-1),
        ),
        dim=-1,
    )
    batched_balance_residual = torch.abs(
        torch.sum(batched_fractions[..., None] * batched_compositions, dim=1) - subset_feed
    ).amax(dim=-1)
    batched_reduction = one_phase_gibbs[indices] - batched_gibbs
    direct_three_phase = (
        (batched_newton_residual <= options.fugacity_tolerance)
        & (batched_balance_residual <= options.material_balance_tolerance)
        & (batched_fractions.amin(dim=-1) > options.phase_fraction_tolerance)
        & (pair_distance.amin(dim=-1) > options.phase_composition_merge_tolerance)
        & (batched_reduction > options.gibbs_reduction_tolerance)
        & torch.isfinite(batched_gibbs)
        & torch.isfinite(batched_compositions).all(dim=(-1, -2))
    )
    promising_candidate = (
        best_candidate_gibbs < current_gibbs[indices] - options.gibbs_reduction_tolerance
    )
    requires_failure_resolution = ~current_converged[indices]
    scalar_refinement = ~direct_three_phase & (promising_candidate | requires_failure_resolution)
    if options.debug:
        print(
            "Fallback candidates:",
            int(direct_three_phase.sum()),
            "accepted in batch,",
            int(scalar_refinement.sum()),
            "sent to scalar refinement,",
            int((~direct_three_phase & ~scalar_refinement).sum()),
            "rejected without a lower Gibbs candidate",
            flush=True,
        )
    direct_results = {
        ordered[local_index]: (
            batched_fractions[local_index].detach(),
            batched_compositions[local_index].detach(),
            batched_gibbs[local_index].detach(),
        )
        for local_index in torch.nonzero(direct_three_phase).flatten().tolist()
    }
    direct_results.update(invariant_results)
    alternative_two_phase = torch.zeros_like(direct_three_phase)
    alternative_results: dict[
        int,
        tuple[Tensor, Tensor, Tensor],
    ] = {}
    alternative_local_indices = torch.nonzero(scalar_refinement).flatten()
    if alternative_local_indices.numel():
        two_phase_seed_compositions = []
        for local_index in alternative_local_indices.tolist():
            seed_fractions, seed_compositions = _merge_candidate_phases(
                best_fractions[local_index],
                best_compositions[local_index],
                options,
            )
            if seed_fractions.numel() == MAX_PHASES:
                distances = torch.stack(
                    (
                        torch.abs(seed_compositions[0] - seed_compositions[1]).amax(),
                        torch.abs(seed_compositions[0] - seed_compositions[2]).amax(),
                        torch.abs(seed_compositions[1] - seed_compositions[2]).amax(),
                    )
                )
                first, second = ((0, 1), (0, 2), (1, 2))[int(distances.argmin())]
                retained = 3 - first - second
                merged_fraction = seed_fractions[first] + seed_fractions[second]
                merged_composition = (
                    seed_fractions[first] * seed_compositions[first]
                    + seed_fractions[second] * seed_compositions[second]
                ) / merged_fraction
                seed_fractions = torch.stack(
                    (
                        merged_fraction,
                        seed_fractions[retained],
                    )
                )
                seed_compositions = torch.stack(
                    (
                        merged_composition,
                        seed_compositions[retained],
                    )
                )
            if seed_fractions.numel() != 2:
                two_phase_seed_compositions.append(
                    torch.stack((subset_feed[local_index], subset_feed[local_index]))
                )
            else:
                two_phase_seed_compositions.append(seed_compositions)

        two_phase_seed = torch.stack(two_phase_seed_compositions)
        trial_k = two_phase_seed[:, 1] / torch.clamp_min(two_phase_seed[:, 0], 1.0e-30)
        straddles = (trial_k.amin(dim=-1) < 1.0) & (trial_k.amax(dim=-1) > 1.0)
        if bool(straddles.any()):
            trial_local = alternative_local_indices[straddles]
            alternative_flash = _batched_two_phase_in_chunks(
                model,
                subset_temperature[trial_local],
                subset_pressure[trial_local],
                subset_feed[trial_local],
                trial_k[straddles],
                options,
            )
            alternative_fractions = torch.stack(
                (
                    alternative_flash.liquid_fraction,
                    alternative_flash.vapor_fraction,
                ),
                dim=-1,
            )
            alternative_compositions = torch.stack(
                (
                    alternative_flash.liquid_composition,
                    alternative_flash.vapor_composition,
                ),
                dim=1,
            )
            with torch.no_grad():
                alternative_log_phi = model.log_fugacity_coefficients(
                    subset_temperature[trial_local, None],
                    subset_pressure[trial_local, None],
                    alternative_compositions,
                    "stable",
                )
                alternative_phase_gibbs = torch.sum(
                    alternative_compositions
                    * (torch.log(alternative_compositions) + alternative_log_phi),
                    dim=-1,
                )
                alternative_gibbs = torch.sum(
                    alternative_fractions * alternative_phase_gibbs,
                    dim=-1,
                )
                alternative_balance = torch.abs(
                    torch.sum(
                        alternative_fractions[..., None] * alternative_compositions,
                        dim=1,
                    )
                    - subset_feed[trial_local]
                ).amax(dim=-1)
                alternative_distance = torch.abs(
                    alternative_compositions[:, 0] - alternative_compositions[:, 1]
                ).amax(dim=-1)
                acceptable = (
                    alternative_flash.converged
                    & (alternative_balance <= options.material_balance_tolerance)
                    & (alternative_fractions.amin(dim=-1) > options.phase_fraction_tolerance)
                    & (alternative_distance > options.phase_composition_merge_tolerance)
                    & (
                        (
                            alternative_gibbs
                            < current_gibbs[indices[trial_local]]
                            - options.gibbs_reduction_tolerance
                        )
                        | requires_failure_resolution[trial_local]
                    )
                )
            for candidate_index in torch.nonzero(acceptable).flatten().tolist():
                local_index = int(trial_local[candidate_index])
                global_index = int(indices[local_index])
                alternative_two_phase[local_index] = True
                alternative_results[global_index] = (
                    alternative_fractions[candidate_index].detach(),
                    alternative_compositions[candidate_index].detach(),
                    alternative_gibbs[candidate_index].detach(),
                )
    direct_results.update(alternative_results)

    def solve_candidate(
        item: tuple[int, Tensor],
    ) -> tuple[int, tuple[Tensor, Tensor, Tensor] | None]:
        local_index, global_index_tensor = item
        global_index = int(global_index_tensor)
        fractions, compositions = _merge_candidate_phases(
            batched_fractions[local_index],
            batched_compositions[local_index],
            options,
        )
        fractions, balance_residual, equilibrium_residual = _candidate_diagnostics(
            model,
            subset_temperature[local_index],
            subset_pressure[local_index],
            subset_feed[local_index],
            fractions,
            compositions,
        )
        if bool(
            (equilibrium_residual > options.fugacity_tolerance)
            | (balance_residual > options.material_balance_tolerance)
        ):
            _, fractions, compositions = _refine_and_reduce_candidate(
                model,
                subset_temperature[local_index],
                subset_pressure[local_index],
                subset_feed[local_index],
                best_logits[local_index],
                options,
            )
            fractions, balance_residual, equilibrium_residual = _candidate_diagnostics(
                model,
                subset_temperature[local_index],
                subset_pressure[local_index],
                subset_feed[local_index],
                fractions,
                compositions,
            )
        if bool(
            (equilibrium_residual > options.fugacity_tolerance)
            | (balance_residual > options.material_balance_tolerance)
        ):
            _, fractions, compositions = _refine_and_reduce_candidate_robust(
                model,
                subset_temperature[local_index],
                subset_pressure[local_index],
                subset_feed[local_index],
                best_logits[local_index],
                options,
            )
            fractions, balance_residual, equilibrium_residual = _candidate_diagnostics(
                model,
                subset_temperature[local_index],
                subset_pressure[local_index],
                subset_feed[local_index],
                fractions,
                compositions,
            )
        split_gibbs = _candidate_gibbs_energy(
            model,
            subset_temperature[local_index],
            subset_pressure[local_index],
            fractions,
            compositions,
        )
        reduction = one_phase_gibbs[global_index] - split_gibbs
        valid = bool(
            (equilibrium_residual <= options.fugacity_tolerance)
            & (balance_residual <= options.material_balance_tolerance)
        )
        if valid and (
            fractions.numel() == 1 or bool(reduction > options.gibbs_reduction_tolerance)
        ):
            return global_index, (fractions, compositions, split_gibbs)
        return global_index, None

    unresolved = torch.nonzero(scalar_refinement & ~alternative_two_phase).flatten()
    items = [(local_index, indices[local_index]) for local_index in unresolved.tolist()]
    if not items:
        return direct_results
    if options.fallback_workers == 1 or len(items) == 1:
        solved = list(map(solve_candidate, items))
    else:
        with ThreadPoolExecutor(
            max_workers=min(options.fallback_workers, len(items)),
            thread_name_prefix="torch-flash-grid",
        ) as executor:
            solved = list(executor.map(solve_candidate, items))
    direct_results.update(
        {global_index: result for global_index, result in solved if result is not None}
    )
    return direct_results


def polish_grid_equilibrium_with_trust_region(
    model: StateModel,
    equilibrium: GridEquilibrium,
    *,
    tolerance: float = 1.0e-8,
    material_balance_tolerance: float = 5.0e-11,
    phase_fraction_tolerance: float = 1.0e-10,
    phase_composition_merge_tolerance: float = 2.0e-3,
    max_iterations: int = 100,
    chunk_size: int = 128,
) -> TrustRegionGridPolishResult:
    """Audit a phase-discovered grid with batched Trust-Region minimization.

    The calculation implements the improved mole-number (NLVM) Gibbs
    formulation of Petitfrere and Nichita with one dependent reference phase
    per component. Independently screened one-phase states are audited with
    the paper's modified-TPD Trust-Region objective. The phase count and
    starting compositions come from a completed :func:`flash_grid` or
    :func:`flash_grid_oracle` result. States sharing a phase count are
    evaluated in PyTorch batches; their exact Hessian blocks remain
    mathematically independent.

    Parameters
    ----------
    model
        Homogeneous-state model used to produce ``equilibrium``.
    equilibrium
        Phase-discovered grid containing temperatures in K, pressures in Pa,
        normalized feeds, phase fractions, and phase compositions.
    tolerance
        Maximum dimensionless Gibbs-gradient and log-fugacity residual.
    material_balance_tolerance
        Maximum absolute component mole-fraction reconstruction residual.
    phase_fraction_tolerance
        Minimum positive molar fraction for every preserved phase.
    phase_composition_merge_tolerance
        Minimum maximum-component distance between every phase pair.
    max_iterations
        Maximum accepted-or-rejected Trust-Region iterations per state.
    chunk_size
        Maximum number of equal-phase-count states whose thermodynamic
        objectives, gradients, and exact Hessians are evaluated together.

    Returns
    -------
    TrustRegionGridPolishResult
        Polished equilibrium plus per-state optimization, residual, curvature,
        and seed-change diagnostics.

    Raises
    ------
    ValueError
        If controls are invalid, grid arrays are inconsistent, a discovered
        phase count lies outside one through three, or an attempted feed is
        not strictly positive.

    Notes
    -----
    This operation follows M. Petitfrere and D. V. Nichita, "Robust and
    efficient Trust-Region based stability analysis and multiphase flash
    calculations", *Fluid Phase Equilibria* 362 (2014), 51-68, equations
    (8)-(15) and sections 3.1-3.4,
    doi:10.1016/j.fluid.2013.08.039.

    Phase discovery and local minimization answer different questions. The
    independent grid supplies the initial phase count and branch seeds. A
    negative one-phase Trust-Region TPD minimum may correct that count from one
    to two, but a local fixed-count minimum is still not a global stability
    proof.
    """
    positive_controls = (
        tolerance,
        material_balance_tolerance,
        phase_fraction_tolerance,
        phase_composition_merge_tolerance,
    )
    if any(not math.isfinite(value) or value <= 0.0 for value in positive_controls):
        raise ValueError("Trust-Region grid-polish tolerances must be finite and positive")
    if max_iterations <= 0 or chunk_size <= 0:
        raise ValueError("Trust-Region grid-polish iteration and chunk counts must be positive")

    state_count, component_count = equilibrium.feeds.shape
    expected_shapes = (
        equilibrium.temperatures.shape == (state_count,),
        equilibrium.pressures.shape == (state_count,),
        equilibrium.phase_fractions.shape == (state_count, MAX_PHASES),
        equilibrium.phase_compositions.shape == (state_count, MAX_PHASES, component_count),
        equilibrium.phase_counts.shape == (state_count,),
        equilibrium.converged.shape == (state_count,),
    )
    if not all(expected_shapes) or math.prod(equilibrium.grid_shape) != state_count:
        raise ValueError("Trust-Region grid-polish arrays are inconsistent")
    if bool(((equilibrium.phase_counts < 1) | (equilibrium.phase_counts > MAX_PHASES)).any()):
        raise ValueError("Trust-Region grid-polish phase counts must lie between one and three")

    started = time.perf_counter()
    attempted = torch.zeros(
        state_count,
        dtype=torch.bool,
        device=equilibrium.feeds.device,
    )
    trust_converged = torch.zeros_like(attempted)
    iterations = torch.zeros(
        state_count,
        dtype=torch.int64,
        device=equilibrium.feeds.device,
    )
    accepted_steps = torch.zeros_like(iterations)
    rejected_steps = torch.zeros_like(iterations)
    gradient_norm = equilibrium.temperatures.new_full((state_count,), torch.nan)
    minimum_hessian_eigenvalue = equilibrium.temperatures.new_full(
        (state_count,),
        torch.nan,
    )
    minimum_tpd = equilibrium.temperatures.new_full((state_count,), torch.nan)
    maximum_phase_composition_change = equilibrium.temperatures.new_full(
        (state_count,),
        torch.nan,
    )
    polished_fractions = equilibrium.phase_fractions.clone()
    polished_compositions = equilibrium.phase_compositions.clone()
    polished_fugacity_residual = equilibrium.fugacity_residual.clone()
    polished_material_balance_residual = equilibrium.material_balance_residual.clone()
    polished_gibbs_reduction = equilibrium.gibbs_reduction.clone()
    polished_converged = equilibrium.converged.clone()
    polished_phase_counts = equilibrium.phase_counts.clone()
    seed_phase_counts = equilibrium.phase_counts.clone()
    seed_fractions = equilibrium.phase_fractions.clone()
    seed_compositions = equilibrium.phase_compositions.clone()

    with torch.no_grad():
        one_phase_log_phi = model.log_fugacity_coefficients(
            equilibrium.temperatures,
            equilibrium.pressures,
            equilibrium.feeds,
            "stable",
        )
        one_phase_gibbs = torch.sum(
            equilibrium.feeds
            * (
                torch.log(
                    torch.clamp_min(equilibrium.feeds, torch.finfo(equilibrium.feeds.dtype).tiny)
                )
                + one_phase_log_phi
            ),
            dim=-1,
        )

    one_phase_indices = torch.nonzero(
        equilibrium.converged & (equilibrium.phase_counts == 1),
    ).flatten()
    for start in range(0, one_phase_indices.numel(), chunk_size):
        selected = one_phase_indices[start : start + chunk_size]
        temperature = equilibrium.temperatures[selected]
        pressure = equilibrium.pressures[selected]
        feed = equilibrium.feeds[selected]
        if not bool(torch.isfinite(feed).all() & (feed > 0.0).all()):
            raise ValueError(
                "Trust-Region grid polish requires finite strictly positive attempted feeds"
            )
        state = ChemicalState(temperature, pressure, feed)
        screening = batched_tangent_plane_stability(
            model,
            state,
            tolerance=max(tolerance, 1.0e-10),
            max_iterations=max_iterations,
        )
        reference = torch.log(feed) + model.log_fugacity_coefficients(
            temperature,
            pressure,
            feed,
            "stable",
        )
        formal_moles = screening.trial_composition * torch.exp(-screening.minimum_tpd)[:, None]
        batch_size = selected.numel()

        def stability_objective(
            current_formal_moles: Tensor,
            *,
            current_temperature: Tensor = temperature,
            current_pressure: Tensor = pressure,
            current_reference: Tensor = reference,
        ) -> Tensor:
            total = current_formal_moles.sum(dim=-1)
            trial_composition = current_formal_moles / total[:, None]
            log_phi = model.log_fugacity_coefficients(
                current_temperature,
                current_pressure,
                trial_composition,
                "stable",
            )
            return (
                1.0
                - total
                + torch.sum(
                    current_formal_moles
                    * (torch.log(current_formal_moles) + log_phi - current_reference),
                    dim=-1,
                )
            )

        def stability_feasible(
            current_formal_moles: Tensor,
            *,
            current_batch_size: int = batch_size,
        ) -> Tensor:
            return (
                (
                    torch.isfinite(current_formal_moles)
                    & (current_formal_moles > torch.finfo(current_formal_moles.dtype).tiny)
                )
                .all(dim=-1)
                .reshape(current_batch_size)
            )

        initial_radius = torch.clamp(
            torch.linalg.vector_norm(formal_moles.detach(), dim=-1) / 10.0,
            min=1.0e-3,
            max=0.1,
        )
        trust_result = minimize_batched_dense_trust_region(
            stability_objective,
            formal_moles,
            is_feasible=stability_feasible,
            initial_radius=initial_radius,
            maximum_radius=torch.maximum(
                10.0 * initial_radius,
                initial_radius.new_ones(initial_radius.shape),
            ),
            gradient_tolerance=tolerance,
            max_iterations=max_iterations,
        )
        current_converged = trust_result.converged & (trust_result.objective >= -10.0 * tolerance)
        attempted[selected] = True
        trust_converged[selected] = current_converged.detach()
        iterations[selected] = trust_result.iterations.detach()
        accepted_steps[selected] = trust_result.accepted_steps.detach()
        rejected_steps[selected] = trust_result.rejected_steps.detach()
        gradient_norm[selected] = trust_result.gradient_norm.detach()
        minimum_hessian_eigenvalue[selected] = trust_result.minimum_hessian_eigenvalue.detach()
        minimum_tpd[selected] = trust_result.objective.detach()
        polished_converged[selected] = current_converged.detach()

        unstable = trust_result.converged & (trust_result.objective < -10.0 * tolerance)
        trial_composition = trust_result.solution / trust_result.solution.sum(
            dim=-1,
            keepdim=True,
        )
        initial_k = trial_composition / feed
        straddles_unity = (initial_k.amin(dim=-1) < 1.0) & (initial_k.amax(dim=-1) > 1.0)
        recovery_local = torch.nonzero(unstable & straddles_unity).flatten()
        if recovery_local.numel():
            recovery = batched_two_phase_flash(
                model,
                ChemicalState(
                    temperature[recovery_local],
                    pressure[recovery_local],
                    feed[recovery_local],
                ),
                initial_k_values=initial_k[recovery_local],
                phase_roots=("stable", "stable"),
                tolerance=tolerance,
                substitution_iterations=40,
                newton_iterations=16,
            )
            recovery_fractions = torch.stack(
                (
                    recovery.liquid_fraction,
                    recovery.vapor_fraction,
                ),
                dim=-1,
            )
            recovery_compositions = torch.stack(
                (
                    recovery.liquid_composition,
                    recovery.vapor_composition,
                ),
                dim=1,
            )
            recovery_separation = (
                (recovery_compositions[:, 0] - recovery_compositions[:, 1]).abs().amax(dim=-1)
            )
            recovered = (
                recovery.converged
                & (recovery_fractions.amin(dim=-1) > phase_fraction_tolerance)
                & (recovery_separation > phase_composition_merge_tolerance)
            )
            recovered_indices = selected[recovery_local[recovered]]
            seed_phase_counts[recovered_indices] = 2
            seed_fractions[recovered_indices] = 0.0
            seed_compositions[recovered_indices] = torch.nan
            seed_fractions[recovered_indices, :2] = recovery_fractions[recovered]
            seed_compositions[recovered_indices, :2] = recovery_compositions[recovered]
            polished_phase_counts[recovered_indices] = 2

    for phase_count in range(2, MAX_PHASES + 1):
        phase_indices = torch.nonzero(
            equilibrium.converged & (seed_phase_counts == phase_count),
        ).flatten()
        for start in range(0, phase_indices.numel(), chunk_size):
            selected = phase_indices[start : start + chunk_size]
            temperature = equilibrium.temperatures[selected]
            pressure = equilibrium.pressures[selected]
            feed = equilibrium.feeds[selected]
            if not bool(torch.isfinite(feed).all() & (feed > 0.0).all()):
                raise ValueError(
                    "Trust-Region grid polish requires finite strictly positive attempted feeds"
                )
            initial_fractions = seed_fractions[selected, :phase_count]
            initial_compositions = seed_compositions[
                selected,
                :phase_count,
            ]
            initial_phase_moles = initial_fractions[..., None] * initial_compositions
            reference_phase = torch.argmax(initial_phase_moles, dim=1)
            phase_axis = torch.arange(
                phase_count,
                dtype=torch.int64,
                device=feed.device,
            ).view(1, 1, phase_count)
            phase_axis = phase_axis.expand(
                selected.numel(),
                component_count,
                phase_count,
            )
            independent_phase = phase_axis[phase_axis != reference_phase[..., None]].reshape(
                selected.numel(), component_count, phase_count - 1
            )
            independent_moles = torch.gather(
                initial_phase_moles.mT,
                2,
                independent_phase,
            )
            mole_floor = 16.0 * torch.finfo(feed.dtype).eps * feed
            independent_moles = torch.maximum(
                independent_moles,
                mole_floor[..., None],
            )
            independent_total = independent_moles.sum(dim=-1)
            independent_scale = torch.minimum(
                torch.ones_like(feed),
                (feed - 2.0 * mole_floor) / independent_total,
            )
            independent_moles = independent_moles * independent_scale[..., None]
            independent_selector = torch.nn.functional.one_hot(
                independent_phase,
                num_classes=phase_count,
            ).to(dtype=feed.dtype)
            reference_selector = torch.nn.functional.one_hot(
                reference_phase,
                num_classes=phase_count,
            ).mT.to(dtype=feed.dtype)

            batch_size = selected.numel()

            def quantities(
                flattened: Tensor,
                *,
                current_batch_size: int = batch_size,
                current_phase_count: int = phase_count,
                current_independent_selector: Tensor = independent_selector,
                current_reference_selector: Tensor = reference_selector,
                current_feed: Tensor = feed,
                current_temperature: Tensor = temperature,
                current_pressure: Tensor = pressure,
            ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
                independent = flattened.reshape(
                    current_batch_size,
                    component_count,
                    current_phase_count - 1,
                )
                independent_by_phase = torch.einsum(
                    "bnq,bnqp->bpn",
                    independent,
                    current_independent_selector,
                )
                reference_moles = current_feed - independent.sum(dim=-1)
                phase_moles = (
                    independent_by_phase + current_reference_selector * reference_moles[:, None, :]
                )
                fractions = phase_moles.sum(dim=-1)
                compositions = phase_moles / fractions[..., None]
                chemical_potential = torch.log(compositions) + model.log_fugacity_coefficients(
                    current_temperature[:, None],
                    current_pressure[:, None],
                    compositions,
                    "stable",
                )
                gibbs = torch.sum(
                    phase_moles * chemical_potential,
                    dim=(-1, -2),
                )
                return gibbs, fractions, compositions, chemical_potential

            flattened_initial = independent_moles.reshape(selected.numel(), -1)

            def feasible(
                flattened: Tensor,
                *,
                current_batch_size: int = batch_size,
                current_phase_count: int = phase_count,
                current_mole_floor: Tensor = mole_floor,
                current_feed: Tensor = feed,
            ) -> Tensor:
                independent = flattened.reshape(
                    current_batch_size,
                    component_count,
                    current_phase_count - 1,
                )
                return (
                    torch.isfinite(independent).all(dim=(-1, -2))
                    & (independent > current_mole_floor[..., None]).all(dim=(-1, -2))
                    & (independent.sum(dim=-1) < current_feed - current_mole_floor).all(dim=-1)
                )

            initial_radius = torch.clamp_min(
                torch.linalg.vector_norm(flattened_initial.detach(), dim=-1) / 10.0,
                0.1,
            )
            trust_result = minimize_batched_dense_trust_region(
                lambda flattened: quantities(flattened)[0],
                flattened_initial,
                is_feasible=feasible,
                initial_radius=initial_radius,
                maximum_radius=10.0 * initial_radius,
                gradient_tolerance=tolerance,
                max_iterations=max_iterations,
            )
            _, fractions, compositions, chemical_potential = quantities(trust_result.solution)
            fugacity_residual = (
                (chemical_potential[:, 1:] - chemical_potential[:, :1]).abs().amax(dim=(-1, -2))
            )
            reconstructed = torch.sum(fractions[..., None] * compositions, dim=1)
            material_balance_residual = (reconstructed - feed).abs().amax(dim=-1)
            pair_distance = (
                (compositions[:, :, None, :] - compositions[:, None, :, :]).abs().amax(dim=-1)
            )
            pair_distance = pair_distance.masked_fill(
                torch.eye(
                    phase_count,
                    dtype=torch.bool,
                    device=feed.device,
                )[None, ...],
                torch.inf,
            )
            separated = pair_distance.amin(dim=(-1, -2)) > phase_composition_merge_tolerance
            physical = fractions.amin(dim=-1) > phase_fraction_tolerance
            current_converged = (
                trust_result.converged
                & torch.isfinite(fugacity_residual)
                & (fugacity_residual <= tolerance)
                & (material_balance_residual <= material_balance_tolerance)
                & physical
                & separated
            )
            split_gibbs = torch.sum(
                fractions
                * torch.sum(
                    compositions * chemical_potential,
                    dim=-1,
                ),
                dim=-1,
            )

            attempted[selected] = True
            trust_converged[selected] = current_converged.detach()
            iterations[selected] = trust_result.iterations.detach()
            accepted_steps[selected] = trust_result.accepted_steps.detach()
            rejected_steps[selected] = trust_result.rejected_steps.detach()
            gradient_norm[selected] = trust_result.gradient_norm.detach()
            minimum_hessian_eigenvalue[selected] = trust_result.minimum_hessian_eigenvalue.detach()
            maximum_phase_composition_change[selected] = (
                (compositions.detach() - initial_compositions).abs().amax(dim=(-1, -2))
            )
            polished_fractions[selected, :phase_count] = fractions.detach()
            polished_compositions[selected, :phase_count] = compositions.detach()
            polished_fugacity_residual[selected] = fugacity_residual.detach()
            polished_material_balance_residual[selected] = material_balance_residual.detach()
            polished_gibbs_reduction[selected] = one_phase_gibbs[selected] - split_gibbs.detach()
            polished_converged[selected] = current_converged.detach()

    elapsed_seconds = time.perf_counter() - started
    polished = GridEquilibrium(
        equilibrium.temperatures,
        equilibrium.pressures,
        equilibrium.feeds,
        equilibrium.grid_shape,
        polished_fractions,
        polished_compositions,
        polished_phase_counts,
        polished_gibbs_reduction,
        polished_fugacity_residual,
        polished_material_balance_residual,
        polished_converged,
        equilibrium.elapsed_seconds + elapsed_seconds,
        equilibrium.batched_search_seconds,
        equilibrium.refinement_seconds + elapsed_seconds,
        equilibrium.difficult_state_count,
        equilibrium.topology_audit_count,
        equilibrium.initial_fallback_replacements,
        equilibrium.topology_audit_replacements,
    )
    return TrustRegionGridPolishResult(
        polished,
        attempted,
        trust_converged,
        iterations,
        accepted_steps,
        rejected_steps,
        gradient_norm,
        minimum_hessian_eigenvalue,
        minimum_tpd,
        maximum_phase_composition_change,
        elapsed_seconds,
    )


def flash_grid(
    model: StateModel,
    state: ChemicalState,
    *,
    options: GridFlashOptions | None = None,
    binary_invariants: tuple[BinaryThreePhaseInvariant, ...] = (),
) -> GridEquilibrium:
    """Flash independent states with batched screening and sparse Gibbs fallback.

    The temperature and pressure tensors must have the same non-scalar batch
    shape. The composition can be common to the batch or have that batch shape
    as leading dimensions. Two-dimensional batches additionally receive a
    topology audit and a Gibbs-gated continuation audit along resolved
    three-phase boundaries.

    Parameters
    ----------
    model
        Homogeneous-state thermodynamic model supplying differentiable
        log-fugacity coefficients, cubic critical constants for Wilson starts,
        and stable-root selection.
    state
        Batched TP states. Temperature is in K, pressure is in Pa, and
        composition contains mole fractions on the final axis. Temperature
        and pressure must have the same non-scalar batch shape. Composition
        can be common to all states or have matching leading dimensions.
    options
        Numerical controls. Defaults target float64 reference calculations.
        The model, state, and all options are reused across the batch without
        changing process-wide PyTorch runtime settings.
    binary_invariants
        Optional converged binary three-phase solutions. A matching temperature
        and pressure uses their fixed phase compositions and a positive
        centered lever rule for feeds inside the outer composition interval.

    Returns
    -------
    GridEquilibrium
        Padded phase fractions, compositions, convergence diagnostics, and
        timing counters flattened in row-major order with ``grid_shape``
        recording the original batch shape.

    Raises
    ------
    ValueError
        If temperature and pressure are scalar or have different shapes, the
        composition batch does not match, a numerical option is invalid, or a
        supplied binary invariant is malformed.
    RuntimeError
        If model evaluation, an optimizer, or an autodiff Newton system fails.

    Notes
    -----
    The hierarchy is:

    1. batched tangent-plane stability screening;
    2. a batched known-two-phase flash for unstable feeds;
    3. stability screening of both returned phases;
    4. sparse three-phase Gibbs-allocation minimization and Newton
       refinement for failed or child-unstable states; and
    5. for two-dimensional batches, an independent reflash of lower-phase
       cells bracketed by higher-phase states and of two-phase cells on the
       advancing boundary of a resolved three-phase region.

    The two-dimensional audits only propose candidates. Three-phase
    continuation advances to a neighboring cell until no new lower-Gibbs
    split is accepted. Every replacement still requires lower Gibbs energy
    plus fugacity and material-balance convergence; visual smoothness never
    overrides the thermodynamic gates.

    Forward-only screening runs without graph retention. Gibbs minimization
    uses PyTorch autograd. For untracked CPU float64 cubic mixtures, the
    three-phase Newton corrector can use analytical composition derivatives
    of Peng and Robinson (1976), Eqs. (4), (19)-(22), doi:10.1021/i160057a011,
    generalized to the selected cubic. Other cases use autodiff. The tensor
    model checks the resulting splits against the same residual tolerances.
    Phase-count decisions, merging, and padded output assembly are discrete,
    so call-level gradients through ``GridEquilibrium`` are not defined. Use
    homogeneous property APIs and :func:`identify_phase` when a differentiable
    diagnostic is required.

    ``chunk_size`` limits memory but does not introduce thermodynamic coupling.
    The states remain independent. On CPU, configure dtype and thread count
    once before constructing the model; library calls never change global
    PyTorch thread settings.
    """
    resolved_options = options or GridFlashOptions()
    temperatures, pressures, feeds = _grid_states(state)
    grid_shape = tuple(state.temperature.shape)
    state_count, component_count = feeds.shape
    started = time.perf_counter()
    if component_count == 1:
        return flash_grid_oracle(
            model,
            state,
            options=resolved_options,
            binary_invariants=binary_invariants,
        )

    with torch.no_grad():
        one_phase_log_phi = model.log_fugacity_coefficients(
            temperatures,
            pressures,
            feeds,
            "stable",
        )
        one_phase_gibbs = torch.sum(
            feeds * (torch.log(feeds) + one_phase_log_phi),
            dim=-1,
        )
    padded_fractions = temperatures.new_zeros((state_count, MAX_PHASES))
    padded_fractions[:, 0] = 1.0
    padded_compositions = temperatures.new_full(
        (state_count, MAX_PHASES, component_count),
        torch.nan,
    )
    padded_compositions[:, 0, :] = feeds
    phase_counts = torch.ones(
        state_count,
        dtype=torch.int64,
        device=feeds.device,
    )
    gibbs_reduction = temperatures.new_zeros(state_count)
    fugacity_residual = temperatures.new_zeros(state_count)
    material_balance_residual = temperatures.new_zeros(state_count)
    converged = torch.ones(
        state_count,
        dtype=torch.bool,
        device=feeds.device,
    )

    stability = _batched_stability_in_chunks(
        model,
        temperatures,
        pressures,
        feeds,
        resolved_options,
    )
    unstable_indices = torch.nonzero(
        stability.minimum_tpd < -resolved_options.stability_tolerance,
    ).flatten()
    difficult_indices: set[int] = set()
    fallback_seed_logits: dict[int, Tensor] = {}

    if unstable_indices.numel():
        converged[unstable_indices] = False
        initial_k = stability.trial_composition[unstable_indices] / torch.clamp_min(
            feeds[unstable_indices],
            1.0e-30,
        )
        two_phase = _batched_two_phase_in_chunks(
            model,
            temperatures[unstable_indices],
            pressures[unstable_indices],
            feeds[unstable_indices],
            initial_k,
            resolved_options,
        )
        converged_two_phase = two_phase.converged
        failed_local = torch.nonzero(~converged_two_phase).flatten()
        difficult_indices.update(unstable_indices[failed_local].tolist())

        if bool(converged_two_phase.any()):
            local = torch.nonzero(converged_two_phase).flatten()
            global_indices = unstable_indices[local]
            fractions = torch.stack(
                (
                    two_phase.liquid_fraction[local],
                    two_phase.vapor_fraction[local],
                ),
                dim=-1,
            )
            compositions = torch.stack(
                (
                    two_phase.liquid_composition[local],
                    two_phase.vapor_composition[local],
                ),
                dim=1,
            )
            with torch.no_grad():
                phase_log_phi = model.log_fugacity_coefficients(
                    temperatures[global_indices, None],
                    pressures[global_indices, None],
                    compositions,
                    "stable",
                )
                phase_gibbs = torch.sum(
                    compositions * (torch.log(compositions) + phase_log_phi),
                    dim=-1,
                )
                split_gibbs = torch.sum(fractions * phase_gibbs, dim=-1)
            reduction = one_phase_gibbs[global_indices] - split_gibbs
            balance = torch.sum(fractions[..., None] * compositions, dim=1)
            balance_residual = torch.abs(
                balance - feeds[global_indices],
            ).amax(dim=-1)
            composition_distance = torch.abs(
                compositions[:, 0] - compositions[:, 1],
            ).amax(dim=-1)
            active = (
                (fractions.amin(dim=-1) > resolved_options.phase_fraction_tolerance)
                & (composition_distance > resolved_options.phase_composition_merge_tolerance)
                & (reduction > resolved_options.gibbs_reduction_tolerance)
                & (balance_residual <= resolved_options.material_balance_tolerance)
            )
            converged[global_indices] = True
            fugacity_residual[global_indices] = two_phase.residual_norm[local]
            material_balance_residual[global_indices] = balance_residual
            active_local = torch.nonzero(active).flatten()
            active_split_indices = global_indices[active_local]
            if active_split_indices.numel():
                active_fractions = fractions[active_local]
                active_compositions = compositions[active_local]
                padded_fractions[active_split_indices, :2] = active_fractions
                padded_compositions[active_split_indices, :2] = active_compositions
                phase_counts[active_split_indices] = 2
                gibbs_reduction[active_split_indices] = reduction[active_local]

                phase_feed = torch.cat(
                    (
                        active_compositions[:, 0],
                        active_compositions[:, 1],
                    ),
                    dim=0,
                )
                phase_temperature = temperatures[active_split_indices].repeat(2)
                phase_pressure = pressures[active_split_indices].repeat(2)
                phase_stability = _batched_stability_in_chunks(
                    model,
                    phase_temperature,
                    phase_pressure,
                    phase_feed,
                    resolved_options,
                )
                child_tpd = phase_stability.minimum_tpd.reshape(2, -1)
                child_composition = phase_stability.trial_composition.reshape(
                    2,
                    -1,
                    component_count,
                )
                child_unstable = (child_tpd < -resolved_options.stability_tolerance).any(dim=0)
                child_candidates = torch.nonzero(child_unstable).flatten()
                child_indices = active_split_indices[child_candidates].tolist()
                difficult_indices.update(child_indices)
                if child_indices:
                    unstable_phase = child_tpd[:, child_candidates].argmin(dim=0)
                    seed_fractions = torch.cat(
                        (
                            0.95 * active_fractions[child_candidates],
                            active_fractions.new_full((len(child_indices), 1), 0.05),
                        ),
                        dim=1,
                    )
                    seed_compositions = torch.cat(
                        (
                            active_compositions[child_candidates],
                            child_composition[unstable_phase, child_candidates, None, :],
                        ),
                        dim=1,
                    )
                    seeds = _logits_from_phases(seed_fractions, seed_compositions)
                    fallback_seed_logits = dict(zip(child_indices, seeds.unbind(), strict=True))

    invariant_indices = _binary_invariant_indices(
        binary_invariants, temperatures, pressures, feeds, resolved_options
    )
    difficult_indices.update(invariant_indices)
    if invariant_indices:
        converged[invariant_indices] = False

    batched_search_seconds = time.perf_counter() - started
    refinement_started = time.perf_counter()
    replacements = _gibbs_fallback_grid_states(
        model,
        temperatures,
        pressures,
        feeds,
        list(difficult_indices),
        one_phase_gibbs,
        one_phase_gibbs - gibbs_reduction,
        converged,
        resolved_options,
        binary_invariants,
        fallback_seed_logits,
    )

    def install_replacements(
        current: dict[int, tuple[Tensor, Tensor, Tensor]],
    ) -> set[int]:
        installed: set[int] = set()
        for state_index, (fractions, compositions, split_gibbs) in current.items():
            fractions, balance_residual, equilibrium_residual = _candidate_diagnostics(
                model,
                temperatures[state_index],
                pressures[state_index],
                feeds[state_index],
                fractions,
                compositions,
            )
            reduction = one_phase_gibbs[state_index] - split_gibbs
            existing_gibbs = one_phase_gibbs[state_index] - gibbs_reduction[state_index]
            lower_gibbs = bool(
                split_gibbs < existing_gibbs - resolved_options.gibbs_reduction_tolerance
            )
            resolves_failure = not bool(converged[state_index])
            if not (lower_gibbs or resolves_failure):
                continue
            count = fractions.numel()
            padded_fractions[state_index] = 0.0
            padded_compositions[state_index] = torch.nan
            padded_fractions[state_index, :count] = fractions
            padded_compositions[state_index, :count] = compositions
            phase_counts[state_index] = count
            gibbs_reduction[state_index] = torch.clamp_min(reduction, 0.0)
            fugacity_residual[state_index] = equilibrium_residual
            material_balance_residual[state_index] = balance_residual
            converged[state_index] = bool(
                (equilibrium_residual <= resolved_options.fugacity_tolerance)
                & (balance_residual <= resolved_options.material_balance_tolerance)
            )
            installed.add(state_index)
        return installed

    fallback_replacement_indices = install_replacements(replacements)
    audited_indices: set[int] = set()
    audited_seed_indices: dict[int, int | None] = {}
    audit_replacements = 0
    if len(grid_shape) == 2:
        n_rows, n_columns = grid_shape
        while True:
            bracketed_indices = set(
                _bracketed_lower_phase_indices(
                    phase_counts,
                    n_rows,
                    n_columns,
                )
            )
            boundary_indices = set(
                _three_phase_boundary_indices(
                    phase_counts,
                    n_rows,
                    n_columns,
                )
            )
            proposed_indices = bracketed_indices | boundary_indices
            proposed_seed_indices = _continuation_seed_indices(
                phase_counts,
                sorted(proposed_indices),
                n_rows,
                n_columns,
            )
            audit_indices = sorted(
                index
                for index in proposed_indices
                if index not in audited_indices
                or (
                    index in boundary_indices
                    and proposed_seed_indices.get(index) != audited_seed_indices.get(index)
                )
            )
            if not audit_indices:
                break
            audited_indices.update(audit_indices)
            for index in audit_indices:
                audited_seed_indices[index] = proposed_seed_indices.get(index)
            audit_seed_logits = _continuation_seed_logits(
                phase_counts,
                padded_fractions,
                padded_compositions,
                audit_indices,
                n_rows,
                n_columns,
            )
            continuation_results = _continuation_grid_states(
                model,
                temperatures,
                pressures,
                feeds,
                one_phase_gibbs,
                resolved_options,
                audit_seed_logits,
            )
            continuation_replacements = install_replacements(continuation_results)
            unresolved_audit_indices = [
                index for index in audit_indices if index not in continuation_replacements
            ]
            audit_results = _gibbs_fallback_grid_states(
                model,
                temperatures,
                pressures,
                feeds,
                unresolved_audit_indices,
                one_phase_gibbs,
                one_phase_gibbs - gibbs_reduction,
                converged,
                resolved_options,
                binary_invariants,
                audit_seed_logits,
            )
            fallback_audit_replacements = install_replacements(audit_results)
            audit_replacements += len(continuation_replacements | fallback_audit_replacements)

    refinement_seconds = time.perf_counter() - refinement_started
    return GridEquilibrium(
        temperatures,
        pressures,
        feeds,
        grid_shape,
        padded_fractions,
        padded_compositions,
        phase_counts,
        gibbs_reduction,
        fugacity_residual,
        material_balance_residual,
        converged,
        time.perf_counter() - started,
        batched_search_seconds,
        refinement_seconds,
        len(difficult_indices),
        len(audited_indices),
        len(fallback_replacement_indices),
        audit_replacements,
    )


def refine_flash_grid_phase_boundaries(
    model: StateModel,
    temperature_axis: Tensor,
    pressure_axis: Tensor,
    composition: Tensor,
    region_codes: Tensor,
    converged: Tensor,
    *,
    identification_method: PhaseIdentificationCriterion = ("pedersen-volume-to-covolume"),
    region_labels: tuple[str, ...] = ("LV", "LL", "three-phase"),
    refinement_iterations: int = 8,
    flash_options: GridFlashOptions | None = None,
) -> PhaseRegionBoundarySet:
    """Refine classified phase-region boundaries by batched edge bisection.

    Parameters
    ----------
    model
        Homogeneous-state model used for both the supplied grid and all
        refinement flashes.
    temperature_axis, pressure_axis
        Strictly increasing one-dimensional grid coordinates in K and Pa.
    composition
        Fixed overall mole-fraction vector for the complete grid.
    region_codes
        Two-dimensional integer classification with shape
        ``(pressure_points, temperature_points)``. Values index
        :data:`GRID_PHASE_REGION_LABELS`.
    converged
        Boolean grid with the same shape. Edges touching a failed coarse state
        are excluded rather than relabeled.
    identification_method
        One physical phase-identification criterion applied to every
        refinement flash. It must match the criterion used to construct
        ``region_codes``.
    region_labels
        Region labels to connect into curves. The default returns vapor-liquid,
        liquid-liquid, and identity-neutral three-phase boundaries.
    refinement_iterations
        Batched bisection passes per unique crossing edge. Eight passes reduce
        each coarse coordinate interval by a factor of 256.
    flash_options
        Optional :class:`GridFlashOptions` used for midpoint states. ``None``
        uses the package defaults.

    Returns
    -------
    PhaseRegionBoundarySet
        Connected curves and explicit refinement diagnostics.

    Raises
    ------
    ValueError
        If axes, grid arrays, composition, labels, or numerical controls are
        invalid.

    Notes
    -----
    A coarse grid remains responsible for global topology. This operation
    spends additional equilibrium solves only on edges whose endpoint region
    codes differ, then connects the refined crossings with a marching-squares
    graph. It removes half-cell contour quantization without pretending that
    interpolation alone solves the phase-equilibrium equations.

    Classification and graph connectivity are discrete and intentionally
    non-differentiable. Midpoint flashes retain the convergence, fugacity, and
    material-balance gates of :func:`flash_grid`. A failed midpoint leaves its
    edge bracket unchanged for that pass; it is counted rather than silently
    used as a phase classification.
    """
    if (
        temperature_axis.ndim != 1
        or pressure_axis.ndim != 1
        or temperature_axis.numel() < 2
        or pressure_axis.numel() < 2
    ):
        raise ValueError("phase-boundary axes must be one-dimensional with at least two points")
    if (
        not temperature_axis.is_floating_point()
        or not pressure_axis.is_floating_point()
        or temperature_axis.dtype != pressure_axis.dtype
        or temperature_axis.device != pressure_axis.device
        or not bool(
            torch.isfinite(temperature_axis).all()
            & torch.isfinite(pressure_axis).all()
            & (temperature_axis > 0.0).all()
            & (pressure_axis > 0.0).all()
            & (torch.diff(temperature_axis) > 0.0).all()
            & (torch.diff(pressure_axis) > 0.0).all()
        )
    ):
        raise ValueError("phase-boundary axes must be matched, finite, positive, and increasing")
    expected_shape = (pressure_axis.numel(), temperature_axis.numel())
    if region_codes.shape != expected_shape or converged.shape != expected_shape:
        raise ValueError("phase-boundary classifications must match the pressure-temperature grid")
    if converged.dtype != torch.bool or region_codes.dtype == torch.bool:
        raise ValueError("phase-boundary convergence and region-code dtypes are invalid")
    composition = composition.to(
        dtype=temperature_axis.dtype,
        device=temperature_axis.device,
    )
    if (
        composition.ndim != 1
        or composition.numel() < 2
        or not bool(
            torch.isfinite(composition).all()
            & (composition > 0.0).all()
            & torch.isclose(
                composition.sum(),
                composition.new_tensor(1.0),
                rtol=1.0e-8,
                atol=1.0e-10,
            )
        )
    ):
        raise ValueError("phase-boundary composition must be one finite normalized vector")
    if refinement_iterations < 1:
        raise ValueError("phase-boundary refinement iterations must be positive")
    if (
        not region_labels
        or len(set(region_labels)) != len(region_labels)
        or any(label not in GRID_PHASE_REGION_LABELS for label in region_labels)
    ):
        raise ValueError("phase-boundary region labels must be unique known labels")
    if identification_method not in DEFAULT_GRID_PHASE_IDENTIFICATION_METHODS:
        raise ValueError("unknown phase-boundary identification method")

    codes = region_codes.detach().to(device=temperature_axis.device)
    valid = converged.detach().to(device=temperature_axis.device)
    crossing_nodes: dict[
        tuple[int, int, int],
        tuple[Tensor, Tensor, Tensor, Tensor, int],
    ] = {}
    pressure_points, temperature_points = expected_shape
    for pressure_index in range(pressure_points):
        for temperature_index in range(temperature_points - 1):
            if bool(
                valid[pressure_index, temperature_index]
                & valid[pressure_index, temperature_index + 1]
                & (
                    codes[pressure_index, temperature_index]
                    != codes[pressure_index, temperature_index + 1]
                )
            ):
                crossing_nodes[(0, pressure_index, temperature_index)] = (
                    temperature_axis[temperature_index],
                    pressure_axis[pressure_index],
                    temperature_axis[temperature_index + 1],
                    pressure_axis[pressure_index],
                    int(codes[pressure_index, temperature_index]),
                )
    for pressure_index in range(pressure_points - 1):
        for temperature_index in range(temperature_points):
            if bool(
                valid[pressure_index, temperature_index]
                & valid[pressure_index + 1, temperature_index]
                & (
                    codes[pressure_index, temperature_index]
                    != codes[pressure_index + 1, temperature_index]
                )
            ):
                crossing_nodes[(1, pressure_index, temperature_index)] = (
                    temperature_axis[temperature_index],
                    pressure_axis[pressure_index],
                    temperature_axis[temperature_index],
                    pressure_axis[pressure_index + 1],
                    int(codes[pressure_index, temperature_index]),
                )

    node_keys = tuple(crossing_nodes)
    if not node_keys:
        return PhaseRegionBoundarySet((), 0, 0, 0, 0, 0.0, 0.0)
    lower_temperature = torch.stack(tuple(crossing_nodes[key][0] for key in node_keys))
    lower_pressure = torch.stack(tuple(crossing_nodes[key][1] for key in node_keys))
    upper_temperature = torch.stack(tuple(crossing_nodes[key][2] for key in node_keys))
    upper_pressure = torch.stack(tuple(crossing_nodes[key][3] for key in node_keys))
    lower_code = torch.tensor(
        tuple(crossing_nodes[key][4] for key in node_keys),
        dtype=codes.dtype,
        device=codes.device,
    )
    failed_midpoints = 0
    for _ in range(refinement_iterations):
        midpoint_temperature = 0.5 * (lower_temperature + upper_temperature)
        midpoint_pressure = 0.5 * (lower_pressure + upper_pressure)
        midpoint_equilibrium = flash_grid(
            model,
            ChemicalState(
                midpoint_temperature,
                midpoint_pressure,
                composition,
            ),
            options=flash_options,
        )
        midpoint_identification = identify_grid_phases(
            model,
            midpoint_equilibrium,
            methods=(identification_method,),
        )
        midpoint_code = midpoint_identification.region_codes[0].reshape(-1)
        midpoint_converged = midpoint_equilibrium.converged.reshape(-1)
        failed_midpoints += int((~midpoint_converged).sum())
        same_as_lower = midpoint_converged & (midpoint_code == lower_code)
        different_from_lower = midpoint_converged & ~same_as_lower
        lower_temperature = torch.where(
            same_as_lower,
            midpoint_temperature,
            lower_temperature,
        )
        lower_pressure = torch.where(
            same_as_lower,
            midpoint_pressure,
            lower_pressure,
        )
        upper_temperature = torch.where(
            different_from_lower,
            midpoint_temperature,
            upper_temperature,
        )
        upper_pressure = torch.where(
            different_from_lower,
            midpoint_pressure,
            upper_pressure,
        )

    node_points = {
        key: (
            0.5 * (lower_temperature[index] + upper_temperature[index]),
            0.5 * (lower_pressure[index] + upper_pressure[index]),
        )
        for index, key in enumerate(node_keys)
    }
    target_codes = tuple(GRID_PHASE_REGION_LABELS.index(label) for label in region_labels)
    connections: dict[int, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
        target_code: [] for target_code in target_codes
    }
    ambiguous_cells = 0
    for pressure_index in range(pressure_points - 1):
        for temperature_index in range(temperature_points - 1):
            cell_valid = valid[
                pressure_index : pressure_index + 2,
                temperature_index : temperature_index + 2,
            ]
            if not bool(cell_valid.all()):
                continue
            corner_codes = (
                int(codes[pressure_index, temperature_index]),
                int(codes[pressure_index, temperature_index + 1]),
                int(codes[pressure_index + 1, temperature_index + 1]),
                int(codes[pressure_index + 1, temperature_index]),
            )
            edge_nodes = (
                (0, pressure_index, temperature_index),
                (1, pressure_index, temperature_index + 1),
                (0, pressure_index + 1, temperature_index),
                (1, pressure_index, temperature_index),
            )
            for target_code in target_codes:
                target_corners = tuple(code == target_code for code in corner_codes)
                crossings = [
                    edge_nodes[edge_index]
                    for edge_index, (first, second) in enumerate(
                        (
                            (target_corners[0], target_corners[1]),
                            (target_corners[1], target_corners[2]),
                            (target_corners[3], target_corners[2]),
                            (target_corners[0], target_corners[3]),
                        )
                    )
                    if first != second and edge_nodes[edge_index] in node_points
                ]
                if len(crossings) == 2:
                    connections[target_code].append((crossings[0], crossings[1]))
                elif len(crossings) == 4:
                    ambiguous_cells += 1
                    if target_corners[0]:
                        connections[target_code].extend(
                            ((crossings[0], crossings[3]), (crossings[1], crossings[2]))
                        )
                    else:
                        connections[target_code].extend(
                            ((crossings[0], crossings[1]), (crossings[2], crossings[3]))
                        )

    curves = []
    for target_code, target_connections in connections.items():
        adjacency: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
        for first, second in target_connections:
            adjacency.setdefault(first, []).append(second)
            adjacency.setdefault(second, []).append(first)
        unused_edges = {frozenset((first, second)) for first, second in target_connections}
        starts = sorted(
            adjacency,
            key=lambda node: (len(adjacency[node]) == 2, node),
        )
        for start in starts:
            while any(
                frozenset((start, neighbor)) in unused_edges for neighbor in adjacency[start]
            ):
                path = [start]
                previous: tuple[int, int, int] | None = None
                current = start
                closed = False
                while True:
                    candidates = [
                        neighbor
                        for neighbor in adjacency[current]
                        if neighbor != previous and frozenset((current, neighbor)) in unused_edges
                    ]
                    if not candidates:
                        break
                    following = candidates[0]
                    unused_edges.remove(frozenset((current, following)))
                    previous, current = current, following
                    if current == start:
                        closed = True
                        path.append(current)
                        break
                    path.append(current)
                if len(path) < 2:
                    continue
                curves.append(
                    PhaseRegionBoundaryCurve(
                        target_code,
                        torch.stack(tuple(node_points[node][0] for node in path)),
                        torch.stack(tuple(node_points[node][1] for node in path)),
                        closed,
                    )
                )

    return PhaseRegionBoundarySet(
        tuple(curves),
        len(node_keys),
        len(node_keys) * refinement_iterations,
        failed_midpoints,
        ambiguous_cells,
        float(torch.max(torch.abs(upper_temperature - lower_temperature))),
        float(torch.max(torch.abs(upper_pressure - lower_pressure))),
    )
