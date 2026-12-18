"""Safeguarded Rachford-Rice solvers.

The bounds span the interval between the nearest denominator singularities,
so the solver also supports the mathematically useful negative flash.

References
----------
H. H. Rachford and J. D. Rice (1952), doi:10.2118/952327-G.
C. F. Leibovici and J. Neoschil (1992),
doi:10.1016/0378-3812(92)85069-K.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from torch_flash.types import RachfordRiceResult, normalize_composition


def _validate_inputs(
    composition: Tensor, k_values: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    z = normalize_composition(composition)
    if z.shape != k_values.shape:
        raise ValueError("composition and K values must have the same shape")
    if not torch.is_floating_point(k_values):
        k_values = k_values.to(z.dtype)
    if not bool((torch.isfinite(k_values) & (k_values > 0.0)).all()):
        raise ValueError("K values must be finite and strictly positive")
    kmin = k_values.amin(dim=-1)
    kmax = k_values.amax(dim=-1)
    if bool(((kmin >= 1.0) | (kmax <= 1.0)).any()):
        raise ValueError("a finite Rachford-Rice root requires Kmin < 1 < Kmax")
    return z, k_values, kmin, kmax


def _iterate(
    z: Tensor,
    km1: Tensor,
    kmin: Tensor,
    kmax: Tensor,
    tol: float,
    max_iterations: int,
    *,
    frozen: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, int]:
    """Return the last evaluated fraction, its terms and the stopping diagnostics."""
    lower = 1.0 / (1.0 - kmax)
    upper = 1.0 / (1.0 - kmin)
    vapor = 0.5 * (lower + upper)
    if z.shape[-1] == 2:
        # Rachford and Rice (1952), Eq. (6), after clearing both denominators:
        # V = z1/(1 - K2) + z2/(1 - K1), with z1 + z2 = 1.
        # A trace component can round the estimate onto a pole. Keep the
        # midpoint in that case so Newton still starts inside the bracket.
        binary_fraction = -(z.flip(-1) / km1).sum(dim=-1)
        interior = (binary_fraction > lower) & (binary_fraction < upper)
        vapor = torch.where(interior, binary_fraction, vapor)

    def evaluate(fraction: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        # Rachford and Rice (1952), Eq. (6), with V denoted by fraction.
        denominator = 1.0 + fraction[..., None] * km1
        terms = km1 / denominator
        residual = torch.sum(z * terms, dim=-1)
        finished = residual.abs() <= tol
        if frozen is not None:
            finished = finished | frozen
        return denominator, terms, residual, finished

    denominator, terms, residual, converged = evaluate(vapor)
    for _iterations in range(1, max_iterations + 1):
        if bool(converged.all()):
            break

        derivative = -torch.sum(z * terms.square(), dim=-1)
        if frozen is not None:
            # A singular row may already be done while its neighbors iterate.
            # Avoid 0/0 in the unused Newton step and its derivative.
            derivative = derivative.masked_fill(converged, -1.0)
        lower = torch.where(residual > 0.0, vapor, lower)
        upper = torch.where(residual < 0.0, vapor, upper)
        newton = vapor - residual / derivative
        midpoint = 0.5 * (lower + upper)
        admissible = torch.isfinite(newton) & (newton > lower) & (newton < upper)
        candidate = torch.where(admissible, newton, midpoint)
        vapor = torch.where(converged, vapor, candidate)

        # Recheck the returned fraction even after the final allowed update.
        denominator, terms, residual, converged = evaluate(vapor)

    return vapor, denominator, terms, residual, converged, _iterations


def _sensitivities(z: Tensor, km1: Tensor, vapor: Tensor) -> tuple[Tensor, Tensor]:
    """Differentiate a simple root with respect to normalized feed and K."""
    # Rachford and Rice (1952), Eq. (6). Write F = sum(z_i t_i),
    # t_i = (K_i - 1)/D_i. Then -F_V = sum(z_i t_i²), F_zi = t_i
    # and F_Ki = z_i/D_i². At a root, dV = -dF|V / F_V.
    denominator = 1.0 + vapor[..., None] * km1
    terms = km1 / denominator
    slope = (z * terms.square()).sum(dim=-1, keepdim=True)
    return terms / slope, (z / denominator.square()) / slope


class _ImplicitVapor(torch.autograd.Function):
    """Attach derivatives to the converged fraction outside the Newton search."""

    generate_vmap_rule = True

    @staticmethod
    def forward(z: Tensor, km1: Tensor, vapor: Tensor) -> Tensor:
        return vapor.clone()

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Tensor, ...], output: Tensor) -> None:
        # Saving the output retains the root dependence for second derivatives.
        z, km1, _ = inputs
        ctx.save_for_backward(z, km1, output)
        ctx.save_for_forward(z, km1, output)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, Tensor, None]:
        dz, dk = _sensitivities(*ctx.saved_tensors)
        return grad[..., None] * dz, grad[..., None] * dk, None

    @staticmethod
    def jvp(ctx: Any, feed: Tensor, ratios: Tensor, unused: Tensor) -> Tensor:
        dz, dk = _sensitivities(*ctx.saved_tensors)
        return (dz * feed + dk * ratios).sum(dim=-1)


def rachford_rice(
    composition: Tensor,
    k_values: Tensor,
    *,
    tolerance: float | None = None,
    max_iterations: int = 100,
) -> RachfordRiceResult:
    """Solve the two-phase material balance with safeguarded Newton steps.

    Parameters
    ----------
    composition
        Overall mole fractions with shape ``(..., ncomponents)``. Leading
        dimensions are independent states and are normalized internally.
    k_values
        Positive vapor-to-liquid equilibrium ratios with the same shape,
        dtype, and device as ``composition``.
    tolerance
        Absolute residual tolerance. The default is eight machine epsilons for
        the input dtype.
    max_iterations
        Maximum safeguarded Newton iterations.

    Returns
    -------
    RachfordRiceResult
        Vapor and liquid fractions, phase compositions, iteration count,
        per-state convergence flags, and the final material-balance residual.

    Raises
    ------
    ValueError
        If the iteration budget is nonpositive, shapes differ, K values are
        nonpositive or nonfinite, or a state lacks a finite root between
        the nearest denominator singularities.

    Notes
    -----
    For binary feeds, clearing the denominators in Rachford and Rice
    (1952), Eq. (6), doi:10.2118/952327-G, gives a linear equation in
    the vapor fraction. Its solution initializes the same safeguarded
    iteration and must meet the same residual tolerance as a larger feed.

    Leading dimensions are independent states on the input device. For
    three or more components, simple converged roots use implicit derivatives
    of Eq. (6). Unresolved or singular rows retain derivatives of the executed
    iterations. Fractions outside ``[0, 1]`` represent a negative flash.
    Phase stability is a separate calculation.
    """
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")
    z, k, kmin, kmax = _validate_inputs(composition, k_values)
    eps = torch.finfo(z.dtype).eps
    tol = 8.0 * eps if tolerance is None else tolerance
    km1 = k - 1.0
    # The binary solution is already explicit. Reverse and forward AD both
    # need the converged-root rule for larger feeds, even at an exact midpoint.
    implicit = z.shape[-1] > 2 and (
        (torch.is_grad_enabled() and (z.requires_grad or km1.requires_grad))
        or torch.autograd.forward_ad.unpack_dual(z).tangent is not None
        or torch.autograd.forward_ad.unpack_dual(km1).tangent is not None
    )
    if implicit:
        vapor, _, terms, _, converged, _iterations = _iterate(
            z.detach(), km1.detach(), kmin.detach(), kmax.detach(), tol, max_iterations
        )
        slope = (z.detach() * terms.square()).sum(dim=-1)
        simple = converged & torch.isfinite(slope) & (slope > 0)
        if bool(simple.all()):
            vapor = _ImplicitVapor.apply(z, km1, vapor)
        else:
            # Replay the actual updates of singular or unresolved rows while
            # freezing simple roots. Keep the original shape and strides since
            # compacting a strided batch can change the summation order.
            traced, *_ = _iterate(z, km1, kmin, kmax, tol, max_iterations, frozen=simple)
            if bool(simple.any()):
                roots = _ImplicitVapor.apply(z[simple], km1[simple], vapor[simple])
                traced = traced.index_put((simple,), roots)
            vapor = traced
        denominator = 1.0 + vapor[..., None] * km1
        residual = torch.sum(z * (km1 / denominator), dim=-1)
    else:
        vapor, denominator, _, residual, converged, _iterations = _iterate(
            z, km1, kmin, kmax, tol, max_iterations
        )
    liquid_composition = z / denominator
    vapor_composition = k * liquid_composition
    liquid = 1.0 - vapor
    return RachfordRiceResult(
        vapor,
        liquid,
        liquid_composition,
        vapor_composition,
        _iterations,
        converged,
        residual,
    )


def rachford_rice_numpy(
    composition: NDArray[np.float64],
    k_values: NDArray[np.float64],
    *,
    tolerance: float = 1.0e-15,
    max_iterations: int = 100,
) -> tuple[int, NDArray[np.float64], NDArray[np.float64], float, float]:
    """NumPy compatibility wrapper matching the Whitson contest signature.

    Parameters
    ----------
    composition
        One-dimensional overall mole-fraction array.
    k_values
        One-dimensional positive vapor-to-liquid equilibrium ratios with the
        same length as ``composition``.
    tolerance
        Accepted for signature compatibility; the delegated double-double
        solver controls its internal stopping criterion.
    max_iterations
        Accepted for signature compatibility and not used by the delegated
        solver.

    Returns
    -------
    tuple
        ``(iterations, vapor_composition, liquid_composition,
        vapor_fraction, liquid_fraction)``. The compatibility iteration count
        is always one.

    Raises
    ------
    ValueError
        If inputs are not equally sized vectors or no finite root is bracketed.

    Notes
    -----
    This exact-compatibility path delegates to the MIT-licensed
    ``chemicals`` dependency. Its implementation applies double-double
    arithmetic to the transformed/bounded formulation of Leibovici and Neoschil,
    *Fluid Phase Equilibria* 74 (1992), 303-308,
    doi:10.1016/0378-3812(92)85069-K. The dependency notice is retained in
    ``THIRD_PARTY_NOTICES.md``.
    """
    from chemicals.rachford_rice import (
        Rachford_Rice_solution_Leibovici_Neoschil_dd,
    )

    z = np.asarray(composition, dtype=np.float64)
    k = np.asarray(k_values, dtype=np.float64)
    if z.ndim != 1 or z.shape != k.shape:
        raise ValueError("the NumPy wrapper accepts equally sized one-dimensional arrays")
    z = z / z.sum()
    if np.any(k <= 0.0) or np.min(k) >= 1.0 or np.max(k) <= 1.0:
        raise ValueError("a finite root requires positive K values with Kmin < 1 < Kmax")
    del tolerance, max_iterations
    liquid, vapor, x, y = Rachford_Rice_solution_Leibovici_Neoschil_dd(z.tolist(), k.tolist())
    return (
        1,
        np.asarray(y, dtype=np.float64),
        np.asarray(x, dtype=np.float64),
        float(vapor),
        float(liquid),
    )
