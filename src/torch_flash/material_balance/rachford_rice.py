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

from importlib import import_module
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from torch_flash.types import RachfordRiceResult, normalize_composition


def _load_native() -> Any:
    """Look for a compatible checkout or wheel kernel, ignoring older binaries."""
    for name in ("_torch_flash_cubic_v1", "_torch_flash_portable_v1._torch_flash_cubic_v1"):
        try:
            module = import_module(name)
        except ImportError:
            continue
        if hasattr(module, "rachford_rice"):
            return module
    return None


_native = _load_native()
_transforms_active = getattr(torch._C, "_are_functorch_transforms_active", lambda: True)


def _validate_inputs(
    composition: Tensor, k_values: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    z = normalize_composition(composition)
    if z.shape != k_values.shape:
        raise ValueError("composition and K values must have the same shape")
    if not torch.is_floating_point(k_values):
        k_values = k_values.to(z.dtype)
    kmin = k_values.amin(dim=-1)
    kmax = k_values.amax(dim=-1)
    # Both reductions propagate NaNs. Reuse the bracket to validate every K.
    if not bool((torch.isfinite(kmax) & (kmin > 0.0)).all()):
        raise ValueError("K values must be finite and strictly positive")
    if bool(((kmin >= 1.0) | (kmax <= 1.0)).any()):
        raise ValueError("a finite Rachford-Rice root requires Kmin < 1 < Kmax")
    return z, k_values, kmin, kmax


def _iterate(
    z: Tensor,
    k: Tensor,
    kmin: Tensor,
    kmax: Tensor,
    tol: float,
    max_iterations: int,
    *,
    frozen: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, int]:
    """Return the last evaluated fraction, its terms and the stopping diagnostics."""
    km1 = k - 1.0

    def evaluate(fraction: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        # Rachford and Rice (1952), Eq. (6), with V denoted by fraction.
        denominator = 1.0 + fraction[..., None] * km1
        terms = km1 / denominator
        residual = torch.sum(z * terms, dim=-1)
        finished = residual.abs() <= tol
        if frozen is not None:
            finished = finished | frozen
        return denominator, terms, residual, finished

    # Only the detached numerical search can cross the CPU boundary.
    # Recheck the root in the caller's reduction order before attaching AD.
    if (
        _native is not None
        and frozen is None
        and z.shape[-1] > 2
        and z.device.type == k.device.type == "cpu"
        and z.dtype == k.dtype == torch.float64
        and z.is_contiguous()
        and k.is_contiguous()
        and not torch.compiler.is_compiling()
        and not _transforms_active()
    ):
        result = _native.rachford_rice(
            z.numpy(force=True), k.numpy(force=True), tol, max_iterations
        )
        if result is not None:
            values, iterations = result
            vapor = torch.from_numpy(values)
            denominator, terms, residual, converged = evaluate(vapor)
            if bool(converged.all()):
                return vapor, denominator, terms, residual, converged, iterations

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
        # Strict comparisons already reject NaN and infinite candidates.
        admissible = (newton > lower) & (newton < upper)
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
    three or more components, a compiled kernel can perform the numerical
    search on contiguous float64 CPU data. PyTorch checks the final residual
    and computes implicit derivatives of Eq. (6) at simple converged roots.
    Unresolved or singular rows retain derivatives of the executed
    iterations. Fractions outside ``[0, 1]`` represent a negative flash.
    Phase stability is a separate calculation.
    """
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")
    z, k, kmin, kmax = _validate_inputs(composition, k_values)
    eps = torch.finfo(z.dtype).eps
    tol = 8.0 * eps if tolerance is None else tolerance
    # The binary solution is already explicit. Reverse and forward AD both
    # need the converged-root rule for larger feeds, even at an exact midpoint.
    implicit = z.shape[-1] > 2 and (
        (torch.is_grad_enabled() and (z.requires_grad or k.requires_grad))
        or torch.autograd.forward_ad.unpack_dual(z).tangent is not None
        or torch.autograd.forward_ad.unpack_dual(k).tangent is not None
    )
    if implicit:
        vapor, _, terms, _, converged, _iterations = _iterate(
            z.detach(), k.detach(), kmin.detach(), kmax.detach(), tol, max_iterations
        )
        km1 = k - 1.0
        slope = (z.detach() * terms.square()).sum(dim=-1)
        simple = converged & torch.isfinite(slope) & (slope > 0)
        if bool(simple.all()):
            vapor = _ImplicitVapor.apply(z, km1, vapor)
        else:
            # Replay the actual updates of singular or unresolved rows while
            # freezing simple roots. Keep the original shape and strides since
            # compacting a strided batch can change the summation order.
            traced, *_ = _iterate(z, k, kmin, kmax, tol, max_iterations, frozen=simple)
            if bool(simple.any()):
                roots = _ImplicitVapor.apply(z[simple], km1[simple], vapor[simple])
                traced = traced.index_put((simple,), roots)
            vapor = traced
        denominator = 1.0 + vapor[..., None] * km1
        residual = torch.sum(z * (km1 / denominator), dim=-1)
    else:
        vapor, denominator, _, residual, converged, _iterations = _iterate(
            z, k, kmin, kmax, tol, max_iterations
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
        Retained for compatibility. This interface uses fixed internal
        precision criteria.
    max_iterations
        Retained for compatibility. Use :func:`rachford_rice` to control
        the iteration budget and inspect convergence.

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
    The native CPU solver applies safeguarded Newton iterations to
    Rachford and Rice (1952), Eq. (6), doi:10.2118/952327-G. One compensated
    correction retains the low-order terms in the residual and the phase
    compositions. Both phase fractions are evaluated before rounding, so
    the smaller fraction need not equal one minus the rounded larger one.

    Without the kernel, or if a correction is unsafe near a pole, the solver
    uses double-double arithmetic in ``chemicals`` for the formulation of
    Leibovici and Neoschil (1992), doi:10.1016/0378-3812(92)85069-K.
    """
    z = np.asarray(composition, dtype=np.float64)
    k = np.asarray(k_values, dtype=np.float64)
    if z.ndim != 1 or z.shape != k.shape:
        raise ValueError("the NumPy wrapper accepts equally sized one-dimensional arrays")
    if not 0.0 < k.min() < 1.0 < k.max() < np.inf:
        raise ValueError("a finite root requires positive K values with Kmin < 1 < Kmax")
    z = z / z.sum()
    if _native is not None:
        split = _native.rachford_rice_numpy(z, k)
        if split is not None:
            iterations, vapor_y, liquid_x, beta_v, beta_l = split
            return iterations, vapor_y, liquid_x, beta_v, beta_l

    from chemicals.rachford_rice import Rachford_Rice_solution_Leibovici_Neoschil_dd

    liquid, vapor, x, y = Rachford_Rice_solution_Leibovici_Neoschil_dd(z.tolist(), k.tolist())
    return (
        1,
        np.asarray(y, dtype=np.float64),
        np.asarray(x, dtype=np.float64),
        float(vapor),
        float(liquid),
    )
