"""Branch-local derivatives shared by scalar and batched equilibrium solvers."""

from collections.abc import Callable

import torch
from torch import Tensor


def _tracked(*values: Tensor) -> bool:
    return any(
        (torch.is_grad_enabled() and value.requires_grad)
        or torch.autograd.forward_ad.unpack_dual(value).tangent is not None
        for value in values
    )


def _blocks(residual: Callable[[Tensor], Tensor], points: Tensor) -> tuple[Tensor, Tensor]:
    """Differentiate each independent row, without forming a (batch*n)² matrix."""

    def column_sums(current: Tensor) -> tuple[Tensor, Tensor]:
        value = residual(current)
        return value.reshape(-1, value.shape[-1]).sum(dim=0), value

    rows, value = torch.func.jacrev(column_sums, has_aux=True)(points)
    return rows.movedim(0, -2), value


def _attach_roots(
    residual: Callable[[Tensor], Tensor], points: Tensor, converged: Tensor, *, order: int = 2
) -> Tensor:
    """Recover local derivatives at simple roots, keeping all primals.

    For F(q, θ) = 0, J = F_q at the solution, the map q - J⁻¹ F has
    zero q-derivative there. One application recovers dq/dθ and the
    second recovers d²q/dθ², even with J held fixed. Recenter the residual
    to avoid changing numerical values, convergence flags or phase choices.
    """
    original = points
    points = points.detach()
    jacobian, value = _blocks(residual, points)
    matrix = jacobian.detach()
    # Singular roots do not have a unique implicit differential.
    factors, pivots, info = torch.linalg.lu_factor_ex(matrix)
    regular = converged & (info == 0) & torch.isfinite(matrix).all(dim=(-2, -1))
    all_regular = bool(regular.all())
    if not all_regular:
        safe = torch.where(
            regular[..., None, None],
            matrix,
            torch.eye(matrix.shape[-1], device=matrix.device, dtype=matrix.dtype),
        )
        factors, pivots = torch.linalg.lu_factor(safe)

    def increment(error: Tensor) -> Tensor:
        centered = torch.where(regular[..., None], error - error.detach(), 0.0)
        correction: Tensor = torch.linalg.lu_solve(factors, pivots, centered[..., None])
        return correction.squeeze(-1)

    result = points - increment(value)
    for _ in range(1, order):
        result = result - increment(residual(result))
    return result if all_regular else torch.where(regular[..., None], result, original)
