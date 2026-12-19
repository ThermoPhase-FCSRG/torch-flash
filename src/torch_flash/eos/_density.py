"""Batched outer density branches for tensor-only Helmholtz states."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from torch_flash.exceptions import ConvergenceError
from torch_flash.types import PhaseKind

if TYPE_CHECKING:
    from .multiparameter import MultiparameterEOS


def _critical_derivatives(
    model: MultiparameterEOS, delta: Tensor, tau: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """First three density derivatives of the nonanalytic terms, per fluid."""
    # Span and Wagner (1996), Eq. (6.5) and Table 32, doi:10.1063/1.555991.
    # Write Delta = theta² + B |y|^(2a), with y = delta - 1. Reuse
    # the powers across the three derivatives of the distance function.
    d = delta[..., None, None]
    y, offset = d - 1, tau[..., None, None] - 1
    r, s = model.pure_nonanalytic_beta.reciprocal(), 2 * model.pure_nonanalytic_a
    power = model.pure_nonanalytic_capital_a * y.abs().pow(r)
    tail = model.pure_nonanalytic_capital_b * y.abs().pow(s)
    theta = power - offset
    distance = theta.square() + tail
    # Linear padding at tau = 1 has zero distance and zero density
    # derivatives. Protect the ratios only, leaving the amplitude live.
    denominator = torch.where((distance == 0) & (model.pure_nonanalytic_b == 1), 1.0, distance)

    # The powers in the CO2 and water tables exceed three. At y = 0
    # their first three derivatives vanish. The critical point itself
    # (Delta = 0) does not define a regular root.
    inverse = torch.where(y == 0, 0.0, y.reciprocal())
    first_theta = r * power * inverse
    second_theta = (r - 1) * first_theta * inverse
    third_theta = (r - 2) * second_theta * inverse
    first_tail = s * tail * inverse
    second_tail = (s - 1) * first_tail * inverse
    third_tail = (s - 2) * second_tail * inverse
    first = (2 * theta * first_theta + first_tail) / denominator
    second = (2 * (first_theta.square() + theta * second_theta) + second_tail) / denominator
    third = (2 * (3 * first_theta * second_theta + theta * third_theta) + third_tail) / denominator

    # Each term is delta * u, where u = n Delta^b Psi. Use derivatives
    # of log|u| so the Gaussian factor and the fractional power occur once.
    b, c = model.pure_nonanalytic_b, model.pure_nonanalytic_capital_c
    psi = torch.exp(-c * y.square() - model.pure_nonanalytic_capital_d * offset.square())
    u = model.pure_nonanalytic_n * distance.pow(b) * psi
    log1 = b * first - 2 * c * y
    log2 = b * (second - first.square()) - 2 * c
    log3 = b * (third - first * (3 * second - 2 * first.square()))
    u1 = u * log1
    u2 = u * (log2 + log1.square())
    u3 = u * (log3 + log1 * (3 * log2 + log1.square()))
    return (u + d * u1).sum(-1), (2 * u1 + d * u2).sum(-1), (3 * u2 + d * u3).sum(-1)


def _differentiate(
    pressure: Callable[[Tensor], Tensor], delta: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Pressure and both density derivatives without cross-state Jacobians."""

    def total(d: Tensor) -> tuple[Tensor, Tensor]:
        value = pressure(d)
        return value.sum(), value

    def first(d: Tensor) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        slope, value = torch.func.grad(total, has_aux=True)(d)
        return slope.sum(), (value, slope)

    curvature, (value, slope) = torch.func.grad(first, has_aux=True)(delta)
    return value, slope, curvature


def _ends(mask: Tensor) -> Tensor:
    """First and last marked intervals in each row."""
    left = mask.int().argmax(1)
    right = mask.shape[1] - 1 - mask.flip(1).int().argmax(1)
    return torch.stack((left, right), dim=1)


def _pressure_roots(
    pressure: Callable[[Tensor], Tensor], target: Tensor, grid: Tensor, values: Tensor
) -> Tensor:
    """Refine the first and last upward crossings with safeguarded secant steps."""
    error = values - target
    index = _ends((error[:, :-1] <= 0) & (error[:, 1:] >= 0))
    left, right = grid.gather(1, index), grid.gather(1, index + 1)
    previous, current = left, right
    old, value = error.gather(1, index), error.gather(1, index + 1)
    tolerance = max(5e-14, 4 * torch.finfo(grid.dtype).eps) * target
    for step in range(12 + 80):
        middle = (left + right) / 2
        done = (value.abs() <= tolerance) | (middle == left) | (middle == right)
        if bool(done.all()):
            break
        candidate = middle
        if step < 12:
            secant = current - value * (current - previous) / (value - old)
            inside = (left <= secant) & (secant <= right) & (secant != current)
            candidate = torch.where(inside, secant, middle)
        previous, old = current, value
        current = torch.where(done, current, candidate)
        value = pressure(current) - target
        left = torch.where(value < 0, current, left)
        right = torch.where(value >= 0, current, right)
    return current


def _select(model: MultiparameterEOS, t: Tensor, p: Tensor, x: Tensor, phase: PhaseKind) -> Tensor:
    """Select roots at fixed T, P and composition, one state per row."""
    tr, scale = model._reducing_functions_normalized(x)
    target = p / (model.gas_constant * t * scale)
    tau = tr / t
    pure, departure, weights = model._residual_series(tau, x)

    def mixture(a: Tensor, b: Tensor) -> Tensor:
        return (x * a).sum(-1) + (weights * b).sum(-1)

    def gaob_pressure(d: Tensor) -> Tensor:
        return d.square() * (x * model._evaluate_gaob_delta(d, tau)).sum(-1)

    def pressure(d: Tensor) -> Tensor:
        # Kunz and Wagner (2012), Eq. (18), in units of rho_r R T.
        derivative = mixture(pure.evaluate(d, True), departure.evaluate(d, True))
        if model._has_nonanalytic_terms:
            derivative = derivative + (x * model._evaluate_nonanalytic_delta(d, tau)).sum(-1)
        q = d * (1 + d * derivative)
        return q + gaob_pressure(d) if model._has_gaob_terms else q

    def responses(d: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        # Eq. (18) and Table B2. Reduce over components before computing
        # the pressure slope and curvature on the shared grid.
        a, b, c = (
            mixture(i, j)
            for i, j in zip(
                pure.density_derivatives(d), departure.density_derivatives(d), strict=True
            )
        )
        if model._has_nonanalytic_terms:
            da, db, dc = ((x * v).sum(-1) for v in _critical_derivatives(model, d, tau))
            a, b, c = a + da, b + db, c + dc
        q = d * (1 + d * a)
        slope = 1 + d * (2 * a + d * b)
        bend = 2 * a + d * (4 * b + d * c)
        if model._has_gaob_terms:
            dq, ds, db = _differentiate(gaob_pressure, d)
            return q + dq, slope + ds, bend + db
        return q, slope, bend

    # Gernert, Jäger & Span (2014), Sec. 5, Eqs. (46)-(50). Search
    # from both endpoints toward the first maximum and last minimum.
    nodes = torch.arange(49, device=t.device, dtype=t.dtype) / 12
    # At delta=tau=1 the nonanalytic terms can have singular derivatives.
    # Move only the sampling node, never a candidate root.
    nodes[12] = torch.nextafter(nodes[12], nodes[13])
    upper = torch.where(pressure(torch.full_like(t, 3.0)) < target, 4.0, 3.0)
    grid = torch.minimum(nodes, upper)
    grid[:, :1] = torch.clamp_max(target * 1e-4, 1e-8)
    values, slope, curvature = responses(grid)

    # Subdivide a turning interval if its endpoint tangents can still
    # reach the target. Keep both ends when two spinodals lie in one
    # interval. Five refinements reduce its width by a factor of 16**5.
    for _ in range(5):
        left, right = slope[:, :-1], slope[:, 1:]
        width = grid.diff()
        hidden = (
            (curvature[:, :-1] < 0)
            & (curvature[:, 1:] > 0)
            & (left > 0)
            & (right > 0)
            & (torch.minimum(left, right) <= curvature.diff() * width)
        )
        turning = (left * right <= 0) | hidden
        indices = _ends(turning)
        # Search inward from each boundary. Once a crossing brackets
        # the target on the outer side, no finer grid is needed there.
        outer = torch.stack((indices[:, 0], indices[:, 1] + 1), dim=1)
        error = values.gather(1, outer) - target
        reach = slope.gather(1, outer) * width.gather(1, indices)
        gap = torch.stack((-error[:, 0], error[:, 1]), dim=1)
        unresolved = (gap > 0) & (gap <= reach) & turning.gather(1, indices)
        unresolved |= hidden.gather(1, indices)
        if not bool(unresolved.any()):
            break
        start = grid.gather(1, indices)
        end = torch.where(unresolved, grid.gather(1, indices + 1), start)
        fractions = torch.arange(1, 16, device=t.device, dtype=t.dtype) / 16
        extra = torch.lerp(start[..., None], end[..., None], fractions).flatten(1)
        more = responses(extra)
        grid, order = torch.cat((grid, extra), dim=1).sort(dim=1)
        values, slope, curvature = (
            torch.cat((field, extension), dim=1).gather(1, order)
            for field, extension in zip((values, slope, curvature), more, strict=True)
        )

    roots = _pressure_roots(pressure, target, grid, values)
    actual, stiffness, bending = responses(roots)
    valid = (actual - target).abs() <= max(1e-10, 32 * torch.finfo(t.dtype).eps) * target
    valid &= (values[:, -1:] >= target) & torch.isfinite(bending)
    valid &= (stiffness > 0) & torch.isfinite(stiffness) & (roots <= upper)
    rho = roots * scale
    if model.has_ideal_terms:
        cv = model.molar_heat_capacity_cv(t, rho, x)
        valid &= (cv > 0) & torch.isfinite(cv)

    # Eqs. (51)-(52). Check each interval all the way to its outer
    # endpoint. The signs at the pressure crossing alone are insufficient.
    increasing = (slope > 0) & torch.isfinite(slope)
    gas_side = grid <= roots[:, :1]
    dense_side = grid >= roots[:, 1:]
    vapor = (~gas_side | (increasing & (curvature < 0))).all(1) & (bending[:, 0] < 0)
    liquid = (~dense_side | (increasing & (curvature > 0))).all(1) & (bending[:, 1] > 0)
    # One crossing outside all loops is a unique homogeneous solution.
    unique = (roots[:, 0] == roots[:, 1]) & (
        (increasing | ~gas_side).all(1) | (increasing | ~dense_side).all(1)
    )
    valid &= torch.stack((vapor | unique, liquid | unique), dim=1)
    if not bool(valid.any(1).all()):
        raise ConvergenceError("no locally admissible outer multiparameter density root")

    volume = rho.reciprocal()
    choose_liquid: Tensor | bool
    if phase == "stable":
        z = target / roots
        gibbs = model.residual_helmholtz_rt(t, volume, x) + z - 1 - z.log()
        choose_liquid = gibbs[:, 1] < gibbs[:, 0]
    else:
        choose_liquid = phase == "liquid"
    dense = valid[:, 1] & (~valid[:, 0] | choose_liquid)
    return torch.where(dense, volume[:, 1], volume[:, 0])


@torch.inference_mode(False)
@torch.no_grad()
def outer_volumes(
    model: MultiparameterEOS, t: Tensor, p: Tensor, x: Tensor, phase: PhaseKind
) -> Tensor:
    """Keep branch selection off the tape and bound state-by-term workspaces."""
    shape = t.shape
    t, p, x = (a.clone() if a.is_inference() else a.detach() for a in (t, p, x))
    t, p = t.reshape(-1, 1), p.reshape(-1, 1)
    x = x.reshape(-1, 1, len(model.names))
    terms = max(model.pure_n.numel(), model.departure_n.numel(), 1)
    limit = (1 << 17) if t.is_cpu else (1 << 22)
    block = max(1, limit // (49 * terms))
    return torch.cat(
        [
            _select(model, temp, pressure, feed, phase)
            for temp, pressure, feed in zip(
                t.split(block), p.split(block), x.split(block), strict=True
            )
        ]
    ).reshape(shape)
