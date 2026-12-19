"""Reduced adjoints for the converged scalar cubic branches.

At fixed composition a phase has a single implicit unknown Z. Eliminate
it by implicit differentiation, then solve for the multipliers of the
remaining equilibrium conditions. Contract the parameter derivatives
only after this solve, so even trainable pairs need O(n²) storage.

The equations differentiated below are Peng and Robinson (1976),
doi:10.1021/i160057a011, Eqs. (4), (17)-(22), and Soave (1972),
doi:10.1016/0009-2509(72)80096-4, Eqs. (4), (13), (15), (21).
The equilibrium conditions follow Michelsen (1982), Part I,
doi:10.1016/0378-3812(82)85001-2, Eqs. (11)-(12), and Part II,
doi:10.1016/0378-3812(82)85002-4, Eq. (5).
"""

from __future__ import annotations

import torch
from torch import Tensor

from ._binary_cubic import _Cubic


def _symmetric(values: Tensor) -> Tensor:
    """Project onto symmetric pairs with zero diagonal, also its own adjoint."""
    symmetric = (values + values.mT) / 2
    return symmetric - torch.diag(symmetric.diagonal())


def _multipliers(
    split: bool,
    x: Tensor,
    amounts: Tensor,
    potential_dx: Tensor,
    grad_x: Tensor,
    grad_amounts: Tensor,
) -> tuple[Tensor, Tensor]:
    """Return weights of mu[1]-mu[0] and the gradient w.r.t. the normalized feed."""
    n = x.shape[1]
    if n == 2:
        # Binary rows store u alone. The direction in (u, 1-u) is (1, -1).
        du = potential_dx[:, :, 0] - potential_dx[:, :, 1]
        rhs = grad_x[:, 0] - grad_x[:, 1]
        if split:
            # The feed affects only the lever rule outside this solve.
            return torch.linalg.solve(torch.stack((du[0], -du[1])), rhs), x.new_zeros(2)
        # The first row is the feed. The trial satisfies d(TPD)/du = 0.
        difference = du[:, 0] - du[:, 1]
        matrix = torch.stack((x.new_tensor([1.0, 0.0]), difference * x.new_tensor([1.0, -1.0])), 1)
        feed, weight = torch.linalg.solve(matrix, rhs).unbind()
        return torch.stack((weight, -weight)), torch.stack((feed, torch.zeros_like(feed)))

    # Michelsen Part I, Eqs. (11)-(12). The common potential difference
    # is the TPD. Its cotangent fixes the sum of the multipliers.
    first, second = potential_dx.mT.unbind()
    ones = x.new_ones((n, 1))
    if not split:
        system = torch.cat(
            (torch.cat((-second, ones), 1), torch.cat((ones.T, x.new_zeros(1, 1)), 1))
        )
        rhs = torch.cat((grad_x[1], grad_amounts[1:]))
        weight = torch.linalg.solve(system, rhs)[:n]
        return weight, grad_x[0] - first @ weight

    # Michelsen Part II, Eq. (5). Columns correspond to equal potentials,
    # material balances and the two phase normalizations, respectively.
    identity = torch.eye(n, dtype=x.dtype, device=x.device)
    zeros = torch.zeros_like(ones)
    liquid = torch.cat((first, amounts[0] * identity, ones, zeros), 1)
    vapor = torch.cat((-second, amounts[1] * identity, zeros, ones), 1)
    balance = torch.cat((x.new_zeros(2, n), x, x.new_zeros(2, 2)), 1)
    rhs = torch.cat((grad_x.flatten(), grad_amounts))
    solution = torch.linalg.solve(torch.cat((liquid, vapor, balance)), rhs)
    return solution[:n], solution[n : 2 * n]


def equilibrium_adjoint(
    split: bool,
    eos: _Cubic,
    gradient: Tensor,
    solution: Tensor,
    temperature: Tensor,
    pressure: Tensor,
    composition: Tensor,
    tc: Tensor,
    pc: Tensor,
    omega: Tensor,
    interaction: Tensor,
    lij: Tensor,
) -> tuple[Tensor, ...]:
    """Contract a scalar loss gradient with the local implicit solution derivative."""
    n = composition.numel()
    if n == 2:
        u, z, _, b, _ = solution.split((1, 1, 2, 1, 1), 1)
        grad_u, grad_z, grad_phi, grad_b, grad_h = gradient.split((1, 1, 2, 1, 1), 1)
        x = torch.cat((u, 1 - u), 1)
        grad_x = torch.cat((grad_u, torch.zeros_like(grad_u)), 1)
        amounts = grad_amounts = composition.new_empty(0)
    else:
        x, _, z, b, _, amounts = solution.split((n, n, 1, 1, 1, 1), 1)
        grad_x, grad_phi, grad_z, grad_b, grad_h, grad_amounts = gradient.split(
            (n, n, 1, 1, 1, 1), 1
        )

    # Peng and Robinson, Eqs. (17)-(18), or Soave, Eqs. (13), (15).
    low, high = eos.low, eos.high
    kappa = torch.where(
        omega <= eos.switch,
        low[0] + omega * (low[1] + omega * low[2]),
        high[0] + omega * (high[1] + omega * (high[2] + omega * high[3])),
    )
    root_tr = torch.sqrt(temperature / tc)
    alpha_root = 1 + kappa * (1 - root_tr)
    slope = -kappa * root_tr / alpha_root
    scale = tc / temperature
    pure_a = eos.omega_a * (pressure / pc) * (scale * alpha_root).square()
    pure_b = eos.omega_b * (pressure / pc) * scale

    # Eqs. (20)-(22). Keep the unconstrained derivatives here. The
    # normalization constraints enter only in the multiplier system.
    geometric = torch.sqrt(torch.outer(pure_a, pure_a))
    matrix = geometric * (1 - _symmetric(interaction))
    rows = x @ matrix
    a = (x * rows).sum(1, keepdim=True)
    a_dx = 2 * rows
    b_dx = partial_b = pure_b
    if lij.numel():
        cross_b = -0.5 * (pure_b[:, None] + pure_b[None, :])
        pairs = _symmetric(lij)
        excess = cross_b * pairs
        excess_rows = x @ excess
        b_dx = pure_b + 2 * excess_rows
        partial_b = b_dx - (x * excess_rows).sum(1, keepdim=True)

    # Eq. (4). Implicit partials of the chosen root, holding B or A fixed.
    d1, d2 = eos.delta1, eos.delta2
    denominator = (z + d1 * b) * (z + d2 * b)
    free = z - b
    cubic_z = denominator + a + (free - 1) * (2 * z + (d1 + d2) * b)
    z_a = -free / cubic_z
    z_b = (denominator + a - (free - 1) * ((d1 + d2) * z + 2 * d1 * d2 * b)) / cubic_z

    # Eq. (19). Separate the effects of A and B from the explicit
    # dependence on the attraction rows and partial covolumes.
    attraction = torch.log1p((d1 - d2) * b / (z + d2 * b)) / (b * (d1 - d2))
    repulsion = (z - 1 + attraction * a) / b
    attraction_a = -z_a / denominator
    attraction_b = (z / denominator - attraction) / b - z_b / denominator
    repulsion_a = (z_a + attraction + a * attraction_a) / b
    repulsion_b = (z_b - repulsion + a * attraction_b) / b
    phi_a = partial_b * repulsion_a - z_a / free - a_dx * attraction_a
    phi_b = partial_b * repulsion_b + (1 - z_b) / free - a_dx * attraction_b
    phi_dx = (
        phi_a[:, :, None] * a_dx[:, None, :]
        + phi_b[:, :, None] * b_dx.unsqueeze(-2)
        - (2 * attraction)[:, :, None] * matrix
    )
    if lij.numel():
        phi_dx = phi_dx + (2 * repulsion)[:, :, None] * (excess - excess_rows[:, None, :])

    # The isobaric departure h/(RT) = Z-1 + attraction * departure.
    weighted_x = x * (slope - 1)
    departure = (weighted_x * rows).sum(1, keepdim=True)
    grad_a = (grad_z + grad_h) * z_a + grad_h * departure * attraction_a
    grad_b = grad_b + (grad_z + grad_h) * z_b + grad_h * departure * attraction_b
    grad_x = (
        grad_x
        + grad_a * a_dx
        + grad_b * b_dx
        + grad_h * attraction * (rows * (slope - 1) + weighted_x @ matrix)
        + (grad_phi[:, :, None] * phi_dx).sum(1)
    )
    weight, grad_feed = _multipliers(
        split,
        x,
        amounts.flatten(),
        phi_dx + torch.diag_embed(x.reciprocal()),
        grad_x,
        grad_amounts.flatten(),
    )

    # Now only fixed-composition partials remain. Contract before forming
    # pair gradients, avoiding one n-by-n matrix per residual equation.
    grad_phi = grad_phi + torch.stack((-weight, weight))
    grad_a = grad_a + (grad_phi * phi_a).sum(1, keepdim=True)
    grad_b = grad_b + (grad_phi * phi_b).sum(1, keepdim=True)
    grad_matrix = x.T @ (grad_a * x + attraction * (grad_h * weighted_x - 2 * grad_phi))
    grad_kij = _symmetric(-geometric * grad_matrix)
    grad_partial_b = grad_phi * repulsion
    grad_pure_b = (grad_b * x + grad_partial_b).sum(0)
    grad_lij = lij
    if lij.numel():
        grad_excess = x.T @ (
            2 * grad_partial_b + (grad_b - grad_partial_b.sum(1, keepdim=True)) * x
        )
        grad_lij = _symmetric(cross_b * grad_excess)
        grad_pure_b = grad_pure_b - 0.5 * ((grad_excess + grad_excess.T) * pairs).sum(1)

    # Chain through the logarithms of the two pure coefficients. T/Tc
    # and P/Pc enter only through ratios, with opposite log derivatives.
    grad_log_a = 0.5 * ((grad_matrix + grad_matrix.T) * matrix).sum(1)
    grad_log_b = pure_b * grad_pure_b
    grad_slope = (grad_h * attraction * x * rows).sum(0)
    grad_log_p = grad_log_a + grad_log_b
    grad_log_t = (slope - 2) * grad_log_a - grad_log_b + 0.5 * slope * (1 - slope) * grad_slope
    grad_kappa = (
        2 * grad_log_a * (1 - root_tr) / alpha_root - grad_slope * root_tr / alpha_root.square()
    )
    kappa_omega = torch.where(
        omega <= eos.switch,
        low[1] + 2 * low[2] * omega,
        high[1] + omega * (2 * high[2] + 3 * high[3] * omega),
    )
    return (
        grad_log_t.sum() / temperature,
        grad_log_p.sum() / pressure,
        grad_feed,
        -grad_log_t / tc,
        -grad_log_p / pc,
        grad_kappa * kappa_omega,
        grad_kij,
        grad_lij,
    )
