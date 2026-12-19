"""CPU binary cubic equilibria on a smooth branch, with implicit derivatives.

The numerical search uses double-precision scalars. Only its converged
equations enter the derivative, so the graph size is independent of the
number of starts, line searches and iterations. Unsupported and ambiguous
cases return to the full tensor solver.

Soave (1972), doi:10.1016/0009-2509(72)80096-4, Eqs. (4), (13), (15), (21).
Peng and Robinson (1976), doi:10.1021/i160057a011, Eqs. (4), (17)-(22).
Michelsen (1982), Part I, doi:10.1016/0378-3812(82)85001-2, Eqs. (11)-(13).
Michelsen (1982), Part II, doi:10.1016/0378-3812(82)85002-4, Eq. (5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from math import acos, cos, exp, log, log1p, sqrt
from typing import NamedTuple

from torch import Tensor

from torch_flash.eos.cubic import PR78, CubicConstants

from ._binary_split import _UnresolvedError as _UnresolvedError
from ._binary_split import binary_split
from ._binary_tpd import minimize_tpd

_PR_D1, _PR_D2 = PR78.delta1, PR78.delta2


class _Cubic(NamedTuple):
    """Immutable scalar coefficients shared by Python and the optional JIT."""

    delta1: float
    delta2: float
    omega_a: float
    omega_b: float
    low: tuple[float, float, float]
    high: tuple[float, float, float, float]
    switch: float


@lru_cache(maxsize=16)
def coefficients(constants: CubicConstants) -> _Cubic:
    """Use the model's actual constants, including any custom parameter set."""
    low = constants.alpha_low
    high, switch = constants.alpha_high, constants.alpha_switch
    if constants.alpha_kind != "pr78":
        high, switch = (*low, 0.0), math.inf
    if high is None or switch is None:
        raise _UnresolvedError
    return _Cubic(
        constants.delta1, constants.delta2, constants.omega_a, constants.omega_b, low, high, switch
    )


def _cube_root(value: float) -> float:
    return math.cbrt(value)


def _root(a: float, b: float, phase: str, d1: float, d2: float) -> float:
    """Select a mechanically admissible cubic root away from coalescence."""
    # Peng and Robinson (1976), Eq. (4), and Soave (1972), Eq. (4).
    # Clearing the denominators gives (Z-B-1)(Z+d1 B)(Z+d2 B) + A(Z-B) = 0.
    # (1+sqrt(2))*(1-sqrt(2)) is -1 exactly. Multiplying the rounded
    # factors can perturb the small liquid root near the phase boundary.
    if d1 == _PR_D1 and d2 == _PR_D2:
        u, w = 2.0, -1.0
    else:
        u, w = d1 + d2, d1 * d2
    c2 = (u - 1) * b - 1.0
    c1 = a - u * b + (w - u) * b * b
    c0 = -b * (a + w * b * (1.0 + b))
    offset = -c2 / 3.0
    p = c1 / 3.0 - offset * offset
    q = (offset * (c1 - 2.0 * offset * offset) + c0) / 2.0
    discriminant = q * q + p**3
    if abs(discriminant) <= 1e-14 * (q * q + abs(p) ** 3):
        raise _UnresolvedError
    if discriminant > 0:
        # Cardano. Compute the larger cube root and use uv = -p for the other.
        u = _cube_root(-q - math.copysign(sqrt(discriminant), q))
        z = offset + u - p / u
    else:
        radius = sqrt(-p)
        angle = acos(-q / radius**3) / 3.0
        vapor = offset + 2.0 * radius * cos(angle)
        liquid = offset + 2.0 * radius * cos(angle + 2.0 * math.pi / 3.0)
        if liquid <= b:
            raise _UnresolvedError
        if phase == "stable":
            # Eq. (19) summed over components gives the residual Gibbs energy.
            def gibbs(root: float) -> float:
                return (
                    root
                    - 1.0
                    - log(root - b)
                    - a * log((root + d1 * b) / (root + d2 * b)) / (b * (d1 - d2))
                )

            difference = gibbs(liquid) - gibbs(vapor)
            if abs(difference) < 1e-12:
                raise _UnresolvedError
            phase = "liquid" if difference < 0 else "vapor"
        z = liquid if phase == "liquid" else vapor
    # Remove cancellation in small liquid roots. Exclude a singular slope.
    slope = (3.0 * z + 2.0 * c2) * z + c1
    if slope <= 1e-10:
        raise _UnresolvedError
    z -= (((z + c2) * z + c1) * z + c0) / slope
    if not z > b * (1.0 + 1e-12):
        raise _UnresolvedError
    return z


@dataclass(frozen=True, slots=True)
class _Isotherm:
    """Dimensionless pure and unlike parameters at a fixed temperature and pressure."""

    a1: float
    a2: float
    a12: float
    b1: float
    b2: float
    k1: float
    k2: float
    slope1: float
    slope2: float
    excess: float
    cubic: _Cubic

    def phase(self, x: float, root: str) -> tuple[float, float, float]:
        """Return Z and both log fugacity coefficients for mole fractions (x, 1-x)."""
        # Peng and Robinson (1976), Eqs. (20)-(22).
        other = 1.0 - x
        row1 = self.a1 * x + self.a12 * other
        row2 = self.a12 * x + self.a2 * other
        a = x * row1 + other * row2
        # B = x B1 + (1-x) B2 + x (1-x) excess. Differentiate nB
        # with respect to each component amount to obtain partial covolumes.
        b = x * self.b1 + other * self.b2 + x * other * self.excess
        partial1 = self.b1 + other * other * self.excess
        partial2 = self.b2 + x * x * self.excess
        d1, d2 = self.cubic.delta1, self.cubic.delta2
        z = _root(a, b, root, d1, d2)
        # Peng and Robinson (1976), Eq. (19). Combine the two attraction
        # terms before multiplying by the logarithmic factor. Subtracting
        # them after adding the free-volume term loses precision in dense
        # liquids, especially when the molar Gibbs energy is near zero.
        attraction = log1p((d1 - d2) * b / (z + d2 * b)) / (b * (d1 - d2))
        free_volume = log(z - b)
        ratio1 = partial1 / b
        ratio2 = partial2 / b
        return (
            z,
            ratio1 * (z - 1.0) - free_volume - attraction * (2.0 * row1 - a * ratio1),
            ratio2 * (z - 1.0) - free_volume - attraction * (2.0 * row2 - a * ratio2),
        )

    def row(self, x: float, phase: tuple[float, float, float]) -> tuple[float, ...]:
        """Retain the converged quantities needed for properties and implicit AD."""
        z, first, second = phase
        d1, d2 = self.cubic.delta1, self.cubic.delta2
        b = x * self.b1 + (1 - x) * self.b2 + x * (1 - x) * self.excess
        # Differentiate Eqs. (17), (20), (22) at fixed x. slope_i is
        # T d ln(a_i)/dT. h^R/(RT) follows from -T d(g^R/RT)/dT at fixed P.
        departure = (
            x * x * self.a1 * (self.slope1 - 1.0)
            + (1 - x) ** 2 * self.a2 * (self.slope2 - 1.0)
            + x * (1 - x) * self.a12 * (self.slope1 + self.slope2 - 2.0)
        )
        enthalpy = z - 1.0 + departure * log1p((d1 - d2) * b / (z + d2 * b)) / (b * (d1 - d2))
        return x, z, first, second, b, enthalpy

    def trials(self, feed: float) -> tuple[float, ...]:
        """Use the same feed, Wilson and component-rich starts as the tensor solver."""
        vapor = feed * self.k1 / (feed * self.k1 + (1 - feed) * self.k2)
        liquid = feed * self.k2 / (feed * self.k2 + (1 - feed) * self.k1)
        return feed, vapor, liquid, 0.95 + 0.05 * feed, 0.05 * feed

    def split(self, feed: float, tolerance: float, limit: int) -> tuple[float, float, int]:
        return binary_split(self.phase, feed, self.k1, self.k2, tolerance, limit)


def _parameters(
    temperature: float,
    pressure: float,
    tc: Tensor,
    pc: Tensor,
    omega: Tensor,
    raw_kij: Tensor,
    raw_lij: Tensor,
    cubic: _Cubic,
) -> _Isotherm:
    """Hoist every composition-independent coefficient outside the iteration."""

    def pure(
        critical_t: float, critical_p: float, factor: float
    ) -> tuple[float, float, float, float]:
        # Peng and Robinson (1976), Eqs. (17)-(18). The high-omega branch
        # uses Robinson and Peng (1978), GPA RR-28, as in CubicEOS.
        # Soave (1972), Eqs. (13), (15), for SRK.
        coeff = cubic.low if factor <= cubic.switch else cubic.high
        kappa = sum(c * factor**i for i, c in enumerate(coeff))
        root_tr = sqrt(temperature / critical_t)
        alpha_root = 1.0 + kappa * (1.0 - root_tr)
        scale = critical_t / temperature
        a = cubic.omega_a * (pressure / critical_p) * (scale * alpha_root) ** 2
        b = cubic.omega_b * (pressure / critical_p) * scale
        wilson = critical_p / pressure * exp(5.373 * (1 + factor) * (1 - scale))
        return a, b, wilson, -kappa * root_tr / alpha_root

    first, second = zip(tc.tolist(), pc.tolist(), omega.tolist(), strict=True)
    a1, b1, k1, slope1 = pure(*first)
    a2, b2, k2, slope2 = pure(*second)
    interaction = raw_kij.tolist()
    k12 = 0.5 * (interaction[0][1] + interaction[1][0])
    excess = 0.0
    if raw_lij.numel():
        cross = raw_lij.tolist()
        excess = -0.5 * (b1 + b2) * (cross[0][1] + cross[1][0])
    return _Isotherm(
        a1, a2, sqrt(a1 * a2) * (1.0 - k12), b1, b2, k1, k2, slope1, slope2, excess, cubic
    )


def _negative_trial(eos: _Isotherm, feed: float, trial: float) -> float | None:
    """Test a Wilson start and its first substitution before a full multistart."""
    _, first, second = eos.phase(feed, "stable")
    h1, h2 = log(feed) + first, log1p(-feed) + second
    for attempt in range(2):
        _, first, second = eos.phase(trial, "stable")
        # Michelsen Part I, Eq. (11). Only a negative value proves instability.
        g = trial * (log(trial) + first - h1) + (1 - trial) * (log1p(-trial) + second - h2)
        if math.isfinite(g) and g < -1e-8:
            return g
        if attempt == 0:
            # Eq. (13) normalized to the binary simplex.
            trial = 1.0 / (1.0 + exp(h2 - second - h1 + first))
    return None


def _solve(
    temperature: Tensor,
    pressure: Tensor,
    composition: Tensor,
    tc: Tensor,
    pc: Tensor,
    omega: Tensor,
    interaction: Tensor,
    lij: Tensor,
    mode: str,
    tolerance: float,
    limit: int,
    cubic: _Cubic,
) -> tuple[Tensor, bool, int]:
    """Find the two stationary compositions, or the feed and a minimum-TPD trial."""
    feed, second = composition.tolist()
    # A binary coordinate reconstructs z2 as 1 - z1. For a trace component
    # cancellation can corrupt ln(z2) even when the mole balance is exact.
    if not 1e-10 < feed < 1 - 1e-10 or abs((1 - feed) - second) > 1e-12 * second:
        raise _UnresolvedError
    eos = _parameters(float(temperature), float(pressure), tc, pc, omega, interaction, lij, cubic)
    trials = eos.trials(feed)
    stability_only = mode == "stability"
    witness = _negative_trial(eos, feed, trials[1]) if mode in ("flash", "decision") else None
    if mode == "decision" and witness is not None:
        return temperature.new_tensor([[witness]]), False, 1
    if mode != "split" and witness is None:
        result = minimize_tpd(
            eos.phase,
            feed,
            trials,
            tolerance if stability_only else 1e-9,
            limit if stability_only else 40,
        )
        if result is None:
            raise _UnresolvedError
        minimum, trial, iterations = result
        if mode == "decision":
            return temperature.new_tensor([[minimum]]), False, iterations
        if stability_only or minimum >= -1e-8:
            rows = [eos.row(x, eos.phase(x, "stable")) for x in (feed, trial)]
            return temperature.new_tensor(rows), False, iterations
    x, y, iterations = eos.split(feed, tolerance, limit)
    liquid, vapor = eos.phase(x, "liquid"), eos.phase(y, "vapor")
    if (
        liquid[0] >= vapor[0]
        or abs(liquid[0] - eos.phase(x, "stable")[0]) > 1e-10
        or abs(vapor[0] - eos.phase(y, "stable")[0]) > 1e-10
    ):
        raise _UnresolvedError
    return temperature.new_tensor([eos.row(x, liquid), eos.row(y, vapor)]), True, iterations
