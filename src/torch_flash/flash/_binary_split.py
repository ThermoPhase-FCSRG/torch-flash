"""Binary phase split at fixed temperature and pressure."""

from collections.abc import Callable
from math import log, log1p


class _UnresolvedError(ArithmeticError):
    """The scalar solve needs the general solver's safeguards."""


def binary_split(
    phase: Callable[[float, str], tuple[float, float, float]],
    feed: float,
    k1: float,
    k2: float,
    tolerance: float,
    limit: int,
) -> tuple[float, float, int]:
    """Solve the two component fugacity equations in the two phase mole fractions."""
    # Rachford and Rice (1952), Eq. (6), doi:10.2118/952327-G.
    # For two components x1 + x2 = K1*x1 + K2*x2 = 1.
    x = (1.0 - k2) / (k1 - k2)
    y = k1 * x
    last_x = last_y = last_liquid = last_vapor = 0.0
    for iteration in range(1, limit + 1):
        if not (1e-10 < x < 1 - 1e-10 and 1e-10 < y < 1 - 1e-10 and abs(y - x) > 1e-6):
            raise _UnresolvedError
        _, lx1, lx2 = phase(x, "liquid")
        _, vy1, vy2 = phase(y, "vapor")
        # Michelsen (1982), Part II, Eq. (5), doi:10.1016/0378-3812(82)85002-4.
        f1 = log(x) + lx1 - log(y) - vy1
        f2 = log1p(-x) + lx2 - log1p(-y) - vy2
        if max(abs(f1), abs(f2)) <= min(1e-12, tolerance):
            beta = (feed - x) / (y - x)
            if not 0.0 < beta < 1.0:
                raise _UnresolvedError
            return x, y, iteration
        # Gibbs-Duhem (Matsoukas, 2019, Eq. 1.54, cited in _binary_tpd)
        # gives d(mu1,mu2)/dx = (1-x,-x) d(mu1-mu2)/dx.
        # Approximate only the search slopes by secants, starting at
        # their ideal-mixture values. AD uses the exact equilibrium equations.
        liquid = log(x) - log1p(-x) + lx1 - lx2
        vapor = log(y) - log1p(-y) + vy1 - vy2
        sx = 1.0 / (x * (1 - x))
        sy = 1.0 / (y * (1 - y))
        if iteration > 1:
            if abs(x - last_x) > 1e-12:
                sx = (liquid - last_liquid) / (x - last_x)
            if abs(y - last_y) > 1e-12:
                sy = (vapor - last_vapor) / (y - last_y)
        # Limit the inverse secant slope to ten times the ideal value.
        # A secant crossing the spinodal can otherwise reverse or
        # diverge even when both final phases are locally stable.
        sx = max(sx, 0.1 / (x * (1 - x)))
        sy = max(sy, 0.1 / (y * (1 - y)))
        last_x, last_y, last_liquid, last_vapor = x, y, liquid, vapor
        dx = -(y * f1 + (1 - y) * f2) / ((y - x) * sx)
        dy = -(x * f1 + (1 - x) * f2) / ((y - x) * sy)
        # Once the tie line brackets the feed, keep it bracketed. A
        # step past the feed can collapse onto the trivial x = y root.
        lower_x, upper_x, lower_y, upper_y = 0.0, 1.0, 0.0, 1.0
        if x < feed < y:
            upper_x = lower_y = feed
        elif y < feed < x:
            lower_x = upper_y = feed
        x += max(0.9 * (lower_x - x), min(dx, 0.9 * (upper_x - x)))
        y += max(0.9 * (lower_y - y), min(dy, 0.9 * (upper_y - y)))
    raise _UnresolvedError
