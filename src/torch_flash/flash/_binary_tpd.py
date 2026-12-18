"""Binary tangent-plane minimization with a scalar, stable-root EOS callback.

M. L. Michelsen, The isothermal flash problem. Part I. Stability (1982),
doi:10.1016/0378-3812(82)85001-2.
T. Matsoukas, CHE 524, Lecture Notes on Statistical Thermodynamics (2019),
https://bpb-us-e1.wpmucdn.com/sites.psu.edu/dist/6/53685/files/2019/09/che524-fa2019.pdf#page=32.
"""

from __future__ import annotations

from collections.abc import Callable
from math import exp, inf, isfinite, log, log1p, ulp


def minimize_tpd(
    phase: Callable[[float, str], tuple[float, float, float]],
    feed: float,
    trials: tuple[float, ...],
    tolerance: float,
    max_iterations: int,
) -> tuple[float, float, int] | None:
    """Find the lowest binary TPD minimum reached from the supplied mole fractions.

    The callback returns Z and both log fugacity coefficients at fixed T and P.
    The result gives the dimensionless minimum, its first mole fraction and
    the winning iteration count. Return None for tensor fallback if a start
    fails, the inputs are singular, or a minimum cannot be resolved.
    """
    if not 0.0 < feed < 1.0 or not trials or not 0.0 < tolerance < inf:
        return None
    # Michelsen (1982), Eq. (11), reference potentials h_i.
    _, feed_log_phi1, feed_log_phi2 = phase(feed, "stable")
    h1 = log(feed) + feed_log_phi1
    h2 = log1p(-feed) + feed_log_phi2
    if not (isfinite(h1) and isfinite(h2)):
        return None
    roundoff = 64.0 * ulp(1.0)

    def evaluate(x: float) -> tuple[float, float]:
        _, log_phi1, log_phi2 = phase(x, "stable")
        first = log(x) + log_phi1 - h1
        second = log1p(-x) + log_phi2 - h2
        # Michelsen (1982), Eqs. (11)-(12). Gibbs-Duhem at fixed T and P
        # (Matsoukas, Eq. 1.54) cancels x dμ1 + (1-x) dμ2 in dg/dx.
        return x * first + (1.0 - x) * second, first - second

    best = (inf, feed, 0)
    for x in trials:
        if not 0.0 < x < 1.0:
            return None
        q = log(x) - log1p(-x)
        value, slope = (0.0, 0.0) if x == feed else evaluate(x)
        previous_q, previous_slope = q, slope
        for iteration in range(1, max_iterations + 1):
            if not (isfinite(value) and isfinite(slope)):
                return None
            # Test dg/dx directly, stricter than |dg/dq| = x(1-x)|dg/dx|.
            if abs(slope) <= tolerance:
                # The feed is always stationary. Check both sides to reject
                # a maximum or an unresolved change of stable root.
                delta = 1.0e-5 * min(x, 1.0 - x)
                left = evaluate(x - delta)[1]
                right = evaluate(x + delta)[1]
                if left < 0.0 < right:
                    # Keep the original start when two searches recover
                    # the same minimum up to EOS roundoff.
                    if value < best[0] - roundoff or (value < best[0] and abs(x - best[1]) > delta):
                        best = (value, x, iteration)
                    break
                if not left > 0.0 > right:
                    return None
                # Leave an unstable stationary point in a descending direction.
                step = 0.1 if abs(right) > abs(left) else -0.1
            else:
                # Michelsen (1982), Eq. (19), in q = log(x/(1-x)).
                # Accelerate by a secant step only for positive curvature.
                step = -slope
                if (q - previous_q) * (slope - previous_slope) > 0.0:
                    step *= (q - previous_q) / (slope - previous_slope)
                step = max(-3.0, min(3.0, step))

            for _ in range(20):
                trial_q = q + step
                if abs(trial_q) > 35.0:
                    return None
                candidate = 1.0 / (1.0 + exp(-trial_q))
                trial_value, trial_slope = evaluate(candidate)
                # Near the solution changes in g can fall below roundoff.
                if trial_value <= value or (
                    trial_value <= value + roundoff and abs(trial_slope) < abs(slope)
                ):
                    break
                step *= 0.5
            else:
                return None
            previous_q, previous_slope = q, slope
            q, x, value, slope = trial_q, candidate, trial_value, trial_slope
        else:
            return None
    return best
