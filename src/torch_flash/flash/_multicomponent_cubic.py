"""Numerical search for a scalar multicomponent cubic equilibrium.

These functions operate on CPU float64 arrays inside the forward pass of a
custom autograd operation. Derivatives use the converged PyTorch equations
in _scalar_cubic, independently of the iteration history or optional JIT.
"""

from __future__ import annotations

from functools import lru_cache
from math import log, log1p
from os import environ
from typing import Any, NamedTuple

import numpy as np

from ._binary_cubic import _Cubic, _root, _UnresolvedError


class _Mixture(NamedTuple):
    matrix: np.ndarray
    pure_b: np.ndarray
    excess: np.ndarray
    d1: float
    d2: float


def _covolume(x: np.ndarray, mixture: _Mixture) -> tuple[float, np.ndarray]:
    """Return B and d(nB)/dn_i. Only nonlinear mixing needs the extra product."""
    b = x @ mixture.pure_b
    if not mixture.excess.size:
        return b, mixture.pure_b
    rows = mixture.excess @ x
    correction = x @ rows
    return b + correction, mixture.pure_b + 2 * rows - correction


def _phase(x: np.ndarray, mixture: _Mixture, root: str) -> tuple[float, np.ndarray]:
    """Return the compressibility factor and log fugacity coefficients."""
    # Peng and Robinson (1976), Eqs. (20)-(22). Reuse the attraction rows in Eq. (19).
    rows = mixture.matrix @ x
    a = x @ rows
    d1, d2 = mixture.d1, mixture.d2
    b, partial_b = _covolume(x, mixture)
    z = _root(a, b, root, d1, d2)
    attraction = log1p((d1 - d2) * b / (z + d2 * b)) / (b * (d1 - d2))
    repulsion = (z - 1 + attraction * a) / b
    return z, repulsion * partial_b - log(z - b) - 2 * attraction * rows


def _curvature(x: np.ndarray, z: float, mixture: _Mixture) -> np.ndarray:
    """Hessian of normalized TPD in the first n-1 fractions at fixed T and P."""
    # Differentiate Peng and Robinson (1976), Eq. (4), or Soave (1972), Eq. (4),
    # with D = (Z+d1 B)(Z+d2 B) along the composition simplex.
    rows = mixture.matrix @ x
    a = x @ rows
    d1, d2 = mixture.d1, mixture.d2
    b, partial_b = _covolume(x, mixture)
    denominator = (z + d1 * b) * (z + d2 * b)
    d_dz = 2 * z + (d1 + d2) * b
    d_db = (d1 + d2) * z + 2 * d1 * d2 * b
    slope = denominator + a + (z - b - 1) * d_dz
    dz = ((denominator + a - (z - b - 1) * d_db) * partial_b - 2 * (z - b) * rows) / slope
    # Eq. (19). The derivative of -ln(Z-B) is common to every species
    # and cancels in the differences of chemical potentials below.
    attraction = log1p((d1 - d2) * b / (z + d2 * b)) / (b * (d1 - d2))
    repulsion = (z - 1 + attraction * a) / b
    d_attraction = (z / denominator - attraction) * partial_b / b - dz / denominator
    d_repulsion = (dz + 2 * attraction * rows + a * d_attraction - repulsion * partial_b) / b
    gradient = np.diag(1 / x) - 2 * attraction * mixture.matrix
    if mixture.excess.size:
        # Projecting removes the common derivative of x.T @ excess @ x.
        gradient += 2 * repulsion * mixture.excess
    gradient += np.outer(partial_b, d_repulsion) - 2 * np.outer(rows, d_attraction)
    # Michelsen (1982), Part I, Eqs. (11)-(12). Project both indices onto
    # directions e_i - e_n so that the total mole fraction stays one.
    reduced: np.ndarray = gradient[:-1] - gradient[-1]
    hessian: np.ndarray = reduced[:, :-1] - reduced[:, -1:]
    return hessian


def _minimum(
    feed: np.ndarray,
    wilson: np.ndarray,
    mixture: _Mixture,
    tolerance: float,
    limit: int,
    decision_only: bool,
) -> tuple[float, np.ndarray, int]:
    """Minimize normalized TPD from all starts, or stop at a negative witness for flash."""
    feed_z, feed_phi = _phase(feed, mixture, "stable")
    reference = np.log(feed) + feed_phi
    # The feed itself is stationary by construction.
    best, trial, winning_iteration, best_z = 0.0, feed, 1, feed_z
    for start in range(feed.size + 2):
        if start == 0:
            x = feed * wilson
        elif start == 1:
            x = feed / wilson
        else:
            x = 0.05 * feed
            x[start - 2] += 0.95
        x /= x.sum()
        z, phi = _phase(x, mixture, "stable")
        difference = np.log(x) + phi - reference
        distance = x @ difference
        for iteration in range(1, limit + 1):
            # Michelsen (1982), Part I, Eq. (11). Any negative trial suffices
            # for instability, but the public minimum needs every start.
            if decision_only and distance < -1e-8:
                return distance, x, iteration
            slope = difference[:-1] - difference[-1]
            norm = np.max(np.abs(slope))
            if norm <= tolerance:
                if distance < best - 2e-14:
                    best, trial, winning_iteration, best_z = distance, x, iteration, z
                break
            # Eq. (13), normalized substitution. Near a stationary point
            # refine with the constrained Hessian, provided it gives descent.
            weights = np.exp(reference - phi)
            step = weights / weights.sum() - x
            if iteration >= 4 and norm < 0.2:
                correction = np.linalg.solve(_curvature(x, z, mixture), -slope)
                if correction @ slope < 0:
                    step[:-1] = correction
                    step[-1] = -correction.sum()
                else:
                    # Leave a saddle along the downhill substitution direction.
                    # Backtracking guards positivity and TPD descent.
                    step *= 8.0
            factor = 1.0
            for _ in range(20):
                candidate = x + factor * step
                if candidate.min() > 0:
                    candidate /= candidate.sum()
                    new_z, new_phi = _phase(candidate, mixture, "stable")
                    new_diff = np.log(candidate) + new_phi - reference
                    new_distance = candidate @ new_diff
                    if new_distance <= distance + 2e-14:
                        x, z, phi, difference, distance = (
                            candidate,
                            new_z,
                            new_phi,
                            new_diff,
                            new_distance,
                        )
                        break
                factor *= 0.5
            else:
                raise _UnresolvedError
        else:
            raise _UnresolvedError
    # Stationarity alone cannot rule out a saddle, including the feed.
    hessian = _curvature(trial, best_z, mixture)
    if np.linalg.eigvalsh(hessian)[0] <= 1e-10:
        raise _UnresolvedError
    return best, trial, winning_iteration


def _balance(
    feed: np.ndarray, k: np.ndarray, beta: float
) -> tuple[float, np.ndarray, np.ndarray, int]:
    """Safeguarded Newton step on the positive-composition interval."""
    # Rachford and Rice (1952), Eq. (6). Negative flashes can initialize
    # the iteration but only a physical fraction can be returned by _split.
    delta = k - 1.0
    if not delta.min() < 0 < delta.max():
        raise _UnresolvedError
    lower, upper = -1.0 / float(delta.max()), -1.0 / float(delta.min())
    for count in range(1, 61):
        ratio = delta / (1 + beta * delta)
        residual = feed @ ratio
        if abs(residual) <= 2e-14:
            x = feed / (1 + beta * delta)
            return beta, x, k * x, count
        if residual > 0:
            lower = beta
        else:
            upper = beta
        proposal = beta + float(residual / (feed @ (ratio * ratio)))
        beta = proposal if lower < proposal < upper else 0.5 * (lower + upper)
    raise _UnresolvedError


def _split(
    feed: np.ndarray,
    wilson: np.ndarray,
    mixture: _Mixture,
    tolerance: float,
    limit: int,
) -> tuple[float, np.ndarray, np.ndarray, int, int]:
    """Solve the log-fugacity equations with extrapolated substitution."""
    log_k = np.log(wilson)
    previous = np.zeros_like(feed)
    beta = 0.5
    for iteration in range(1, limit + 1):
        if log_k.min() >= 0 or log_k.max() <= 0:
            log_k -= feed @ log_k
        beta, x, y, count = _balance(feed, np.exp(log_k), min(1.0, max(0.0, beta)))
        zl, liquid = _phase(x, mixture, "liquid")
        zv, vapor = _phase(y, mixture, "vapor")
        # Michelsen (1982), Part II, Eq. (5) in logarithmic form.
        residual = liquid - vapor - log_k
        if np.max(np.abs(residual)) <= min(1e-12, tolerance):
            if not 0 < beta < 1 or not zl < zv or np.max(np.abs(x - y)) < 1e-7:
                raise _UnresolvedError
            if (
                abs(_phase(x, mixture, "stable")[0] - zl) > 1e-10
                or abs(_phase(y, mixture, "stable")[0] - zv) > 1e-10
            ):
                raise _UnresolvedError
            return beta, x, y, iteration, count
        # Fit a scalar contraction to consecutive updates. Extrapolate
        # only after an ordinary step and bound the inverse slope.
        factor = 1.0
        if iteration % 2 == 0 and previous @ previous > 0:
            rate = (residual @ previous) / (previous @ previous)
            if 0 < rate < 1:
                factor = min(8.0, 1.0 / (1.0 - rate))
        log_k += factor * residual
        previous = residual
    raise _UnresolvedError


def _row(
    x: np.ndarray,
    mixture: _Mixture,
    slope: np.ndarray,
    root: str,
    amount: float,
) -> np.ndarray:
    """Store x, ln(phi), Z, B, residual enthalpy / RT and fraction or TPD."""
    z, phi = _phase(x, mixture, root)
    d1, d2 = mixture.d1, mixture.d2
    b, _ = _covolume(x, mixture)
    # Isobaric temperature departure of Peng and Robinson (1976), Eq. (19).
    attraction = log1p((d1 - d2) * b / (z + d2 * b)) / (b * (d1 - d2))
    enthalpy = z - 1 + attraction * ((x * (slope - 1)) @ (mixture.matrix @ x))
    return np.concatenate((x, phi, np.array([z, b, enthalpy, amount])))


def _solve(
    temperature: float,
    pressure: float,
    feed: np.ndarray,
    tc: np.ndarray,
    pc: np.ndarray,
    omega: np.ndarray,
    interaction: np.ndarray,
    lij: np.ndarray,
    mode: str,
    tolerance: float,
    limit: int,
    cubic: _Cubic,
) -> tuple[np.ndarray, bool, int, int, float | None]:
    """Reuse the pure parameters and unlike attraction matrix throughout the solve."""
    if feed.min() <= 1e-12 or tolerance <= 0 or limit < 1:
        raise _UnresolvedError
    # Peng and Robinson (1976), Eqs. (17)-(18), with the PR78 high-omega
    # coefficients from Robinson and Peng (1978), GPA RR-28.
    # Soave (1972), Eqs. (13), (15), for SRK.
    lower, upper = cubic.low, cubic.high
    low = lower[0] + omega * (lower[1] + omega * lower[2])
    high = upper[0] + omega * (upper[1] + omega * (upper[2] + omega * upper[3]))
    kappa = np.where(omega <= cubic.switch, low, high)
    scale = tc / temperature
    root_tr = np.sqrt(temperature / tc)
    alpha_root = 1 + kappa * (1 - root_tr)
    pure_a = cubic.omega_a * (pressure / pc) * (scale * alpha_root) ** 2
    pure_b = cubic.omega_b * (pressure / pc) * scale
    slope = -kappa * root_tr / alpha_root
    matrix = np.sqrt(np.outer(pure_a, pure_a)) * (1 - 0.5 * (interaction + interaction.T))
    for i in range(feed.size):
        matrix[i, i] = pure_a[i]
    # The additive part of Bij = (Bi + Bj)(1-lij)/2 is already in pure_b.
    excess = lij
    if lij.size:
        excess = -0.25 * (pure_b[:, None] + pure_b[None, :]) * (lij + lij.T)
        for i in range(feed.size):
            excess[i, i] = 0.0
    mixture = _Mixture(matrix, pure_b, excess, cubic.delta1, cubic.delta2)
    wilson = pc / pressure * np.exp(5.373 * (1 + omega) * (1 - scale))
    if mode != "split":
        standalone = mode == "stability"
        minimum, trial, iterations = _minimum(
            feed,
            wilson,
            mixture,
            tolerance if standalone else 1e-9,
            limit if standalone else 40,
            not standalone,
        )
        if mode == "decision":
            # No equilibrium properties or minimum are requested here.
            return np.full((1, 1), minimum), False, iterations, 0, None
        if standalone or minimum >= -1e-8:
            first = _row(feed, mixture, slope, "stable", 1.0)
            second = _row(trial, mixture, slope, "stable", minimum)
            return np.stack((first, second)), False, iterations, 0, None
    beta, x, y, iterations, count = _split(feed, wilson, mixture, tolerance, limit)
    liquid = _row(x, mixture, slope, "liquid", 1 - beta)
    vapor = _row(y, mixture, slope, "vapor", beta)
    # Fugacity equality alone also admits saddles. Apply the same local
    # curvature test as in _minimum to each converged phase (Michelsen,
    # Part I, Eqs. (11)-(12)). Z is the first scalar after x and ln(phi).
    liquid_curvature = np.linalg.eigvalsh(_curvature(x, liquid[-4], mixture))[0]
    vapor_curvature = np.linalg.eigvalsh(_curvature(y, vapor[-4], mixture))[0]
    return (
        np.stack((liquid, vapor)),
        True,
        iterations,
        count,
        min(liquid_curvature, vapor_curvature),
    )


@lru_cache(maxsize=1)
def numerical_solver() -> Any:
    """Prefer the prebuilt kernel. Explicit 0 and 1 select NumPy and Numba."""
    choice = environ.get("TORCH_FLASH_NUMBA")
    if choice is None:
        try:
            from _torch_flash_cubic_v1 import solve
        except ImportError:
            try:
                from _torch_flash_portable_v1._torch_flash_cubic_v1 import solve
            except ImportError:
                return _solve
        return solve
    if choice != "1":
        return _solve
    from importlib import import_module

    try:
        from numba import njit
        from numba.extending import overload, register_jitable

        import_module("scipy.linalg")  # Numba uses SciPy for BLAS and LAPACK.
    except ImportError as error:
        raise ImportError("TORCH_FLASH_NUMBA=1 requires Numba and SciPy") from error

    from ._binary_cubic import _cube_root

    # Numba does not lower math.cbrt. The root gets the same Newton correction.
    @overload(_cube_root, strict=False)
    def cube_root(value: Any) -> Any:
        return lambda value: np.cbrt(value)

    for func in (_root, _covolume, _phase, _curvature, _minimum, _balance, _split, _row):
        register_jitable(func)
    return njit(cache=True)(_solve)
