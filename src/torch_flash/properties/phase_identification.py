"""Physical phase-identification diagnostics for homogeneous and flashed states.

The five comparison criteria follow Bennett and Schmidt, *Energy & Fuels* 31
(2017), 3370-3379, doi:10.1021/acs.energyfuels.6b02316. The dimensionless
pressure-derivative criterion follows Venkatarathnam and Oellrich, *Fluid
Phase Equilibria* 301 (2011), 225-233,
doi:10.1016/j.fluid.2010.12.001. Root selection, physical phase
identification, and the equilibrium phase count remain separate concepts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, cast

import torch
from torch import Tensor

from torch_flash.components import ComponentSet
from torch_flash.constants import R
from torch_flash.eos.cubic import CubicEOS
from torch_flash.exceptions import InvalidStateError
from torch_flash.initialization import wilson_k_values
from torch_flash.mixing import QuadraticMixing, TemperatureDependentQuadraticMixing
from torch_flash.types import (
    ChemicalState,
    PhaseIdentification,
    PhaseIdentificationCriterion,
    PhaseIdentityKind,
    PhaseKind,
    PhaseProperties,
    normalize_composition,
)

DEFAULT_PHASE_IDENTIFICATION_METHOD: PhaseIdentificationCriterion = "pedersen-volume-to-covolume"
DEFAULT_VOLUME_TO_COVOLUME_THRESHOLD = 1.75
DEFAULT_PSEUDO_CRITICAL_TEMPERATURE_FACTOR = 1.0
DEFAULT_AMBIGUITY_RELATIVE_TOLERANCE = 0.05


class _PhaseIdentificationParameterSingularityError(ValueError):
    """Signal that the pressure-derivative ratio is not numerically defined."""


@dataclass(frozen=True)
class PhaseResponseDerivatives:
    """Differentiable response functions used by the two derivative criteria.

    Attributes
    ----------
    molar_volume
        Homogeneous physical molar volume in m3/mol.
    isothermal_compressibility
        ``kappa = -(1/V)(dV/dP)_T`` in 1/Pa.
    thermal_expansion_coefficient
        ``alpha = (1/V)(dV/dT)_P`` in 1/K.
    isothermal_compressibility_temperature_derivative
        ``(d kappa/dT)_P`` in 1/(Pa K).
    thermal_expansion_temperature_derivative
        ``(d alpha/dT)_P`` in 1/K^2.

    Notes
    -----
    The derivatives are assembled from first and second partials of the
    model's explicit ``P(T, V, x)`` function. The supplied
    homogeneous root is evaluated once per state; no finite-difference step is
    used. Matching leading state batches are supported.
    """

    molar_volume: Tensor
    isothermal_compressibility: Tensor
    thermal_expansion_coefficient: Tensor
    isothermal_compressibility_temperature_derivative: Tensor
    thermal_expansion_temperature_derivative: Tensor


@dataclass(frozen=True)
class _PhaseResponseDetails:
    values: PhaseResponseDerivatives
    compressibility_derivative_scale: Tensor
    expansion_derivative_scale: Tensor


def _validate_options(threshold: float, ambiguity_relative_tolerance: float) -> None:
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("volume-to-covolume threshold must be finite and positive")
    if not math.isfinite(ambiguity_relative_tolerance) or ambiguity_relative_tolerance < 0.0:
        raise ValueError("ambiguity relative tolerance must be finite and non-negative")


def _validate_positive_factor(value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("pseudo-critical-temperature factor must be finite and positive")


def _validate_pip_denominator_tolerance(value: float | None) -> None:
    if value is not None and (not math.isfinite(value) or value < 0.0):
        raise ValueError("PIP denominator relative tolerance must be finite and non-negative")


def _unavailable_identification() -> PhaseIdentification:
    return PhaseIdentification(
        kind="unknown",
        method="unavailable",
        criterion_value=None,
        threshold=None,
        ambiguous=True,
    )


def _model_tensor(model: object, name: str) -> Tensor | None:
    value = getattr(model, name, None)
    return value if isinstance(value, Tensor) else None


def _covolume(model: object, state: ChemicalState) -> Tensor | None:
    mixture_parameters: Any = getattr(model, "mixture_parameters", None)
    if not callable(mixture_parameters):
        return None
    _, covolume = cast(
        tuple[Tensor, Tensor],
        mixture_parameters(
            state.temperature,
            state.composition,
        ),
    )
    return _checked_covolume(covolume)


def _checked_covolume(covolume: Tensor) -> Tensor:
    if not bool(((covolume > 0.0) & (covolume < torch.inf)).all()):
        raise ValueError("model mixture covolume must be finite and positive")
    return covolume


def li_pseudo_critical_temperature(
    model: object,
    composition: Tensor,
    *,
    factor: float = DEFAULT_PSEUDO_CRITICAL_TEMPERATURE_FACTOR,
    critical_volume: Tensor | None = None,
) -> Tensor:
    """Return Li's volume-weighted pseudo-critical temperature.

    Parameters
    ----------
    model
        Model exposing per-component critical temperatures and, unless
        supplied explicitly, critical molar volumes.
    composition
        Mole fractions with components on the final axis.
    factor
        Dimensionless tuning factor ``r1``. Bennett and Schmidt use one.
    critical_volume
        Optional per-component critical molar volumes in m3/mol.

    Returns
    -------
    Tensor
        Pseudo-critical temperature in K with the composition batch shape.

    Notes
    -----
    This implements ``Tc = r1*sum(xj*Vcj*Tcj)/sum(xj*Vcj)``. A phase is
    labeled vapor when its actual temperature exceeds this value.
    """
    _validate_positive_factor(factor)
    critical_temperature = _model_tensor(model, "critical_temperature")
    if critical_temperature is None:
        raise TypeError("pseudo-critical-temperature model lacks critical temperatures")
    volume = _model_tensor(model, "critical_volume") if critical_volume is None else critical_volume
    if volume is None:
        raise TypeError("pseudo-critical-temperature method requires critical volumes")
    if (
        critical_temperature.ndim != 1
        or volume.ndim != 1
        or critical_temperature.shape != volume.shape
    ):
        raise ValueError("critical temperatures and volumes must be equal-length vectors")
    if not bool(torch.isfinite(critical_temperature).all().detach()) or bool(
        (critical_temperature <= 0.0).any().detach()
    ):
        raise ValueError("critical temperatures must be finite and positive")
    if not bool(torch.isfinite(volume).all().detach()) or bool((volume <= 0.0).any().detach()):
        raise ValueError("critical volumes must be finite and positive")
    x = normalize_composition(composition)
    if x.shape[-1] != critical_temperature.numel():
        raise ValueError("composition and critical-property component counts differ")
    weights = x * volume
    return factor * torch.sum(weights * critical_temperature, dim=-1) / weights.sum(dim=-1)


def volume_to_covolume_ratio(
    model: object,
    state: ChemicalState,
    phase: PhaseKind = "stable",
) -> Tensor:
    """Return the differentiable cubic-family ``V/b`` phase diagnostic.

    Parameters
    ----------
    model
        Model implementing ``select_z`` and cubic ``mixture_parameters``.
    state
        Temperature in K, pressure in Pa, and mole fractions.
    phase
        Homogeneous root-selection request.

    Returns
    -------
    Tensor
        Positive dimensionless EOS volume-to-covolume ratio.

    Raises
    ------
    TypeError
        If the model lacks root selection or a mixture covolume.
    ValueError
        If the evaluated covolume or ratio is nonpositive/nonfinite.

    Notes
    -----
    Leading batch dimensions are supported. Cubic volume translations are
    excluded because Pedersen's criterion uses the volume entering the cubic
    repulsive term.
    """
    select_z: Any = getattr(model, "select_z", None)
    if not callable(select_z):
        raise TypeError("phase-identification model must implement select_z")
    ratio = _pedersen_ratio(model, state, phase)
    if ratio is None:
        raise TypeError("phase-identification model does not expose a mixture covolume")
    if not bool(torch.isfinite(ratio).all().detach()) or bool((ratio <= 0.0).any().detach()):
        raise ValueError("volume-to-covolume ratio must be finite and positive")
    return ratio


def negative_flash_residual(model: object, state: ChemicalState) -> Tensor:
    r"""Evaluate Perschke's dimensionless negative-flash residual.

    Parameters
    ----------
    model
        Component parameter source exposing critical temperature in K,
        critical pressure in Pa, and acentric factor tensors. These are the
        quantities used by the Wilson equilibrium-ratio estimate.
    state
        Temperature in K, pressure in Pa, and normalized composition.
        Matching leading state batches are supported; components occupy the
        final composition axis.

    Returns
    -------
    Tensor
        Perschke's dimensionless residual

        .. math::

            G(0.5)=\sum_i
            \frac{x_i(K_i^{\mathrm{Wilson}}-1)}
                 {1+0.5(K_i^{\mathrm{Wilson}}-1)}

        with the leading state shape. Positive values are vapor-like and
        negative values are liquid-like under this diagnostic. The tensor
        retains its PyTorch graph to differentiable state inputs and component
        parameters used by the Wilson estimate.

    Raises
    ------
    TypeError
        If any required critical-temperature, critical-pressure, or
        acentric-factor tensor is unavailable.

    Notes
    -----
    This function evaluates a homogeneous-state diagnostic only. It does not
    perform a negative flash, select an EoS root, establish phase stability,
    or determine the number of equilibrium phases.
    """
    required = ("critical_temperature", "critical_pressure", "acentric_factor")
    if not all(isinstance(getattr(model, name, None), Tensor) for name in required):
        raise TypeError("negative-flash method requires critical constants and acentric factors")
    return _negative_flash_terms(model, state).sum(dim=-1)


def _negative_flash_terms(model: object, state: ChemicalState) -> Tensor:
    """Reuse Wilson ratios for both the signed residual and the ambiguity scale."""
    k_minus_one = wilson_k_values(cast(ComponentSet, model), state.temperature, state.pressure) - 1
    return state.composition * k_minus_one / (1.0 + 0.5 * k_minus_one)


def _quadratic_attraction(
    model: CubicEOS,
    mixing: QuadraticMixing | TemperatureDependentQuadraticMixing,
    t: Tensor,
    x: Tensor,
    pure_a: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return mixture attraction and its first two derivatives at fixed composition."""
    # Peng and Robinson (1976), Eqs. (17), (20), (22). With u_i = x_i sqrt(a_i),
    # a = u^T M u and u_TT = -u_T/(2 T) on each smooth alpha branch.
    root_a = pure_a.sqrt()
    kappa = model._kappa()
    root_tr = (t[..., None] / model.critical_temperature).sqrt()
    alpha_factor = 1.0 + kappa * (1.0 - root_tr)
    u = x * root_a
    u_t = -0.5 * u * kappa * root_tr / (t[..., None] * alpha_factor)
    if isinstance(mixing, QuadraticMixing):
        interaction = 1.0 - mixing.kij
        rows = u @ interaction
        attraction = (x * (root_a * rows)).sum(-1)
        first = 2 * (u_t * rows).sum(-1)
        second = 2 * (u_t * (u_t @ interaction)).sum(-1) - first / (2 * t)
        return attraction, first, second

    # For M = 1 - A - B/T, M_T = B/T² and M_TT = -2 M_T/T.
    # Contract each constant matrix before broadcasting over temperatures.
    constant, coefficient_b = 1.0 - mixing.a, mixing.b
    correction = (u @ coefficient_b) / t[..., None]
    rows = u @ constant - correction
    fixed_rows_t = u_t @ constant - (u_t @ coefficient_b) / t[..., None]
    attraction = (x * mixing._attraction_rows(t, x, pure_a)).sum(-1)
    fixed_slope = 2 * (u_t * rows).sum(-1)
    interaction_slope = (u * correction).sum(-1) / t
    first = fixed_slope + interaction_slope
    second = (
        2 * (u_t * fixed_rows_t).sum(-1)
        - fixed_slope / (2 * t)
        + (4 * (u_t * correction).sum(-1) - 2 * interaction_slope) / t
    )
    return attraction, first, second


def _response_point(
    model: Any, state: ChemicalState, phase: PhaseKind, volume: Tensor | None = None
) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor, Tensor, Tensor] | None]:
    """Select V and, for classical cubics, reuse the pure terms for explicit partials."""
    t, p = state.temperature, state.pressure
    if (
        type(model) is not CubicEOS
        or type(model.mixing) not in (QuadraticMixing, TemperatureDependentQuadraticMixing)
        or volume is not None
        or {
            "pressure",
            "pure_parameters",
            "component_volume_translation",
            "molar_volume",
            "select_z",
            "dimensionless_parameters",
            "mixture_parameters",
        }.intersection(vars(model))
        or {"_attraction_rows", "cross_a", "forward", "kij"}.intersection(vars(model.mixing))
        or model.critical_temperature.dtype != t.dtype
        or t.dtype != state.composition.dtype
        or (isinstance(model.mixing, QuadraticMixing) and model.mixing.raw_kij.dtype != t.dtype)
        or (
            isinstance(model.mixing, TemperatureDependentQuadraticMixing)
            and (model.mixing.raw_a.dtype != t.dtype or model.mixing.raw_b.dtype != t.dtype)
        )
    ):
        return (
            model.molar_volume(t, p, state.composition, phase) if volume is None else volume
        ), None

    x = normalize_composition(state.composition)
    pure_a, pure_b = model.pure_parameters(t)
    # Keep the root calculation identical to CubicEOS.molar_volume, including
    # the mixing rule's own normalization and all admissibility checks.
    mixing = cast(QuadraticMixing | TemperatureDependentQuadraticMixing, model.mixing)
    a, b = mixing(t, x, pure_a, pure_b)
    dim_a, dim_b = model._dimensionless_from_mixture(t, p, a, b)
    z = model._select_z_from_dimensionless(dim_a, dim_b, phase)
    shift = (x * model.component_volume_translation(t)).sum(-1)
    volume = z * R * t / p + shift
    covolume, _ = mixing._covolume_terms(x, pure_b)
    attraction, attraction_t, attraction_tt = _quadratic_attraction(model, mixing, t, x, pure_a)

    # Peng and Robinson (1976), Eq. (4), in the model's factored cubic form.
    # First differentiate at fixed untranslated volume w, then use w = V - c(T).
    w = volume - shift
    if bool((w <= covolume).any()):
        raise InvalidStateError("molar volume must exceed the mixture covolume")
    shift_t = (x * model.volume_translation_slope).sum(-1)
    repulsion = (w - covolume).reciprocal()
    first = (w + model.constants.delta1 * covolume).reciprocal()
    second = (w + model.constants.delta2 * covolume).reciprocal()
    inverse = first * second
    slope = first + second
    p_t = R * repulsion - attraction_t * inverse
    p_v = -R * t * repulsion.square() + attraction * inverse * slope
    p_vt = -R * repulsion.square() + attraction_t * inverse * slope
    p_vv = 2 * R * t * repulsion.pow(3) - attraction * inverse * (
        slope.square() + first.square() + second.square()
    )
    p_tt = -attraction_tt * inverse - 2 * shift_t * p_vt + shift_t.square() * p_vv
    return volume, (p_t - shift_t * p_v, p_v, p_vt - shift_t * p_vv, p_vv, p_tt)


def _pressure_partials(
    pressure_function: Any, temperature: Tensor, volume: Tensor, composition: Tensor
) -> tuple[Tensor, Tensor]:
    """Differentiate each independent state's pressure with respect to T and V."""

    def total(t: Tensor, v: Tensor) -> Tensor:
        return cast(Tensor, pressure_function(t, v, composition).sum())

    pressure_temperature, pressure_volume = torch.func.grad(total, argnums=(0, 1))(
        temperature, volume
    )
    return pressure_temperature, pressure_volume


def phase_identification_parameter(
    model: object,
    state: ChemicalState,
    phase: PhaseKind = "stable",
    *,
    denominator_relative_tolerance: float | None = None,
) -> Tensor:
    r"""Evaluate the Venkatarathnam-Oellrich phase-identification parameter.

    The dimensionless parameter is

    .. math::

        \Pi = V\left[
        \frac{(\partial^2 P/\partial V\partial T)_x}
             {(\partial P/\partial T)_{V,x}}
        -
        \frac{(\partial^2 P/\partial V^2)_{T,x}}
             {(\partial P/\partial V)_{T,x}}
        \right].

    Venkatarathnam and Oellrich classify a mechanically stable homogeneous
    state as liquid or liquid-like when ``Pi > 1`` and vapor-like when
    ``Pi <= 1``. The method labels a supplied homogeneous state; it does not
    select an EoS root, perform a stability test, or determine the equilibrium
    phase count.

    Parameters
    ----------
    model
        Homogeneous-state model implementing ``pressure(T, V, x)`` and
        ``molar_volume(T, P, x, phase)`` with PyTorch tensor operations.
        ``pressure`` must return pressure in Pa for physical molar volume in
        m3/mol.
    state
        Temperature in K, pressure in Pa, and normalized composition. Matching
        leading state batches are supported; components occupy the final
        composition axis.
    phase
        Homogeneous EoS root used only to obtain the evaluation volume. The
        default ``"stable"`` selects the admissible root of lowest residual
        Gibbs energy; it does not perform a flash.
    denominator_relative_tolerance
        Optional non-negative singularity threshold. ``|P_T|`` is compared
        with this value times ``|P/T|`` and ``|P_V|`` with this value times
        ``|P/V|``. When omitted, the threshold is the square root of machine
        epsilon for the state's dtype. Set zero only for controlled numerical
        experiments that require exact-zero guards.

    Returns
    -------
    Tensor
        Dimensionless ``Pi`` with the leading state shape. A scalar state
        returns a scalar tensor. The result remains connected through the
        first and second pressure derivatives, the selected molar volume, the
        state tensors, and any trainable model parameters.

    Raises
    ------
    TypeError
        If the model does not expose differentiable ``pressure`` and
        ``molar_volume`` methods.
    ValueError
        If the state shapes are inconsistent, any molar volume or pressure
        derivative is nonfinite, any volume is nonpositive, ``P_V >= 0``
        indicates a mechanically unstable root, a scaled denominator is
        singular, or the relative tolerance is invalid. For a batch, invalid
        state checks reject the complete batch so callers can isolate or
        subdivide it explicitly.

    Notes
    -----
    The parameter follows Venkatarathnam and Oellrich (2011), Eq. (17),
    doi:10.1016/j.fluid.2010.12.001. Cubics with classical quadratic
    mixing use analytic pressure derivatives. Other models use PyTorch
    autodiff. Differentiating the pressure sum gives independent first
    derivatives because each pressure depends only on the matching state.
    A second reverse pass through the same evaluation gives the mixed and
    second volume derivatives without building a cross-state Jacobian.

    The paper describes an additional high-temperature inversion correction
    for isolated superheated states. It also states that this correction is
    unnecessary when identifying saturated split phases after a converged
    flash. This function returns the local parameter itself and does not
    perform a remote temperature root search.
    """
    _validate_pip_denominator_tolerance(denominator_relative_tolerance)
    state_shape = state.temperature.shape
    if state.pressure.shape != state_shape or state.composition.shape[:-1] != state_shape:
        raise ValueError("phase-identification parameter state shapes are inconsistent")
    pressure_function: Any = getattr(model, "pressure", None)
    volume_function: Any = getattr(model, "molar_volume", None)
    if not callable(pressure_function) or not callable(volume_function):
        raise TypeError("phase-identification parameter requires pressure and molar_volume methods")
    volume, cubic = _response_point(model, state, phase)
    if volume.shape != state_shape or not bool(((volume > 0) & (volume < torch.inf)).all()):
        raise ValueError(
            "phase-identification molar volume must match the state shape and be finite positive"
        )

    def volume_slope(t: Tensor, v: Tensor) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        partials = _pressure_partials(pressure_function, t, v, state.composition)
        return partials[1].sum(), partials

    if cubic is None:
        (
            (pressure_volume_temperature, pressure_volume_second),
            (pressure_temperature, pressure_volume),
        ) = torch.func.grad(volume_slope, argnums=(0, 1), has_aux=True)(state.temperature, volume)
    else:
        (
            pressure_temperature,
            pressure_volume,
            pressure_volume_temperature,
            pressure_volume_second,
            _,
        ) = cubic
    derivatives = torch.stack(
        (
            pressure_temperature,
            pressure_volume,
            pressure_volume_temperature,
            pressure_volume_second,
        )
    )
    if not bool(torch.isfinite(derivatives).all().detach()):
        raise ValueError("phase-identification pressure derivatives are nonfinite")
    if bool((pressure_volume >= 0.0).any().detach()):
        raise _PhaseIdentificationParameterSingularityError(
            "phase-identification parameter requires a mechanically stable P_V < 0 root"
        )

    relative_tolerance = (
        math.sqrt(torch.finfo(volume.dtype).eps)
        if denominator_relative_tolerance is None
        else denominator_relative_tolerance
    )
    pressure_temperature_scale = torch.abs(state.pressure / state.temperature)
    pressure_volume_scale = torch.abs(state.pressure / volume)
    singular = (pressure_temperature.abs() <= relative_tolerance * pressure_temperature_scale) | (
        pressure_volume.abs() <= relative_tolerance * pressure_volume_scale
    )
    if bool(singular.any()):
        raise _PhaseIdentificationParameterSingularityError(
            "phase-identification parameter has a scaled singular P_T or P_V denominator"
        )
    # Venkatarathnam and Oellrich (2011), Eq. (17).
    return cast(
        Tensor,
        volume
        * (
            pressure_volume_temperature / pressure_temperature
            - pressure_volume_second / pressure_volume
        ),
    )


def _phase_response_details(
    model: object,
    state: ChemicalState,
    phase: PhaseKind,
    *,
    molar_volume: Tensor | None = None,
) -> _PhaseResponseDetails:
    state_shape = state.temperature.shape
    if state.pressure.shape != state_shape or state.composition.shape[:-1] != state_shape:
        raise ValueError("phase-response state shapes are inconsistent")
    pressure_function: Any = getattr(model, "pressure", None)
    volume_function: Any = getattr(model, "molar_volume", None)
    if not callable(pressure_function) or not callable(volume_function):
        raise TypeError("phase-response derivatives require pressure and molar_volume methods")
    volume, cubic = _response_point(model, state, phase, molar_volume)
    if volume.shape != state_shape or not bool(((volume > 0) & (volume < torch.inf)).all()):
        raise ValueError("phase molar volume must match the state shape and be finite positive")

    def response_sums(temperature: Tensor, current_volume: Tensor) -> tuple[Tensor, Tensor]:
        pressure_temperature, pressure_volume = _pressure_partials(
            pressure_function, temperature, current_volume, state.composition
        )
        volume_temperature = -pressure_temperature / pressure_volume
        compressibility = -1.0 / (current_volume * pressure_volume)
        expansion = volume_temperature / current_volume
        response = torch.stack(
            (compressibility, expansion, volume_temperature, pressure_volume), dim=-1
        )
        return torch.stack((compressibility.sum(), expansion.sum())), response

    if cubic is None:
        (response_temperature, response_volume), response = torch.func.jacrev(
            response_sums, argnums=(0, 1), has_aux=True
        )(state.temperature, volume)
    else:
        # Bennett and Schmidt (2017), Eqs. (8) and (9). Keep the T and V
        # partials separate for the ambiguity scale near a sign change.
        p_t, p_v, p_vt, p_vv, p_tt = cubic
        volume_t = -p_t / p_v
        kappa = -1.0 / (volume * p_v)
        kappa_t = -kappa * p_vt / p_v
        kappa_v = -kappa * (volume.reciprocal() + p_vv / p_v)
        response = torch.stack((kappa, volume_t / volume, volume_t, p_v), dim=-1)
        response_temperature = torch.stack((kappa_t, kappa_t * p_t + kappa * p_tt))
        response_volume = torch.stack((kappa_v, kappa_v * p_t + kappa * p_vt))
    if not bool(torch.isfinite(response).all().detach()):
        raise ValueError("phase-response autodiff produced nonfinite values")
    if bool((response[..., 3] >= 0.0).any().detach()):
        raise ValueError("phase-response derivatives require a mechanically stable root")
    volume_temperature = response[..., 2]
    compressibility_terms = torch.stack(
        (
            response_temperature[0],
            response_volume[0] * volume_temperature,
        ),
        dim=-1,
    )
    expansion_terms = torch.stack(
        (
            response_temperature[1],
            response_volume[1] * volume_temperature,
        ),
        dim=-1,
    )
    compressibility_derivative = compressibility_terms.sum(dim=-1)
    expansion_derivative = expansion_terms.sum(dim=-1)
    derivatives = PhaseResponseDerivatives(
        molar_volume=volume,
        isothermal_compressibility=response[..., 0],
        thermal_expansion_coefficient=response[..., 1],
        isothermal_compressibility_temperature_derivative=compressibility_derivative,
        thermal_expansion_temperature_derivative=expansion_derivative,
    )
    if not bool(
        torch.isfinite(
            torch.stack(
                (
                    derivatives.isothermal_compressibility_temperature_derivative,
                    derivatives.thermal_expansion_temperature_derivative,
                ),
                dim=-1,
            )
        )
        .all()
        .detach()
    ):
        raise ValueError("phase-response second derivatives are nonfinite")
    return _PhaseResponseDetails(
        derivatives,
        compressibility_terms.abs().sum(dim=-1),
        expansion_terms.abs().sum(dim=-1),
    )


def phase_response_derivatives(
    model: object,
    state: ChemicalState,
    phase: PhaseKind = "stable",
) -> PhaseResponseDerivatives:
    r"""Evaluate differentiable batched homogeneous response functions.

    Parameters
    ----------
    model
        Homogeneous-state model implementing differentiable
        ``pressure(T, V, x)`` and ``molar_volume(T, P, x, phase)`` methods.
        Pressure is in Pa and physical molar volume is in m3/mol.
    state
        Temperature in K, pressure in Pa, and normalized composition.
        Temperature and pressure share the leading state shape; components
        occupy the final composition axis. Scalar and leading-batch states are
        both supported.
    phase
        Homogeneous EoS root request used to obtain the evaluation volume.
        Root selection remains separate from the returned physical response.

    Returns
    -------
    PhaseResponseDerivatives
        Molar volume, isothermal compressibility, thermal-expansion
        coefficient, and their constant-pressure temperature derivatives.
        Every field has the leading state shape and remains connected to state
        tensors and trainable model parameters.

    Raises
    ------
    TypeError
        If the model lacks the required pressure or molar-volume operation.
    ValueError
        If state or volume shapes are inconsistent, any volume or derivative
        is nonfinite, any volume is nonpositive, or a selected root has
        ``P_V >= 0`` and is therefore mechanically unstable.

    Notes
    -----
    The response definitions follow Bennett and Schmidt (2017), Eqs. (8)
    and (9), doi:10.1021/acs.energyfuels.6b02316. Cubics with classical
    quadratic mixing use analytic derivatives of the factored pressure
    equation. Other models use PyTorch autodiff. Because each state depends
    only on its matching input, the Jacobian of two response sums gives
    separate state derivatives with one pressure evaluation. The Jacobian
    has two rows regardless of batch size.
    """
    return _phase_response_details(model, state, phase).values


def _scalar_identification(
    *,
    criterion: Tensor,
    threshold: Tensor,
    method: PhaseIdentificationCriterion,
    vapor_if_positive: bool,
    ambiguity_margin: Tensor,
    ambiguity_limit: Tensor,
) -> PhaseIdentification:
    if criterion.ndim != 0 or threshold.ndim != 0:
        raise ValueError("phase identification currently accepts one scalar T-P state")
    if not bool(torch.isfinite(criterion).detach()) or not bool(torch.isfinite(threshold).detach()):
        raise ValueError("phase-identification criterion and threshold must be finite")
    positive = bool((criterion > threshold).detach())
    vapor = positive if vapor_if_positive else not positive
    kind: PhaseIdentityKind = "vapor" if vapor else "liquid"
    return PhaseIdentification(
        kind=kind,
        method=method,
        criterion_value=criterion,
        threshold=threshold,
        ambiguous=bool((ambiguity_margin.abs() <= ambiguity_limit).detach()),
    )


def _pedersen_ratio(model: Any, state: ChemicalState, phase: PhaseKind) -> Tensor | None:
    """Compute Z and b in one pass through the mixing rule for standard cubic roots."""
    t, p, x = state.temperature, state.pressure, state.composition
    if type(model) is CubicEOS and not {"select_z", "dimensionless_parameters"}.intersection(
        vars(model)
    ):
        attraction, covolume = model.mixture_parameters(t, x)
        _checked_covolume(covolume)
        dim_a, dim_b = model._dimensionless_from_mixture(t, p, attraction, covolume)
        z = model._select_z_from_dimensionless(dim_a, dim_b, phase)
    else:
        z = model.select_z(t, p, x, phase)
        mixed_b = _covolume(model, state)
        if mixed_b is None:
            return None
        covolume = mixed_b
    return (z * R * t / p) / covolume


def _pedersen_identification(
    ratio: Tensor | None, *, threshold: float, ambiguity_relative_tolerance: float
) -> PhaseIdentification:
    if ratio is None:
        return _unavailable_identification()
    if ratio.ndim != 0 or not bool(torch.isfinite(ratio).detach()) or bool((ratio <= 0.0).detach()):
        raise ValueError("volume-to-covolume ratio must be a finite positive scalar")
    threshold_tensor = ratio.new_tensor(threshold)
    return _scalar_identification(
        criterion=ratio,
        threshold=threshold_tensor,
        method="pedersen-volume-to-covolume",
        vapor_if_positive=True,
        ambiguity_margin=torch.log(ratio / threshold_tensor),
        ambiguity_limit=torch.log1p(ratio.new_tensor(ambiguity_relative_tolerance)),
    )


def identify_phase(
    model: object,
    state: ChemicalState,
    phase: PhaseKind = "stable",
    *,
    method: PhaseIdentificationCriterion = DEFAULT_PHASE_IDENTIFICATION_METHOD,
    threshold: float = DEFAULT_VOLUME_TO_COVOLUME_THRESHOLD,
    pseudo_critical_temperature_factor: float = DEFAULT_PSEUDO_CRITICAL_TEMPERATURE_FACTOR,
    ambiguity_relative_tolerance: float = DEFAULT_AMBIGUITY_RELATIVE_TOLERANCE,
    pip_denominator_relative_tolerance: float | None = None,
) -> PhaseIdentification:
    """Identify one homogeneous state with a selected literature criterion.

    Parameters
    ----------
    model
        Homogeneous-state model exposing the properties required by
        ``method``. The derivative methods require differentiable
        ``pressure(T, V, x)`` and ``molar_volume(T, P, x, phase)`` methods.
    state
        One scalar temperature in K, scalar pressure in Pa, and one normalized
        composition vector.
    phase
        Homogeneous EoS root-selection request. It is separate from the
        returned physical identity and does not perform a flash.
    method
        Literature criterion used for the label. The default remains
        Pedersen's ``V/b`` rule for backward compatibility. The
        Venkatarathnam-Oellrich method compares its dimensionless
        phase-identification parameter with one.
    threshold
        Positive dimensionless ``V/b`` threshold used only by Pedersen's
        method.
    pseudo_critical_temperature_factor
        Positive multiplier in Li's volume-weighted pseudo-critical
        temperature, used only by that method.
    ambiguity_relative_tolerance
        Non-negative relative ambiguity band around the selected separator.
        The returned liquid/vapor label still follows the exact inequality;
        this value changes only the ``ambiguous`` flag.
    pip_denominator_relative_tolerance
        Optional scaled singularity guard forwarded to
        :func:`phase_identification_parameter`. It is ignored by the other
        methods. ``None`` selects the square root of machine epsilon.

    Returns
    -------
    PhaseIdentification
        Physical identity, method, native criterion tensor, decision
        threshold, and ambiguity flag. A method whose required model
        properties are unavailable returns ``kind="unknown"``. A singular or
        mechanically unstable PIP state also returns an ambiguous unknown
        result rather than an infinite criterion.

    Raises
    ------
    ValueError
        If the state is batched, a numerical option is invalid, the method
        name is unknown, or an evaluated non-PIP criterion is invalid.
    TypeError
        If a mandatory model operation for the selected available criterion
        is missing.

    Notes
    -----
    Every returned criterion tensor remains connected to the PyTorch graph;
    only the string label and ambiguity flag require a detached scalar
    decision. Phase identification is post-processing: it neither establishes
    stability nor changes phase compositions, fractions, or phase count.
    """
    _validate_options(threshold, ambiguity_relative_tolerance)
    _validate_positive_factor(pseudo_critical_temperature_factor)
    _validate_pip_denominator_tolerance(pip_denominator_relative_tolerance)
    if state.temperature.ndim != 0 or state.pressure.ndim != 0 or state.composition.ndim != 1:
        raise ValueError("phase identification currently accepts one scalar T-P state")

    if method == "pedersen-volume-to-covolume":
        select_z: Any = getattr(model, "select_z", None)
        if not callable(select_z):
            raise TypeError("phase-identification model must implement select_z")
        return _pedersen_identification(
            _pedersen_ratio(model, state, phase),
            threshold=threshold,
            ambiguity_relative_tolerance=ambiguity_relative_tolerance,
        )

    if method == "li-pseudo-critical-temperature":
        if (
            _model_tensor(model, "critical_temperature") is None
            or _model_tensor(model, "critical_volume") is None
        ):
            return _unavailable_identification()
        pseudo_critical = li_pseudo_critical_temperature(
            model,
            state.composition,
            factor=pseudo_critical_temperature_factor,
        )
        ratio = state.temperature / pseudo_critical
        one = ratio.new_tensor(1.0)
        return _scalar_identification(
            criterion=ratio,
            threshold=one,
            method=method,
            vapor_if_positive=True,
            ambiguity_margin=torch.log(ratio),
            ambiguity_limit=torch.log1p(ratio.new_tensor(ambiguity_relative_tolerance)),
        )

    if method == "perschke-negative-flash":
        required = ("critical_temperature", "critical_pressure", "acentric_factor")
        if not all(_model_tensor(model, name) is not None for name in required):
            return _unavailable_identification()
        terms = _negative_flash_terms(model, state)
        residual = terms.sum(dim=-1)
        scale = terms.abs().sum(dim=-1)
        zero = residual.new_zeros(())
        return _scalar_identification(
            criterion=residual,
            threshold=zero,
            method=method,
            vapor_if_positive=True,
            ambiguity_margin=residual,
            ambiguity_limit=scale * ambiguity_relative_tolerance,
        )

    if method == "venkatarathnam-oellrich-phase-identification-parameter":
        if not callable(getattr(model, "pressure", None)) or not callable(
            getattr(model, "molar_volume", None)
        ):
            return _unavailable_identification()
        one = state.temperature.new_tensor(1.0)
        try:
            parameter = phase_identification_parameter(
                model,
                state,
                phase,
                denominator_relative_tolerance=pip_denominator_relative_tolerance,
            )
        except _PhaseIdentificationParameterSingularityError:
            return PhaseIdentification(
                kind="unknown",
                method=method,
                criterion_value=None,
                threshold=one,
                ambiguous=True,
            )
        return _scalar_identification(
            criterion=parameter,
            threshold=one,
            method=method,
            vapor_if_positive=False,
            ambiguity_margin=parameter - one,
            ambiguity_limit=one * ambiguity_relative_tolerance,
        )

    if method in (
        "pasad-isothermal-compressibility-derivative",
        "bennett-thermal-expansion-derivative",
    ):
        if not callable(getattr(model, "pressure", None)) or not callable(
            getattr(model, "molar_volume", None)
        ):
            return _unavailable_identification()
        response = _phase_response_details(model, state, phase)
        if method == "pasad-isothermal-compressibility-derivative":
            criterion = response.values.isothermal_compressibility_temperature_derivative
            scale = response.compressibility_derivative_scale
        else:
            criterion = response.values.thermal_expansion_temperature_derivative
            scale = response.expansion_derivative_scale
        zero = criterion.new_zeros(())
        return _scalar_identification(
            criterion=criterion,
            threshold=zero,
            method=method,
            vapor_if_positive=False,
            ambiguity_margin=criterion,
            ambiguity_limit=scale * ambiguity_relative_tolerance,
        )

    raise ValueError(f"unknown phase-identification method {method!r}")


def identify_phase_from_properties(
    model: object,
    state: ChemicalState,
    properties: PhaseProperties,
    *,
    threshold: float = DEFAULT_VOLUME_TO_COVOLUME_THRESHOLD,
    ambiguity_relative_tolerance: float = DEFAULT_AMBIGUITY_RELATIVE_TOLERANCE,
) -> PhaseIdentification:
    """Apply the default ``V/b`` rule while reusing evaluated properties."""
    _validate_options(threshold, ambiguity_relative_tolerance)
    if state.temperature.ndim != 0 or state.pressure.ndim != 0 or state.composition.ndim != 1:
        return _unavailable_identification()
    covolume = _covolume(model, state)
    volume = properties.compressibility_factor * R * state.temperature / state.pressure
    return _pedersen_identification(
        None if covolume is None else volume / covolume,
        threshold=threshold,
        ambiguity_relative_tolerance=ambiguity_relative_tolerance,
    )


def identify_flash_phases(
    phases: tuple[PhaseProperties, ...],
    *,
    ambiguity_relative_tolerance: float = DEFAULT_AMBIGUITY_RELATIVE_TOLERANCE,
) -> tuple[PhaseProperties, ...]:
    """Fill wholly unavailable multiphase identities by molar-volume ordering.

    Parameters
    ----------
    phases
        Equilibrium homogeneous-phase properties for one flash result. Every
        molar volume must be a finite positive scalar when density ordering is
        required. Existing identifications produced by a named method are
        treated as authoritative and are not mixed with this fallback.
    ambiguity_relative_tolerance
        Non-negative relative separation required between the largest and
        second-largest molar volumes. If their ratio is no greater than
        ``1 + ambiguity_relative_tolerance``, all fallback identities are
        reported as unknown.

    Returns
    -------
    tuple[PhaseProperties, ...]
        The original tuple when it is empty, contains one phase, or at least
        one phase already has an available named-method identification.
        Otherwise, copies of the supplied properties carry
        ``method="density-ordering"`` identifications. The unique
        largest-volume phase is vapor and the remaining phases are liquid when
        the volume separation is unambiguous.

    Raises
    ------
    ValueError
        If the ambiguity tolerance is negative or nonfinite, or if fallback
        ordering is required but any molar volume is batched, nonfinite, or
        nonpositive.

    Notes
    -----
    This is a conservative last-resort labeling heuristic for phases already
    returned by a converged flash. It does not alter compositions or phase
    fractions, solve equilibrium, distinguish multiple liquid types, or prove
    that the largest-volume phase is thermodynamically vapor.
    """
    _validate_options(DEFAULT_VOLUME_TO_COVOLUME_THRESHOLD, ambiguity_relative_tolerance)
    if not phases:
        return phases
    has_named_identification = tuple(
        phase.phase_identification is not None
        and phase.phase_identification.method != "unavailable"
        for phase in phases
    )
    if any(has_named_identification):
        return phases
    if len(phases) == 1:
        return phases

    volumes = torch.stack(tuple(phase.molar_volume for phase in phases))
    if volumes.ndim != 1 or not bool(torch.isfinite(volumes).all()) or bool((volumes <= 0.0).any()):
        raise ValueError("phase molar volumes must be finite positive scalars")
    sorted_volumes, _ = torch.sort(volumes)
    vapor_volume = sorted_volumes[-1]
    next_volume = sorted_volumes[-2]
    separator = torch.sqrt(vapor_volume * next_volume)
    separation = vapor_volume / next_volume
    ambiguous = bool(separation <= 1.0 + ambiguity_relative_tolerance)

    identified = []
    for phase, volume in zip(phases, volumes, strict=True):
        if ambiguous:
            kind: PhaseIdentityKind = "unknown"
        else:
            kind = "vapor" if bool(volume > separator) else "liquid"
        identification = PhaseIdentification(
            kind=kind,
            method="density-ordering",
            criterion_value=volume,
            threshold=separator,
            ambiguous=ambiguous,
        )
        identified.append(replace(phase, phase_identification=identification))
    return tuple(identified)
