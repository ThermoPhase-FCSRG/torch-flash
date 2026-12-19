"""Thermodynamic properties evaluated without solving phase equilibrium."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol, TypeGuard

import torch
from torch import Tensor

from torch_flash.constants import STANDARD_PRESSURE, R
from torch_flash.eos import CPAEOS, CubicEOS, MultiparameterEOS
from torch_flash.standard_state import StandardState
from torch_flash.types import ChemicalState, PhaseKind, PhaseProperties

from .phase_identification import identify_phase_from_properties


class StateModel(Protocol):
    """Protocol required for pressure-specified homogeneous-state properties.

    Implementations must accept component mole fractions on the final tensor
    axis, preserve compatible leading batch dimensions, and return results on
    the caller's dtype and device. Root selection is a homogeneous-state
    choice and must not implicitly perform phase-equilibrium calculations.
    """

    def select_z(
        self,
        temperature: Tensor,
        pressure: Tensor,
        composition: Tensor,
        phase: PhaseKind = "stable",
    ) -> Tensor:
        """Return a compressibility factor."""

    def molar_volume(
        self,
        temperature: Tensor,
        pressure: Tensor,
        composition: Tensor,
        phase: PhaseKind = "stable",
    ) -> Tensor:
        """Return molar volume."""

    def log_fugacity_coefficients(
        self,
        temperature: Tensor,
        pressure: Tensor,
        composition: Tensor,
        phase: PhaseKind = "stable",
    ) -> Tensor:
        """Return component log fugacity coefficients."""


class HelmholtzStateModel(StateModel, Protocol):
    """State model exposing an extensive residual Helmholtz-energy route.

    The additional function is evaluated at fixed temperature, total physical
    volume, and component mole numbers. Its extensivity enables chemical
    potentials and fugacities to be recovered by automatic differentiation.
    """

    def residual_helmholtz_rt(
        self,
        temperature: Tensor,
        volume: Tensor,
        moles: Tensor,
    ) -> Tensor:
        """Return extensive ``A^R/(R*T)`` at fixed ``T``, total ``V``, and ``n``."""


@dataclass(frozen=True)
class ThermodynamicDerivatives:
    """First homogeneous-state derivatives.

    Component derivatives are provided in both unconstrained softmax-logit
    coordinates and ``n-1`` independent mole fractions, where the last mole
    fraction is ``1 - sum(x_independent)``. Temperature and pressure
    derivatives hold composition fixed.

    Mole-number derivatives hold ``T`` and ``P`` fixed and are evaluated at
    ``n_i = x_i mol`` (a one-mole total basis). Because all returned
    properties are intensive, the corresponding derivative at another total
    amount is this value divided by that amount in mol.

    Fugacity derivatives have Pa per coordinate units.
    ``dlog_fugacity_*`` differentiates the dimensionless
    ``ln(f_i / p_standard)``. Chemical-potential derivatives have J/mol per
    coordinate units; the reduced variants differentiate ``mu_i / (R*T)``.
    Molar-volume derivatives have m3/mol per coordinate units.

    Attributes
    ----------
    dfugacity_coefficient_dlogits
        Jacobian of dimensionless ``phi_i`` with respect to unconstrained
        softmax logits.
    dfugacity_coefficient_dindependent_composition
        Jacobian of ``phi_i`` with respect to the first ``n-1`` mole fractions.
    dfugacity_coefficient_dtemperature, dfugacity_coefficient_dpressure
        Fixed-composition derivatives of ``phi_i`` in 1/K and 1/Pa.
    dfugacity_coefficient_dmoles
        Unit-total-mole-basis derivative of ``phi_i`` with respect to moles.
    dlog_fugacity_coefficient_dlogits
        Jacobian of ``ln(phi_i)`` with respect to logits.
    dlog_fugacity_coefficient_dindependent_composition
        Jacobian of ``ln(phi_i)`` with respect to independent mole fractions.
    dlog_fugacity_coefficient_dtemperature, dlog_fugacity_coefficient_dpressure
        Fixed-composition derivatives of ``ln(phi_i)``.
    dlog_fugacity_coefficient_dmoles
        Unit-basis mole-number derivative of ``ln(phi_i)``.
    dfugacity_dlogits, dfugacity_dindependent_composition
        Fugacity Jacobians in Pa with respect to the two composition
        coordinate systems.
    dfugacity_dtemperature, dfugacity_dpressure, dfugacity_dmoles
        Fugacity derivatives in Pa/K, dimensionless Pa/Pa, and Pa/mol on the
        documented one-mole basis.
    dlog_fugacity_dlogits, dlog_fugacity_dindependent_composition
        Jacobians of dimensionless ``ln(f_i / p_standard)``.
    dlog_fugacity_dtemperature, dlog_fugacity_dpressure, dlog_fugacity_dmoles
        Temperature, pressure, and unit-basis mole-number derivatives of
        dimensionless log fugacity.
    dchemical_potential_dlogits, dchemical_potential_dindependent_composition
        Chemical-potential Jacobians in J/mol per composition coordinate.
    dchemical_potential_dtemperature, dchemical_potential_dpressure
        Fixed-composition derivatives in J/(mol K) and J/(mol Pa).
    dchemical_potential_dmoles
        Unit-basis mole-number Jacobian in J/mol2.
    dreduced_chemical_potential_dlogits
        Jacobian of ``mu_i/(RT)`` with respect to logits.
    dreduced_chemical_potential_dindependent_composition
        Jacobian of ``mu_i/(RT)`` with respect to independent mole fractions.
    dreduced_chemical_potential_dtemperature
        Fixed-composition derivative of ``mu_i/(RT)`` in 1/K.
    dreduced_chemical_potential_dpressure
        Fixed-composition derivative of ``mu_i/(RT)`` in 1/Pa.
    dreduced_chemical_potential_dmoles
        Unit-basis mole-number Jacobian of ``mu_i/(RT)``.
    dmolar_volume_dlogits, dmolar_volume_dindependent_composition
        Molar-volume Jacobians in m3/mol per composition coordinate.
    dmolar_volume_dtemperature, dmolar_volume_dpressure
        Fixed-composition derivatives in m3/(mol K) and m3/(mol Pa).
    dmolar_volume_dmoles
        Unit-basis mole-number derivative in m3/mol2.
    dgibbs_dtemperature, dgibbs_dpressure
        Fixed-composition total molar Gibbs derivatives in J/(mol K) and
        J/(mol Pa).

    Notes
    -----
    Composition Jacobians place the property/component output axis before the
    coordinate axis. Scalar temperature and pressure derivatives retain only
    the property/component output shape.
    """

    dfugacity_coefficient_dlogits: Tensor
    dfugacity_coefficient_dindependent_composition: Tensor
    dfugacity_coefficient_dtemperature: Tensor
    dfugacity_coefficient_dpressure: Tensor
    dfugacity_coefficient_dmoles: Tensor
    dlog_fugacity_coefficient_dlogits: Tensor
    dlog_fugacity_coefficient_dindependent_composition: Tensor
    dlog_fugacity_coefficient_dtemperature: Tensor
    dlog_fugacity_coefficient_dpressure: Tensor
    dlog_fugacity_coefficient_dmoles: Tensor
    dfugacity_dlogits: Tensor
    dfugacity_dindependent_composition: Tensor
    dfugacity_dtemperature: Tensor
    dfugacity_dpressure: Tensor
    dfugacity_dmoles: Tensor
    dlog_fugacity_dlogits: Tensor
    dlog_fugacity_dindependent_composition: Tensor
    dlog_fugacity_dtemperature: Tensor
    dlog_fugacity_dpressure: Tensor
    dlog_fugacity_dmoles: Tensor

    dchemical_potential_dlogits: Tensor
    dchemical_potential_dindependent_composition: Tensor
    dchemical_potential_dtemperature: Tensor
    dchemical_potential_dpressure: Tensor
    dchemical_potential_dmoles: Tensor
    dreduced_chemical_potential_dlogits: Tensor
    dreduced_chemical_potential_dindependent_composition: Tensor
    dreduced_chemical_potential_dtemperature: Tensor
    dreduced_chemical_potential_dpressure: Tensor
    dreduced_chemical_potential_dmoles: Tensor
    dmolar_volume_dlogits: Tensor
    dmolar_volume_dindependent_composition: Tensor
    dmolar_volume_dtemperature: Tensor
    dmolar_volume_dpressure: Tensor
    dmolar_volume_dmoles: Tensor
    dgibbs_dtemperature: Tensor
    dgibbs_dpressure: Tensor


def _gas_constant(model: StateModel) -> Tensor | float:
    """Use the same gas constant as the pressure equation and density root."""
    return model.gas_constant if isinstance(model, MultiparameterEOS) else R


def _log_fugacities_from_coefficients(
    log_fugacity_coefficients: Tensor,
    pressure: Tensor,
    composition: Tensor,
) -> Tensor:
    """Return ``ln(f_i / p_standard)`` from log fugacity coefficients."""
    safe_x = torch.clamp_min(composition, torch.finfo(composition.dtype).tiny)
    reduced_pressure = torch.log(pressure / STANDARD_PRESSURE)[..., None]
    return torch.log(safe_x) + log_fugacity_coefficients + reduced_pressure


def _chemical_potentials_from_log_fugacities(
    log_fugacity: Tensor,
    temperature: Tensor,
    standard_state: StandardState | None,
    gas_constant: Tensor | float,
) -> Tensor:
    """Return chemical potentials from dimensionless log fugacities."""
    temperature_by_component = temperature[..., None]
    departure = gas_constant * temperature_by_component * log_fugacity
    if standard_state is None:
        return departure
    return standard_state.chemical_potential(temperature) + departure


def _reduced_residual_chemical_potentials(
    model: HelmholtzStateModel, temperature: Tensor, volume: Tensor, moles: Tensor
) -> Tensor:
    """Return the mole derivatives of A^r/(RT) at fixed temperature and volume."""
    if isinstance(model, MultiparameterEOS):
        return model._reduced_chemical_potentials(temperature, volume, moles)
    gradient: Tensor = torch.func.grad(
        lambda n: model.residual_helmholtz_rt(temperature, volume, n).sum()
    )(moles)
    return gradient


def log_fugacities_tv(
    model: HelmholtzStateModel,
    temperature: Tensor,
    volume: Tensor,
    moles: Tensor,
) -> Tensor:
    """Return ``ln(f_i/p_standard)`` from an explicit ``T-V-n`` state.

    Parameters
    ----------
    model
        Model exposing an extensive residual Helmholtz energy.
    temperature
        Scalar positive temperature in K.
    volume
        Scalar positive total physical volume in m3.
    moles
        Strictly positive component amounts in mol.

    Returns
    -------
    Tensor
        Dimensionless component ``ln(f_i / 1 bar)`` values.

    Raises
    ------
    ValueError
        If state shapes or positivity/finite-value requirements are violated.

    Notes
    -----
    ``volume`` is the total physical volume in m3 and ``moles`` are component
    amounts in mol. The identity

    ``ln(f_i/p_standard) = ln(n_i*R*T/(V*p_standard)) + d(A^R/RT)/dn_i``

    provides an independent Helmholtz-route check of the usual TP fugacity
    calculation. The model's residual Helmholtz energy must be extensive and
    referenced to an ideal gas at the same physical volume.
    """
    if temperature.ndim != 0 or volume.ndim != 0:
        raise ValueError("log_fugacities_tv currently accepts scalar temperature and volume")
    if moles.ndim != 1:
        raise ValueError("log_fugacities_tv currently accepts one mole-number vector")
    if bool((temperature <= 0.0) | (volume <= 0.0)):
        raise ValueError("temperature and volume must be positive")
    if bool((~torch.isfinite(moles)).any() | (moles <= 0.0).any()):
        raise ValueError("moles must be finite and strictly positive")

    residual_mu_rt = _reduced_residual_chemical_potentials(model, temperature, volume, moles)
    ideal_log_fugacity = torch.log(
        moles * _gas_constant(model) * temperature / (volume * STANDARD_PRESSURE)
    )
    return ideal_log_fugacity + residual_mu_rt


def fugacities_tv(
    model: HelmholtzStateModel,
    temperature: Tensor,
    volume: Tensor,
    moles: Tensor,
) -> Tensor:
    """Return component fugacities from an explicit ``T-V-n`` state.

    Parameters
    ----------
    model
        Model exposing an extensive residual Helmholtz energy.
    temperature
        Scalar positive temperature in K.
    volume
        Scalar positive total physical volume in m3.
    moles
        Strictly positive component amounts in mol with shape
        ``(ncomponents,)``.

    Returns
    -------
    Tensor
        Component fugacities in Pa, obtained by exponentiating
        :func:`log_fugacities_tv`.

    Raises
    ------
    ValueError
        If the state is not scalar/vector shaped or contains nonpositive or
        nonfinite inputs.
    """
    return STANDARD_PRESSURE * torch.exp(log_fugacities_tv(model, temperature, volume, moles))


def _has_shared_root(model: StateModel) -> TypeGuard[CubicEOS | CPAEOS | MultiparameterEOS]:
    """Use native joint evaluations without bypassing subclass overrides."""
    # Helmholtz models already call the instance's molar_volume inside
    # _phase_values. Cubic models compute the volume from the selected root.
    return (
        type(model) in (CubicEOS, CPAEOS, MultiparameterEOS)
        and "log_fugacity_coefficients" not in vars(model)
        and "select_z" not in vars(model)
        and (type(model) is not CubicEOS or "molar_volume" not in vars(model))
    )


def _caloric_phase_values(
    model: CubicEOS | CPAEOS | MultiparameterEOS,
    temperature: Tensor,
    pressure: Tensor,
    composition: Tensor,
    phase: PhaseKind,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return Z, volume, log phi and residual enthalpy from one scalar root."""
    if isinstance(model, MultiparameterEOS):
        z_factor, volume, log_phi = model._phase_values(temperature, pressure, composition, phase)
        _, dalpha_dt, _ = model.alpha_residual_and_derivatives(
            temperature, volume.reciprocal(), composition
        )
        # Kunz and Wagner (2012), Eqs. (18)-(19), after subtracting the ideal gas.
        # At fixed density, tau * alpha^r_tau = -T * alpha^r_T. This avoids
        # differentiating the implicit density root an extra time through Gibbs.
        enthalpy = model.gas_constant * temperature * (z_factor - 1 - temperature * dalpha_dt)
        return z_factor, volume, log_phi, enthalpy

    gas_constant = _gas_constant(model)

    def gibbs_over_t(t: Tensor) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor]]:
        z_factor, volume, log_phi = model._phase_values(t, pressure, composition, phase)
        return gas_constant * torch.sum(composition * log_phi), (z_factor, volume, log_phi)

    # Keep the primal properties from the same root as the temperature derivative.
    derivative, (z_factor, volume, log_phi) = torch.func.grad(gibbs_over_t, has_aux=True)(
        temperature
    )
    return z_factor, volume, log_phi, -temperature.square() * derivative


def phase_properties(
    model: StateModel,
    state: ChemicalState,
    phase: PhaseKind = "stable",
    *,
    caloric: bool = True,
    standard_state: StandardState | None = None,
) -> PhaseProperties:
    """Evaluate a homogeneous state, without any equilibrium calculation.

    Parameters
    ----------
    model
        Homogeneous-state model.
    state
        Temperature in K, pressure in Pa, and mole fractions.
    phase
        Liquid, vapor, or stable-root request.
    caloric
        Evaluate scalar-state residual enthalpy and entropy when possible.
    standard_state
        Optional component standard chemical potentials.

    Returns
    -------
    PhaseProperties
        Homogeneous properties, reference-aware chemical potentials, residual
        free energies, and physical phase-identification diagnostics.

    Notes
    -----
    Fugacities are returned in Pa and logarithmic fugacities are
    ``ln(f_i / p_standard)`` with ``p_standard = 1 bar``. Chemical potentials
    and total free energies use a zero ideal-gas standard chemical potential
    at that pressure unless ``standard_state`` is supplied. The corresponding
    dimensionless chemical potential is ``mu_i / (R*T)``; it is the
    thermodynamically meaningful alternative to ``ln(mu_i)``, which is not
    generally defined for a dimensional, reference-dependent quantity that
    may be negative.

    The caloric outputs are residual enthalpy and entropy. Native
    multiparameter models evaluate ``h^R/(R*T) = Z - 1 - T*(d alpha^r/dT)_{rho,x}``
    at the selected density, where ``alpha^r`` is the reduced residual
    Helmholtz energy. See Kunz and Wagner, The GERG-2008 Wide-Range Equation
    of State (2012), Eqs. (18)-(19), doi:10.1021/je300655b. Derivatives
    follow the selected simple root and may jump when the branch changes.

    The reduced molar free energies are
    ``reduced_gibbs_energy = g/(R*T)`` and
    ``reduced_helmholtz_energy = a/(R*T)``, with ``a = g - P*v``. The
    reference-independent departures follow
    ``g^R/(R*T) = sum(x_i*ln(phi_i))`` and
    ``a^R/(R*T) = g^R/(R*T) - Z + 1 + ln(Z)``, where
    ``Z = P*v/(R*T)``.

    At an exactly zero mole fraction, the logarithmic component properties
    use the smallest positive value of the tensor dtype as a finite trace
    limit. ``state_derivatives`` instead requires a strictly positive,
    interior composition because logarithmic composition derivatives are
    singular on the simplex boundary.
    """
    gas_constant = _gas_constant(model)
    temperature = state.temperature
    pressure = state.pressure
    composition = state.composition
    scalar_caloric = caloric and temperature.ndim == pressure.ndim == 0 and composition.ndim == 1
    residual_enthalpy: Tensor | None = None
    if scalar_caloric and _has_shared_root(model):
        z_factor, volume, log_phi, residual_enthalpy = _caloric_phase_values(
            model, temperature, pressure, composition, phase
        )
    elif _has_shared_root(model):
        z_factor, volume, log_phi = model._phase_values(temperature, pressure, composition, phase)
    else:
        z_factor = model.select_z(temperature, pressure, composition, phase)
        volume = model.molar_volume(temperature, pressure, composition, phase)
        if scalar_caloric:
            # Keep custom volume and root selection outside the temperature transform.
            def gibbs_over_t(t: Tensor) -> tuple[Tensor, Tensor]:
                coefficients = model.log_fugacity_coefficients(t, pressure, composition, phase)
                return gas_constant * torch.sum(composition * coefficients), coefficients

            derivative, log_phi = torch.func.grad(gibbs_over_t, has_aux=True)(temperature)
            residual_enthalpy = -temperature.square() * derivative
        else:
            log_phi = model.log_fugacity_coefficients(temperature, pressure, composition, phase)
    return _assemble_phase_properties(
        model, state, phase, z_factor, volume, log_phi, residual_enthalpy, standard_state
    )


def _assemble_phase_properties(
    model: StateModel,
    state: ChemicalState,
    phase: PhaseKind,
    z_factor: Tensor,
    volume: Tensor,
    log_phi: Tensor,
    residual_enthalpy: Tensor | None,
    standard_state: StandardState | None = None,
) -> PhaseProperties:
    """Complete the public properties without repeating a converged root search."""
    gas_constant = _gas_constant(model)
    temperature, pressure, composition = state.temperature, state.pressure, state.composition
    log_fugacity = _log_fugacities_from_coefficients(log_phi, pressure, composition)
    fugacity = STANDARD_PRESSURE * torch.exp(log_fugacity)
    chemical_potentials = _chemical_potentials_from_log_fugacities(
        log_fugacity,
        temperature,
        standard_state,
        gas_constant,
    )
    reduced_chemical_potentials = chemical_potentials / (gas_constant * temperature[..., None])
    gibbs = torch.sum(composition * chemical_potentials, dim=-1)
    pressure_volume_over_rt = pressure * volume / (gas_constant * temperature)
    helmholtz = gibbs - pressure * volume
    reduced_gibbs = gibbs / (gas_constant * temperature)
    reduced_helmholtz = helmholtz / (gas_constant * temperature)
    reduced_residual_gibbs = torch.sum(composition * log_phi, dim=-1)
    reduced_residual_helmholtz = (
        reduced_residual_gibbs - pressure_volume_over_rt + 1.0 + torch.log(pressure_volume_over_rt)
    )

    residual_entropy: Tensor | None = None
    if residual_enthalpy is not None:
        residual_gibbs = gas_constant * temperature * reduced_residual_gibbs
        residual_entropy = (residual_enthalpy - residual_gibbs) / temperature

    properties = PhaseProperties(
        kind=phase,
        composition=composition,
        compressibility_factor=z_factor,
        molar_volume=volume,
        log_fugacity_coefficients=log_phi,
        fugacities=fugacity,
        log_fugacities=log_fugacity,
        chemical_potentials=chemical_potentials,
        reduced_chemical_potentials=reduced_chemical_potentials,
        molar_gibbs_energy=gibbs,
        molar_helmholtz_energy=helmholtz,
        reduced_gibbs_energy=reduced_gibbs,
        reduced_helmholtz_energy=reduced_helmholtz,
        reduced_residual_gibbs_energy=reduced_residual_gibbs,
        reduced_residual_helmholtz_energy=reduced_residual_helmholtz,
        residual_enthalpy=residual_enthalpy,
        residual_entropy=residual_entropy,
    )
    return replace(
        properties,
        phase_identification=identify_phase_from_properties(model, state, properties),
    )


def state_derivatives(
    model: StateModel,
    state: ChemicalState,
    phase: PhaseKind = "stable",
    *,
    standard_state: StandardState | None = None,
) -> ThermodynamicDerivatives:
    """Differentiate homogeneous TP properties with PyTorch autodiff.

    Parameters
    ----------
    model
        Homogeneous-state model to differentiate.
    state
        One scalar temperature-pressure state. Temperature is in K, pressure
        in Pa, and composition is a strictly positive mole-fraction vector.
    phase
        Root-selection request held fixed throughout every derivative.
    standard_state
        Optional component standard chemical potentials. When omitted,
        chemical potentials contain only the ideal-mixing/fugacity departure
        relative to 1 bar.

    Returns
    -------
    ThermodynamicDerivatives
        Jacobians with respect to unconstrained logits, ``n-1`` independent
        mole fractions, unit-basis mole numbers, temperature, and pressure.
        Field units and coordinate conventions are documented on the result
        class.

    Raises
    ------
    ValueError
        If temperature or pressure is not scalar, composition is not a vector,
        or a mole fraction is zero or negative.

    Notes
    -----
    The phase root is not differentiated through a root-switching event.
    Derivatives near coalescing roots or the composition-simplex boundary can
    be ill-conditioned even when the underlying property value is finite.

    For any intensive output ``h``, let ``D_j = dh/dn_j`` at a total of one
    mole, with mole numbers expressed in mol. The chain rule gives both
    composition Jacobians from the same mole-number derivatives.

    1. For logits ``u_j = ln(x_j)``, normalizing ``n_j = exp(u_j)`` gives
       the softmax composition. Thus ``dh/du_j = x_j D_j``.
    2. Increasing an independent fraction ``x_j`` at fixed total decreases
       the last fraction by the same amount. Thus ``dh/dx_j = D_j - D_last``.

    Both transformations retain the supplied last fraction even when
    subtracting the other fractions from unity would round it to zero.
    """
    if state.temperature.ndim != 0 or state.pressure.ndim != 0:
        raise ValueError("state_derivatives currently accepts one scalar T-P state")
    if state.composition.ndim != 1:
        raise ValueError("state_derivatives currently accepts one composition vector")
    if bool((state.composition <= 0.0).any()):
        raise ValueError("state_derivatives requires strictly positive mole fractions")

    gas_constant = _gas_constant(model)

    def properties_from_moles(
        moles: Tensor, temperature: Tensor, pressure: Tensor
    ) -> tuple[tuple[Tensor, ...], tuple[Tensor, Tensor, Tensor]]:
        composition = moles / moles.sum()
        if _has_shared_root(model):
            _, volume, log_phi = model._phase_values(temperature, pressure, composition, phase)
        else:
            log_phi = model.log_fugacity_coefficients(temperature, pressure, composition, phase)
            volume = model.molar_volume(temperature, pressure, composition, phase)
        log_fugacity = _log_fugacities_from_coefficients(log_phi, pressure, composition)
        chemical_potential = _chemical_potentials_from_log_fugacities(
            log_fugacity, temperature, standard_state, gas_constant
        )
        gibbs = torch.sum(composition * chemical_potential)
        values = log_phi, log_fugacity, chemical_potential, volume, gibbs
        return values, (log_phi, log_fugacity, chemical_potential)

    # Share each property evaluation between all reverse-mode derivatives and
    # retain the values needed to differentiate the exponentials and mu/(RT).
    jacobians, (log_phi, log_fugacity, chemical_potential) = torch.func.jacrev(
        properties_from_moles, argnums=(0, 1, 2), has_aux=True
    )(state.composition, state.temperature, state.pressure)
    (
        (dlog_phi_dmoles, dlog_phi_dt, dlog_phi_dp),
        (dlog_fugacity_dmoles, dlog_fugacity_dt, dlog_fugacity_dp),
        (dmu_dmoles, dmu_dt, dmu_dp),
        (dvolume_dmoles, dvolume_dt, dvolume_dp),
        (_, dg_dt, dg_dp),
    ) = jacobians

    # Eq. (1) above. On the one-mole basis, n_j = exp(u_j) = x_j in mol.
    dlog_phi_dlogits = dlog_phi_dmoles * state.composition
    dlog_fugacity_dlogits = dlog_fugacity_dmoles * state.composition
    dmu_dlogits = dmu_dmoles * state.composition
    dvolume_dlogits = dvolume_dmoles * state.composition

    # Eq. (2) above. Transfer each mole increment from the last component.
    dlog_phi_dindependent = dlog_phi_dmoles[:, :-1] - dlog_phi_dmoles[:, -1:]
    dlog_fugacity_dindependent = dlog_fugacity_dmoles[:, :-1] - dlog_fugacity_dmoles[:, -1:]
    dmu_dindependent = dmu_dmoles[:, :-1] - dmu_dmoles[:, -1:]
    dvolume_dindependent = dvolume_dmoles[:-1] - dvolume_dmoles[-1:]

    fugacity = STANDARD_PRESSURE * torch.exp(log_fugacity)
    phi = torch.exp(log_phi)
    dphi_dlogits = phi[:, None] * dlog_phi_dlogits
    dphi_dindependent = phi[:, None] * dlog_phi_dindependent
    dphi_dmoles = phi[:, None] * dlog_phi_dmoles
    dphi_dt = phi * dlog_phi_dt
    dphi_dp = phi * dlog_phi_dp
    dfugacity_dlogits = fugacity[:, None] * dlog_fugacity_dlogits
    dfugacity_dindependent = fugacity[:, None] * dlog_fugacity_dindependent
    dfugacity_dmoles = fugacity[:, None] * dlog_fugacity_dmoles
    dfugacity_dt = fugacity * dlog_fugacity_dt
    dfugacity_dp = fugacity * dlog_fugacity_dp

    rt = gas_constant * state.temperature
    dreduced_mu_dlogits = dmu_dlogits / rt
    dreduced_mu_dindependent = dmu_dindependent / rt
    dreduced_mu_dmoles = dmu_dmoles / rt
    dreduced_mu_dt = dmu_dt / rt - chemical_potential / (gas_constant * state.temperature.square())
    dreduced_mu_dp = dmu_dp / rt

    return ThermodynamicDerivatives(
        dfugacity_coefficient_dlogits=dphi_dlogits,
        dfugacity_coefficient_dindependent_composition=dphi_dindependent,
        dfugacity_coefficient_dtemperature=dphi_dt,
        dfugacity_coefficient_dpressure=dphi_dp,
        dfugacity_coefficient_dmoles=dphi_dmoles,
        dlog_fugacity_coefficient_dlogits=dlog_phi_dlogits,
        dlog_fugacity_coefficient_dindependent_composition=dlog_phi_dindependent,
        dlog_fugacity_coefficient_dtemperature=dlog_phi_dt,
        dlog_fugacity_coefficient_dpressure=dlog_phi_dp,
        dlog_fugacity_coefficient_dmoles=dlog_phi_dmoles,
        dfugacity_dlogits=dfugacity_dlogits,
        dfugacity_dindependent_composition=dfugacity_dindependent,
        dfugacity_dtemperature=dfugacity_dt,
        dfugacity_dpressure=dfugacity_dp,
        dfugacity_dmoles=dfugacity_dmoles,
        dlog_fugacity_dlogits=dlog_fugacity_dlogits,
        dlog_fugacity_dindependent_composition=dlog_fugacity_dindependent,
        dlog_fugacity_dtemperature=dlog_fugacity_dt,
        dlog_fugacity_dpressure=dlog_fugacity_dp,
        dlog_fugacity_dmoles=dlog_fugacity_dmoles,
        dchemical_potential_dlogits=dmu_dlogits,
        dchemical_potential_dindependent_composition=dmu_dindependent,
        dchemical_potential_dtemperature=dmu_dt,
        dchemical_potential_dpressure=dmu_dp,
        dchemical_potential_dmoles=dmu_dmoles,
        dreduced_chemical_potential_dlogits=dreduced_mu_dlogits,
        dreduced_chemical_potential_dindependent_composition=dreduced_mu_dindependent,
        dreduced_chemical_potential_dtemperature=dreduced_mu_dt,
        dreduced_chemical_potential_dpressure=dreduced_mu_dp,
        dreduced_chemical_potential_dmoles=dreduced_mu_dmoles,
        dmolar_volume_dlogits=dvolume_dlogits,
        dmolar_volume_dindependent_composition=dvolume_dindependent,
        dmolar_volume_dtemperature=dvolume_dt,
        dmolar_volume_dpressure=dvolume_dp,
        dmolar_volume_dmoles=dvolume_dmoles,
        dgibbs_dtemperature=dg_dt,
        dgibbs_dpressure=dg_dp,
    )
