"""Parameter-driven GERG/EOS-CG multiparameter Helmholtz kernel.

This module implements the shared multiparameter Helmholtz structure used by
the GERG multi-fluid approximation and the EOS-CG multiparameter mixture
model. A model is only GERG-2008 or EOS-CG when supplied with the complete,
versioned coefficient set for that model; the constructors deliberately
require such parameters instead of silently substituting a generic mixture
backend.

The named GERG-2008 and EOS-CG-2021 parameterizations are defined by Kunz and
Wagner (2012), doi:10.1021/je300655b, and Neumann et al. (2023),
doi:10.1007/s10765-023-03263-6, respectively.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, overload

import torch
from torch import Tensor, nn

from torch_flash.constants import R
from torch_flash.exceptions import ConvergenceError
from torch_flash.types import PhaseKind, normalize_composition


@dataclass(frozen=True)
class MultiparameterMetadata:
    """Identity and validation scope of one multiparameter coefficient set.

    Attributes
    ----------
    model
        Exact published model or fitted-parameter identity.
    reference
        Defining bibliographic reference.
    version
        Version of the serialized coefficient set.
    validated_components
        Component inventory for which the parameterization is defined.
    """

    model: str
    reference: str
    version: str
    validated_components: tuple[str, ...]


@dataclass(frozen=True)
class HelmholtzTerms:
    """Power, exponential, Gaussian, and GERG-special terms.

    The full form is ``n*delta^d*tau^t*exp(-delta^l
    -eta*(delta-epsilon)^2-beta*(tau-gamma)^2
    -linear_density*(delta-linear_shift))``. Setting the optional arrays to
    zero recovers the power-exponential subset. The final linear-density
    factor is the binary departure form used by GERG-2008.

    Attributes
    ----------
    n, d, t, decay
        Term amplitudes, reduced-density exponents, inverse-reduced-temperature
        exponents, and exponential density powers.
    eta, epsilon
        Optional Gaussian density width and center arrays.
    beta, gamma
        Optional Gaussian temperature width and center arrays.
    linear_density, linear_shift
        Optional GERG linear-density exponential parameters.

    Notes
    -----
    Every present tensor has the same term-table shape. Pure tables typically
    use component rows; departure tables use component-pair rows.
    """

    n: Tensor
    d: Tensor
    t: Tensor
    decay: Tensor
    eta: Tensor | None = None
    epsilon: Tensor | None = None
    beta: Tensor | None = None
    gamma: Tensor | None = None
    linear_density: Tensor | None = None
    linear_shift: Tensor | None = None

    def __post_init__(self) -> None:
        if not (self.n.shape == self.d.shape == self.t.shape == self.decay.shape):
            raise ValueError("all Helmholtz term arrays must have equal shape")
        gaussian = (self.eta, self.epsilon, self.beta, self.gamma)
        if any(value is not None for value in gaussian) and not all(
            value is not None and value.shape == self.n.shape for value in gaussian
        ):
            raise ValueError("Gaussian arrays must all be present with the term-table shape")
        linear = (self.linear_density, self.linear_shift)
        if any(value is not None for value in linear) and not all(
            value is not None and value.shape == self.n.shape for value in linear
        ):
            raise ValueError("linear-density arrays must both have the term-table shape")


@dataclass(frozen=True)
class GaoBTerms:
    """Gao-B critical-region residual Helmholtz coefficient arrays.

    Attributes
    ----------
    n, d, t
        Term amplitude and reduced-density/reduced-temperature exponents.
    eta, epsilon, beta, gamma, b
        Critical-region shape parameters. Every tensor must have the same
        shape as ``n``.
    """

    n: Tensor
    d: Tensor
    t: Tensor
    eta: Tensor
    epsilon: Tensor
    beta: Tensor
    gamma: Tensor
    b: Tensor

    def __post_init__(self) -> None:
        arrays = (self.d, self.t, self.eta, self.epsilon, self.beta, self.gamma, self.b)
        if not all(value.shape == self.n.shape for value in arrays):
            raise ValueError("all Gao-B term arrays must have equal shape")


@dataclass(frozen=True)
class NonAnalyticTerms:
    """Span--Wagner non-analytic critical-region coefficient arrays.

    Attributes
    ----------
    n
        Term amplitudes.
    capital_a, capital_b, capital_c, capital_d
        Non-analytic shape coefficients.
    a, b, beta
        Critical exponents and crossover parameters. Every tensor must have
        the same shape as ``n``.
    """

    n: Tensor
    capital_a: Tensor
    capital_b: Tensor
    capital_c: Tensor
    capital_d: Tensor
    a: Tensor
    b: Tensor
    beta: Tensor

    def __post_init__(self) -> None:
        arrays = (
            self.capital_a,
            self.capital_b,
            self.capital_c,
            self.capital_d,
            self.a,
            self.b,
            self.beta,
        )
        if not all(value.shape == self.n.shape for value in arrays):
            raise ValueError("all non-analytic term arrays must have equal shape")


@dataclass(frozen=True)
class IdealHelmholtzTerms:
    """Canonical pure-fluid ideal Helmholtz term tables.

    Every component has lead, logarithmic, power, Planck--Einstein, and
    optional GERG sinh/cosh terms. ``gas_scale`` is the ratio between the gas
    constant of the original pure-fluid equation and the common mixture gas
    constant. It multiplies the density-independent part only, preserving the
    exact ideal-gas pressure limit.

    Attributes
    ----------
    lead_constant, lead_tau, log_tau, tau_log_tau
        One leading coefficient of each analytic form per component.
    power_n, power_t
        Amplitudes and exponents for pure power terms.
    planck_n, planck_theta
        Planck--Einstein amplitudes and characteristic-temperature ratios.
    gerg_n, gerg_theta, gerg_sign
        GERG hyperbolic-term amplitudes, arguments, and sinh/cosh selectors.
    gas_scale
        Per-component ratio of the source pure-fluid gas constant to the
        common mixture gas constant.
    """

    lead_constant: Tensor
    lead_tau: Tensor
    log_tau: Tensor
    tau_log_tau: Tensor
    power_n: Tensor
    power_t: Tensor
    planck_n: Tensor
    planck_theta: Tensor
    gerg_n: Tensor
    gerg_theta: Tensor
    gerg_sign: Tensor
    gas_scale: Tensor

    def __post_init__(self) -> None:
        component_shape = self.lead_constant.shape
        vectors = (
            self.lead_tau,
            self.log_tau,
            self.tau_log_tau,
            self.gas_scale,
        )
        if len(component_shape) != 1 or not all(
            value.shape == component_shape for value in vectors
        ):
            raise ValueError("all ideal Helmholtz lead arrays must have one value per component")
        paired = (
            (self.power_n, self.power_t),
            (self.planck_n, self.planck_theta),
            (self.gerg_n, self.gerg_theta, self.gerg_sign),
        )
        if not all(
            all(value.ndim == 2 and value.shape[0] == component_shape[0] for value in group)
            and all(value.shape == group[0].shape for value in group)
            for group in paired
        ):
            raise ValueError("ideal Helmholtz term tables must have one row per component")


@dataclass(frozen=True)
class _ResidualSeries:
    """Regular residual terms at fixed reduced temperature, one row per fluid or pair."""

    n: Tensor
    d: Tensor
    temperature_power: Tensor
    decay: Tensor
    eta: Tensor
    epsilon: Tensor
    thermal_exponent: Tensor
    linear_density: Tensor
    linear_shift: Tensor

    def evaluate(self, delta: Tensor, derivative: bool) -> Tensor:
        """Sum over the final term axis, keeping the component or pair axis."""
        delta = delta[..., None, None]
        # Kunz and Wagner (2012), Eqs. (14)-(15) and Tables B7-B8.
        # Neumann et al. (2023), Eq. (9) adds Gaussian departure terms.
        active_decay = self.decay != 0.0
        offset = delta - self.epsilon
        exponent = (
            -delta.pow(self.decay) * active_decay
            - self.eta * offset.square()
            - self.thermal_exponent
            - self.linear_density * (delta - self.linear_shift)
        )
        terms = self.n * delta.pow(self.d) * self.temperature_power * torch.exp(exponent)
        del exponent  # Release this state-by-term temporary before allocating the slope.
        if derivative:
            logarithmic_derivative = (
                self.d / delta
                - self.decay * delta.pow(self.decay - 1.0) * active_decay
                - 2.0 * self.eta * offset
                - self.linear_density
            )
            terms = terms * logarithmic_derivative
        return torch.sum(terms, dim=-1)


class MultiparameterEOS(nn.Module):
    """Autodifferentiable multiparameter Helmholtz equation of state.

    Parameters
    ----------
    names
        Canonical component names defining the final tensor axis.
    critical_temperature, critical_density, molar_mass
        Pure-component reducing constants in K, mol/m3, and kg/mol.
    pure_terms, departure_terms
        Pure residual and binary departure Helmholtz coefficient tables.
    beta_temperature, gamma_temperature, beta_volume, gamma_volume
        Symmetric binary reducing-function matrices.
    departure_scale
        Symmetric binary departure-function multipliers.
    metadata
        Exact model identity and supported-component scope.
    trainable
        Register coefficient arrays as trainable PyTorch parameters.
    gas_constant
        Model gas constant in J/(mol K).

    Notes
    -----
    Property kernels preserve leading batches and gradients. Density inversion
    and root selection are iterative; failure raises
    :class:`~torch_flash.exceptions.ConvergenceError`. Float64 is the
    reference precision, especially near critical or coalescing roots.
    """

    critical_temperature: Tensor
    critical_density: Tensor
    critical_pressure: Tensor
    acentric_factor: Tensor
    molar_mass: Tensor
    pure_n: Tensor
    pure_d: Tensor
    pure_t: Tensor
    pure_decay: Tensor
    pure_eta: Tensor
    pure_epsilon: Tensor
    pure_beta: Tensor
    pure_gamma: Tensor
    pure_linear_density: Tensor
    pure_linear_shift: Tensor
    departure_n: Tensor
    departure_d: Tensor
    departure_t: Tensor
    departure_decay: Tensor
    departure_eta: Tensor
    departure_epsilon: Tensor
    departure_beta: Tensor
    departure_gamma: Tensor
    departure_linear_density: Tensor
    departure_linear_shift: Tensor
    pure_gaob_n: Tensor
    pure_gaob_d: Tensor
    pure_gaob_t: Tensor
    pure_gaob_eta: Tensor
    pure_gaob_epsilon: Tensor
    pure_gaob_beta: Tensor
    pure_gaob_gamma: Tensor
    pure_gaob_b: Tensor
    pure_nonanalytic_n: Tensor
    pure_nonanalytic_capital_a: Tensor
    pure_nonanalytic_capital_b: Tensor
    pure_nonanalytic_capital_c: Tensor
    pure_nonanalytic_capital_d: Tensor
    pure_nonanalytic_a: Tensor
    pure_nonanalytic_b: Tensor
    pure_nonanalytic_beta: Tensor
    beta_temperature: Tensor
    gamma_temperature: Tensor
    beta_volume: Tensor
    gamma_volume: Tensor
    departure_scale: Tensor
    gas_constant: Tensor
    ideal_lead_constant: Tensor
    ideal_lead_tau: Tensor
    ideal_log_tau: Tensor
    ideal_tau_log_tau: Tensor
    ideal_power_n: Tensor
    ideal_power_t: Tensor
    ideal_planck_n: Tensor
    ideal_planck_theta: Tensor
    ideal_gerg_n: Tensor
    ideal_gerg_theta: Tensor
    ideal_gerg_sign: Tensor
    ideal_gas_scale: Tensor
    _upper_triangle: Tensor
    _critical_temperature_pair: Tensor
    _inverse_density_pair: Tensor

    def __init__(
        self,
        names: tuple[str, ...],
        critical_temperature: Tensor,
        critical_density: Tensor,
        molar_mass: Tensor,
        pure_terms: HelmholtzTerms,
        departure_terms: HelmholtzTerms,
        beta_temperature: Tensor,
        gamma_temperature: Tensor,
        beta_volume: Tensor,
        gamma_volume: Tensor,
        departure_scale: Tensor,
        metadata: MultiparameterMetadata,
        *,
        trainable: bool = False,
        gas_constant: float = R,
        pure_gaob_terms: GaoBTerms | None = None,
        pure_nonanalytic_terms: NonAnalyticTerms | None = None,
        ideal_terms: IdealHelmholtzTerms | None = None,
        critical_pressure: Tensor | None = None,
        acentric_factor: Tensor | None = None,
    ) -> None:
        super().__init__()
        ncomponents = len(names)
        if pure_terms.n.shape[0] != ncomponents:
            raise ValueError("pure term table must have one row per component")
        expected_pair = (ncomponents, ncomponents)
        if departure_terms.n.shape[:2] != expected_pair:
            raise ValueError("departure term table must start with (component, component)")
        for matrix in (
            beta_temperature,
            gamma_temperature,
            beta_volume,
            gamma_volume,
            departure_scale,
        ):
            if matrix.shape != expected_pair:
                raise ValueError("all multiparameter interaction matrices must be square")
        self.names = names
        self.metadata = metadata
        self.register_buffer(
            "gas_constant",
            critical_temperature.new_tensor(gas_constant),
        )
        self.register_buffer("critical_temperature", critical_temperature.clone())
        self.register_buffer("critical_density", critical_density.clone())
        self.register_buffer(
            "critical_pressure",
            (
                torch.full_like(critical_temperature, torch.nan)
                if critical_pressure is None
                else critical_pressure.clone()
            ),
        )
        self.register_buffer(
            "acentric_factor",
            (
                torch.full_like(critical_temperature, torch.nan)
                if acentric_factor is None
                else acentric_factor.clone()
            ),
        )
        self.register_buffer("molar_mass", molar_mass.clone())
        self._store_terms("pure", pure_terms, trainable)
        self._store_terms("departure", departure_terms, trainable)
        self._store_gaob_terms(pure_gaob_terms, ncomponents, critical_temperature, trainable)
        self._store_nonanalytic_terms(
            pure_nonanalytic_terms, ncomponents, critical_temperature, trainable
        )
        # Padded absent critical terms are common in GERG parameter documents.
        # Keep trainable tables active because a caller may intentionally fit a
        # coefficient initialized at zero; immutable all-zero tables can bypass
        # otherwise relatively expensive critical-term algebra.
        self._has_gaob_terms = trainable or bool(torch.count_nonzero(self.pure_gaob_n))
        self._has_nonanalytic_terms = trainable or bool(
            torch.count_nonzero(self.pure_nonanalytic_n)
        )
        self._store_ideal_terms(ideal_terms, ncomponents, critical_temperature, trainable)
        self._store_parameter("beta_temperature", beta_temperature, trainable)
        self._store_parameter("gamma_temperature", gamma_temperature, trainable)
        self._store_parameter("beta_volume", beta_volume, trainable)
        self._store_parameter("gamma_volume", gamma_volume, trainable)
        self._store_parameter("departure_scale", departure_scale, trainable)
        self.register_buffer(
            "_upper_triangle",
            torch.triu(torch.ones_like(beta_temperature), diagonal=1),
        )
        self.register_buffer(
            "_critical_temperature_pair",
            torch.sqrt(critical_temperature[:, None] * critical_temperature[None, :]),
        )
        self.register_buffer(
            "_inverse_density_pair",
            0.125
            * (
                critical_density[:, None].pow(-1.0 / 3.0)
                + critical_density[None, :].pow(-1.0 / 3.0)
            ).pow(3),
        )

    def _store_parameter(self, name: str, value: Tensor, trainable: bool) -> None:
        if trainable:
            setattr(self, name, nn.Parameter(value.clone()))
        else:
            self.register_buffer(name, value.clone())

    def _store_terms(self, prefix: str, terms: HelmholtzTerms, trainable: bool) -> None:
        self._store_parameter(f"{prefix}_n", terms.n, trainable)
        self.register_buffer(f"{prefix}_d", terms.d.clone())
        self.register_buffer(f"{prefix}_t", terms.t.clone())
        self.register_buffer(f"{prefix}_decay", terms.decay.clone())
        for name in ("eta", "epsilon", "beta", "gamma", "linear_density", "linear_shift"):
            value = getattr(terms, name)
            self.register_buffer(
                f"{prefix}_{name}",
                torch.zeros_like(terms.n) if value is None else value.clone(),
            )

    def _store_gaob_terms(
        self,
        terms: GaoBTerms | None,
        ncomponents: int,
        like: Tensor,
        trainable: bool,
    ) -> None:
        if terms is None:
            zeros = like.new_zeros((ncomponents, 1))
            terms = GaoBTerms(zeros, zeros, zeros, zeros, zeros, zeros, zeros, zeros + 1.0)
        if terms.n.shape[0] != ncomponents:
            raise ValueError("Gao-B term table must have one row per component")
        self._store_parameter("pure_gaob_n", terms.n, trainable)
        for name in ("d", "t", "eta", "epsilon", "beta", "gamma", "b"):
            self.register_buffer(f"pure_gaob_{name}", getattr(terms, name).clone())

    def _store_nonanalytic_terms(
        self,
        terms: NonAnalyticTerms | None,
        ncomponents: int,
        like: Tensor,
        trainable: bool,
    ) -> None:
        if terms is None:
            zeros = like.new_zeros((ncomponents, 1))
            ones = zeros + 1.0
            terms = NonAnalyticTerms(zeros, zeros, zeros, zeros, zeros, ones, ones, ones)
        if terms.n.shape[0] != ncomponents:
            raise ValueError("non-analytic term table must have one row per component")
        self._store_parameter("pure_nonanalytic_n", terms.n, trainable)
        for name in ("capital_a", "capital_b", "capital_c", "capital_d", "a", "b", "beta"):
            self.register_buffer(f"pure_nonanalytic_{name}", getattr(terms, name).clone())

    def _store_ideal_terms(
        self,
        terms: IdealHelmholtzTerms | None,
        ncomponents: int,
        like: Tensor,
        trainable: bool,
    ) -> None:
        self.has_ideal_terms = terms is not None
        if terms is None:
            vector = like.new_zeros(ncomponents)
            table = like.new_zeros((ncomponents, 1))
            terms = IdealHelmholtzTerms(
                vector,
                vector,
                vector,
                vector,
                table,
                table,
                table,
                table + 1.0,
                table,
                table + 1.0,
                table,
                vector + 1.0,
            )
        if terms.lead_constant.shape != (ncomponents,):
            raise ValueError("ideal Helmholtz tables must have one row per component")
        for name in (
            "lead_constant",
            "lead_tau",
            "log_tau",
            "tau_log_tau",
            "power_n",
            "planck_n",
            "gerg_n",
        ):
            self._store_parameter(f"ideal_{name}", getattr(terms, name), trainable)
        for name in (
            "power_t",
            "planck_theta",
            "gerg_theta",
            "gerg_sign",
            "gas_scale",
        ):
            self.register_buffer(f"ideal_{name}", getattr(terms, name).clone())

    def _reducing_functions_normalized(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Evaluate reducing functions for an already normalized composition."""
        xi = x[..., :, None]
        xj = x[..., None, :]
        # The pair contribution vanishes if both species are absent. Retain
        # the one-sided derivative when only one mole fraction vanishes.
        absent = (xi == 0) & (xj == 0)
        # Kunz and Wagner (2012), Eqs. (16)-(17). Neumann et al. (2023), Eqs. (5)-(6).
        pair_fraction_t = (
            2.0
            * xi
            * xj
            * self.beta_temperature
            * self.gamma_temperature
            * (xi + xj)
            / (self.beta_temperature.square() * xi + xj).masked_fill(absent, 1.0)
        )
        pair_fraction_v = (
            2.0
            * xi
            * xj
            * self.beta_volume
            * self.gamma_volume
            * (xi + xj)
            / (self.beta_volume.square() * xi + xj).masked_fill(absent, 1.0)
        )
        reducing_temperature = torch.sum(
            x.square() * self.critical_temperature,
            dim=-1,
        ) + torch.sum(
            self._upper_triangle * pair_fraction_t * self._critical_temperature_pair,
            dim=(-2, -1),
        )
        inverse_reducing_density = torch.sum(
            x.square() / self.critical_density,
            dim=-1,
        ) + torch.sum(
            self._upper_triangle * pair_fraction_v * self._inverse_density_pair,
            dim=(-2, -1),
        )
        return reducing_temperature, inverse_reducing_density.reciprocal()

    def reducing_functions(self, composition: Tensor) -> tuple[Tensor, Tensor]:
        """Evaluate composition-dependent mixture reducing functions.

        Parameters
        ----------
        composition
            Mole fractions with components on the final axis.

        Returns
        -------
        tuple
            Reducing temperature in K and reducing molar density in mol/m3,
            with the broadcast leading shape.
        """
        return self._reducing_functions_normalized(normalize_composition(composition))

    def _departure_rows(self) -> tuple[Tensor, Tensor]:
        """Gather each pair once. Keep zero coefficients when they can vary."""
        coefficients = self.departure_n
        if (
            torch.compiler.is_compiling()
            or coefficients.requires_grad
            or torch.autograd.forward_ad.unpack_dual(coefficients).tangent is not None
        ):
            i, j = torch.triu_indices(
                len(self.names), len(self.names), offset=1, device=coefficients.device
            )
            return i, j

        # Select from the live buffer, including after a parameter-table reload.
        active = coefficients.ne(0).any(dim=-1) & self._upper_triangle.bool()
        i, j = torch.nonzero(active, as_tuple=True)
        return i, j

    def _prepare_residual(
        self, tau: Tensor, x: Tensor, *, derivative: bool
    ) -> Callable[[Tensor], Tensor]:
        """Reuse temperature powers and pair weights across a density solve."""
        scaled_tau = tau[..., None, None]
        pure = _ResidualSeries(
            self.pure_n,
            self.pure_d,
            scaled_tau.pow(self.pure_t),
            self.pure_decay,
            self.pure_eta,
            self.pure_epsilon,
            self.pure_beta * (scaled_tau - self.pure_gamma).square(),
            self.pure_linear_density,
            self.pure_linear_shift,
        )

        if len(self.names) <= 2:
            # Contiguous view of the sole binary pair (empty for a pure fluid).
            rows: tuple[int, slice] | tuple[Tensor, Tensor] = (0, slice(1, 2))
            weights = x[..., :1] * x[..., 1:2]
        else:
            i, j = self._departure_rows()
            rows = i, j
            weights = x[..., i] * x[..., j]
        # Kunz and Wagner (2012), Eq. (10). Neumann et al. (2023), Eqs. (3), (8).
        weights = weights * self.departure_scale[rows]
        departure = _ResidualSeries(
            self.departure_n[rows],
            self.departure_d[rows],
            scaled_tau.pow(self.departure_t[rows]),
            self.departure_decay[rows],
            self.departure_eta[rows],
            self.departure_epsilon[rows],
            self.departure_beta[rows] * (scaled_tau - self.departure_gamma[rows]).square(),
            self.departure_linear_density[rows],
            self.departure_linear_shift[rows],
        )

        def evaluate(delta: Tensor) -> Tensor:
            pure_values = pure.evaluate(delta, derivative)
            if self._has_gaob_terms:
                gaob = self._evaluate_gaob_delta if derivative else self._evaluate_gaob
                pure_values = pure_values + gaob(delta, tau)
            if self._has_nonanalytic_terms:
                critical = (
                    self._evaluate_nonanalytic_delta if derivative else self._evaluate_nonanalytic
                )
                pure_values = pure_values + critical(delta, tau)
            mixture = torch.sum(x * pure_values, dim=-1)
            return mixture + torch.sum(weights * departure.evaluate(delta, derivative), dim=-1)

        return evaluate

    def _evaluate_gaob(self, delta: Tensor, tau: Tensor) -> Tensor:
        delta = delta[(..., None, None)]
        tau = tau[(..., None, None)]
        exponent = (
            self.pure_gaob_d * torch.log(delta)
            + self.pure_gaob_t * torch.log(tau)
            + self.pure_gaob_eta * (delta - self.pure_gaob_epsilon).square()
            + (
                self.pure_gaob_beta * (tau - self.pure_gaob_gamma).square() + self.pure_gaob_b
            ).reciprocal()
        )
        return torch.sum(self.pure_gaob_n * torch.exp(exponent), dim=-1)

    def _evaluate_gaob_delta(self, delta: Tensor, tau: Tensor) -> Tensor:
        """Evaluate the Gao-B residual derivative with respect to delta."""
        delta = delta[(..., None, None)]
        tau = tau[(..., None, None)]
        exponent = (
            self.pure_gaob_d * torch.log(delta)
            + self.pure_gaob_t * torch.log(tau)
            + self.pure_gaob_eta * (delta - self.pure_gaob_epsilon).square()
            + (
                self.pure_gaob_beta * (tau - self.pure_gaob_gamma).square() + self.pure_gaob_b
            ).reciprocal()
        )
        terms = self.pure_gaob_n * torch.exp(exponent)
        logarithmic_derivative = self.pure_gaob_d / delta + 2.0 * self.pure_gaob_eta * (
            delta - self.pure_gaob_epsilon
        )
        return torch.sum(terms * logarithmic_derivative, dim=-1)

    def _evaluate_nonanalytic(self, delta: Tensor, tau: Tensor) -> Tensor:
        delta = delta[(..., None, None)]
        tau = tau[(..., None, None)]
        delta_offset = delta - 1.0
        delta_squared = delta_offset.square().clamp_min(torch.finfo(delta.dtype).tiny)
        tau_offset = tau - 1.0
        psi = torch.exp(
            -self.pure_nonanalytic_capital_c * delta_squared
            - self.pure_nonanalytic_capital_d * tau_offset.square()
        )
        theta = -tau_offset + self.pure_nonanalytic_capital_a * delta_squared.pow(
            0.5 / self.pure_nonanalytic_beta
        )
        capital_delta = theta.square() + self.pure_nonanalytic_capital_b * delta_squared.pow(
            self.pure_nonanalytic_a
        )
        return torch.sum(
            self.pure_nonanalytic_n * delta * psi * capital_delta.pow(self.pure_nonanalytic_b),
            dim=-1,
        )

    def _evaluate_nonanalytic_delta(self, delta: Tensor, tau: Tensor) -> Tensor:
        """Evaluate the nonanalytic critical-term derivative with respect to delta."""
        delta = delta[(..., None, None)]
        tau = tau[(..., None, None)]
        delta_offset = delta - 1.0
        raw_delta_squared = delta_offset.square()
        tiny = torch.finfo(delta.dtype).tiny
        delta_squared = raw_delta_squared.clamp_min(tiny)
        delta_squared_derivative = torch.where(
            raw_delta_squared > tiny,
            2.0 * delta_offset,
            torch.zeros_like(delta_offset),
        )
        tau_offset = tau - 1.0
        psi = torch.exp(
            -self.pure_nonanalytic_capital_c * delta_squared
            - self.pure_nonanalytic_capital_d * tau_offset.square()
        )
        theta_power = 0.5 / self.pure_nonanalytic_beta
        theta = -tau_offset + self.pure_nonanalytic_capital_a * delta_squared.pow(theta_power)
        theta_derivative = (
            self.pure_nonanalytic_capital_a
            * theta_power
            * delta_squared.pow(theta_power - 1.0)
            * delta_squared_derivative
        )
        capital_delta = theta.square() + self.pure_nonanalytic_capital_b * delta_squared.pow(
            self.pure_nonanalytic_a
        )
        capital_delta_derivative = (
            2.0 * theta * theta_derivative
            + self.pure_nonanalytic_capital_b
            * self.pure_nonanalytic_a
            * delta_squared.pow(self.pure_nonanalytic_a - 1.0)
            * delta_squared_derivative
        )
        capital_delta_safe = capital_delta.clamp_min(tiny)
        capital_delta_power = capital_delta_safe.pow(self.pure_nonanalytic_b)
        psi_log_derivative = -self.pure_nonanalytic_capital_c * delta_squared_derivative
        derivative = (
            self.pure_nonanalytic_n
            * psi
            * (
                capital_delta_power
                + delta
                * (
                    psi_log_derivative * capital_delta_power
                    + self.pure_nonanalytic_b
                    * capital_delta_safe.pow(self.pure_nonanalytic_b - 1.0)
                    * capital_delta_derivative
                )
            )
        )
        return torch.sum(derivative, dim=-1)

    def alpha_residual(
        self, temperature: Tensor, molar_density: Tensor, composition: Tensor
    ) -> Tensor:
        """Evaluate dimensionless molar residual Helmholtz energy.

        Parameters
        ----------
        temperature
            Temperature in K.
        molar_density
            Molar density in mol/m3.
        composition
            Mole fractions with components on the final axis.

        Returns
        -------
        Tensor
            Dimensionless ``alpha^r = a^r/(RT)``.
        """
        x = normalize_composition(composition)
        reducing_temperature, reducing_density = self._reducing_functions_normalized(x)
        # Kunz and Wagner (2012), Eq. (11). Neumann et al. (2023), Eq. (4).
        tau = reducing_temperature / temperature
        delta = molar_density / reducing_density
        return self._prepare_residual(tau, x, derivative=False)(delta)

    def alpha_residual_delta(
        self, temperature: Tensor, molar_density: Tensor, composition: Tensor
    ) -> Tensor:
        """Return the residual Helmholtz derivative with respect to reduced density."""
        x = normalize_composition(composition)
        reducing_temperature, reducing_density = self._reducing_functions_normalized(x)
        tau = reducing_temperature / temperature
        delta = molar_density / reducing_density
        return self._alpha_residual_delta_reduced(delta, tau, x)

    def _alpha_residual_delta_reduced(
        self,
        delta: Tensor,
        tau: Tensor,
        x: Tensor,
    ) -> Tensor:
        """Evaluate ``d(alpha_r)/d(delta)`` from reduced state variables."""
        return self._prepare_residual(tau, x, derivative=True)(delta)

    def alpha_ideal(
        self, temperature: Tensor, molar_density: Tensor, composition: Tensor
    ) -> Tensor:
        """Evaluate dimensionless molar ideal-gas Helmholtz energy.

        Parameters
        ----------
        temperature
            Temperature in K.
        molar_density
            Molar density in mol/m3.
        composition
            Mole fractions with components on the final axis.

        Returns
        -------
        Tensor
            Dimensionless ideal contribution ``alpha^0``.

        Raises
        ------
        RuntimeError
            If the model was constructed without ideal Helmholtz terms.
        """
        if not self.has_ideal_terms:
            raise RuntimeError("this multiparameter model has no ideal Helmholtz coefficient table")
        x = normalize_composition(composition)
        tau = self.critical_temperature / temperature[..., None]
        log_tau = torch.log(tau)
        thermal = (
            self.ideal_lead_constant
            + self.ideal_lead_tau * tau
            + self.ideal_log_tau * log_tau
            + self.ideal_tau_log_tau * tau * log_tau
            + torch.sum(
                self.ideal_power_n * tau[..., :, None].pow(self.ideal_power_t),
                dim=-1,
            )
        )
        planck_argument = self.ideal_planck_theta * tau[..., :, None]
        thermal = thermal + torch.sum(
            self.ideal_planck_n * torch.log(-torch.expm1(-planck_argument)),
            dim=-1,
        )
        gerg_argument = (self.ideal_gerg_theta * tau[..., :, None]).abs()
        safe_argument = gerg_argument.clamp_min(torch.finfo(gerg_argument.dtype).tiny)
        log_two = torch.log(safe_argument.new_tensor(2.0))
        log_sinh = safe_argument + torch.log(-torch.expm1(-2.0 * safe_argument)) - log_two
        log_cosh = torch.logaddexp(safe_argument, -safe_argument) - log_two
        gerg_value = torch.where(self.ideal_gerg_sign > 0.0, log_sinh, -log_cosh)
        thermal = thermal + torch.sum(self.ideal_gerg_n * gerg_value, dim=-1)
        pure = (
            torch.log(molar_density[..., None] / self.critical_density)
            + self.ideal_gas_scale * thermal
        )
        return torch.sum(x * pure + torch.special.xlogy(x, x), dim=-1)

    def alpha_total(
        self, temperature: Tensor, molar_density: Tensor, composition: Tensor
    ) -> Tensor:
        """Evaluate total dimensionless molar Helmholtz energy.

        Parameters
        ----------
        temperature
            Temperature in K.
        molar_density
            Molar density in mol/m3.
        composition
            Mole fractions on the final axis.

        Returns
        -------
        Tensor
            ``alpha^0 + alpha^r``.
        """
        return self.alpha_ideal(temperature, molar_density, composition) + self.alpha_residual(
            temperature, molar_density, composition
        )

    def residual_helmholtz_rt(self, temperature: Tensor, volume: Tensor, moles: Tensor) -> Tensor:
        """Evaluate extensive reduced residual Helmholtz energy.

        Parameters
        ----------
        temperature
            Temperature in K.
        volume
            Total volume in m3.
        moles
            Component amounts in mol on the final axis.

        Returns
        -------
        Tensor
            Dimensionless extensive ``A^R/(RT)``.
        """
        total = moles.sum(dim=-1)
        x = moles / total[..., None]
        density = total / volume
        return total * self.alpha_residual(temperature, density, x)

    def helmholtz_rt(self, temperature: Tensor, volume: Tensor, moles: Tensor) -> Tensor:
        """Evaluate extensive total reduced Helmholtz energy.

        Parameters
        ----------
        temperature
            Temperature in K.
        volume
            Total volume in m3.
        moles
            Component amounts in mol on the final axis.

        Returns
        -------
        Tensor
            Dimensionless extensive ``A/(RT)``.
        """
        total = moles.sum(dim=-1)
        x = moles / total[..., None]
        return total * self.alpha_total(temperature, total / volume, x)

    def molar_helmholtz_energy(
        self, temperature: Tensor, molar_density: Tensor, composition: Tensor
    ) -> Tensor:
        """Return total molar Helmholtz energy.

        Parameters
        ----------
        temperature, molar_density, composition
            Temperature in K, density in mol/m3, and final-axis mole fractions.

        Returns
        -------
        Tensor
            Molar Helmholtz energy in J/mol.
        """
        return (
            self.gas_constant
            * temperature
            * self.alpha_total(temperature, molar_density, composition)
        )

    def molar_entropy(
        self, temperature: Tensor, molar_density: Tensor, composition: Tensor
    ) -> Tensor:
        """Return total molar entropy by temperature differentiation.

        Parameters
        ----------
        temperature, molar_density, composition
            Temperature in K, fixed density in mol/m3, and mole fractions.

        Returns
        -------
        Tensor
            Molar entropy in J/(mol K).
        """
        return self._helmholtz_and_entropy(temperature, molar_density, composition)[1]

    def _helmholtz_and_entropy(
        self, temperature: Tensor, molar_density: Tensor, composition: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Retain the Helmholtz value when differentiating it at fixed density."""

        def energy(t: Tensor) -> tuple[Tensor, Tensor]:
            helmholtz = self.molar_helmholtz_energy(t, molar_density, composition)
            return helmholtz.sum(), helmholtz

        # A shared temperature needs one partial derivative per state. Expanding
        # before grad prevents the reverse pass from summing different states.
        batch = torch.broadcast_shapes(
            temperature.shape, molar_density.shape, composition.shape[:-1]
        )
        derivative, helmholtz = torch.func.grad(energy, has_aux=True)(temperature.expand(batch))
        return helmholtz, -derivative

    def molar_internal_energy(
        self, temperature: Tensor, molar_density: Tensor, composition: Tensor
    ) -> Tensor:
        """Return total molar internal energy.

        Parameters
        ----------
        temperature, molar_density, composition
            Temperature in K, density in mol/m3, and mole fractions.

        Returns
        -------
        Tensor
            Molar internal energy in J/mol.
        """
        helmholtz, entropy = self._helmholtz_and_entropy(temperature, molar_density, composition)
        return helmholtz + temperature * entropy

    def molar_heat_capacity_cv(
        self, temperature: Tensor, molar_density: Tensor, composition: Tensor
    ) -> Tensor:
        """Return isochoric molar heat capacity.

        Parameters
        ----------
        temperature, molar_density, composition
            Temperature in K, fixed density in mol/m3, and mole fractions.

        Returns
        -------
        Tensor
            ``C_v`` in J/(mol K).
        """
        batch = torch.broadcast_shapes(
            temperature.shape, molar_density.shape, composition.shape[:-1]
        )
        derivative: Tensor = torch.func.grad(
            lambda current: self.molar_internal_energy(
                current,
                molar_density,
                composition,
            ).sum()
        )(temperature.expand(batch))
        return derivative

    def molar_heat_capacity_cp(
        self, temperature: Tensor, molar_density: Tensor, composition: Tensor
    ) -> Tensor:
        """Return isobaric molar heat capacity from Helmholtz derivatives.

        Parameters
        ----------
        temperature, molar_density, composition
            Temperature in K, density in mol/m3, and mole fractions.

        Returns
        -------
        Tensor
            ``C_p`` in J/(mol K).
        """
        return self._heat_capacities_and_slope(temperature, molar_density, composition)[1]

    def _heat_capacities_and_slope(
        self, temperature: Tensor, molar_density: Tensor, composition: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return Cv, Cp and the isothermal pressure derivative with respect to density."""
        cv = self.molar_heat_capacity_cv(temperature, molar_density, composition)

        def pressure_sum(t: Tensor, density: Tensor) -> Tensor:
            return self.pressure(t, density.reciprocal(), composition).sum()

        dp_dt, dp_drho = torch.func.grad(pressure_sum, argnums=(0, 1))(
            temperature.expand_as(cv), molar_density.expand_as(cv)
        )
        # Neumann et al. (2023), Table 1, Eq. (12), expressed with pressure derivatives.
        cp = cv + temperature * dp_dt.square() / (molar_density.square() * dp_drho)
        return cv, cp, dp_drho

    def molar_enthalpy(
        self, temperature: Tensor, molar_density: Tensor, composition: Tensor
    ) -> Tensor:
        """Return total molar enthalpy.

        Parameters
        ----------
        temperature, molar_density, composition
            Temperature in K, density in mol/m3, and mole fractions.

        Returns
        -------
        Tensor
            Molar enthalpy in J/mol.
        """
        volume = molar_density.reciprocal()
        return (
            self.molar_internal_energy(temperature, molar_density, composition)
            + self.pressure(temperature, volume, composition) * volume
        )

    def molar_gibbs_energy(
        self, temperature: Tensor, molar_density: Tensor, composition: Tensor
    ) -> Tensor:
        """Return total molar Gibbs energy.

        Parameters
        ----------
        temperature, molar_density, composition
            Temperature in K, density in mol/m3, and mole fractions.

        Returns
        -------
        Tensor
            Molar Gibbs energy in J/mol.
        """
        volume = molar_density.reciprocal()
        return (
            self.molar_helmholtz_energy(temperature, molar_density, composition)
            + self.pressure(temperature, volume, composition) * volume
        )

    def chemical_potentials(
        self, temperature: Tensor, molar_volume: Tensor, composition: Tensor
    ) -> Tensor:
        """Return total component chemical potentials.

        Parameters
        ----------
        temperature
            Temperature in K.
        molar_volume
            Homogeneous molar volume in m3/mol.
        composition
            Mole fractions on the final axis.

        Returns
        -------
        Tensor
            Component chemical potentials in J/mol.
        """
        x = normalize_composition(composition)
        batch = torch.broadcast_shapes(temperature.shape, molar_volume.shape, x.shape[:-1])
        reduced: Tensor = torch.func.grad(
            lambda moles: self.helmholtz_rt(
                temperature,
                molar_volume,
                moles,
            ).sum()
        )(x.expand(*batch, x.shape[-1]))
        return (self.gas_constant * temperature)[..., None] * reduced

    def speed_of_sound(
        self, temperature: Tensor, molar_density: Tensor, composition: Tensor
    ) -> Tensor:
        """Return homogeneous-phase speed of sound.

        Parameters
        ----------
        temperature, molar_density, composition
            Temperature in K, density in mol/m3, and mole fractions.

        Returns
        -------
        Tensor
            Speed of sound in m/s.
        """
        x = normalize_composition(composition)
        cv, cp, dp_drho = self._heat_capacities_and_slope(temperature, molar_density, x)
        mixture_molar_mass = torch.sum(x * self.molar_mass, dim=-1)
        # Neumann et al. (2023), Table 1, Eq. (13), with molar density and molar mass.
        return torch.sqrt((cp / cv) * dp_drho / mixture_molar_mass)

    def pressure(self, temperature: Tensor, molar_volume: Tensor, composition: Tensor) -> Tensor:
        """Return pressure from the exact residual-Helmholtz density derivative."""
        x = normalize_composition(composition)
        molar_density = molar_volume.reciprocal()
        reducing_temperature, reducing_density = self._reducing_functions_normalized(x)
        delta = molar_density / reducing_density
        tau = reducing_temperature / temperature
        alpha_delta = self._alpha_residual_delta_reduced(delta, tau, x)
        # Kunz and Wagner (2012), Eq. (18). Neumann et al. (2023), Eq. (11).
        return self.gas_constant * temperature * molar_density * (1.0 + delta * alpha_delta)

    def _density_residual(
        self, temperature: Tensor, pressure: Tensor, x: Tensor
    ) -> Callable[[Tensor], Tensor]:
        """Prepare a relative pressure residual for one fixed T, P and feed."""
        if (
            type(self) is not MultiparameterEOS
            or "pressure" in vars(self)
            or "reducing_functions" in vars(self)
        ):

            def custom(current: Tensor) -> Tensor:
                return (self.pressure(temperature, torch.exp(-current), x) - pressure) / pressure

            return custom

        # The caller already validated the feed. Match pressure's second
        # normalization without another device-to-host validation barrier.
        x = x / x.sum(dim=-1, keepdim=True)
        reducing_temperature, reducing_density = self._reducing_functions_normalized(x)
        tau = reducing_temperature / temperature
        rt = self.gas_constant * temperature
        evaluate = self._prepare_residual(tau, x, derivative=True)

        def residual(current: Tensor) -> Tensor:
            density = torch.exp(-current).reciprocal()
            delta = density / reducing_density
            alpha_delta = evaluate(delta)
            return (rt * density * (1.0 + delta * alpha_delta) - pressure) / pressure

        return residual

    def _restore_density_derivatives(
        self,
        log_density: Tensor,
        residual: Callable[[Tensor], Tensor],
        temperature: Tensor,
        pressure: Tensor,
        composition: Tensor,
    ) -> Tensor:
        """Differentiate a converged simple root without recording its search."""
        inputs = (temperature, pressure, composition, *self.parameters())
        # A forward tangent can be present even with requires_grad=False.
        if not any(
            value.requires_grad or torch.autograd.forward_ad.unpack_dual(value).tangent is not None
            for value in inputs
        ):
            return log_density

        def sum_with_values(current: Tensor) -> tuple[Tensor, Tensor]:
            # Independent states have a diagonal residual Jacobian.
            values = residual(current)
            return values.sum(), values

        # At a simple root the map u -> u - F(u)/F'(u*) has vanishing
        # u-derivative. With the slope held fixed, each pass recovers one
        # more derivative. Three passes preserve the third derivatives of
        # two Newton steps without building a graph for the pressure slope.
        slope, (_, value) = torch.func.grad_and_value(sum_with_values, has_aux=True)(log_density)
        slope = slope.detach()
        log_density = log_density - value / slope
        for _ in range(2):
            log_density = log_density - residual(log_density) / slope
        return log_density

    @staticmethod
    @torch.no_grad()
    def _bracketed_log_densities(grid: Tensor, residual: Callable[[Tensor], Tensor]) -> Tensor:
        """Refine every finite sign change together, in ascending density order."""
        values = residual(grid)
        finite = torch.isfinite(values)
        zero = values == 0.0
        crossing = torch.signbit(values[:-1]) != torch.signbit(values[1:])
        valid = finite[:-1] & finite[1:] & (crossing | zero[:-1] | zero[1:])
        if not bool(valid.any()):
            raise ConvergenceError("multiparameter density solve did not converge")

        left, right = grid[:-1][valid], grid[1:][valid]
        previous, current = left, right
        left_value, value = values[:-1][valid], values[1:][valid]
        previous_value = left_value
        # The secant uses consecutive evaluations, while the sign bracket
        # remains valid even if an extrapolation leaves the interval. Reserve
        # the full bisection budget for flat or nearly coincident roots.
        for step in range(12 + 80):
            midpoint = (left + right) * 0.5
            done = (value.abs() <= 1.0e-13) | (midpoint == left) | (midpoint == right)
            if bool(done.all()):
                break
            candidate = midpoint
            if step < 12:
                secant = current - value * (current - previous) / (value - previous_value)
                inside = (secant >= left) & (secant <= right) & (secant != current)
                candidate = torch.where(inside, secant, midpoint)
            previous, previous_value = current, value
            current = torch.where(done, current, candidate)
            value = residual(current)
            move_right = torch.signbit(left_value) != torch.signbit(value)
            right = torch.where(move_right, current, right)
            left = torch.where(move_right, left, current)
            left_value = torch.where(move_right, left_value, value)

        # At machine precision use the rounded bracket midpoint as in
        # bisection. Which endpoint was visited last depends on the secant.
        if bool((value.abs() > 1.0e-13).any()):
            current = torch.where(value.abs() <= 1.0e-13, current, (left + right) * 0.5)
            value = residual(current)
        # A discontinuity can bracket a sign change without a pressure root.
        roots = current[torch.isfinite(value) & (value.abs() <= 1.0e-8)]
        if roots.numel() == 0:
            raise ConvergenceError("multiparameter density solve did not find an admissible root")
        if roots.numel() > 1:
            separated = torch.expm1(roots[1:] - roots[:-1]).abs() > 1.0e-8
            roots = torch.cat((roots[:1], roots[1:][separated]))
        return roots.detach()

    @torch.no_grad()
    def _admissible_density_roots(
        self,
        temperature: Tensor,
        pressure: Tensor,
        composition: Tensor,
        log_density: Tensor,
        residual: Callable[[Tensor], Tensor],
    ) -> Tensor:
        """Check local mechanical and thermal stability at fixed composition."""
        density = torch.exp(-log_density).reciprocal()
        native = (
            type(self) is MultiparameterEOS
            and "pressure" not in vars(self)
            and "molar_heat_capacity_cv" not in vars(self)
            and not torch.is_inference_mode_enabled()
        )
        # Gernert et al. (2014), Eqs. (51)-(52), require a positive isothermal
        # pressure slope. Convert d[(P_eos - P)/P]/d ln(rho) to Pa m³/mol.
        if native:
            # Only the sign is needed. Local perturbations avoid nesting
            # transforms or mutating the caller's gradient requirements.
            with torch.enable_grad():
                step = torch.zeros_like(log_density, requires_grad=True)
                (slope,) = torch.autograd.grad(residual(log_density + step).sum(), step)
        else:
            slope = torch.func.grad(lambda values: residual(values).sum())(log_density)
        dp_drho = slope * pressure / density
        admissible = torch.isfinite(dp_drho) & (dp_drho > 0)
        if self.has_ideal_terms:
            # Liu (2019), Introduction to Continuum Mechanics, Eq. (9.27).
            # Thermal stability requires the total Cv in J/(mol K), unavailable
            # in residual-only models. See Neumann et al. (2023), Eq. (12).
            if native:
                # At fixed density Cv = -T d²A/dT². Give each candidate its
                # own perturbation even when its temperature is broadcast.
                with torch.enable_grad():
                    dt = torch.zeros_like(density, requires_grad=True)
                    energy = self.molar_helmholtz_energy(temperature + dt, density, composition)
                    (first,) = torch.autograd.grad(energy.sum(), dt, create_graph=True)
                    (second,) = torch.autograd.grad(first.sum(), dt)
                cv = -temperature * second
            else:
                cv = self.molar_heat_capacity_cv(temperature, density, composition)
            admissible = admissible & torch.isfinite(cv) & (cv > 0)
        return admissible

    def molar_volume(
        self,
        temperature: Tensor,
        pressure: Tensor,
        composition: Tensor,
        phase: PhaseKind = "stable",
    ) -> Tensor:
        """Solve and select a homogeneous density root.

        Scalar phase requests first try a safeguarded secant iteration.
        Stable states and unresolved phase requests use a logarithmic scan
        and simultaneous bracket refinement. The stable scalar branch compares
        residual Gibbs energies at crossings with positive isothermal pressure
        slope and, when ideal terms are available, positive total Cv. Batched
        states check the two outer branches before falling back to the scalar
        scan. These local checks do not establish stability against demixing.
        Derivatives apply locally to the selected simple root.
        """
        x = normalize_composition(composition)
        if x.shape[-1] != len(self.names):
            raise ValueError("multiparameter composition has the wrong number of components")
        if phase not in ("vapor", "liquid", "stable"):
            raise ValueError(f"unknown phase root {phase!r}")
        batch_shape = torch.broadcast_shapes(
            temperature.shape,
            pressure.shape,
            x.shape[:-1],
        )
        if batch_shape:
            temperature = torch.broadcast_to(temperature, batch_shape)
            pressure = torch.broadcast_to(pressure, batch_shape)
            x = torch.broadcast_to(x, (*batch_shape, len(self.names)))
            if phase in ("vapor", "liquid"):
                return self._batched_phase_volume(temperature, pressure, x, phase)
            if phase == "stable":
                return self._batched_stable_volume(temperature, pressure, x)

        ideal_density = pressure / (self.gas_constant * temperature)
        density_scale = torch.sum(x * self.critical_density)
        residual = self._density_residual(temperature, pressure, x)

        def volume_with_implicit_gradient(current: Tensor) -> Tensor:
            corrected = self._restore_density_derivatives(
                current, residual, temperature, pressure, x
            )
            return torch.exp(-corrected)

        # Locate a phase-specific root with detached, safeguarded secant steps.
        # One centered slope initializes the iteration; subsequent slopes reuse
        # adjacent residual values instead of evaluating pressure twice more at
        # every step. The scan below remains the conservative fallback near
        # spinodals or when the conventional seed converges to another root.
        if phase != "stable":
            reducing_temperature, _ = self.reducing_functions(x)
            density = (
                ideal_density
                if phase == "vapor"
                else torch.maximum(ideal_density, 3.0 * density_scale)
            )
            log_density = torch.log(density)
            slope_offset = log_density.new_tensor(1.0e-4)
            value = residual(log_density)
            derivative = (
                residual(log_density + slope_offset) - residual(log_density - slope_offset)
            ) / (2.0 * slope_offset)
            for _ in range(20):
                if float(value.detach().abs()) <= 1.0e-10:
                    solved_density = torch.exp(log_density)
                    phase_consistent = (
                        solved_density <= density_scale
                        if phase == "vapor"
                        else solved_density >= density_scale
                    )
                    if bool((temperature >= reducing_temperature) | phase_consistent):
                        return volume_with_implicit_gradient(log_density)
                    break
                step = torch.clamp(-value / derivative, -0.5, 0.5)
                if not bool(torch.isfinite(step)):
                    break
                next_log_density = (log_density + step).detach()
                next_value = residual(next_log_density)
                log_density_step = next_log_density - log_density
                next_derivative = (next_value - value) / log_density_step
                if not bool(
                    torch.isfinite(next_derivative)
                    & (next_derivative.abs() > torch.finfo(next_derivative.dtype).tiny)
                ):
                    next_derivative = (
                        residual(next_log_density + slope_offset)
                        - residual(next_log_density - slope_offset)
                    ) / (2.0 * slope_offset)
                log_density = next_log_density
                value = next_value
                derivative = next_derivative

        minimum = torch.minimum(ideal_density * 1.0e-4, density_scale * 1.0e-8)
        maximum = torch.maximum(
            ideal_density * 10.0,
            100.0 * torch.max(self.critical_density),
        )

        def find_roots(points: int) -> Tensor:
            grid = torch.logspace(
                float(torch.log10(minimum.detach())),
                float(torch.log10(maximum.detach())),
                points,
                dtype=temperature.dtype,
                device=temperature.device,
            )
            candidates = self._bracketed_log_densities(grid.log(), scan)
            if phase == "stable":
                valid = self._admissible_density_roots(temperature, pressure, x, candidates, scan)
                candidates = candidates[valid]
                if candidates.numel() == 0:
                    raise ConvergenceError("no locally admissible multiparameter density root")
            return candidates

        scan = residual
        if type(self) is not MultiparameterEOS or "pressure" in vars(self):
            # User pressure overrides may only support scalar volume inputs.
            def scan(points: Tensor) -> Tensor:
                return torch.stack([residual(point) for point in points.unbind()])

        try:
            roots = find_roots(96)
        except ConvergenceError:
            # Closely spaced crossings can share a single grid interval.
            # Retain every original interval boundary and halve the spacing.
            roots = find_roots(191)
        selected = roots[-1] if phase == "liquid" else roots[0]
        if phase == "stable" and roots.numel() > 1:
            with torch.no_grad():
                volumes = torch.exp(-roots)
                z = pressure * volumes / (self.gas_constant * temperature)
                # Kunz and Wagner (2012), Table B1 and Eqs. (9), (12), (18).
                # Subtract the ideal gas at the same T, P and composition.
                alpha = self.residual_helmholtz_rt(temperature, volumes, x)
                gibbs = alpha + z - 1.0 - torch.log(z)
                selected = roots[torch.argmin(gibbs)]
        return volume_with_implicit_gradient(selected)

    def _batched_stable_volume(
        self,
        temperature: Tensor,
        pressure: Tensor,
        composition: Tensor,
    ) -> Tensor:
        """Select the lower-Gibbs outer root, scanning only failed states."""
        volume, converged = self._batched_phase_volume(
            temperature, pressure, composition, "stable", return_convergence=True
        )
        return self._complete_volume_batch(
            temperature, pressure, composition, "stable", volume, converged
        )

    def _complete_volume_batch(
        self,
        temperature: Tensor,
        pressure: Tensor,
        composition: Tensor,
        phase: PhaseKind,
        volume: Tensor,
        converged: Tensor,
    ) -> Tensor:
        """Run the conservative scalar root scan only where every seed failed."""
        if bool(converged.all()):
            return volume
        failed = torch.nonzero(~converged.reshape(-1), as_tuple=False).flatten()
        t = temperature.reshape(-1)
        p = pressure.reshape(-1)
        x = composition.reshape(-1, len(self.names))
        fallback = torch.stack(
            [self.molar_volume(t[i], p[i], x[i], phase) for i in failed.tolist()]
        )
        return volume.reshape(-1).index_copy(0, failed, fallback).reshape(temperature.shape)

    @overload
    def _batched_phase_volume(
        self,
        temperature: Tensor,
        pressure: Tensor,
        composition: Tensor,
        phase: PhaseKind,
        *,
        return_convergence: Literal[False] = False,
    ) -> Tensor: ...

    @overload
    def _batched_phase_volume(
        self,
        temperature: Tensor,
        pressure: Tensor,
        composition: Tensor,
        phase: PhaseKind,
        *,
        return_convergence: Literal[True],
    ) -> tuple[Tensor, Tensor]: ...

    def _batched_phase_volume(
        self,
        temperature: Tensor,
        pressure: Tensor,
        composition: Tensor,
        phase: PhaseKind,
        *,
        return_convergence: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Search one or both outer density roots for each independent state.

        The first axis indexes states. The second indexes seeds, then the
        requested outer roots. Below the reducing temperature, or after a
        failed primary solve, both branches use ten identical extra seeds.
        Evaluate these once and keep each branch's own primary restart.
        """
        t = temperature.reshape(-1, 1)
        p = pressure.reshape(-1, 1)
        x = composition.reshape(-1, 1, len(self.names))
        residual = self._density_residual(t, p, x)
        branches = ("vapor", "liquid") if phase == "stable" else (phase,)
        # Pressure temporarily expands each density over the Helmholtz terms.
        # Limit each such array to approximately 512 KiB on CPU or 32 MiB
        # on accelerators in float64 when splitting the extra seeds into blocks.
        terms = max(self.pure_n.numel(), self.departure_n.numel(), 1)
        work_limit = (1 << 16) if t.device.type == "cpu" else (1 << 22)

        def iterate(
            current: Tensor, evaluate: Callable[[Tensor], Tensor], *, polish: bool = False
        ) -> Tensor:
            # Fuse the centered difference into one call for small workloads.
            # Larger ones reuse buffers across the three evaluations.
            offset = current.new_tensor(1.0e-4)
            fuse = 3 * current.numel() * terms <= work_limit
            for _ in range(2 if polish else 10):
                if fuse:
                    samples = torch.stack((current, current + offset, current - offset))
                    value, upper, lower = evaluate(samples).unbind(0)
                else:
                    value = evaluate(current)
                    upper = evaluate(current + offset)
                    lower = evaluate(current - offset)
                slope = (upper - lower) / (2.0 * offset)
                if polish:
                    valid = torch.isfinite(slope) & (slope.abs() > torch.finfo(slope.dtype).tiny)
                    step = torch.where(valid, -value / slope, 0.0)
                else:
                    step = torch.clamp(-value / slope, -0.5, 0.5)
                    step = torch.where(torch.isfinite(step), step, 0.0)
                current = (current + step).detach()
            return current

        with torch.no_grad():
            ideal = p / (self.gas_constant * t)
            scale = torch.sum(x * self.critical_density, dim=-1)
            reducing_temperature, _ = self.reducing_functions(x)
            primary = torch.cat(
                [
                    ideal if branch == "vapor" else torch.maximum(ideal, 3 * scale)
                    for branch in branches
                ],
                dim=1,
            )
            log_density = iterate(primary.log(), residual)
            value = residual(log_density)
            converged = torch.isfinite(value) & (value.abs() <= 1.0e-8)
            # Below the reducing temperature a converged primary can be a
            # middle root. Always check the outer roots in that case.
            needs_candidates = ~(converged & (t >= reducing_temperature))
            indices = torch.nonzero(needs_candidates.any(dim=1), as_tuple=False).flatten()
            block_size = max(1, work_limit // ((10 + len(branches)) * terms))
            for block in indices.split(block_size):
                if not block.numel():
                    break
                gas, dense = ideal[block], scale[block]
                seeds = torch.cat(
                    (
                        0.2 * gas,
                        gas,
                        2 * gas,
                        0.25 * dense,
                        0.5 * dense,
                        0.75 * dense,
                        dense,
                        1.5 * dense,
                        3 * dense,
                        10 * dense,
                        log_density[block].exp(),
                    ),
                    dim=1,
                )
                evaluate = self._density_residual(t[block], p[block], x[block])
                candidates = iterate(seeds.log(), evaluate)
                values = evaluate(candidates)
                valid = torch.isfinite(values) & (values.abs() <= 1.0e-8)
                for column, branch in enumerate(branches):
                    # The first ten seeds are shared. The last one continues
                    # the original search for this branch only.
                    roots = torch.cat(
                        (candidates[:, :10], candidates[:, 10 + column : 11 + column]), dim=1
                    )
                    usable = torch.cat((valid[:, :10], valid[:, 10 + column : 11 + column]), dim=1)
                    rank = torch.where(usable, roots if branch == "vapor" else -roots, torch.inf)
                    best = rank.argmin(dim=1, keepdim=True)
                    selected = roots.gather(1, best).squeeze(1)
                    update = needs_candidates[block, column]
                    log_density[block, column] = torch.where(
                        update, selected, log_density[block, column]
                    )
                    converged[block, column] = torch.where(
                        update, usable.any(1), converged[block, column]
                    )
            log_density = iterate(log_density, residual, polish=True)
            if phase == "stable":
                converged = converged & self._admissible_density_roots(
                    t, p, x, log_density, residual
                )

        # A rejected seed can have undefined pressure derivatives. Exclude
        # it before differentiating. Replacing its output by the scalar
        # fallback alone would still leave 0 * NaN in reverse mode.
        needs_adjoint = torch.is_grad_enabled() and any(
            v.requires_grad for v in (temperature, pressure, composition, *self.parameters())
        )
        if needs_adjoint and not bool(converged.all()):
            rows, columns = torch.where(converged)
            if rows.numel():
                active = self._density_residual(t[rows, 0], p[rows, 0], x[rows, 0])
                log_density[rows, columns] = self._restore_density_derivatives(
                    log_density[rows, columns], active, temperature, pressure, composition
                )
        else:
            log_density = self._restore_density_derivatives(
                log_density, residual, temperature, pressure, composition
            )
        volume = torch.exp(log_density).reciprocal()
        with torch.no_grad():
            value = residual(log_density)
            converged = converged & torch.isfinite(value) & (value.abs() <= 1.0e-9)
            if phase == "stable":
                z = p * volume / (self.gas_constant * t)
                gibbs = self.residual_helmholtz_rt(t, volume, x) + z - 1.0 - torch.log(z)
                use_liquid = converged[:, 1] & (~converged[:, 0] | (gibbs[:, 1] < gibbs[:, 0]))
                converged = converged.any(dim=1)
        if phase == "stable":
            # The discrete root choice is fixed for derivatives on this branch.
            volume = torch.where(use_liquid, volume[:, 1], volume[:, 0])
        volume = volume.reshape(temperature.shape)
        converged = converged.reshape(temperature.shape)
        if return_convergence:
            return volume, converged
        return self._complete_volume_batch(
            temperature, pressure, composition, phase, volume, converged
        )

    def select_z(
        self,
        temperature: Tensor,
        pressure: Tensor,
        composition: Tensor,
        phase: PhaseKind = "stable",
    ) -> Tensor:
        """Return the compressibility factor for a selected density root.

        Parameters
        ----------
        temperature, pressure
            Temperature in K and pressure in Pa.
        composition
            Mole fractions on the final axis.
        phase
            Liquid, vapor, or stable-root request.

        Returns
        -------
        Tensor
            Dimensionless ``Z = Pv/(RT)``.
        """
        volume = self.molar_volume(temperature, pressure, composition, phase)
        return pressure * volume / (self.gas_constant * temperature)

    def log_fugacity_coefficients(
        self,
        temperature: Tensor,
        pressure: Tensor,
        composition: Tensor,
        phase: PhaseKind = "stable",
    ) -> Tensor:
        """Return component log fugacity coefficients.

        Parameters
        ----------
        temperature, pressure
            Temperature in K and pressure in Pa.
        composition
            Mole fractions on the final axis.
        phase
            Liquid, vapor, or stable-root request.

        Returns
        -------
        Tensor
            Dimensionless ``ln(phi_i)`` with a final component axis.

        Notes
        -----
        Residual chemical potentials are obtained by differentiating the
        extensive residual Helmholtz energy at fixed volume.
        """
        return self._phase_values(temperature, pressure, composition, phase)[2]

    def _phase_values(
        self, temperature: Tensor, pressure: Tensor, composition: Tensor, phase: PhaseKind
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Use one density root for Z, molar volume and the fixed-volume derivative."""
        x = normalize_composition(composition)
        volume = self.molar_volume(temperature, pressure, x, phase)
        # A common feed must yield one gradient per state, not their sum.
        moles_by_state = x.expand(*volume.shape, x.shape[-1])
        residual_mu: Tensor = torch.func.grad(
            lambda moles: self.residual_helmholtz_rt(
                temperature,
                volume,
                moles,
            ).sum()
        )(moles_by_state)
        z = pressure * volume / (self.gas_constant * temperature)
        return z, volume, residual_mu - torch.log(z)[..., None]
