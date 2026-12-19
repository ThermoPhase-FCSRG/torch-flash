"""Scalar CPU cubic equilibria on a smooth branch, with implicit derivatives.

The numerical search uses double-precision scalars. Only its converged
equations enter the derivative, so the graph size is independent of the
number of starts, line searches and iterations. Unsupported and ambiguous
cases return to the full tensor solver.

Peng and Robinson (1976), doi:10.1021/i160057a011, Eqs. (4), (17)-(22).
Michelsen (1982), Part I, doi:10.1016/0378-3812(82)85001-2, Eqs. (11)-(13).
Michelsen (1982), Part II, doi:10.1016/0378-3812(82)85002-4, Eq. (5).
"""

from __future__ import annotations

from math import exp, log, log1p
from typing import Any, TypeGuard, cast

import numpy as np
import torch
from torch import Tensor

from torch_flash.constants import STANDARD_PRESSURE, R
from torch_flash.eos.cubic import CubicEOS
from torch_flash.material_balance.rachford_rice import _native
from torch_flash.mixing import PPR78Mixing, QuadraticMixing, TemperatureDependentQuadraticMixing
from torch_flash.properties.phase_identification import (
    DEFAULT_AMBIGUITY_RELATIVE_TOLERANCE,
    DEFAULT_VOLUME_TO_COVOLUME_THRESHOLD,
)
from torch_flash.properties.state import phase_properties
from torch_flash.solvers import NewtonResult
from torch_flash.types import (
    ChemicalState,
    FlashResult,
    PhaseIdentification,
    PhaseProperties,
    StabilityResult,
)

from ._binary_cubic import _solve as solve_binary
from ._binary_cubic import coefficients
from ._cubic_adjoint import equilibrium_adjoint
from ._multicomponent_cubic import numerical_solver

# PyTorch uses this probe in Function.apply. An outer transform can wrap
# constant inputs in storage-free views, so only bypass apply if it is
# known to be safe. On versions without the probe always use apply.
_transforms_active = getattr(torch._C, "_are_functorch_transforms_active", lambda: True)
_CUSTOM_METHODS = frozenset(
    {
        "log_fugacity_coefficients",
        "pure_parameters",
        "select_z",
        "molar_volume",
        "component_volume_translation",
    }
)
SHORT_TIE_LINE = 1.0e-3
_LINEAR = torch.empty((0, 0), dtype=torch.float64, device="cpu")


class _Equilibrium(torch.autograd.Function):
    """Use F(q,theta)=0 to differentiate the converged solution q on its branch."""

    generate_vmap_rule = True

    @staticmethod
    def forward(*args: Any) -> tuple[Tensor, bool, int, int, float | None]:
        temperature, pressure, feed, tc, pc, omega, kij, lij, mode, tolerance, limit, eos = args
        if feed.numel() == 2:
            return (*solve_binary(*args), 0, None)
        # Autograd deliberately excludes the search. The arrays are read-only
        # inputs to the numerical kernel. Only its fresh output is shared.
        rows, split, iterations, count, curvature = numerical_solver()(
            float(temperature),
            float(pressure),
            feed.numpy(),
            tc.numpy(),
            pc.numpy(),
            omega.numpy(),
            kij.numpy(),
            lij.numpy(),
            mode,
            tolerance,
            limit,
            eos,
        )
        return torch.from_numpy(rows), split, iterations, count, curvature

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, bool, int, int, float | None]
    ) -> None:
        solution, ctx.split, _, _, _ = output
        ctx.decision = inputs[-4] == "decision"
        if ctx.decision:
            ctx.mark_non_differentiable(solution)
            return
        ctx.eos = inputs[-1]
        # Save the output itself so a second differentiation includes dq/dtheta.
        ctx.save_for_backward(solution, *inputs[:-4])
        ctx.save_for_forward(solution, *inputs[:-4])

    @staticmethod
    def backward(ctx: Any, gradient: Tensor, *unused: Any) -> tuple[Any, ...]:
        return (
            *equilibrium_adjoint(ctx.split, ctx.eos, gradient, *ctx.saved_tensors),
            None,
            None,
            None,
            None,
        )

    @staticmethod
    def jvp(ctx: Any, *tangents: Any) -> tuple[Tensor | None, None, None, None, None]:
        if ctx.decision:
            return None, None, None, None, None

        # The pullback is linear in its seed. Transpose it for the tangent
        # without materializing Jacobians for either interaction matrix.
        def adjoint(seed: Tensor) -> tuple[Tensor, ...]:
            return equilibrium_adjoint(ctx.split, ctx.eos, seed, *ctx.saved_tensors)

        transpose = torch.func.vjp(adjoint, torch.zeros_like(ctx.saved_tensors[0]))[1]
        return transpose(tangents[:-4])[0], None, None, None, None


def _property_fields(temperature: Any, pressure: Any, row: Any) -> tuple[Any, ...]:
    """Use the same algebra for scalar values and their tensor derivatives."""
    if len(row) == 6:
        x, z, first, second, b, h = row
        fractions, log_phi = (x, 1 - x), (first, second)
    else:
        n = (len(row) - 4) // 2
        fractions, log_phi = row[:n], row[n : 2 * n]
        z, b, h, _ = row[-4:]
    logarithm, exponential = (torch.log, torch.exp) if isinstance(z, Tensor) else (log, exp)
    rt = R * temperature
    pressure_term = logarithm(pressure / STANDARD_PRESSURE)
    logs = tuple(
        logarithm(x) + phi + pressure_term for x, phi in zip(fractions, log_phi, strict=True)
    )
    gibbs = sum(x * f for x, f in zip(fractions, logs, strict=True))
    residual = sum(x * phi for x, phi in zip(fractions, log_phi, strict=True))
    # Keep scalar fields together, then vectors in PhaseProperties order.
    return (
        z,
        z * rt / pressure,
        rt * gibbs,
        rt * (gibbs - z),
        gibbs,
        gibbs - z,
        residual,
        residual - z + 1 + logarithm(z),
        rt * h,
        R * (h - residual),
        z / b,
        *fractions,
        *log_phi,
        *(STANDARD_PRESSURE * exponential(f) for f in logs),
        *logs,
        *(rt * f for f in logs),
    )


def _tensor_properties(temperature: Tensor, pressure: Tensor, rows: Tensor) -> Tensor:
    """Differentiate both phases together, without repeating the root search."""
    return torch.stack(_property_fields(temperature, pressure, rows.unbind(1)), dim=1)


class _PhaseTable(torch.autograd.Function):
    """Avoid dispatching dozens of one-element tensor operations per phase."""

    generate_vmap_rule = True

    @staticmethod
    def forward(temperature: Tensor, pressure: Tensor, rows: Tensor) -> Tensor:
        temp, p = float(temperature), float(pressure)
        return rows.new_tensor([_property_fields(temp, p, row) for row in rows.tolist()])

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Tensor, ...], output: Tensor) -> None:
        ctx.save_for_backward(*inputs, output)
        ctx.save_for_forward(*inputs)

    @staticmethod
    def backward(ctx: Any, gradient: Tensor) -> tuple[Tensor, ...]:
        # Contract both phases and all species together. Save the table
        # itself so higher derivatives still see the dependence on T,P,x.
        temperature, pressure, rows, table = ctx.saved_tensors
        n = (table.shape[1] - 11) // 5
        layout = (11, n, n, n, n, n)
        scalars, x, phi, fugacity, logs, mu = table.split(layout, 1)
        weights, g_x, g_phi, g_f, g_logs, g_mu = gradient.split(layout, 1)
        z, volume, gibbs, helmholtz, _, _, _, _, enthalpy, _, ratio = scalars.unbind(1)
        g_z, g_v, g_g, g_a, g_grt, g_art, g_gr, g_ar, g_h, g_s, g_ratio = weights.unbind(1)
        rt = R * temperature
        b = rows[:, -2 if n == 2 else -3]

        # Backpropagate through the two reduced Gibbs energies and
        # log(f_i/P°) = log(x_i) + log(phi_i) + log(P/P°).
        g_grt = g_grt + g_art + rt * (g_g + g_a)
        g_gr = g_gr + g_ar - R * g_s
        g_logs = g_logs + g_mu * rt + g_grt[:, None] * x
        g_x = g_x + g_grt[:, None] * logs + g_gr[:, None] * phi + g_logs / x
        # At fixed log(phi_i), f_i is linear in x_i. Preserve its exact
        # zero second derivative instead of differentiating f_i/x_i.
        g_x = g_x + g_f * pressure * phi.exp()
        g_logs = g_logs + g_f * fugacity
        g_phi = g_phi + g_gr[:, None] * x + g_logs

        # Explicit T and P factors at fixed phase rows. The root, B and
        # reduced enthalpy derivatives enter via the equilibrium adjoint.
        g_temperature = (
            (g_v * volume + g_g * gibbs + g_a * helmholtz + g_h * enthalpy).sum()
            + (g_mu * mu).sum()
        ) / temperature
        g_pressure = (g_logs.sum() - (g_v * volume).sum()) / pressure
        g_z = (
            g_z + g_v * rt / pressure - g_a * rt - g_art + g_ar * (z.reciprocal() - 1) + g_ratio / b
        )
        g_b = -g_ratio * ratio / b
        g_h = rt * g_h + R * g_s
        if n == 2:
            g_rows = torch.stack((g_x[:, 0] - g_x[:, 1], g_z, *g_phi.unbind(1), g_b, g_h), 1)
        else:
            thermo = torch.stack((g_z, g_b, g_h, torch.zeros_like(g_h)), 1)
            g_rows = torch.cat((g_x, g_phi, thermo), 1)
        return g_temperature, g_pressure, g_rows

    @staticmethod
    def jvp(ctx: Any, *tangents: Tensor) -> Tensor:
        return cast(Tensor, torch.func.jvp(_tensor_properties, ctx.saved_tensors, tangents)[1])


def _phases(
    state: ChemicalState, rows: Tensor, split: bool, track: bool
) -> tuple[PhaseProperties, ...]:
    """Expose scalar and component views without copying the property table."""
    assemble = _PhaseTable.apply if track else _PhaseTable.forward
    # The stationary trial in a homogeneous flash is not a reported phase.
    table = assemble(state.temperature, state.pressure, rows if split else rows[:1])
    threshold = rows.new_tensor(DEFAULT_VOLUME_TO_COVOLUME_THRESHOLD)
    phases = []
    scalar_fields, vectors = table.split((11, 5 * state.composition.numel()), dim=1)
    kinds = ("liquid", "vapor") if split else ("stable",)
    for scalars, components, kind in zip(
        scalar_fields.unbind(), vectors.unbind(), kinds, strict=True
    ):
        z, volume, g, a, g_rt, a_rt, gr_rt, ar_rt, enthalpy, entropy, ratio = scalars.unbind()
        composition, log_phi, fugacity, logs, chemical_potential = components.view(5, -1).unbind()
        relative_volume = float(ratio.detach()) / DEFAULT_VOLUME_TO_COVOLUME_THRESHOLD
        identity = PhaseIdentification(
            "vapor" if relative_volume > 1 else "liquid",
            "pedersen-volume-to-covolume",
            ratio,
            threshold,
            abs(log(relative_volume)) <= log1p(DEFAULT_AMBIGUITY_RELATIVE_TOLERANCE),
        )
        phases.append(
            PhaseProperties(
                kind=kind,
                composition=composition,
                compressibility_factor=z,
                molar_volume=volume,
                log_fugacity_coefficients=log_phi,
                fugacities=fugacity,
                log_fugacities=logs,
                chemical_potentials=chemical_potential,
                reduced_chemical_potentials=logs,
                molar_gibbs_energy=g,
                molar_helmholtz_energy=a,
                reduced_gibbs_energy=g_rt,
                reduced_helmholtz_energy=a_rt,
                reduced_residual_gibbs_energy=gr_rt,
                reduced_residual_helmholtz_energy=ar_rt,
                residual_enthalpy=None if split else enthalpy,
                residual_entropy=None if split else entropy,
                phase_identification=identity,
            )
        )
    return tuple(phases)


def _interaction_matrices(model: CubicEOS, temperature: Tensor) -> tuple[Tensor, Tensor] | None:
    # At fixed T, group contributions and A+B/T are ordinary pair energies.
    # Keep this evaluation in PyTorch so AD includes their temperature dependence.
    mixing = model.mixing
    kij: Tensor
    if type(mixing) is QuadraticMixing:
        kij = mixing.raw_kij
        lij = _LINEAR if mixing._linear_covolume else mixing.raw_lij
    elif type(mixing) is TemperatureDependentQuadraticMixing:
        kij = mixing.kij(temperature)
        lij = _LINEAR if mixing._linear_covolume else mixing.raw_lij
    elif type(mixing) is PPR78Mixing:
        kij = mixing.kij(temperature, *model.pure_parameters(temperature))
        lij = _LINEAR
    else:
        return None
    return kij, lij


def _can_use_native_cubic(model: object, *inputs: Tensor) -> TypeGuard[CubicEOS]:
    """Exclude customized models, transformed views and differentiable inputs."""
    if (
        type(model) is not CubicEOS
        or torch.compiler.is_compiling()
        or _transforms_active()
        or _CUSTOM_METHODS.intersection(vars(model))
        or {
            "_kappa",
            "_root_and_log_phi",
            "_isothermal_log_phi",
            "_fixed_tp_log_phi",
            "_z_factors_from_dimensionless",
            "_select_z_from_dimensionless",
            "_select_admissible_root",
            "_dimensionless_from_mixture",
            "_phase_values",
        }.intersection(vars(model))
        or {"cross_a", "cross_b", "_attraction_rows", "_covolume_terms", "kij"}.intersection(
            vars(model.mixing)
        )
    ):
        return False
    # Integer group-pair indices stay inside PPR78's PyTorch calculation
    # of kij(T). Only floating-point tables enter the native solve.
    indices = getattr(model.mixing, "pair_indices", None)
    tables = (t for t in model.buffers() if t is not indices)
    return all(
        t.device.type == "cpu"
        and t.dtype == torch.float64
        and not t.requires_grad
        and torch.autograd.forward_ad.unpack_dual(t).tangent is None
        for t in (*inputs, *tables, *model.parameters())
    )


def cubic_saturation_rows(
    model: object,
    parent: Tensor,
    specification: Tensor,
    initial: Tensor,
    lower: Tensor,
    upper: Tensor,
    phase_kinds: tuple[str, str],
    tolerance: float,
    limit: int,
    *,
    controlled: int = -1,
    substitutions: int = 0,
) -> Tensor | None:
    """Correct a single CPU float64 point or continue a branch from its seed.

    The specification is T in kelvin, or ln(K[controlled]) when T is
    unknown. A vector includes the seed coordinate, then one specification
    per output row. Each row stores the solution, residual and iteration count.
    Volume translations cancel between phases. A transformed
    input, fitted table or override must keep the full PyTorch equations.
    """
    if (
        not hasattr(_native, "saturation")
        or not _can_use_native_cubic(model, parent, specification, initial, lower, upper)
        or parent.shape != (model.ncomponents,)
        or ((controlled >= 0 or specification.ndim) and type(model.mixing) is not QuadraticMixing)
    ):
        return None
    interactions = _interaction_matrices(model, specification)
    if interactions is None:
        return None
    tables = (
        parent,
        model.critical_temperature,
        model.critical_pressure,
        model.acentric_factor,
        *interactions,
    )
    try:
        output = _native.saturation(
            *(t.numpy() for t in tables),
            coefficients(model.constants),
            initial.numpy(),
            lower.numpy(),
            upper.numpy(),
            specification.numpy(),
            controlled,
            phase_kinds[0] == "liquid",
            substitutions,
            tolerance,
            limit,
            *phase_kinds,
            SHORT_TIE_LINE,
        )
    except ValueError:
        # Coalescing cubic roots or an unsuccessful corrector.
        return None
    return torch.from_numpy(output)


def cubic_saturation_newton(
    model: object,
    parent: Tensor,
    specification: Tensor,
    initial: Tensor,
    lower: Tensor,
    upper: Tensor,
    phase_kinds: tuple[str, str],
    tolerance: float,
    limit: int,
    *,
    controlled: int = -1,
    substitutions: int = 0,
) -> NewtonResult | None:
    """Adapt one native correction to the same result as damped_newton."""
    rows = cubic_saturation_rows(
        model,
        parent,
        specification,
        initial,
        lower,
        upper,
        phase_kinds,
        tolerance,
        limit,
        controlled=controlled,
        substitutions=substitutions,
    )
    if rows is None:
        return None
    solution, residual = rows[0, :-1].chunk(2)
    return NewtonResult(solution, residual, residual.abs().max(), int(rows[0, -1]), True)


def scalar_equilibrium(
    model: object, state: ChemicalState, mode: str, tolerance: float, limit: int
) -> FlashResult | StabilityResult | bool | None:
    """Try a scalar quadratic cubic on CPU float64, with tensor fallback."""
    if (
        type(model) is not CubicEOS
        or _CUSTOM_METHODS.intersection(vars(model))
        or state.composition.shape != (model.ncomponents,)
        or state.temperature.ndim
        or state.pressure.ndim
        or model.ncomponents < 2
        or torch.compiler.is_compiling()
    ):
        return None
    inputs: tuple[Tensor, ...] = (
        state.temperature,
        state.pressure,
        state.composition,
        model.critical_temperature,
        model.critical_pressure,
        model.acentric_factor,
    )
    if any(t.dtype != torch.float64 or t.device.type != "cpu" for t in inputs):
        return None
    interactions = _interaction_matrices(model, state.temperature)
    if interactions is None:
        return None
    kij, lij = interactions
    if any(t.dtype != torch.float64 or t.device.type != "cpu" for t in (kij, lij)):
        return None
    # A shift cancels from the equilibrium conditions, but a transformed
    # shift still requires the autograd boundary around the NumPy solve.
    shifts = (model.volume_translation, model.volume_translation_slope)
    track_shift = mode != "decision" and any(
        t.requires_grad or torch.autograd.forward_ad.unpack_dual(t).tangent is not None
        for t in shifts
    )
    if track_shift:
        # Retain a zero derivative for autograd.grad(beta, shift), even
        # when the shift is the only trainable parameter in the model.
        kij = kij + 0.0 * model.component_volume_translation(state.temperature).sum()
    inputs = (*inputs, kij, lij)
    track = (
        _transforms_active()
        or track_shift
        or any(
            t.requires_grad
            or (mode != "decision" and torch.autograd.forward_ad.unpack_dual(t).tangent is not None)
            for t in inputs
        )
    )
    solve = _Equilibrium.apply if track else _Equilibrium.forward
    try:
        rows, split, iterations, count, curvature = solve(
            *inputs, mode, tolerance, limit, coefficients(model.constants)
        )
    except (ArithmeticError, ValueError, np.linalg.LinAlgError):
        return None

    if mode == "decision":
        return bool(float(rows.detach()) >= -1e-8)
    binary = model.ncomponents == 2
    size = "binary" if binary else "multicomponent"
    solver = f"{size}-{model.constants.name.lower()}"
    # P*c_i/(RT) is identical in both phases and cancels from the TPD.
    # Restore the physical volume and fugacities only for the reported phases.
    # For short CPU vectors a direct read avoids two reduction kernels.
    # Transformed tensors may have no storage, so keep tensor reductions there.
    translated = mode != "stability" and (
        track_shift or any(bool(t.any()) if track else any(t.tolist()) for t in shifts)
    )
    if not split:
        if binary:
            trial = torch.stack((rows[1, 0], 1 - rows[1, 0]))
            difference = (trial.log() + rows[1, 2:4]) - (state.composition.log() + rows[0, 2:4])
            distance = torch.dot(trial, difference)
        else:
            trial, distance = rows[1, : model.ncomponents], rows[1, -1]
        if mode == "stability":
            return StabilityResult(
                bool(distance >= -10 * tolerance), distance, trial, iterations, True
            )
        # The caloric departure must include dkij/dT for varying interactions.
        phases = (
            (phase_properties(model, state),)
            if translated or type(model.mixing) is not QuadraticMixing
            else _phases(state, rows, False, track)
        )
        return FlashResult(
            rows.new_ones(1),
            phases,
            True,
            iterations,
            distance.clamp_min(0),
            True,
            {"solver": solver, "minimum_tpd": float(distance.detach())},
        )
    if binary:
        x, y = rows[:, 0].unbind()
        beta = (state.composition[0] - x) / (y - x)
        fractions = torch.stack((1 - beta, beta))
    else:
        fractions = rows[:, -1]
    if translated:
        compositions = (
            torch.stack((rows[:, 0], 1 - rows[:, 0]), dim=1)
            if binary
            else rows[:, : model.ncomponents]
        )
        liquid, vapor = (ChemicalState(state.temperature, state.pressure, x) for x in compositions)
        phases = (
            phase_properties(model, liquid, "liquid", caloric=False),
            phase_properties(model, vapor, "vapor", caloric=False),
        )
    else:
        phases = _phases(state, rows, True, track)
    residual = (phases[0].log_fugacities - phases[1].log_fugacities).abs().max()
    if not bool(residual <= tolerance):
        return None
    diagnostics: dict[str, float | int | bool | str] = {
        "solver": solver,
        "rachford_rice_iterations": count,
    }
    if curvature is not None:
        diagnostics["minimum_phase_curvature"] = curvature
    return FlashResult(
        fractions,
        phases,
        True,
        iterations,
        residual,
        curvature is None or curvature > 1e-10,
        diagnostics,
    )
