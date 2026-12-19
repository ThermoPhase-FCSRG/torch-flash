"""Scalar multiparameter equilibrium searches and their implicit derivatives."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, cast

import torch
from torch import Tensor

from torch_flash.components import ComponentSet
from torch_flash.eos import _helmholtz_cpu
from torch_flash.eos.multiparameter import MultiparameterEOS
from torch_flash.exceptions import ConvergenceError
from torch_flash.initialization import wilson_k_values
from torch_flash.properties import identify_flash_phases
from torch_flash.properties.state import _assemble_phase_properties
from torch_flash.types import (
    ChemicalState,
    FlashResult,
    PhaseKind,
    PhaseProperties,
    StabilityResult,
)

from ._binary_tpd import minimize_tpd


def binary_model(model: object, state: ChemicalState) -> MultiparameterEOS | None:
    """Reserve the scalar search for native double-precision binary states."""
    z = state.composition
    if (
        type(model) is not MultiparameterEOS
        or len(model.names) != 2
        or z.shape != (2,)
        or state.temperature.ndim
        or state.pressure.ndim
        or torch.compiler.is_compiling()
        or {"pressure", "molar_volume", "log_fugacity_coefficients", "_phase_values"}.intersection(
            vars(model)
        )
    ):
        return None
    inputs = (state.temperature, state.pressure, z, model.pure_n)
    if any(t.dtype != torch.float64 or t.device.type != "cpu" for t in inputs):
        return None
    # Reconstructing the second fraction from the first loses relative
    # accuracy at the dilute limit. Preserve the tensor path there.
    first, second = float(z[0].detach()), float(z[1].detach())
    if not 1e-10 < first < 1 - 1e-10 or abs((1 - first) - second) > 1e-12 * second:
        return None
    return model


def phase_evaluator(
    model: MultiparameterEOS, state: ChemicalState
) -> Callable[[float, str], tuple[float, float, float]]:
    """Evaluate Z and log fugacity coefficients on the requested branch."""

    @torch.no_grad()
    def evaluate(first: float, phase: str) -> tuple[float, float, float]:
        x = state.composition.new_tensor([first, 1.0 - first])
        z, _, log_phi = model._phase_values(
            state.temperature, state.pressure, x, cast(PhaseKind, phase)
        )
        return float(z), float(log_phi[0]), float(log_phi[1])

    return evaluate


def binary_stability(
    model: MultiparameterEOS,
    state: ChemicalState,
    starts: tuple[Tensor, ...],
    tolerance: float,
    limit: int,
) -> StabilityResult | None:
    """Search in log ratios, then differentiate the selected interior minimum."""
    z = state.composition
    trials = tuple(float((trial[0] / trial.sum()).detach()) for trial in starts)
    search_state = ChemicalState(state.temperature.detach(), state.pressure.detach(), z.detach())
    try:
        best = minimize_tpd(
            phase_evaluator(model, search_state), float(z[0].detach()), trials, tolerance, limit
        )
    except ConvergenceError:
        return None
    if best is None:
        return None
    minimum, first, iterations = best
    distance, trial = z.new_tensor(minimum), z.new_tensor([first, 1.0 - first])
    inputs = (state.temperature, state.pressure, z, *model.parameters())
    if any(
        t.requires_grad or torch.autograd.forward_ad.unpack_dual(t).tangent is not None
        for t in inputs
    ):

        def potentials(x: Tensor) -> Tensor:
            return x.log() + model.log_fugacity_coefficients(
                state.temperature, state.pressure, x, "stable"
            )

        reference = potentials(z)

        def stationarity(fraction: Tensor) -> Tensor:
            # Michelsen (1982), Part I, Eqs. (11)-(12), at fixed T and P.
            # Gibbs-Duhem reduces d(TPD)/dx to the potential difference.
            x = torch.stack((fraction, 1.0 - fraction))
            difference = potentials(x) - reference
            return difference[0] - difference[1]

        # At a stationary point, the update with a fixed local curvature
        # recovers one additional derivative per pass without a higher-order
        # graph for the curvature itself.
        fraction = trial[0]
        curvature, gradient = torch.func.grad_and_value(stationarity)(fraction)
        if not bool(torch.isfinite(curvature) & (curvature > 0)):
            return None
        fraction = fraction - gradient / curvature.detach()
        if not bool((fraction > 0) & (fraction < 1)):
            return None
        for _ in range(2):
            fraction = fraction - stationarity(fraction) / curvature.detach()
            if not bool((fraction > 0) & (fraction < 1)):
                return None
        trial = torch.stack((fraction, 1.0 - fraction))
        distance = torch.dot(trial, potentials(trial) - reference)
    return StabilityResult(bool(distance >= -10 * tolerance), distance, trial, iterations, True)


def _equilibrium_equations(
    model: MultiparameterEOS, split: bool
) -> Callable[[Tensor, Tensor], Tensor]:
    """Smooth equations at the two density roots, independent of the discrete search."""

    def energy(t: Tensor, v: Tensor, x: Tensor) -> Tensor:
        return model._reduced_energy_from_amounts(t, v, x).sum()

    def equations(solution: Tensor, state: Tensor) -> Tensor:
        t, pressure, feed = state[0], state[1], state[2:]
        n = feed.numel()
        x, log_phi, fields = solution.split((n, n, 3), dim=1)
        z, enthalpy, amount = fields.unbind(1)
        volume = z * model.gas_constant * t / pressure

        # Kunz & Wagner (2012), Eq. (18), Tables B1 and B3. Differentiate
        # extensive A^r/(RT) on a one-mole basis for both phases at once.
        dt, dv, dn = torch.func.grad(energy, argnums=(0, 1, 2))(t.expand_as(z), volume, x)
        eos = (
            z - 1 + volume * dv,
            enthalpy - z + 1 + t * dt,
            (log_phi + z.log()[:, None] - dn).flatten(),
        )
        potentials = x.log() + log_phi
        difference = potentials[1] - potentials[0]
        if split:
            # Michelsen (1982), Part II, Eq. (5) and component balances.
            # The two unit sums and all balances also imply sum(amount)=1.
            conditions = (difference, amount @ x - feed, x.sum(1) - 1)
        else:
            # Part I, Eqs. (11)-(12). At an interior stationary point
            # every potential difference equals the common TPD.
            conditions = (
                x[0] - feed,
                difference - amount[1],
                torch.stack((x[1].sum() - 1, amount[0] - 1)),
            )
        return torch.cat((*eos, *conditions))

    return equations


def _tensor_jacobian(model: MultiparameterEOS, split: bool, rows: Tensor, inputs: Tensor) -> Tensor:
    equations = _equilibrium_equations(model, split)
    jacobian, forcing = torch.func.jacrev(equations, argnums=(0, 1))(rows, inputs)
    return torch.cat((jacobian.flatten(1), forcing), dim=1)


class _EquilibriumJacobian(torch.autograd.Function):
    """Evaluate [F_solution | F_state] once, retaining both inputs for higher orders."""

    generate_vmap_rule = True

    @staticmethod
    def forward(
        rows: Tensor, inputs: Tensor, model: MultiparameterEOS, kernel: Any, split: bool
    ) -> Tensor:
        # Function.forward is the only storage boundary. The native evaluation
        # reads the two selected roots and never repeats the phase search.
        matrix = kernel.equilibrium_jacobian(rows.detach().numpy(), inputs.detach().numpy(), split)
        return torch.from_numpy(matrix)

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Tensor) -> None:
        rows, state, ctx.model, ctx.kernel, ctx.split = inputs
        ctx.save_for_backward(rows, state)
        ctx.save_for_forward(rows, state)

    @staticmethod
    def backward(ctx: Any, gradient: Tensor) -> tuple[Any, ...]:
        # Differentiating the Jacobian needs third Helmholtz derivatives.
        # Replay only the smooth equations, including motion of both roots.
        _, pullback, *_ = torch.func.vjp(_replay(ctx), *ctx.saved_tensors)
        return *pullback(gradient), None, None, None

    @staticmethod
    def jvp(ctx: Any, drows: Tensor, dstate: Tensor, *unused: Any) -> Tensor:
        tangent: Tensor = torch.func.jvp(_replay(ctx), ctx.saved_tensors, (drows, dstate))[1]
        return tangent


def _check_tables(ctx: Any) -> None:
    if not ctx.kernel.current(ctx.model._buffers, True):
        raise RuntimeError("Helmholtz coefficients changed between forward and backward")


def _replay(ctx: Any) -> Callable[[Tensor, Tensor], Tensor]:
    _check_tables(ctx)
    return partial(_tensor_jacobian, ctx.model, ctx.split)


def _linearize(ctx: Any) -> tuple[Tensor, Tensor]:
    """Use the same analytic blocks for the adjoint and the forward tangent."""
    _check_tables(ctx)
    rows, inputs = ctx.saved_tensors
    return _jacobian_blocks(ctx.model, ctx.kernel, ctx.split, rows, inputs)


def _jacobian_blocks(
    model: MultiparameterEOS, kernel: Any, split: bool, rows: Tensor, inputs: Tensor
) -> tuple[Tensor, Tensor]:
    if not hasattr(kernel, "equilibrium_jacobian"):
        # Editable installs can still contain the original search-only module.
        matrix = _tensor_jacobian(model, split, rows, inputs)
    elif torch.is_grad_enabled() or _helmholtz_cpu._transformed():
        matrix = _EquilibriumJacobian.apply(rows, inputs, model, kernel, split)
    else:
        # A terminal reverse pass needs no additional autograd node.
        matrix = _EquilibriumJacobian.forward(rows, inputs, model, kernel, split)
    jacobian, forcing = matrix.split((rows.numel(), inputs.numel()), dim=1)
    return jacobian, forcing


def _restore_nested_tangents(
    model: MultiparameterEOS, kernel: Any, split: bool, rows: Tensor, inputs: Tensor
) -> Tensor:
    """Recover cross derivatives when multiple forward transforms are nested."""
    transforms = torch._C._functorch
    stack = transforms.get_interpreter_stack() or ()
    depth = sum(layer.key() == transforms.TransformType.Jvp for layer in stack)
    if depth < 2:
        return rows
    # Function.jvp provides the first tangent, but forward-over-forward
    # can lose the outer dual on saved tensors. As in _attach_roots, the
    # fixed-Jacobian map has zero solution derivative at a simple root.
    # Each centered correction restores one order without moving the root.
    jacobian, _ = _jacobian_blocks(model, kernel, split, rows, inputs)
    equations = _equilibrium_equations(model, split)
    for _ in range(depth - 1):
        residual = equations(rows, inputs)
        correction = torch.linalg.solve(jacobian, residual - residual.detach())
        rows = rows - correction.view_as(rows)
    return rows


class _Equilibrium(torch.autograd.Function):
    """Attach the implicit differential to the solution, including higher orders."""

    generate_vmap_rule = True

    @staticmethod
    def forward(
        inputs: Tensor,
        model: MultiparameterEOS,
        mode: str,
        tolerance: float,
        limit: int,
    ) -> tuple[Tensor, bool, int, int, float | None, Any]:
        # Only forward sees unwrapped tensor storage under torch.func.
        kernel = _helmholtz_cpu._kernel(model, with_ideal=True)
        if kernel is None:
            raise ValueError("Multifluid tables need tensor evaluation")
        t, p = inputs[:2].unbind()
        wilson = wilson_k_values(cast(ComponentSet, model), t, p)
        # The discrete search is outside AD. Its initial guesses do not
        # enter the implicit equations on a fixed, converged branch.
        rows, split, iterations, count, curvature = kernel.equilibrium(
            float(t), float(p), inputs[2:].tolist(), wilson.tolist(), mode, tolerance, limit
        )
        return torch.from_numpy(rows), split, iterations, count, curvature, kernel

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        state, ctx.model, mode, _, _ = inputs
        rows, ctx.split, _, _, _, ctx.kernel = output
        if mode == "decision":
            ctx.mark_non_differentiable(rows)
            return
        # Save the output itself. A higher derivative must include the
        # motion of the solution whenever the Jacobian is differentiated.
        ctx.save_for_backward(rows, state)
        ctx.save_for_forward(rows, state)

    @staticmethod
    def backward(ctx: Any, gradient: Tensor, *unused: Any) -> tuple[Any, ...]:
        jacobian, forcing = _linearize(ctx)
        adjoint = torch.linalg.solve(jacobian.T, -gradient.flatten())
        return forcing.T @ adjoint, None, None, None, None

    @staticmethod
    def jvp(ctx: Any, direction: Tensor, *unused: Any) -> tuple[Any, ...]:
        if not ctx.saved_tensors:
            return (None,) * 6
        jacobian, forcing = _linearize(ctx)
        tangent = torch.linalg.solve(jacobian, -(forcing @ direction))
        return tangent.view_as(ctx.saved_tensors[0]), None, None, None, None, None


def _minimum_isobaric_curvature(
    model: MultiparameterEOS, t: Tensor, rho: Tensor, x: Tensor
) -> Tensor:
    """Lowest eigenvalue of the reduced Gibbs Hessian along e_i - e_last."""
    # Kunz & Wagner (2012), Eqs. (10)-(11), Table B3. Include the ideal
    # contribution to d(mu/RT)/d(rho_i) before eliminating density at dP=0.
    h = model.residual_helmholtz_density_hessian(t, rho * x) * (rho / (model.gas_constant * t))
    h = h + torch.diag(x.reciprocal())
    # Gibbs-Duhem at fixed T gives dP = rho x^T dmu. The denominator is
    # the isothermal pressure slope divided by RT on this density root.
    cross = h @ x
    stiffness = x @ cross
    if not bool(torch.isfinite(stiffness) & (stiffness > 0)):
        raise ConvergenceError("Cannot eliminate density at a singular or unstable root")
    g = h - torch.outer(cross, cross) / stiffness
    projected = g[:-1, :-1] - g[-1:, :-1] - g[:-1, -1:] + g[-1, -1]
    eigenvalues: Tensor = torch.linalg.eigvalsh(projected)
    return eigenvalues[0]


@torch.no_grad()
def density_root_conflicts(
    model: MultiparameterEOS, state: ChemicalState, phases: tuple[PhaseProperties, ...]
) -> dict[str, float | int | bool | str]:
    """Diagnose a split on explicit branches independently of its fugacity residual."""
    t, p = state.temperature, state.pressure
    details: dict[str, float | int | bool | str] = {}
    for phase in phases:
        x, volume = phase.composition, phase.molar_volume
        try:
            selected = model.molar_volume(t, p, x, "stable")
            # Same Z comparison as the native search. At lower precision
            # allow for rounding of both compressibility factors.
            rt = model.gas_constant * t
            if bool(
                ((selected - volume) * p / rt).abs() <= max(1e-10, 8 * torch.finfo(x.dtype).eps)
            ):
                continue
            # Kunz & Wagner (2012), Table B1. At common T, P and x the
            # ideal-gas reference cancels from the difference in Gibbs energy.
            z = p * selected / rt
            g = model.residual_helmholtz_rt(t, selected, x) + z - 1 - z.log()
            key = phase.kind
            details["density_root_conflict"] = True
            details[f"{key}_gibbs_root_density"] = float(selected.reciprocal())
            details[f"{key}_reduced_gibbs_gap"] = float(phase.reduced_residual_gibbs_energy - g)
            details[f"{key}_branch_curvature"] = float(
                _minimum_isobaric_curvature(model, t, volume.reciprocal(), x)
            )
            details[f"{key}_gibbs_root_curvature"] = float(
                _minimum_isobaric_curvature(model, t, selected.reciprocal(), x)
            )
        except (ConvergenceError, torch.linalg.LinAlgError):
            # A missing competing root or singular curvature cannot certify
            # stability. Keep the branch values and convergence diagnostics.
            details["density_root_check_failed"] = True
    return details


def multicomponent_equilibrium(
    model: object, state: ChemicalState, mode: str, tolerance: float, limit: int
) -> FlashResult | StabilityResult | bool | None:
    """Try the shared Eigen search for fixed multifluid tables on CPU float64."""
    if type(model) is not MultiparameterEOS or len(model.names) < 2:
        return None
    t, p, feed = state.temperature, state.pressure, state.composition
    if (
        torch.compiler.is_compiling()
        or model.density_root_policy != "outer-branches"
        or not hasattr(_helmholtz_cpu.Kernel, "equilibrium")
        or not hasattr(_helmholtz_cpu.Kernel, "equilibrium_density_policy")
        or not model.has_ideal_terms
        or t.ndim
        or p.ndim
        or feed.shape != (len(model.names),)
        or any(v.dtype != torch.float64 or v.device.type != "cpu" for v in (t, p, feed))
        or {
            "select_z",
            "log_fugacity_coefficients",
            "molar_volume",
            "_phase_values",
            "reducing_functions",
            "_reduced_chemical_potentials",
            "_bracketed_log_densities",
            "_admissible_density_roots",
        }.intersection(vars(model))
    ):
        return None
    # A model constructed within a transform may have storage-free buffers.
    # Its coefficients must remain in the tensor equations as well.
    if _helmholtz_cpu._transformed() and any(
        torch._C._functorch.is_functorch_wrapped_tensor(b) for b in model.buffers()
    ):
        return None
    inputs = torch.cat((t[None], p[None], feed))
    try:
        rows, split, iterations, count, curvature, kernel = _Equilibrium.apply(
            inputs, model, mode, tolerance, limit
        )
    except ValueError:
        # A missing density root, singular minimum or unresolved split
        # must return to the general solver, never become a stable feed.
        return None
    if mode == "decision":
        return bool(rows[0, 0] >= -1e-8)
    if _helmholtz_cpu._transformed():
        rows = _restore_nested_tangents(model, kernel, split, rows, inputs)

    n = feed.numel()
    x, log_phi, fields = rows.split((n, n, 3), dim=1)
    z, enthalpy, amount = fields.unbind(1)
    distance = amount[1]
    if mode == "stability":
        return StabilityResult(bool(distance >= -10 * tolerance), distance, x[1], iterations, True)

    def phase(i: int, kind: PhaseKind) -> PhaseProperties:
        phase_state = ChemicalState(t, p, x[i]) if split else state
        rt = model.gas_constant * t
        return _assemble_phase_properties(
            model,
            phase_state,
            kind,
            z[i],
            z[i] * rt / p,
            log_phi[i],
            None if split else enthalpy[i] * rt,
        )

    diagnostics = {
        "solver": "binary-multifluid" if n == 2 else "multicomponent-multifluid",
        "density_root_policy": kernel.equilibrium_density_policy,
    }
    if not split:
        return FlashResult(
            feed.new_ones(1),
            (phase(0, "stable"),),
            True,
            iterations,
            distance.clamp_min(0),
            True,
            {**diagnostics, "minimum_tpd": float(distance.detach())},
        )
    liquid, vapor = phase(0, "liquid"), phase(1, "vapor")
    mismatch = (liquid.log_fugacities - vapor.log_fugacities).abs().max()
    balance = (amount[0] * liquid.composition + amount[1] * vapor.composition - feed).abs().max()
    if not bool((mismatch <= tolerance) & (balance <= 1e-13)):
        return None
    return FlashResult(
        amount,
        identify_flash_phases((liquid, vapor)),
        True,
        iterations,
        mismatch,
        curvature > 1e-10,
        {**diagnostics, "rachford_rice_iterations": count, "minimum_phase_curvature": curvature},
    )
