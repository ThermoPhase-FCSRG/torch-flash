"""Optional scalar CPU kernels for fixed multiparameter coefficient tables.

Only eager CPU float64 states cross the C++ boundary. The LibTorch build
uses analytic first and second derivatives. Subsequent derivatives replay
the tensor equations, which also handle JVP, vmap and fitted parameters.
"""

from __future__ import annotations

from contextvars import ContextVar
from functools import cache
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

import torch
from torch import Tensor

if TYPE_CHECKING:
    from .multiparameter import MultiparameterEOS

try:
    from _torch_flash_libtorch_v1._torch_flash_helmholtz_v1 import Kernel
except ImportError:
    try:
        from _torch_flash_helmholtz_v1 import Kernel
    except ImportError:
        try:
            from _torch_flash_portable_v1._torch_flash_helmholtz_v1 import Kernel
        except ImportError:
            Kernel = None

# Do not serialize an ABI-specific extension or duplicate parameter tables
# when users copy models. The native views keep the original buffers alive.
_kernels: WeakKeyDictionary[MultiparameterEOS, Any] = WeakKeyDictionary()
_transformed = getattr(torch._C, "_are_functorch_transforms_active", lambda: True)
_overrides = frozenset(
    (
        "alpha_residual",
        "_alpha_residual_normalized",
        "alpha_residual_delta",
        "alpha_ideal",
        "pressure",
        "_reducing_functions_normalized",
        "_prepare_residual",
        "_density_residual",
        "_alpha_residual_delta_reduced",
        "molar_heat_capacity_cv",
        "residual_helmholtz_rt",
        "residual_helmholtz_density",
        "molar_internal_energy",
        "molar_helmholtz_energy",
        "_evaluate_gaob",
        "_evaluate_gaob_delta",
        "_evaluate_nonanalytic",
        "_evaluate_nonanalytic_delta",
    )
)


def _kernel(model: MultiparameterEOS, with_ideal: bool = False) -> Any:
    if model._parameters or not _overrides.isdisjoint(vars(model)):
        return None
    buffers = model._buffers
    cached = _kernels.get(model)
    if cached is not None and cached.current(buffers, with_ideal):
        return cached
    if any(
        b is None
        or b.requires_grad
        or b.dtype != torch.float64
        or b.device.type != "cpu"
        or not b.is_contiguous()
        or b.is_inference()
        or b.numel() == 0
        for b in buffers.values()
    ):
        return None
    _kernels[model] = Kernel(
        buffers, len(model.names), model._has_nonanalytic_terms, model._has_gaob_terms
    )
    return _kernels[model]


_replaying: ContextVar[bool] = ContextVar("helmholtz_graph_replay", default=False)
_state_methods = {
    "pressure": "pressure",
    "alpha": "alpha_residual",
    "delta": "alpha_residual_delta",
    "extensive": "residual_helmholtz_rt",
    "psir": "residual_helmholtz_density",
}


@cache
def _model_type() -> type[MultiparameterEOS]:
    """Resolve the import cycle once, outside the steady-state kernel dispatch."""
    from .multiparameter import MultiparameterEOS

    return MultiparameterEOS


def _check_tables(model: MultiparameterEOS, kernel: Any) -> None:
    if not kernel.current(model._buffers, False):
        raise RuntimeError("Helmholtz coefficients changed between forward and backward")


def _replay(
    model: MultiparameterEOS,
    kernel: Any,
    task: str,
    t: Tensor,
    y: Tensor,
    x: Tensor,
    seed: Tensor | None,
    cotangents: tuple[Tensor | None, ...] | None = None,
) -> tuple[Tensor | None, ...]:
    """Rebuild the differentiable pullback only when a derivative graph is needed."""
    _check_tables(model, kernel)
    # Give each argument its own edge. Two inputs can share a parent, or
    # one may be a function of another. The outer graph handles that chain.
    inputs = tuple(v.view_as(v) if v.requires_grad else v for v in (t, y, x))
    active = tuple(v for v in inputs if v.requires_grad)
    token = _replaying.set(True)
    try:
        if task == "psir":
            value = model.residual_helmholtz_density(inputs[0], inputs[2])
        else:
            value = getattr(model, _state_methods[task])(*inputs)
    finally:
        _replaying.reset(token)
    first = torch.autograd.grad(value, active, seed, create_graph=True)
    if cotangents is None:
        gradients = iter(first)
    else:
        directions = (g for v, g in zip(inputs, cotangents, strict=True) if v.requires_grad)
        pairs = [(d, g) for d, g in zip(first, directions, strict=True) if g is not None]
        partials, weights = zip(*pairs, strict=True)
        gradients = iter(torch.autograd.grad(partials, active, weights, create_graph=True))
    return tuple(next(gradients) if v.requires_grad else None for v in inputs)


class _DerivativeGraph:
    """Keep the forward model and its exact coefficient views alive for both nodes."""

    __slots__ = ("kernel", "model", "task")

    def __init__(self, model: MultiparameterEOS, kernel: Any, task: str) -> None:
        self.model, self.kernel, self.task = model, kernel, task

    def hessian(self, t: Tensor, y: Tensor, x: Tensor) -> Tensor:
        _check_tables(self.model, self.kernel)
        matrix: Tensor = self.kernel.hessian(self.task, t, y, x)
        return matrix

    def __call__(
        self,
        t: Tensor,
        y: Tensor,
        x: Tensor,
        seed: Tensor | None,
        cotangents: tuple[Tensor | None, ...] | None = None,
    ) -> tuple[Tensor | None, ...]:
        return _replay(self.model, self.kernel, self.task, t, y, x, seed, cotangents)


def _transformed_product(
    graph: _DerivativeGraph, t: Tensor, y: Tensor, x: Tensor, directions: tuple[Tensor | None, ...]
) -> tuple[Tensor | None, ...]:
    a, b, c = directions
    if c is not None and c.is_sparse:
        c = c.to_dense()
    size = x.numel() + 2
    product = t.new_zeros(size)
    seed = [0.0] * size
    for i in range(size):
        weight = (a if i == 0 else b) if i < 2 else (None if c is None else c[i - 2])
        if weight is not None:
            seed[i] = 1.0
            column = graph.kernel.curvature_action(graph.task, t.item(), y.item(), x.tolist(), seed)
            product = product + t.new_tensor(column) * weight
            seed[i] = 0.0
    return tuple(
        v if u.requires_grad else None
        for u, v in zip((t, y, x), (product[0], product[1], product[2:]), strict=True)
    )


class _Partials(torch.autograd.Function):
    """Keep a small differentiable gradient graph in the ABI-independent wheel."""

    @staticmethod
    def forward(
        graph: _DerivativeGraph, slopes: Any, t: Tensor, y: Tensor, x: Tensor
    ) -> tuple[Tensor | None, ...]:
        return tuple(
            arg.new_tensor(slope) if arg.requires_grad else None
            for arg, slope in zip((t, y, x), slopes, strict=True)
        )

    @staticmethod
    def setup_context(ctx: Any, inputs: Any, output: Any) -> None:
        ctx.graph, _, t, y, x = inputs
        ctx.save_for_backward(t, y, x)
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx: Any, *directions: Tensor | None) -> tuple[Any, ...]:
        graph = ctx.graph
        t, y, x = ctx.saved_tensors
        if torch.is_grad_enabled():
            return None, None, *graph(t, y, x, None, directions)
        _check_tables(graph.model, graph.kernel)
        # Tensor transforms cannot expose a raw pointer for wrapped seeds.
        # Apply one basis column at a time, leaving weights inside PyTorch.
        if (
            _transformed()
            or torch.autograd.forward_ad._current_level >= 0
            or any(
                v is not None and (v.is_sparse or torch._C._functorch.is_legacy_batchedtensor(v))
                for v in directions
            )
        ):
            result = _transformed_product(graph, t, y, x, directions)
            return None, None, *result
        a, b, c = directions
        seed = [a.item() if a is not None else 0.0, b.item() if b is not None else 0.0]
        seed.extend(c.tolist() if c is not None else [0.0] * x.numel())
        values = graph.kernel.curvature_action(graph.task, t.item(), y.item(), x.tolist(), seed)
        return (
            None,
            None,
            t.new_tensor(values[0]) if ctx.needs_input_grad[2] else None,
            y.new_tensor(values[1]) if ctx.needs_input_grad[3] else None,
            x.new_tensor(values[2:]) if ctx.needs_input_grad[4] else None,
        )


class _Scalar(torch.autograd.Function):
    """First-order pullback for state inputs, with graph replay for higher orders."""

    @staticmethod
    def forward(
        ctx: Any,
        model: MultiparameterEOS,
        task: str,
        result: Any,
        temperature: Tensor,
        coordinate: Tensor,
        amounts: Tensor,
    ) -> Tensor:
        value, dt, dy, dx = result
        ctx.save_for_backward(temperature, coordinate, amounts)
        ctx.model = model
        ctx.kernel = _kernels[model]
        ctx.task = task
        ctx.partials = dt, dy, dx
        return temperature.new_tensor(value)

    @staticmethod
    def backward(ctx: Any, gradient: Tensor) -> tuple[Any, ...]:
        inputs = ctx.saved_tensors
        if torch.is_grad_enabled():
            t, y, x = inputs
            if hasattr(type(ctx.kernel), "curvature_action"):
                _check_tables(ctx.model, ctx.kernel)
                graph = _DerivativeGraph(ctx.model, ctx.kernel, ctx.task)
                parts = _Partials.apply(graph, ctx.partials, t, y, x)
                derivatives = tuple(None if p is None else gradient * p for p in parts)
            else:
                derivatives = _replay(ctx.model, ctx.kernel, ctx.task, t, y, x, gradient)
            return None, None, None, *derivatives
        dt, dy, dx = ctx.partials
        return (
            None,
            None,
            None,
            gradient * dt if ctx.needs_input_grad[3] else None,
            gradient * dy if ctx.needs_input_grad[4] else None,
            gradient * inputs[2].new_tensor(dx) if ctx.needs_input_grad[5] else None,
        )


def scalar(model: MultiparameterEOS, task: str, t: Tensor, y: Tensor, x: Tensor) -> Tensor | None:
    """Use a fused value or first-order VJP when the scalar state is eligible."""
    data = evaluate(model, task, t, y, x)
    if data is None:
        return None
    if isinstance(data, Tensor):
        return data
    if isinstance(data, tuple):
        output: Tensor = _Scalar.apply(model, task, data, t, y, x)
        return output
    return t.new_tensor(data)


def evaluate(model: MultiparameterEOS, task: str, t: Tensor, y: Tensor, x: Tensor) -> Any:
    """Evaluate one request with the existing tensor implementation as fallback."""
    if (
        torch.compiler.is_compiling()
        or Kernel is None
        or _replaying.get()
        or _transformed()
        or torch.autograd.forward_ad._current_level >= 0
        or t.ndim
        or (y.ndim and (task not in ("isotherm", "screen", "psir_hvp") or y.ndim != 1))
        or x.ndim != 1
        or not t.is_cpu
        or not y.is_cpu
        or not x.is_cpu
        or t.dtype != torch.float64
        or y.dtype != torch.float64
        or x.dtype != torch.float64
    ):
        return None
    if type(model) is not _model_type():
        return None
    track = torch.is_grad_enabled() and (t.requires_grad or y.requires_grad or x.requires_grad)
    if track and task not in _state_methods:
        return None
    if task in ("alpha_hessian", "pressure_hessian", "psir_hessian") and not getattr(
        Kernel, "supports_hessians", False
    ):
        # A previously installed extension can still serve the scalar API.
        return None
    if task == "psir" and not getattr(Kernel, "supports_density_energy", False):
        return None
    kernel = _kernel(model, task in ("ideal", "cv", "heat", "screen"))
    if kernel is None:
        return None
    if track and hasattr(type(kernel), "tracked"):
        replay = _DerivativeGraph(model, kernel, task)
        return kernel.tracked(task, t, y, x, replay)
    if task == "psir_hvp":
        if not hasattr(type(kernel), "density_hvp"):
            return None
        return kernel.density_hvp(t.item(), x.tolist(), y.tolist())
    if task in ("isotherm", "screen"):
        data = kernel.isotherm(t.item(), x.tolist(), y.reshape(-1).tolist(), task == "screen")
        return t.new_tensor(
            data, dtype=torch.bool if task == "screen" else torch.float64
        ).reshape_as(y)
    return kernel.evaluate(task, t.item(), y.item(), x.tolist(), track)
