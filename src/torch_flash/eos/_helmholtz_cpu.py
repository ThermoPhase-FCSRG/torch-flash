"""Optional CPU kernels for fixed multiparameter coefficient tables.

Only eager CPU float64 states cross the C++ boundary. The LibTorch build
uses analytic partials and contractions through third order. Higher
derivative graphs, JVP, vmap and fitted parameters use tensor equations.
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
        "alpha_residual_and_derivatives",
        "pressure_and_derivatives",
        "residual_chemical_potentials",
        "residual_helmholtz_properties",
        "alpha_residual",
        "_alpha_residual_normalized",
        "_reduced_energy_from_amounts",
        "alpha_residual_delta",
        "alpha_ideal",
        "_alpha_ideal_normalized",
        "alpha_total",
        "molar_helmholtz_properties",
        "molar_entropy",
        "molar_enthalpy",
        "molar_gibbs_energy",
        "molar_heat_capacity_cp",
        "speed_of_sound",
        "pressure",
        "_reducing_functions_normalized",
        "_reducing_scales",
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
    if cached is not None and type(cached) is Kernel and cached.current(buffers, with_ideal):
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


def _volume_kernel(model: MultiparameterEOS) -> Any:
    """Obtain unwrapped storage only inside the discrete search."""
    if model._parameters:
        # The discrete search may read fitted coefficients at their current
        # values. Never retain these views across steps of an optimizer.
        tables = {**model._buffers, **model._parameters}
        if any(
            a is None
            or not a.is_cpu
            or a.dtype != torch.float64
            or a.is_inference()
            or not a.is_contiguous()
            or not a.numel()
            for a in tables.values()
        ):
            return None
        kernel = Kernel(
            {name: a.detach() for name, a in tables.items() if a is not None},
            len(model.names),
            model._has_nonanalytic_terms,
            model._has_gaob_terms,
        )
    else:
        kernel = _kernel(model, with_ideal=True)
    return kernel


class _VolumeSearch(torch.autograd.Function):
    """Unwrap only the discrete root search under torch.func transforms."""

    generate_vmap_rule = True

    @staticmethod
    def forward(states: Tensor, model: MultiparameterEOS, phase: str) -> Tensor:
        kernel = _volume_kernel(model)
        if kernel is None:
            raise ValueError("Density search needs tensor tables")
        return torch.from_numpy(kernel.outer_volumes(states.numpy(), phase))

    @staticmethod
    def setup_context(ctx: Any, inputs: Any, output: Tensor) -> None:
        ctx.mark_non_differentiable(output)

    @staticmethod
    def jvp(ctx: Any, *directions: Any) -> None:
        return None


def outer_volumes(
    model: MultiparameterEOS, t: Tensor, p: Tensor, x: Tensor, phase: str
) -> Tensor | None:
    """Locate roots in float64. The pressure identity supplies all derivatives."""
    if (
        torch.compiler.is_compiling()
        or not hasattr(Kernel, "outer_volumes")
        or not model.has_ideal_terms
        or any(not a.is_cpu or a.dtype != torch.float64 for a in (t, p, x))
        or not _overrides.isdisjoint(vars(model))
    ):
        return None
    if _transformed() and any(
        torch._C._functorch.is_functorch_wrapped_tensor(b)
        for b in (*model.buffers(), *model.parameters())
    ):
        return None
    states = (
        torch.cat((t[..., None], p[..., None], x), dim=-1).detach().reshape(-1, x.shape[-1] + 2)
    )
    try:
        search = _VolumeSearch.apply if _transformed() else _VolumeSearch.forward
        result: Tensor = search(states, model, phase)
    except ValueError:
        return None
    return result.view(t.shape)


_replaying: ContextVar[bool] = ContextVar("helmholtz_graph_replay", default=False)
_state_methods = {
    "pressure": "pressure",
    "alpha": "alpha_residual",
    "delta": "alpha_residual_delta",
    "extensive": "residual_helmholtz_rt",
    "psir": "residual_helmholtz_density",
}


def replaying_backward() -> bool:
    """Return whether a scalar native node is rebuilding an ordinary reverse graph."""
    return _replaying.get() and not _transformed()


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
        elif task == "extensive":
            # The scalar forward checked nonnegative amounts and a positive
            # total. Normalize once, as in the native kernel. Normalizing the
            # fractions again introduces cancellation in mixed derivatives.
            temperature, volume, amounts = inputs
            total = amounts.sum()
            value = total * model._alpha_residual_normalized(
                temperature, total / volume, amounts / total
            )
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

    def batch_product(
        self, t: Tensor, y: Tensor, x: Tensor, direction: Tensor, scale: Tensor | None
    ) -> Tensor:
        """Differentiate independent row gradients for transforms and higher orders."""
        volume = torch.ones_like(t) if self.task == "psir" else y

        def total(amounts: Tensor) -> Tensor:
            reduced = self.model._reduced_energy_from_amounts(t, volume, amounts)
            energy = self.model.gas_constant * t * reduced if self.task == "psir" else reduced
            return (energy if scale is None else energy * scale).sum()

        if direction.is_sparse:
            direction = direction.to_dense()
        if _transformed():
            _, pullback, *_ = torch.func.vjp(torch.func.grad(total), x)
            product: Tensor = pullback(direction)[0]
            return product
        create_graph = torch.is_grad_enabled()
        with torch.enable_grad():
            (mu,) = torch.autograd.grad(total(x), x, create_graph=True)
            return torch.autograd.grad(mu, x, direction, create_graph=create_graph)[0]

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


def _cpu_tensor(value: Any) -> Tensor:
    # The adapter accepts only CPU float64 states. Materialize a dense
    # result without inheriting a lazy negative view or sparse layout.
    return torch.tensor(value, device="cpu", dtype=torch.float64)


def _transformed_product(
    graph: _DerivativeGraph, t: Tensor, y: Tensor, x: Tensor, directions: tuple[Tensor | None, ...]
) -> tuple[Tensor | None, ...]:
    a, b, c = directions
    if c is not None and c.is_sparse:
        c = c.to_dense()
    size = x.numel() + 2
    product = torch.zeros(size, device="cpu", dtype=torch.float64)
    seed = [0.0] * size
    for i in range(size):
        weight = (a if i == 0 else b) if i < 2 else (None if c is None else c[i - 2])
        if weight is not None:
            seed[i] = 1.0
            column = graph.kernel.curvature_action(graph.task, t.item(), y.item(), x.tolist(), seed)
            product = product + _cpu_tensor(column) * weight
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
            _cpu_tensor(slope) if arg.requires_grad else None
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
        # PyTorch can represent a zero cotangent without allocating storage.
        seed.extend([0.0] * x.numel() if c is None or c._is_zerotensor() else c.tolist())
        action = graph.kernel.curvature_action
        if not any(ctx.needs_input_grad[2:4]) and getattr(
            graph.kernel, "supports_amount_product", False
        ):
            values = action(graph.task, t.item(), y.item(), x.tolist(), seed, True)
        else:
            values = action(graph.task, t.item(), y.item(), x.tolist(), seed)
        return (
            None,
            None,
            _cpu_tensor(values[0]) if ctx.needs_input_grad[2] else None,
            _cpu_tensor(values[1]) if ctx.needs_input_grad[3] else None,
            _cpu_tensor(values[2:]) if ctx.needs_input_grad[4] else None,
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
        return _cpu_tensor(value)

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
            gradient * _cpu_tensor(dx) if ctx.needs_input_grad[5] else None,
        )


# An explicit derivative can be a new differentiable output. These
# operations share the same three input slots as a scalar kernel. For
# the concentration HVP the second slot holds the direction instead.
_molar_methods = {
    "molar": "molar_helmholtz_properties",
    "helmholtz": "molar_helmholtz_energy",
    "entropy": "molar_entropy",
    "internal_energy": "molar_internal_energy",
    "enthalpy": "molar_enthalpy",
    "gibbs": "molar_gibbs_energy",
    "sound": "speed_of_sound",
}
_ideal_tasks = frozenset((*_molar_methods, "ideal", "cv", "heat", "screen"))
_property_methods = {
    **_molar_methods,
    "alpha_partials": "alpha_residual_and_derivatives",
    "partials": "pressure_and_derivatives",
    "alpha_hessian": "alpha_residual_hessian",
    "pressure_hessian": "pressure_hessian",
    "psir_hessian": "residual_helmholtz_density_hessian",
    "psir_hvp": "residual_helmholtz_density_hvp",
    "log_phi": "log_fugacity_coefficients_at_density",
    "mu": "_reduced_chemical_potentials",
    "chemical_potentials": "residual_chemical_potentials",
    "properties": "residual_helmholtz_properties",
    "cv": "molar_heat_capacity_cv",
    "heat": "_heat_capacities_and_slope",
}


class _PropertyGraph:
    """Recreate only the derivative graph requested after a native property call."""

    __slots__ = ("kernel", "model", "task")

    def __init__(self, model: MultiparameterEOS, kernel: Any, task: str) -> None:
        self.model, self.kernel, self.task = model, kernel, task

    def _values(self, t: Tensor, y: Tensor, x: Tensor) -> Any:
        if self.task == "psir_hvp" and not _transformed():
            # Three reverse passes through the scalar energy avoid a dense
            # Hessian and nested forward AD. The last pass runs in __call__.
            c = x.requires_grad_() if not x.requires_grad else x
            energy = self.model.residual_helmholtz_density(t, c)
            (mu,) = torch.autograd.grad(energy, c, create_graph=True)
            return torch.autograd.grad(mu, c, y, create_graph=True)[0]
        if self.task in ("mu", "chemical_potentials") and not _transformed():
            # Keep saved-tensor hooks active throughout nested backward.
            n = x if x.requires_grad else x.requires_grad_()
            energy = self.model._reduced_energy_from_amounts(t, y, n)
            (mu,) = torch.autograd.grad(energy, n, create_graph=True)
            return mu if self.task == "mu" else self.model.gas_constant * t * mu
        method = getattr(self.model, _property_methods[self.task])
        if self.task == "psir_hvp":
            return method(t, x, y)
        if self.task in ("psir_hessian", "properties"):
            return method(t, x)
        return method(t, y, x)

    def __call__(
        self, t: Tensor, y: Tensor, x: Tensor, weights: tuple[Tensor | None, ...]
    ) -> tuple[Tensor | None, ...]:
        if not self.kernel.current(self.model._buffers, self.task in _ideal_tasks):
            raise RuntimeError("Helmholtz coefficients changed between forward and backward")
        create_graph = torch.is_grad_enabled()
        # Each argument needs its own edge even when x and y are aliases.
        # A view also keeps the temporary concentration leaf local to this VJP.
        with torch.enable_grad():
            inputs = tuple(v.view_as(v) for v in (t, y, x))
            active = tuple(v for v in inputs if v.requires_grad)
            token = _replaying.set(True)
            try:
                if _transformed():
                    # A retained graph can receive a mapped or dual seed.
                    # torch.func needs a matching tuple, including unused fields.
                    def as_tuple(*args: Tensor) -> tuple[Tensor, ...]:
                        result = self._values(*args)
                        return tuple(result) if isinstance(result, tuple) else (result,)

                    outputs, pullback, *_ = torch.func.vjp(as_tuple, *inputs)
                    cotangents = tuple(
                        torch.zeros_like(v) if w is None else w
                        for v, w in zip(outputs, weights, strict=True)
                    )
                    return tuple(pullback(cotangents))
                values = self._values(*inputs)
            finally:
                _replaying.reset(token)
            outputs = values if isinstance(values, tuple) else (values,)
            fields, seeds = [], []
            for value, weight in zip(outputs, weights, strict=True):
                if weight is not None:
                    fields.append(value.reshape(weight.shape))
                    seeds.append(weight.to_dense() if weight.is_sparse else weight)
            gradients = iter(torch.autograd.grad(fields, active, seeds, create_graph=create_graph))
        return tuple(next(gradients) if v.requires_grad else None for v in (t, y, x))


class _Property(torch.autograd.Function):
    """Apply the same property VJP when the wheel has no LibTorch bridge."""

    @staticmethod
    def forward(ctx: Any, graph: _PropertyGraph, values: Any, *inputs: Tensor) -> Any:
        ctx.graph = graph
        ctx.save_for_backward(*inputs)
        ctx.set_materialize_grads(False)
        return values

    @staticmethod
    def backward(ctx: Any, *weights: Tensor | None) -> tuple[Any, ...]:
        return None, None, *ctx.graph(*ctx.saved_tensors, weights)


def _property(
    model: MultiparameterEOS, kernel: Any, task: str, t: Tensor, y: Tensor, x: Tensor, track: bool
) -> Any:
    """Keep native tensors attached, converting only legacy or portable results."""
    graph = _PropertyGraph(model, kernel, task) if track else None
    if hasattr(type(kernel), "operators"):
        return kernel.operators(task, t, y, x, graph, model._buffers)
    if task in ("properties", "chemical_potentials") and not getattr(
        type(kernel), "supports_properties", False
    ):
        return None
    if task == "psir_hvp":
        if not hasattr(type(kernel), "density_hvp"):
            return None
        direction = [0.0] * x.numel() if y._is_zerotensor() else y.tolist()
        data = kernel.density_hvp(t.item(), x.tolist(), direction)
    else:
        data = kernel.evaluate(
            task, t.item(), 1.0 if task == "psir_hessian" else y.item(), x.tolist(), False
        )
    if data is None:
        return None
    if isinstance(data, tuple):
        values: Tensor | tuple[Tensor, ...] = tuple(map(_cpu_tensor, data))
    else:
        values = _cpu_tensor(data)
        if task in ("psir_hessian", "alpha_hessian", "pressure_hessian"):
            size = x.numel() if task == "psir_hessian" else 2
            values = values.reshape(size, size)
    return _Property.apply(graph, values, t, y, x) if track else values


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
    return _cpu_tensor(data)


def evaluate(model: MultiparameterEOS, task: str, t: Tensor, y: Tensor, x: Tensor) -> Any:
    """Evaluate one request with the existing tensor implementation as fallback."""
    if (
        torch.compiler.is_compiling()
        or Kernel is None
        or _replaying.get()
        or _transformed()
        or torch.autograd.forward_ad._current_level >= 0
        or type(model) is not _model_type()
    ):
        return None
    # Earlier wheels cannot supply the total molar fields. A residual-only
    # model must reach the tensor implementation's missing-table error.
    if task in _molar_methods and (
        not model.has_ideal_terms or getattr(Kernel, "supports_molar", False) is not True
    ):
        return None
    track = torch.is_grad_enabled() and (t.requires_grad or y.requires_grad or x.requires_grad)
    # Value-only states can use the same tensor bridge as the molar fields.
    # Tracked states need their own pullback for the gradient and HVP.
    value_only = not track and task in _state_methods
    if (task in _property_methods or value_only) and hasattr(Kernel, "operators"):
        # The linked property call validates the layout and coefficient
        # versions in C++, including whenever only the direction is active.
        if model._parameters or not _overrides.isdisjoint(vars(model)):
            return None
        cached = _kernels.get(model)
        if type(cached) is Kernel:
            result = _property(model, cached, task, t, y, x, track)
            if result is not None:
                return result
    elif track and task not in _property_methods:
        if task not in _state_methods:
            return None
        if x.ndim > 1 and task in ("psir", "extensive") and hasattr(Kernel, "batch_energy"):
            if t.requires_grad or y.requires_grad:
                return None
            kernel = _kernel(model)
            if kernel is None:
                return None
            return kernel.batch_energy(task, t, y, x, _DerivativeGraph(model, kernel, task))
        # Avoid a second Python/C++ crossing for every tracked scalar.
        cached = _kernels.get(model)
        if cached is not None and type(cached) is Kernel and hasattr(Kernel, "cached_scalar"):
            if model._parameters or not _overrides.isdisjoint(vars(model)):
                return None
            result = cached.cached_scalar(
                task, t, y, x, _DerivativeGraph(model, cached, task), model._buffers
            )
            if result is not None:
                return result
    if (
        t.ndim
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
    if task in ("alpha_hessian", "pressure_hessian", "psir_hessian") and not getattr(
        Kernel, "supports_hessians", False
    ):
        # A previously installed extension can still serve the scalar API.
        return None
    if task == "psir" and not getattr(Kernel, "supports_density_energy", False):
        return None
    kernel = _kernel(model, task in _ideal_tasks)
    if kernel is None:
        return None
    if task in _property_methods:
        return _property(model, kernel, task, t, y, x, track)
    if track and hasattr(type(kernel), "tracked"):
        replay = _DerivativeGraph(model, kernel, task)
        return kernel.tracked(task, t, y, x, replay)
    if task in ("isotherm", "screen"):
        data = kernel.isotherm(t.item(), x.tolist(), y.reshape(-1).tolist(), task == "screen")
        return torch.tensor(
            data, device="cpu", dtype=torch.bool if task == "screen" else torch.float64
        ).reshape_as(y)
    return kernel.evaluate(task, t.item(), y.item(), x.tolist(), track)
