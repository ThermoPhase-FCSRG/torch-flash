"""Measure CPU storage retained by an eager gradient of A^r/(RT) with respect to n.

Select one build per process with PYTHONPATH. Each block keeps independent
gradients of fresh scalar evaluations on shared inputs. A detached-gradient
control includes the output tensor. The paired difference estimates the
additional native heap storage needed to reuse the graph for Hessian actions.
Use --psir for the scaled energy and direction in benchmark_helmholtz_hvp.py.

Allocator counters include native objects, tensor data and allocation rounding.
They can miss Python objects served by preallocated pools and allocations made
by other allocators. CPU tensor events are measured in separate single calls.
Their byte counts overlap the heap measurements and must not be added to them.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import json
import platform
from statistics import median
from typing import ClassVar

import torch

import torch_flash as tf
from torch_flash.eos import GERG2008_COMPONENTS
from torch_flash.eos._helmholtz_cpu import Kernel


def _allocator():
    """Read current bytes in use without replacing or flushing the allocator."""
    libc = ct.CDLL(None)
    if platform.system() == "Darwin":
        # Darwin malloc/malloc.h. A null zone sums malloc_statistics_t over all zones.
        class Stats(ct.Structure):
            _fields_: ClassVar[list[tuple[str, type]]] = [
                ("blocks_in_use", ct.c_uint),
                ("size_in_use", ct.c_size_t),
                ("max_size_in_use", ct.c_size_t),
                ("size_allocated", ct.c_size_t),
            ]

        stats = Stats()
        read_stats = libc.malloc_zone_statistics
        read_stats.argtypes = [ct.c_void_p, ct.POINTER(Stats)]
        read_stats.restype = None

        def darwin_bytes():
            read_stats(None, ct.byref(stats))
            return stats.size_in_use

        return "malloc_zone_statistics", darwin_bytes

    if platform.system() != "Linux" or not hasattr(libc, "mallinfo"):
        raise RuntimeError("This benchmark requires Darwin malloc or Linux with glibc")
    # glibc malloc.h. Include large mappings in addition to allocated arena
    # chunks. Older glibc uses int fields and cannot represent large heaps.
    modern = hasattr(libc, "mallinfo2")
    field = ct.c_size_t if modern else ct.c_int

    class MallInfo(ct.Structure):
        _fields_: ClassVar[list[tuple[str, type]]] = [
            (name, field)
            for name in (
                "arena",
                "ordblks",
                "smblks",
                "hblks",
                "hblkhd",
                "usmblks",
                "fsmblks",
                "uordblks",
                "fordblks",
                "keepcost",
            )
        ]

    read_info = libc.mallinfo2 if modern else libc.mallinfo
    read_info.argtypes = []
    read_info.restype = MallInfo

    def linux_bytes():
        info = read_info()
        if min(info.uordblks, info.hblkhd) < 0:
            raise OverflowError("Allocator counters overflowed, use glibc 2.33 or later")
        return info.uordblks + info.hblkhd

    return read_info.__name__, linux_bytes


def _tensor_bytes(call):
    """Track live and peak CPU tensor bytes above the start of one operation."""
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as trace:
        output = call()
    events = trace.profiler.kineto_results.events()
    live = peak = 0
    for event in sorted(events, key=lambda e: e.start_ns()):
        if event.name() == "[memory]":
            live += event.nbytes()
            peak = max(peak, live)
    if live < output.untyped_storage().nbytes() or peak < live:
        raise RuntimeError("CPU memory events did not account for the result")
    return dict(live=live, peak=peak)


def _heap_bytes(read, gradient, hvp, graphs, repeats):
    # Allocate the holders once and clear individual slots so even the list's
    # pointer array stays alive across all snapshots. Never accumulate .grad.
    held = [None] * graphs

    def block(track):
        before = read()
        for i in range(graphs):
            held[i] = gradient(track)
        built = read()
        if track:
            for i in range(graphs):
                hvp(held[i])
        used = read()
        for i in range(graphs):
            held[i] = None
        released = read()
        return tuple((value - before) / graphs for value in (built, used, released))

    block(False)
    block(True)
    samples = []
    for i in range(repeats):
        blocks = {track: block(track) for track in ((False, True) if i % 2 else (True, False))}
        detached, _, control_drift = blocks[False]
        retained, after_hvp, graph_drift = blocks[True]
        samples.append(
            dict(
                detached=detached,
                retained=retained,
                after_hvp=after_hvp,
                extra=retained - detached,
                extra_after_hvp=after_hvp - detached,
                control_drift=control_drift,
                graph_drift=graph_drift,
            )
        )
    return dict(median={k: median(s[k] for s in samples) for k in samples[0]}, samples=samples)


def _case(cfg, factory, names, read, args):
    model = factory(names)
    n = len(names)
    x = cfg.tensor([0.90] + [0.10 / (n - 1)] * (n - 1))
    temperature, volume = cfg.tensor(320.0), cfg.tensor(1.0)
    amounts = (1000.0 * x).requires_grad_()
    direction = torch.arange(1, n + 1, dtype=amounts.dtype)
    direction[1::2] *= -1
    direction /= torch.linalg.vector_norm(direction)
    # At V = 1 m³, n_i and rho_i are numerically equal. Multiplying by RT
    # sets a nonunit seed for the pullback and changes the graph footprint.
    rt = float(model.gas_constant) * temperature

    def energy(moles):
        reduced = model.residual_helmholtz_rt(temperature, volume, moles)
        return rt * reduced if args.psir else reduced

    def gradient(track=True):
        return torch.autograd.grad(energy(amounts), amounts, create_graph=track)[0]

    def hvp(first, retain=True):
        return torch.autograd.grad(first, amounts, grad_outputs=direction, retain_graph=retain)[0]

    # The independent tensor path also exercises the prescribed direction.
    first = gradient()
    product = hvp(first)
    reference = torch.func.jvp(torch.func.grad(energy), (amounts.detach(),), (direction,))
    for actual, expected in (
        (first, reference[0]),
        (gradient(False), reference[0]),
        (product, reference[1]),
        (hvp(first), product),
    ):
        torch.testing.assert_close(actual, expected, rtol=2e-12, atol=5e-14)
    heap = _heap_bytes(read, gradient, hvp, args.graphs, args.repeats)
    pending = gradient()
    tensors = dict(
        detached=_tensor_bytes(lambda: gradient(False)),
        retained=_tensor_bytes(gradient),
        fresh_hvp=_tensor_bytes(lambda: hvp(gradient(), retain=False)),
        first_hvp=_tensor_bytes(lambda: hvp(pending)),
        repeated_hvp=_tensor_bytes(lambda: hvp(pending)),
    )
    return dict(
        family=factory.__name__,
        components=names,
        N=n,
        x=x.tolist(),
        direction=direction.tolist(),
        R_J_mol_K=float(model.gas_constant),
        node=first.grad_fn.name(),
        heap_bytes=heap,
        tensor_bytes=tensors,
    )


def main():
    """Write per-graph allocator deltas and separate per-call tensor traces."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--psir", action="store_true", help="Measure A^r/V at V = 1 m³")
    args = parser.parse_args()
    if min(args.graphs, args.repeats) < 1:
        parser.error("--graphs and --repeats must be positive")
    if not hasattr(Kernel, "tracked"):
        parser.error("Install the native Helmholtz extension with LibTorch autograd")
    cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1, num_interop_threads=1)
    allocator, read = _allocator()
    # Detect a different allocator backing tensor storage before quoting heap deltas.
    before = read()
    probe = torch.empty(1 << 18, dtype=torch.float64)
    observed = read() - before
    if observed < probe.untyped_storage().nbytes():
        raise RuntimeError("Allocator counters cannot observe the CPU tensor storage")
    del probe
    cases = [(tf.gerg2008, GERG2008_COMPONENTS[:n]) for n in (2, 3, 5, 8, 21)]
    cases.extend(
        (tf.eoscg2021, names)
        for names in (
            ("carbon_dioxide", "water"),
            ("carbon_dioxide", "hydrogen"),
            ("carbon_dioxide", "hydrogen", "water"),
        )
    )
    rows = [_case(cfg, factory, names, read, args) for factory, names in cases]
    print(
        json.dumps(
            dict(
                allocator=allocator,
                probe_bytes=observed,
                python=platform.python_version(),
                torch=str(torch.__version__),
                objective="A^r/V" if args.psir else "A^r/(RT)",
                dtype="float64",
                graphs=args.graphs,
                repeats=args.repeats,
                T_K=320.0,
                V_m3=1.0,
                rho_mol_m3=1000.0,
                rows=rows,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
