# %% [markdown]
# # Time, memory and parallel scaling of batched PR78 calculations
#
# For how many states does a larger batch improve throughput? Does adding
# CPU threads or a second GPU reduce elapsed time at fixed work, and does it
# hold elapsed time constant when work grows with the resource count?
#
# This is a computational verification study. We analyze the saved samples
# from [benchmark_scaling.py](../../scripts/benchmark_scaling.py). The
# [performance guide](../../docs/performance.md) gives the full and smoke
# runs. We use the same float64 PyTorch build for CPU and GPU measurements
# here. The scalar comparison in notebook 31 uses a separate CPU build
# and ThermoPack's component data.
#
# ## Workloads and measurement boundaries
#
# The two Xeon Silver 4216 processors have 16 physical cores each. The CPU
# runs use one process with 1, 2, 4, 8, 16 or 32 intra-operation threads
# and one inter-operation thread. CPU affinity excludes sibling hardware
# threads. The 32-thread run spans both sockets. The GPU runs use one
# process per RTX A5000 (24 GiB each, driver 535.261.03), with one CPU
# thread per process. The machine was shared.
#
# We prepared parameters and inputs on the target device before timing.
# Each GPU receives a disjoint contiguous part of a global ramp. After a
# barrier the timer spans the earliest process start to the latest
# synchronized finish on the same host. The times include dispatch and
# synchronization within each call. Process startup, data transfers to the
# device and gathering the outputs are excluded.
#
# The first call at each shape precedes verification and two warm-up calls.
# Seven subsequent calls yield the median and interquartile range (IQR).
# Memory profiling runs separately. These observations describe one run
# order, without independent repetitions of hardware placement. The baseline
# is Git revision `a65b099`. Both revisions use the same measurement script.

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display

from torch_flash import (
    ChemicalState,
    batched_two_phase_flash,
    component_set,
    configure,
    peng_robinson_1978,
)

directory = Path("notebooks/performance")
if not directory.is_dir():
    directory = Path(".") if Path("results").is_dir() else Path("performance")
records = []
versions = set()
for path in sorted((directory / "results").glob("*[0-9].json")):
    run = json.loads(path.read_text())
    config = run["config"]
    versions.add(
        (config["python"], config["torch"], config["torch_flash"], config["chemicals"])
    )
    assert config["full"] and config["repeats"] == 7 and config["dtype"] == "float64"
    for row in run["rows"]:
        q1, median, q3 = np.percentile(row["samples_ms"], [25, 50, 75])
        assert len(row["samples_ms"]) == 7 and 0 < q1 <= median <= q3
        records.append(
            dict(
                revision=path.stem.split("_")[0],
                device="GPU" if config["gpus"] else "CPU",
                count=config["gpus"] or config["threads"],
                ms=median,
                q1=q1,
                q3=q3,
                **row,
                **row["errors"],
            )
        )
assert len(versions) == 1
print("Python, PyTorch, torch-flash, chemicals:", next(iter(versions)))
measurements = pd.DataFrame(records)
measurements["throughput"] = 1000 * measurements.states / measurements.ms
measurements["MiB"] = measurements.peak_bytes / 2**20
current = measurements.query("revision == 'new' and components == 2").copy()
operations = ["pressure", "pressure gradient", "liquid volume", "known split"]
colors = {"CPU": "#175984", "GPU": "#bd4c17"}
assert sorted(current.query("device == 'CPU'")["count"].unique()) == [
    1,
    2,
    4,
    8,
    16,
    32,
]
assert sorted(current.query("device == 'GPU'")["count"].unique()) == [1, 2]

# %% [markdown]
# ## Model and accuracy checks
#
# The binary feed is methane/n-butane with $k_{12}=0.0133$ and $l_{12}=0$.
# PR78 uses `cubic.pr-1978` and the `components.default` database (2026.1).
# Temperature and methane mole fraction increase linearly from 265 to
# 275 K and from 0.45 to 0.55, respectively. A one-row batch uses the
# midpoint. The four calls have different outputs.
#
# - **Pressure** uses a supplied volume of 0.001 m³/mol.
# - **Pressure gradient** returns pressure and both derivatives with
#   respect to temperature and volume. Each row is independent, so one
#   reverse pass through the sum gives the row derivatives.
# - **Liquid volume** selects the smallest admissible root at 3 MPa.
# - **Known split** solves the two-phase branch at 3 MPa, with Wilson
#   initialization, up to 12 substitution passes and 16 Newton passes.
#   This call assumes a two-phase feed. It omits phase discovery and has
#   a different scope from the stability-tested scalar flash in notebook 31.
#
# We compare pressure and its derivatives against the explicit dense mixing
# rule, and substitute the recovered liquid volume back into the pressure
# equation. Every split must converge with two positive, distinct phases.
# We check normalization, component balances and equality of log fugacities
# on every shard before considering the timings.

# %%
assert measurements.relative.max() <= 1e-11
assert measurements.balance.max() <= 1e-12
assert measurements.log_fugacity.max() <= 1e-8
print(
    f"Max relative error in pressure, slopes or closure = {measurements.relative.max():.2e}"
)
print(f"Maximum mole balance or normalization error: {measurements.balance.max():.2e}")
print(f"Maximum absolute log-fugacity mismatch: {measurements.log_fugacity.max():.2e}")

cfg = configure(device="cpu", num_threads=1, dtype=torch.float64)
model = peng_robinson_1978(
    component_set(("methane", "n_butane")), kij=cfg.tensor([[0, 0.0133], [0.0133, 0]])
)
temperature = torch.linspace(265, 275, 51, **cfg.tensor_options)
methane = torch.linspace(0.45, 0.55, len(temperature), **cfg.tensor_options)
composition = torch.stack((methane, 1 - methane), dim=-1)
state = ChemicalState(temperature, torch.full_like(temperature, 3e6), composition)
split = batched_two_phase_flash(model, state, tolerance=1e-8)
assert split.converged.all() and split.residual_norm.max() <= 1e-8
assert ((split.vapor_fraction > 0) & (split.vapor_fraction < 1)).all()
assert (split.vapor_composition[:, 0] > split.liquid_composition[:, 0]).all()
torch.testing.assert_close(
    split.vapor_fraction[:, None] * split.vapor_composition
    + split.liquid_fraction[:, None] * split.liquid_composition,
    composition,
    rtol=0,
    atol=1e-12,
)

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.3), layout="constrained")
axes[0].plot(temperature, split.vapor_fraction, lw=2.6, color="#175984")
axes[0].set_ylabel("Vapor mole fraction")
for label, values, color in (
    ("Vapor", split.vapor_composition[:, 0], "#bd4c17"),
    ("Feed", methane, "#596774"),
    ("Liquid", split.liquid_composition[:, 0], "#175984"),
):
    axes[1].plot(temperature, values, label=label, color=color, lw=2.2)
axes[1].set(ylabel="Methane mole fraction", ylim=(0, 1.04))
axes[1].legend(frameon=False, ncol=3, loc="center", bbox_to_anchor=(0.5, 0.71))
for ax in axes:
    ax.set_xlabel("Temperature along the feed ramp (K)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.18)
plt.show()

# %% [markdown]
# Both temperature and feed composition change along this path. A slope in
# these panels is therefore not a partial temperature derivative at fixed feed.
#
# ## Throughput and peak tensor storage
#
# We measured peak storage with one thread or one GPU. The peak includes
# results and temporary tensors allocated during a call.
# On CPU we accumulate signed PyTorch allocation events in time order.
# On GPU we subtract the initial allocated bytes from the peak allocator
# count after resetting its statistics. Neither metric includes resident
# inputs, process memory, reserved allocator pools or all library workspaces.
# Allocation granularity dominates some small GPU cases.

# %%
single = current.query("count == 1").sort_values("states")
fig, axes = plt.subplots(2, 4, figsize=(13, 6.3), sharex="col", layout="constrained")
for column, operation in enumerate(operations):
    axes[0, column].set_title(operation.capitalize(), loc="left")
    for device, group in single[single.operation == operation].groupby("device"):
        color = colors[device]
        x = group.states.to_numpy()
        axes[0, column].plot(
            x, group.throughput, "o-", ms=4, lw=2, color=color, label=device
        )
        axes[0, column].fill_between(
            x,
            1000 * x / group.q3.to_numpy(),
            1000 * x / group.q1.to_numpy(),
            color=color,
            alpha=0.19,
        )
        axes[1, column].plot(
            x,
            group.MiB,
            "o-",
            color=color,
            ms=8 if device == "CPU" else 4,
            mfc="none" if device == "CPU" else color,
            lw=2,
        )
    axes[1, column].set_xlabel("States per call")
for ax in axes.flat:
    ax.set(xscale="log", yscale="log")
    ax.grid(alpha=0.2)
    ax.spines[["right", "top"]].set_visible(False)
axes[0, 0].set_ylabel("States per second")
axes[1, 0].set_ylabel("Peak tensor storage (MiB)")
axes[0, 0].legend(frameon=False)
plt.show()

# %%
# Compare the revisions at the same batch size within each device.
large = measurements.query("count == 1 and strong").set_index(
    ["device", "operation", "revision"]
)
metrics = large[["ms", "MiB"]].unstack("revision")
display(
    pd.DataFrame(
        {
            "States": large.states.unstack()["new"],
            "Baseline (ms)": metrics.ms.base,
            "Revised (ms)": metrics.ms.new,
            "Speedup": metrics.ms.base / metrics.ms.new,
            "Baseline (MiB)": metrics.MiB.base,
            "Revised (MiB)": metrics.MiB.new,
        }
    ).round(3)
)
display(
    single[single.strong][
        ["device", "operation", "states", "first_ms", "q1", "ms", "q3", "throughput"]
    ]
    .rename(
        columns={
            "q1": "Q1 (ms)",
            "ms": "Median (ms)",
            "q3": "Q3 (ms)",
            "first_ms": "First (ms)",
            "throughput": "States/s",
        }
    )
    .round(3)
)

# %% [markdown]
# ## Scaling at fixed work and fixed work per resource
#
# For $p$ CPU threads or GPUs, strong speedup is $S_p=T_1(N)/T_p(N)$
# and strong efficiency is $S_p/p$. Weak efficiency is
# $E_p=T_1(n)/T_p(pn)$ for a fixed $n$ states per resource.
# Both efficiencies are one under ideal linear scaling. We compare medians
# from separate samples. Whiskers in the CPU plots vary the denominator
# over its IQR with the one-thread median fixed. They are descriptive.
#
# CPU strong scaling uses 262,144 states for properties and 16,384 for
# phase splits. Weak scaling uses 16,384 and 1,024 per thread. GPU strong
# scaling uses 1,048,576 and 65,536 states. GPU weak scaling uses 524,288
# and 32,768 states per device. With two GPUs the two experiments share
# the same two-GPU time in the denominator. Each uses a different
# one-GPU reference workload in the numerator.

# %%
series = []
for protocol in ("strong", "weak"):
    trial = current[current[protocol]].copy()
    keys = ["device", "operation"]
    reference = trial[trial["count"] == 1].set_index(keys)["ms"]
    trial = trial.join(reference.rename("t1"), on=keys)
    trial["ratio"] = trial.t1 / trial.ms
    trial["efficiency"] = (
        trial.ratio / trial["count"] if protocol == "strong" else trial.ratio
    )
    trial["protocol"] = protocol
    series.append(trial)
scaling = pd.concat(series).sort_values("count")
fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), layout="constrained")
palette = ["#135580", "#bc4b18", "#087463", "#794992"]
for ax, protocol in zip(axes, ("strong", "weak"), strict=True):
    subset = scaling[(scaling.device == "CPU") & (scaling.protocol == protocol)]
    for operation, color in zip(operations, palette, strict=True):
        rows = subset[subset.operation == operation]
        ax.errorbar(
            rows["count"],
            rows.ratio,
            fmt="o-",
            capsize=3,
            ms=5,
            label=operation,
            color=color,
            yerr=[rows.ratio - rows.t1 / rows.q3, rows.t1 / rows.q1 - rows.ratio],
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32], labels=[1, 2, 4, 8, 16, 32])
    ax.set(xlabel="CPU threads", ylim=(0, None))
    ax.grid(alpha=0.2)
    ax.spines[["right", "top"]].set_visible(False)
axes[0].set_ylabel("Strong speedup")
axes[0].legend(frameon=False, fontsize=9)
axes[1].axhline(1, ls="--", color="#555f67", lw=1)
axes[1].set_ylabel("Weak efficiency")
plt.show()

# %%
for device in ("CPU", "GPU"):
    view = scaling[scaling.device == device]
    print(f"{device} efficiencies, percent")
    display(
        (
            100
            * view.pivot(
                index=["protocol", "operation"], columns="count", values="efficiency"
            )
        ).round(1)
    )
gpu = scaling.query("device == 'GPU' and count == 2")
display(
    gpu[["protocol", "operation", "states", "t1", "q1", "ms", "q3", "ratio"]]
    .rename(
        columns={
            "t1": "1 GPU (ms)",
            "q1": "2 GPUs Q1",
            "ms": "2 GPUs (ms)",
            "q3": "2 GPUs Q3",
            "ratio": "Speedup or efficiency",
        }
    )
    .round(3)
)

# %% [markdown]
# ## Component count and computational complexity
#
# For $N$ states and $C$ components, the dense interaction rule in
# [Peng and Robinson (1976), Eqs. (20) and (22)](https://doi.org/10.1021/i160057a011)
# gives $a=\sum_{ij} x_i x_j\sqrt{a_i a_j}(1-k_{ij})$.
# With constant $k_{ij}$, define $w_i=x_i\sqrt{a_i}$ and $M_{ij}=1-k_{ij}$.
# A matrix product $wM$ followed by a row dot product with $w$ costs
# $O(NC^2)$ arithmetic and $O(NC+C^2)$ storage. Explicitly storing every
# cross attraction costs $O(NC^2)$ storage. The full $C\times C$ matrix
# remains shared across states. This argument covers constant interactions
# with linear covolume. Other mixing rules can require state-dependent matrices.
#
# Pressure, its two scalar-input derivatives and the cubic root selection
# have linear work in $N$ at fixed $C$. Per flash iteration the material
# balance and two phase evaluations add work. A dense Newton step requires
# $C$ residual-gradient rows and $O(NC^3)$ work for the independent linear
# solves, with $O(NC^2)$ storage for their matrices. Iteration counts,
# line searches and synchronization can dominate small batches.
#
# The following contraction experiment fixes $N=4096$, uses nested component
# lists from the script, and retains the binary composition ramp for $C=2$.
# For $C\geq4$ every mole fraction is $1/C$.
# All binary interactions except the first pair are zero. The larger
# mixtures test computational cost only. No phase classification or
# experimental interpretation is implied.

# %%
sweep = measurements.query(
    "count == 1 and states == 4096 and operation == 'pressure'"
).sort_values("components")
fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), layout="constrained")
for (revision, device), rows in sweep.groupby(["revision", "device"]):
    label = device + (" baseline" if revision == "base" else " revised")
    for ax, field in zip(axes, ["ms", "MiB"], strict=True):
        ax.plot(
            rows.components,
            rows[field],
            marker="o" if device == "CPU" else "s",
            color=colors[device],
            ls="--" if revision == "base" else "-",
            lw=2,
            ms=10 if device == "CPU" else 5,
            mfc="none" if device == "CPU" else colors[device],
            label=label,
        )
for ax in axes:
    ax.set_xscale("log", base=2)
    ax.set(yscale="log", xlabel="Components")
    ax.set_xticks([2, 4, 8, 16, 32], labels=[2, 4, 8, 16, 32])
    ax.grid(alpha=0.2)
    ax.spines[["right", "top"]].set_visible(False)
axes[0].set_ylabel("Median pressure time (ms)")
axes[1].set_ylabel("Peak tensor storage (MiB)")
axes[0].legend(frameon=False, fontsize=9)
plt.show()

# %%
for device in colors:
    end = sweep[(sweep.device == device) & (sweep.components == 32)].set_index(
        "revision"
    )
    print(
        f"{device}, 32 components: {end.ms.base / end.ms.new:.2f}x speedup, "
        f"{end.MiB.base:.2f} to {end.MiB.new:.2f} MiB peak tensor storage."
    )
    strong = scaling[(scaling.device == device) & (scaling.protocol == "strong")]
    for operation in operations:
        group = strong[strong.operation == operation]
        top = group.iloc[group.ratio.argmax()]
        print(
            f"  {operation}: best measured strong speedup {top.ratio:.2f}x at {top['count']}."
        )

# %% [markdown]
# ## Where parallelism helped
#
# At 256 states, one CPU thread was faster than one GPU for all four calls.
# At 4,096 states, one GPU was faster for all four. These are sampled
# batch sizes. The measurements do not locate an exact crossover or
# include transfers from a CPU application.
#
# For pressure at fixed work, 32 CPU threads reduced the median from
# 67.60 to 8.28 ms (8.17×). With 16,384 states per thread the corresponding
# weak efficiency was 40%. The known split reached its best strong speedup
# at eight threads (1.29×). At 32 threads its weak efficiency was 18%.
#
# Adding a second GPU reduced the liquid-volume time from 13.02 to 7.66 ms
# (1.70×), with 87% weak efficiency. The known split took 108.63 ms on one
# GPU and 215.71 ms on two for 65,536 states (0.50×), with 49% weak
# efficiency. These timings establish a slowdown for this configuration.
# They do not isolate its cause or predict scaling beyond two GPUs.
#
# At 32 components, the factored mixing rule reduced peak CPU tensor
# storage from 68.07 to 5.07 MiB. CPU and GPU peaks nearly coincide for
# large batches, where the shared shape dominates allocation granularity.
