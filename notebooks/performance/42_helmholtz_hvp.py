# %% [markdown]
# # Hessian-vector products for GERG-2008 and EOS-CG-2021
#
# How much time and memory does one directional derivative of the residual
# chemical potentials require? We compare the full-matrix implementation in
# [study 41](41_helmholtz_hessians.ipynb) with a product that contracts each
# pair as it is evaluated. We time the direct call and two calls to
# `torch.autograd.grad` separately. The latter can differentiate a larger
# objective and can reuse its first gradient for additional directions.
#
# ## Variables and state paths
#
# With $c_i=n_i/V$, $\rho=\sum_i c_i$ and $x_i=c_i/\rho$, the residual
# Helmholtz energy density is $\Psi^r=A^r/V=RT\rho\alpha^r$. At fixed $T$,
# $H_c d=D_d\boldsymbol{\mu}^r$ for $H_c=\nabla_c^2\Psi^r$. The direction
# $d_i\propto(-1)^{i-1}i$ for $i=1,\ldots,C$ has Euclidean norm 1 mol/m³ per
# unit step. The result has units of J/mol per step. The direction changes
# both total density and composition. The ideal contribution is excluded.
#
# * The 50 GERG states use the first 2, 3, 5, 8 or 21 species in model order.
#   Methane accounts for 65 or 90 mol%. The $(T,\rho)$ pairs in K and mol/m³
#   are (260, 100), (300, 1000), (320, 3000), (380, 6000) and (420, 8000).
# * The 30 EOS-CG states contain 90 or 98 mol% CO₂ with water, hydrogen
#   or both. The pairs are (300, 100), (320, 1000), (350, 3000), (380, 8000)
#   and (390, 14000). In both families the other species share the balance
#   equally. These are prescribed homogeneous states. Positive pressure and
#   isothermal slope do not establish global phase stability.
#
# The [model setup](../../scripts/benchmark_helmholtz_kernels.py) checks
# constants and reducing functions against teqp 0.23.2. The GERG reference
# uses `GERG2008resid`. The EOS-CG multifluid reference uses the torch-flash CO₂/H₂
# coefficients for all 20 states containing hydrogen. This comparison
# therefore tests the implementation with those coefficients. It provides
# no independent validation of their fit.
#
# ## Computing one product
#
# For total amount $N=\sum_i n_i$, the normalized composition has Jacobian
# $J=(I-x\mathbf{1}^\mathsf{T})/N$. Given an amount direction $v$, the
# fraction tangent is $w=Jv$. For a scalar function of $x$ with
# $g=J^\mathsf{T}\nabla_x f$, the chain rule gives
#
# $$H_n v=J^\mathsf{T}(H_x w)-
# \frac{g(\mathbf{1}^\mathsf{T}v)+\mathbf{1}(g^\mathsf{T}v)}{N}.$$
#
# Each binary cross derivative contributes to two entries of $H_x w$.
# The [kernel](../../src/native/helmholtz_hessian.hpp) also propagates the
# contributions of density, temperature and the extensive factor $N$.
# This differentiates the mixture in [Kunz and Wagner (2012)](https://doi.org/10.1021/je300655b),
# Eqs. (10)-(11), (16)-(18), and [Neumann et al. (2023)](https://doi.org/10.1007/s10765-023-03263-6),
# Eqs. (3)-(6), (8) and (11). At two simultaneously absent species the
# reducing functions use the zero-pair convention. A unique limiting
# second derivative may not exist there. The timed states are interior.

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display
from matplotlib.lines import Line2D

import torch_flash as tf

root = next(
    p for p in (Path.cwd(), *Path.cwd().parents) if (p / "src/torch_flash").is_dir()
)
data = root / "notebooks/performance/results/helmholtz_hvp"
cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1)


def read(name):
    return json.loads((data / f"{name}.json").read_text(encoding="utf-8"))


tags = ("before", "after", "after_repeat", "before_repeat")
runs = {tag: read(tag) for tag in tags}
states = runs["after"]["checks"]
print("Recorded CPU environment", runs["after"]["versions"])
print("Notebook environment", str(torch.__version__))

# %% [markdown]
# The example uses the ternary mixture at 350 K. The second reverse pass
# requests a graph to check the derivative of the product with respect to
# the concentrations. For this check $V=1$ m³. The timing below uses the
# usual terminal second pass without `create_graph=True`.

# %%
state = states[72]
model = tf.eoscg2021(tuple(state["components"]))
t = cfg.tensor(state["T_K"])
c = cfg.tensor(state["composition"]) * state["rho_mol_m3"]
d = cfg.tensor(state["direction"])
apply = model.residual_helmholtz_density_hvp
direct = apply(t, c, d)
np.testing.assert_allclose(direct, state["teqp"]["psir_hvp"], rtol=2e-12, atol=5e-14)

c.requires_grad_()
energy = model.gas_constant * t * model.residual_helmholtz_rt(t, t.new_ones(()), c)
(mu,) = torch.autograd.grad(energy, c, create_graph=True)
(hd,) = torch.autograd.grad(mu, c, d, create_graph=True)
(triple,) = torch.autograd.grad(hd @ d, c)
(triple_direct,) = torch.autograd.grad(apply(t, c, d) @ d, c)
torch.testing.assert_close(hd, direct, rtol=2e-12, atol=5e-14)
torch.testing.assert_close(triple_direct, triple, rtol=2e-12, atol=5e-14)
display(
    pd.DataFrame(
        {
            "species": state["components"],
            "c (mol/m³)": c.detach().tolist(),
            "d (mol/m³)": d.tolist(),
            "D μʳ (J/mol)": direct.tolist(),
        }
    )
)


# %% [markdown]
# ## Accuracy over all 80 states
#
# The [reference API](https://pages.nist.gov/teqp-docs/en/latest/api/teqp.html)
# returns a dense concentration Hessian. We multiply it by the same direction.
# We also test the Hessian of pressure in $(T,\rho,n_1,\ldots,n_C)$ along
# $(1\ \mathrm{K},0.01\rho,0.01d)$, using the numerical entries of $d$ in mol
# for a feed of one mole. The reference for this mixed product is forward
# differentiation of the gradient of the PyTorch equations. Each entry must
# satisfy $|a-b|\leq 5\times10^{-14}+2\times10^{-12}|b|$ in its own units.
# The table reports the largest fraction of that bound in each comparison.

# %%
def validate(actual, expected):
    a, b = map(np.asarray, (actual, expected))
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    np.testing.assert_allclose(a, b, rtol=2e-12, atol=5e-14, equal_nan=False)
    return np.abs(a - b) / (5e-14 + 2e-12 * np.abs(b))


def same_state(a, b):
    for key in ("case", "components", "composition", "T_K", "rho_mol_m3", "R_J_mol_K"):
        assert a[key] == b[key]


errors = []
for tag, run in runs.items():
    assert run["versions"] == runs["after"]["versions"]
    assert len(run["checks"]) == len(states) == 80
    for row, baseline in zip(run["checks"], states, strict=True):
        same_state(row, baseline)
        assert row["direction"] == baseline["direction"]
        for op, ref in (("psir_hvp", "teqp"), ("pressure_hvp", "tensor_jvp")):
            methods = ["torch_flash", "second_reverse"]
            if op == "psir_hvp":
                methods += ["matrix"] + (["direct"] if tag.startswith("after") else [])
            for method in methods:
                error = validate(row[method][op], baseline[ref][op])
                errors.append((tag, op, method, len(error), error.max()))

summary = pd.DataFrame(
    errors, columns=["run", "product", "method", "entries", "error / limit"]
)
display(
    summary.groupby(["product", "method", "run"])
    .agg({"entries": "sum", "error / limit": "max"})
    .unstack("run")
    .round(4)
)

# %% [markdown]
# The curves show one composition per family. Both temperature and density
# change along each path. A change in species count also changes the direction.
# The connecting lines only indicate sample order.

# %%
colors = ["#007366", "#bb4e19", "#3a5fab", "#9c497d", "#564584"]
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "figure.dpi": 125,
    }
)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
paths = [
    ("GERG-2008   ·   90 mol% CH₄", range(0, 50, 10), ["2", "3", "5", "8", "21"]),
    ("EOS-CG-2021   ·   98 mol% CO₂", [50, 60, 70], ["H₂O", "H₂", "H₂ + H₂O"]),
]
for axis, (title, starts, labels) in zip(axes, paths, strict=True):
    for color, start, label in zip(colors[: len(starts)], starts, labels, strict=True):
        rows = states[start : start + 5]
        rho = [r["rho_mol_m3"] / 1000 for r in rows]
        axis.plot(
            rho,
            [r["direct"]["psir_hvp"][0] for r in rows],
            color=color,
            lw=2,
            label=label,
        )
        axis.scatter(
            rho,
            [r["teqp"]["psir_hvp"][0] for r in rows],
            s=33,
            edgecolor=color,
            facecolor="white",
            linewidth=1.5,
            zorder=3,
        )
    axis.axhline(0, color="#84919e", lw=0.7, zorder=0)
    axis.set(title=title, xlabel="Molar density (kmol/m³)")
    axis.grid(axis="y", alpha=0.2)
    axis.legend(
        title="Species count" if axis is axes[0] else "Other species",
        ncol=2,
        frameon=False,
        fontsize=9,
        loc="upper right",
    )
axes[0].set_ylabel("First component of H d (J/mol per step)")
fig.legend(
    [
        Line2D([], [], color="#32485a", lw=2),
        Line2D([], [], marker="o", color="#32485a", mfc="white", linestyle="none"),
    ],
    ["torch-flash direct product", "teqp matrix product"],
    loc="lower center",
    ncol=2,
    frameon=False,
)
fig.tight_layout(rect=(0, 0.1, 1, 1))
plt.show()


# %% [markdown]
# ## Latency and variation across states
#
# The [driver](../../scripts/benchmark_helmholtz_hvp.py) uses one pinned
# thread on an Intel Xeon Silver 4216, Python 3.13.14, PyTorch 2.12.1 and
# float64. A first call and one warm-up precede seven blocks of 20 calls.
# Each library receives prepared inputs (tensors or NumPy arrays). The order
# within a paired block alternates. The initial session runs the previous
# build first. The replication reverses the build order. Model construction,
# reference checks and compilation lie outside the timers.
#
# * `combined` builds a new scalar graph, computes its gradient and applies
#   the direction with a second reverse pass.
# * `second_reverse` reuses a gradient graph. Only the second pass is timed.
# * `matrix` forms the complete concentration Hessian in torch-flash and
#   multiplies by the direction. `direct` calls the new product method.
#   The paired teqp call in all three fresh concentration comparisons is
#   `build_Psir_Hessian_autodiff(T, c) @ d`. This comparison does not measure
#   a dedicated teqp product kernel.
#
# Entries are medians of state medians in µs. The quartiles describe
# variation across states in the first session. The first call may include
# one-time framework setup. It is not a process startup measurement.

# %%
def timings(run):
    frame = pd.DataFrame(run["timings"])
    for row in frame.itertuples():
        np.testing.assert_allclose(
            np.quantile(row.samples_us, [0.25, 0.5, 0.75]),
            [row.q25_us, row.median_us, row.q75_us],
        )
    frame["C"] = pd.cut(frame.ncomponents, [0, 3, 8, 21], labels=["2-3", "5-8", "21"])
    return frame


def local(run):
    return timings(run).query("library == 'torch-flash'")


keys = ["operation", "stage", "C"]
grouped = {tag: local(run).groupby(keys, observed=True) for tag, run in runs.items()}
table = pd.concat(
    {tag: group.median_us.median() for tag, group in grouped.items()}, axis=1
)
table["after Q1"] = grouped["after"].median_us.quantile(0.25)
table["after Q3"] = grouped["after"].median_us.quantile(0.75)
table["after first"] = grouped["after"].first_us.median()
table["states"] = grouped["after"].size()
display(table.round(2).fillna("—"))

# %%
matched = []
for tag in tags:
    frame = timings(runs[tag]).query(
        "operation == 'psir_hvp' and stage != 'second_reverse'"
    )
    pairs = frame.pivot(
        index=["case", "model", "ncomponents", "stage"],
        columns="library",
        values="median_us",
    ).reset_index()
    pairs["ratio"] = pairs["torch-flash"] / pairs["teqp"]
    assert pairs.ratio.gt(0).all()
    matched.append(pairs.assign(run=tag))
ratios = pd.concat(matched)
display(
    ratios.groupby(["run", "stage", "model"])
    .ratio.agg(
        median="median", maximum="max", below_10=lambda s: (s < 10).sum(), states="size"
    )
    .round(3)
)

# %% [markdown]
# In each session the direct call took less than ten times the paired
# teqp time at all 80 states. The largest ratios were 1.94 and 2.01.
# The generic product met that threshold at 60 states, up from 50.
# The remaining 20 were the methane/nitrogen and CO₂/hydrogen binaries.
# Neither a retained graph nor the mixed pressure product has a timed
# teqp comparator in this experiment.
#
# Across the 50 binary and ternary states, a fresh generic concentration
# product took 177.1 µs before and 132.7 µs after the change in the first
# session, then 178.1 and 133.0 µs in the replication. Median time for the
# new direct method was 22.0 and 21.9 µs. With 21 species the corresponding
# generic comparison was 374.3 versus 187.1 µs, then 362.9 versus 185.4 µs.
#
# ## Storage per retained gradient
#
# In the [native reverse pass](../../src/native/helmholtz_autograd.hpp), a
# fixed composition needs three independent second partials. With active
# amounts the node shares the normalized composition, three arrays of
# partials, scalar derivatives and references to the inputs and tables.
# Each reducing or departure pair contributes directly to a vector. For
# bounded term counts per species and pair the work per ordinary product
# is $O(C^2)$ and additional storage is $O(C)$. A batch of $B$ directions
# also needs $O(BC)$ space for seeds and results. Full matrix requests
# and the underlying model tables can still require quadratic storage.
#
# The [memory experiment](../../scripts/benchmark_helmholtz_graph_memory.py)
# holds 1,024 independent gradients on shared inputs, at 320 K and
# 1,000 mol/m³ with 90 mol% of the first species and the balance split
# equally. It alternates seven pairs of blocks with and without a gradient
# graph. We subtract the detached control in each pair before taking the
# median. The allocator counter (`mallinfo`) includes native objects and
# tensor data, with allocator rounding. It may miss allocations from other
# pools. The PyTorch profiler separately reports live tensor storage and
# peak incremental tensor storage. These counts overlap. The profiler
# does not measure temporary C++ vectors or total process peak memory.

# %%
memory = []
for tag in ["before", "after"]:
    report = read(tag + "_memory")
    assert (report["graphs"], report["repeats"], report["objective"]) == (
        1024,
        7,
        "A^r/V",
    )
    for case, row in enumerate(report["rows"]):
        heap = pd.DataFrame(row["heap_bytes"]["samples"])
        tensors = row["tensor_bytes"]
        n = row["N"]
        assert tensors["retained"]["live"] == (
            8 * n if tag == "after" else 8 * (n + (n + 2) ** 2 + 1)
        )
        memory.append(
            dict(
                run=tag,
                mixture=case,
                C=n,
                model=row["family"],
                graph=heap.extra.median(),
                Q1=heap.extra.quantile(0.25),
                Q3=heap.extra.quantile(0.75),
                after_use=heap.extra_after_hvp.median(),
                drift=heap.graph_drift.median(),
                live=tensors["retained"]["live"],
                fresh_peak=tensors["fresh_hvp"]["peak"],
                reuse_peak=tensors["repeated_hvp"]["peak"],
            )
        )
memory = pd.DataFrame(memory)
display(memory.set_index(["model", "mixture", "C", "run"]).sort_index().round(1))

# %%
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.7))
counts = [2, 3, 5, 8, 21]
positions = np.array(counts)
for color, tag, mode, label in [
    (colors[2], "before", "combined", "Previous autograd"),
    (colors[1], "after", "combined", "Current autograd"),
    (colors[0], "after", "direct", "Direct product"),
]:
    selected = ratios[
        (ratios.run == tag) & (ratios.stage == mode) & (ratios.model == "GERG-2008")
    ]
    q = (
        selected.groupby("ncomponents")["torch-flash"]
        .quantile([0.25, 0.5, 0.75])
        .unstack()
    )
    left.plot(positions, q[0.5], marker="o", lw=2, color=color, label=label)
    left.fill_between(positions, q[0.25], q[0.75], alpha=0.13, color=color)
for tag, color in (("before", colors[2]), ("after", colors[1])):
    sample = memory.query("run == @tag and model == 'gerg2008'")
    right.plot(
        positions,
        sample.graph,
        color=color,
        lw=2,
        marker="o",
        label="Previous graph" if tag == "before" else "Current graph",
    )
    right.plot(
        positions,
        sample.live,
        color=color,
        lw=1.5,
        marker="s",
        linestyle="--",
        label="Previous tensors" if tag == "before" else "Current tensors",
    )
for axis in (left, right):
    axis.set_xticks(positions, counts)
    axis.set_xlabel("Number of species")
    axis.grid(axis="y", alpha=0.2)
    axis.set_ylim(bottom=0)
    axis.legend(frameon=False, fontsize=9, loc="upper left")
left.set(title="GERG   ·   One fresh product", ylabel="Median time (µs)")
right.set(title="GERG   ·   One retained gradient", ylabel="Storage (bytes)")
fig.tight_layout()
plt.show()

# %% [markdown]
# The bands span the middle half of the ten GERG state medians at each
# species count. The right panel shows allocator differences and live
# tensors separately. With 21 components the additional heap per retained
# gradient fell from 8,027 to 2,680 bytes. The previous graph held
# a $23\times23$ matrix including the temperature and volume axes.
# The new graph has 168 live tensor bytes, the size of the 21-entry
# gradient. Its remaining storage includes the analytic slopes in C++.
#
# ## Temporary storage in the native kernel
#
# A [separate C++17 check](../../scripts/verify_helmholtz_workspace.py)
# records the largest single allocation and the maximum simultaneous
# live payload requested through `operator new` during a direct call to
# the curvature kernel. It uses the second state on each of the eight
# paths plotted above. This instrumented build disables optimization
# to avoid compiler allocation elision. It checks each output against
# teqp before reporting memory. Counts include the returned vector or
# matrix and exclude inputs, stack, allocator overhead, autograd and
# Python. We do not use this build for timing.

# %%
workspace = pd.read_csv(data / "workspace.csv")
products = workspace.query("operation == 'product'")
assert products["case"].tolist() == list(range(1, 80, 10))
assert (products.largest_request_bytes <= 8 * (products.species + 2)).all()
assert (products.returned_bytes == 8 * products.species).all()
display(
    workspace.pivot(
        index=["case", "model", "species"],
        columns="operation",
        values=["peak_live_bytes", "largest_request_bytes", "returned_bytes"],
    )
)

# %% [markdown]
# At 21 species, forming a matrix used 34,944 bytes at peak. The product
# used 3,416 bytes. Its largest individual allocation was 184 bytes, the
# size of one 23-entry float64 vector including both state coordinates.
#
# ## Complete matrices and first derivatives
#
# The previous two timing drivers check what happens when the caller
# needs the full matrix or only a first derivative. The state Hessian
# uses two reverse rows and the concentration Hessian uses a batched
# identity. Each combined time includes a fresh graph. First derivatives
# use 40 calls per block. We retain the strict external comparison for all
# 6,240 matrix entries, including the previously reported discrepancy in
# $P_{TT}$ at case 74. The [independent check](../../scripts/verify_helmholtz_curvature.py)
# differentiates the EOS-CG terms at 60 and 85 decimal digits.

# %%
controls = {}
for tag in ("before", "after"):
    for suffix in ("first", "hessians"):
        report = read(f"{tag}_{suffix}")
        for row, state in zip(report["checks"], states, strict=True):
            same_state(row, state)
        if suffix == "hessians":
            (failure,) = report["strict_failures"]
            assert (failure["case"], failure["operation"], failure["index"]) == (
                74,
                "pressure_hessian",
                [0, 0],
            )
            for check in read(f"{tag}_curvature")["checks"]:
                assert check["torch_flash"]["abs_error"] < check["allowed"]
                if check["case"] == 74:
                    assert check["teqp"]["abs_error"] > check["allowed"]
        frame = local(report).query("stage == 'combined'")
        controls[tag, suffix] = frame.groupby(
            ["operation", "C"], observed=True
        ).median_us.median()
control = pd.concat(
    {
        tag: pd.concat([controls[tag, s] for s in ("first", "hessians")])
        for tag in ("before", "after")
    },
    axis=1,
)
control["before / after"] = control.before / control.after
display(control.round(2))

# %% [markdown]
# For the 50 binary and ternary states, median time fell from 176 to
# 156 µs for the full residual energy Hessian in $(T,\rho)$, from
# 274 to 237 µs for pressure and from 301 to 225 µs for the concentration
# Hessian. For 21 species the batched identity took about 629 µs in both
# builds. The explicit matrix method remains useful when every column
# is needed. Preparing second partials in the forward pass can cost extra
# when only a gradient is requested. For example, the binary and ternary
# pressure calculation with first derivatives took 81.2 and 83.4 µs.
#
# ## Differentiation beyond a terminal product
#
# When a second backward must itself produce a graph, PyTorch replays
# the tensor equations. The public product uses a forward derivative of
# the gradient for tracked inputs, trainable coefficients, batches and
# CUDA. Pairwise tensor intermediates can still scale quadratically.
# The [device check](../../scripts/verify_helmholtz_hvp_devices.py) uses
# one GERG and one EOS-CG state. It compares $H d$ with the full matrix
# action on each device, then evaluates $F=\|H d\|^2$ and its first two
# derivatives along a fixed direction in $(T,\rho,x,d)$. These contractions
# involve third and fourth derivatives of the energy. This is a numerical
# check on two states. The latency and heap results above apply to CPU only.

# %%
devices = read("devices")
print(devices["gpu"], devices["torch"])
for row in devices["rows"]:
    np.testing.assert_allclose(
        row["cpu"], row["cuda"], rtol=5e-12, atol=1e-13, equal_nan=False
    )
    print(
        row["model"],
        "maximum absolute difference",
        f"{np.max(np.abs(np.subtract(row['cpu'], row['cuda']))):.3g}",
    )

# %% [markdown]
# For a single direction with fixed coefficients, the direct method met
# the latency target on all 80 states. The generic route is useful for
# composed objectives and repeated directions, with a remaining cost
# above the target on 20 binary states. Use the full matrix method when
# subsequent operations need all its entries.
#
# See the [performance guide](../../docs/performance.md#reproducing-study-42).
# The [tests](../../tests/test_helmholtz_hessian.py) also cover absent species,
# strided seeds, repeated directions, broadcasting and fitted parameters.
