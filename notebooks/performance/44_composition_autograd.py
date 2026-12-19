# %% [markdown]
# # How much does a composition derivative cost?
#
# In [study 43](43_automatic_defaults.ipynb), methane and nitrogen accounted
# for every state where the default PyTorch calculation took at least ten
# times as long as teqp. Can a change to the graph for any number of species
# bring these ten ratios below ten? We repeat the comparison for all 80
# homogeneous states in that study. This is a numerical verification and a
# CPU latency measurement. The states are prescribed, with no phase split
# or global stability calculation.
#
# ## Directional change in the residual chemical potentials
#
# At fixed temperature $T$, let $c_i=n_i/V$ be the concentration of component
# $i$ in mol/m³, $\rho=\sum_i c_i$ and $x=c/\rho$. For a unit step in the
# direction $d=(1,-2,3,\ldots)/\|(1,-2,3,\ldots)\|_2$ in mol/m³, we compute
#
# $$\Psi^r=RT\rho\alpha^r(T,\rho,x),\qquad
# \mu^r=\nabla_c\Psi^r,\qquad D_d\mu^r=\nabla_c^2\Psi^r\,d.$$
#
# The energy density is in J/m³. Each entry of the final vector is a change
# in J/mol per step. The first call below uses PyTorch's default unit
# gradient for a scalar. The timed calculation ends at the second call.

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display

import torch_flash as tf

root = next(
    p for p in (Path.cwd(), *Path.cwd().parents) if (p / "src/torch_flash").is_dir()
)
data = root / "notebooks/performance/results/binary_autograd"
full = ["before", "after", "after_repeat", "before_repeat"]
focused = ["before_focus", "after_focus", "after_focus2", "before_focus2"]
runs = {k: json.loads((data / f"{k}.json").read_text()) for k in full + focused}
states = runs["after"]["checks"]
cfg = tf.get_config()
sample = states[0]
model = tf.gerg2008(sample["components"])
t = cfg.tensor(sample["T_K"])
c = (sample["rho_mol_m3"] * cfg.tensor(sample["composition"])).requires_grad_()
d = cfg.tensor(sample["direction"])
energy = model.residual_helmholtz_density(t, c)
(mu,) = torch.autograd.grad(energy, c, create_graph=True)
(product,) = torch.autograd.grad(mu, c, d)
torch.testing.assert_close(
    product, cfg.tensor(sample["teqp"]["psir_hvp"]), rtol=2e-12, atol=5e-14
)
print("Recorded versions", runs["after"]["versions"])
print("First state at", t.item(), "K and", c.sum().item(), "mol/m³")
print("D_d μʳ in J/mol per step", product.tolist())

# %% [markdown]
# ## What changes when only amounts require gradients?
#
# For amounts $n$, let $N=\sum_i n_i>0$ and $s=\sum_i d_i$. The tangent
# $D_d x=(d-xs)/N$ removes the part of the perturbation that preserves
# composition. At fixed volume, $D_d\rho=s/V$. For the concentration
# coordinates above, use a unit volume. This keeps both the change in
# total density and the redistribution between species.
#
# Let $f=\alpha^r$, $\delta=\rho v_r(x)$ and $g=\nabla_x f$ at fixed
# $T,\rho$, including the dependence of the reducing functions on $x$.
# Differentiate $\mu_i^r/(RT)=f+\delta f_\delta+g_i-x^\mathsf{T}g$.
# The composition term in $D_d f$ cancels $g^\mathsf{T} D_d x$, giving
#
# $$\frac{D_d\mu_i^r}{RT}
# =f_\delta(v_r D_d\rho+D_d\delta)+\delta D_d f_\delta
#   +D_dg_i-x^\mathsf{T} D_dg.$$
#
# The [kernel](../../src/native/helmholtz_hessian.hpp) contracts each pair
# with the tangent as it visits that pair. This works for either model
# and for any component count its tables support. The pair traversal
# takes $O(C^2)$ work and $O(C)$ additional space for $C$ species.
# The same normalization applies to pressure at fixed molar volume,
# the reduced extensive energy, the molar residual energy and its
# reduced-density derivative. For intensive properties at fixed molar
# density, $D_d\rho=0$ and the projection also differentiates $1/N$.
#
# With temperature and the second state coordinate fixed, the reverse
# graph needs just one edge to the amount vector. It still checks all
# saved inputs for changes. Active state scalars use the full graph.
# Requesting another derivative with `create_graph=True` on the second
# reverse pass rebuilds the tensor equations. Their pair arrays can use
# quadratic storage. The [tests](../../tests/test_helmholtz_amount_graph.py)
# compare derivatives through order four with successive forward
# derivatives of a tensor gradient.

# %% [markdown]
# ## Matched inputs and timing protocol
#
# The [driver](../../scripts/benchmark_helmholtz_hvp.py) compares GERG-2008
# with teqp's GERG2008resid and EOS-CG-2021 with its multifluid model.
# It matches $R$, critical constants and both reducing functions before
# timing. The CO₂ and hydrogen comparison uses shared pair coefficients.
# Agreement checks the implementation. Assessing predictive accuracy
# would require independent measurements. [Study 43](43_automatic_defaults.ipynb) gives the
# mixture equations and parameter sources.
#
# We used float64 on one logical CPU of a Xeon Silver 4216 with one
# thread and the extension linked to PyTorch. Each process ran one
# revision. The order was previous, current, current, previous. The first
# series used 80 states and seven blocks of 20 calls. The second repeated
# the ten methane-nitrogen states with 15 blocks of 60 calls. Each stage
# recorded its first call, warmed up once more, then alternated the order
# of the two libraries between timed blocks. Inputs were prepared in advance.
#
# For each state and process we divide the median block time per call
# by the corresponding teqp median. teqp forms a full residual Hessian
# and multiplies it by the direction. The default torch-flash calculation
# includes a new scalar graph and two reverse passes. Both return one
# vector. The strict criterion is a ratio below 10. The repeated timings
# measure variation on this CPU and are not independent physical states.

# %%
identity = (
    "case",
    "model",
    "components",
    "reference",
    "R_J_mol_K",
    "T_K",
    "rho_mol_m3",
    "composition",
    "direction",
    "pressure_direction",
)
assert len(states) == 80
assert all(row["components"] == ["methane", "nitrogen"] for row in states[:10])
limits = dict(rtol=2e-12, atol=5e-14, equal_nan=False)
tables = {}
for tag, run in runs.items():
    options = run["inputs"]
    count, blocks, calls = (10, 15, 60) if tag in focused else (80, 7, 20)
    assert (options["repeats"], options["paired_calls"]) == (blocks, calls)
    assert (options["rtol"], options["atol"]) == (limits["rtol"], limits["atol"])
    assert options["binary_gerg"] == (tag in focused)
    assert run["versions"] == runs["after"]["versions"]
    for row, state in zip(run["checks"], states[:count], strict=True):
        assert all(row[k] == state[k] for k in identity)
        for path in (
            "torch_flash",
            "density",
            "seeded",
            "matrix",
            "direct",
            "second_reverse",
            "teqp",
        ):
            np.testing.assert_allclose(
                row[path]["psir_hvp"], state["teqp"]["psir_hvp"], **limits
            )
        for path in ("torch_flash", "second_reverse"):
            np.testing.assert_allclose(
                row[path]["pressure_hvp"], state["tensor_jvp"]["pressure_hvp"], **limits
            )
    frame = pd.DataFrame(run["timings"])
    samples = np.stack(frame.samples_us)
    assert samples.shape[1] == blocks and frame.calls_per_repeat.eq(calls).all()
    assert (samples > 0).all() and np.isfinite(samples).all()
    np.testing.assert_array_equal(
        np.median(samples, axis=1), frame.median_us.to_numpy()
    )
    tables[tag] = frame.set_index(
        ["operation", "stage", "library", "case"]
    ).sort_index()
print("Maximum absolute error in the default product, J/mol per step")
print(
    max(
        row["max_abs_error"]["density"]
        for tag in ("after", "after_repeat", "after_focus", "after_focus2")
        for row in runs[tag]["checks"]
    )
)


# %% [markdown]
# ## Ten methane and nitrogen states
#
# Each row summarizes ten states in a single process. The first-call and
# warm columns give medians across states in µs. A first call can reuse
# work from other stages in that process, so it is not a process startup
# time. The quartiles describe the ten ratios, each computed before
# aggregation. A single state can cross the threshold between runs.

# %%
def times(
    tag,
    stage="density",
    library="torch-flash",
    operation="psir_hvp",
    column="median_us",
):
    values = tables[tag].loc[(operation, stage, library), column]
    assert values.index.tolist() == list(range(len(runs[tag]["checks"])))
    return values.to_numpy()


def ratios(tag, stage="density"):
    return times(tag, stage) / times(tag, stage, "teqp")


rows = []
for tag in runs:
    r = ratios(tag)[:10]
    rows.append(
        [
            tag,
            np.median(times(tag, column="first_us")[:10]),
            np.median(times(tag, column="first_us", library="teqp")[:10]),
            np.median(times(tag)[:10]),
            np.median(times(tag, library="teqp")[:10]),
            *np.percentile(r, [25, 50, 75, 100]),
            np.count_nonzero(r < 10),
        ]
    )
display(
    pd.DataFrame(
        rows,
        columns=[
            "Run",
            "First",
            "teqp first",
            "Warm",
            "teqp warm",
            "Q1",
            "Ratio",
            "Q3",
            "Max",
            "Below 10",
        ],
    )
    .set_index("Run")
    .round(2)
)

# %%
previous = [k for k in runs if k.startswith("before")]
current = [k for k in runs if k.startswith("after")]
points = np.arange(1, 11)
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
blue, copper = "#126479", "#b24719"
for start, color in [(0, blue), (5, copper)]:
    subset = states[start : start + 5]
    rho = [s["rho_mol_m3"] / 1000 for s in subset]
    fraction = subset[0]["composition"][0]
    left.plot(
        rho,
        [s["density"]["psir_hvp"][0] for s in subset],
        color=color,
        lw=2.2,
        label=f"torch-flash, x(CH₄) = {fraction:.2f}",
    )
    left.scatter(
        rho,
        [s["teqp"]["psir_hvp"][0] for s in subset],
        s=55,
        facecolor="white",
        edgecolor=color,
        linewidth=1.6,
        zorder=4,
        label="teqp" if not start else None,
    )
left.set(
    title="Methane response along each path",
    xlabel="Molar density (kmol/m³)",
    ylabel="Change in residual μ of CH₄ (J/mol per step)",
)
left.legend(frameon=False)
right.axhline(10, color="#526273", ls="--", lw=1.2)
for group, shift, color, label in [
    (previous, -0.13, copper, "Previous"),
    (current, 0.13, blue, "Current"),
]:
    values = np.stack([ratios(k)[:10] for k in group])
    low, middle, high = np.percentile(values, [0, 50, 100], axis=0)
    right.vlines(points + shift, low, high, color=color, alpha=0.65, lw=2)
    right.scatter(points + shift, middle, s=38, color=color, label=label)
right.axvline(5.5, color="#c7d1d3", lw=1)
right.set(
    xticks=points,
    xlabel="State along the two paths",
    ylabel="torch-flash time / teqp time",
    title="Default reverse passes relative to teqp",
)
right.legend(frameon=False, ncol=2, loc="lower center")
right.margins(y=0.23)
for ax in (left, right):
    ax.grid(axis="y", alpha=0.20)
    ax.spines[["top", "right"]].set_visible(False)
plt.show()

# %% [markdown]
# **Figure 1.** Lines connect five prescribed states at 260, 300, 320,
# 380 and 420 K in order of increasing density. The circles on the left
# show the teqp prediction. The paths are not isotherms. States 1 to 5 have
# $x_{\mathrm{CH_4}}=0.90$ and states 6 to 10 have $x_{\mathrm{CH_4}}=0.65$.
# On the right, points show medians across the four processes for each
# revision and vertical lines span their ranges. The dashed line marks 10.

# %%
state_table = pd.DataFrame(
    {
        "State": points,
        "x(CH₄)": [s["composition"][0] for s in states[:10]],
        "T (K)": [s["T_K"] for s in states[:10]],
        "Density (mol/m³)": [s["rho_mol_m3"] for s in states[:10]],
    }
)
for group, label in [(previous, "Previous"), (current, "Current")]:
    state_table[f"{label} (µs)"] = np.median([times(k)[:10] for k in group], axis=0)
    values = np.stack([ratios(k)[:10] for k in group])
    state_table[f"{label} ratio"] = np.median(values, axis=0)
    state_table[f"{label} below 10"] = (values < 10).sum(axis=0)
display(state_table.set_index("State").round(3))
print("Median times and ratios across the ten state medians")
display(
    state_table[["Previous (µs)", "Current (µs)", "Previous ratio", "Current ratio"]]
    .median()
    .round(3)
)

# %% [markdown]
# ## Does the improvement extend to other mixtures?
#
# Each family contributes ten states. The full series uses identical
# repeat counts for all eight families. We first take the median of the
# two process medians for each state, then the median across the ten
# states. Speedups divide the previous time by the current time per state.
# The mixed pressure control varies temperature, molar density and
# independent mole amounts together. It uses the full graph and a
# forward derivative of the tensor gradient as its numerical reference.

# %%
labels = [
    "CH₄ / N₂",
    "GERG 3",
    "GERG 5",
    "GERG 8",
    "GERG 21",
    "CO₂ / H₂O",
    "CO₂ / H₂",
    "EOS-CG 3",
]


def paired(group, **kwargs):
    return np.median([times(k, **kwargs) for k in group[:2]], axis=0)


def by_family(values):
    return np.median(values.reshape(8, 10), axis=1)


old, new = paired(previous), paired(current)
teqp = paired(current, library="teqp")
pressure = dict(stage="combined", operation="pressure_hvp")
summary = pd.DataFrame(
    {
        "Mixture": labels,
        "Previous (µs)": by_family(old),
        "Current (µs)": by_family(new),
        "teqp (µs)": by_family(teqp),
        "Speedup": by_family(old / new),
        "Mixed pressure speedup": by_family(
            paired(previous, **pressure) / paired(current, **pressure)
        ),
        "Below 10, run 1": (ratios("after").reshape(8, 10) < 10).sum(axis=1),
        "Below 10, run 2": (ratios("after_repeat").reshape(8, 10) < 10).sum(axis=1),
    }
)
display(summary.set_index("Mixture").round(2))

# %% [markdown]
# The [allocation check](../../scripts/verify_helmholtz_workspace.py)
# measures the peak live bytes requested from C++ operator new by the
# standalone kernel on one state per family. It uses the same directional
# equations without a saved graph. The count includes the returned vector
# or matrix. It excludes the stack, allocator overhead, coefficient tables,
# PyTorch tensors and graph. The dense calculation ends when the matrix is ready.

# %%
workspace = pd.read_csv(data / "workspace.csv")
peak = workspace.pivot(
    index=["case", "species"], columns="operation", values="peak_live_bytes"
).reset_index()
assert peak["case"].tolist() == list(range(1, 80, 10))
assert peak["species"].tolist() == [s["ncomponents"] for s in states[1::10]]
assert (peak["product"] == 80 * peak["species"]).all()
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
positions = np.arange(len(labels))
for offset, col, label, color in [
    (-0.22, "Previous (µs)", "Previous", copper),
    (0, "Current (µs)", "Current", blue),
    (0.22, "teqp (µs)", "teqp", "#706291"),
]:
    left.scatter(summary[col], positions + offset, label=label, color=color, s=48)
left.set(
    xscale="log",
    yticks=positions,
    yticklabels=labels,
    title="Time for one directional response",
    xlabel="Median time (µs)",
)
left.invert_yaxis()
left.legend(frameon=False, loc="upper right")
gerg = peak.iloc[:5]
for field, color, label in [
    ("matrix", copper, "Full Hessian"),
    ("product", blue, "One direction"),
]:
    right.plot(
        gerg.species, gerg[field] / 1024, color=color, marker="o", lw=2, label=label
    )
right.set(
    xticks=gerg.species,
    yscale="log",
    title="Live C++ allocations in GERG-2008",
    xlabel="Number of components",
    ylabel="Peak requested storage (KiB)",
)
right.legend(frameon=False)
for ax in (left, right):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x" if ax is left else "y", alpha=0.20)
plt.show()

# %% [markdown]
# **Figure 2.** Each point on the left represents ten states. Both time and storage
# use logarithmic scales. The allocation check on the right uses one
# GERG state per component count. Across both models, the directional kernel
# requested 80 bytes per component at its peak. At 21 components the
# peak was 1,680 bytes for the product and 34,944 bytes for the matrix.
#
# ## Cost of different calls
#
# The default density call and the reduced energy multiplied by $RT$ at
# unit volume both use two reverse passes. The latter adds operations to
# the graph. The explicit seed supplies an existing scalar one to the first
# reverse pass. The direct call returns only the product. Each comparison
# has its own paired teqp measurement.

# %%
rows = []
for stage, name in [
    ("density", "Default"),
    ("combined", "RT times reduced energy"),
    ("seeded", "Explicit unit seed"),
    ("direct", "Direct product"),
]:
    for tag in full:
        r = ratios(tag, stage)
        rows.append(
            [
                name,
                tag,
                np.median(times(tag, stage)[:10]),
                np.median(r[:10]),
                sum(r[:10] < 10),
                sum(r < 10),
            ]
        )
display(
    pd.DataFrame(
        rows,
        columns=[
            "Method",
            "Run",
            "CH₄ / N₂ (µs)",
            "CH₄ / N₂ ratio",
            "Below 10 of 10",
            "Below 10 of 80",
        ],
    )
    .set_index(["Method", "Run"])
    .round(2)
)

# %% [markdown]
# ## What the comparison establishes
#
# Across the four processes for each revision, the per-state median
# ratios for methane and nitrogen ranged from 10.09 to 10.59 before
# and from 9.23 to 9.70 after the change. The median across the ten
# states fell from 103.8 to 95.8 µs. All ten current medians were
# below ten, but two individual measurements exceeded the threshold.
# At a methane mole fraction of 0.65, the ratio reached 10.012 at
# 320 K and 3000 mol/m³ and 10.022 at 380 K and 6000 mol/m³.
#
# The full series gave 79 and 80 states below ten, compared with 72
# and 70 previously. The median speedup by family ranged from 1.05
# to 1.11. Changes in the mixed pressure control went in both directions
# (0.98 to 1.03). These results apply to the scalar CPU graph. They
# give no timing bound for higher derivatives, GPU batches or a portable
# build without the PyTorch bridge.
#
# The [reproduction commands](../../docs/performance.md#reproducing-study-44)
# generate the eight independent process records and allocation counts.
# This notebook replays the stored measurements and checks the first
# state with the installed package.
