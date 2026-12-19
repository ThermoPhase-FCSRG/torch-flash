# %% [markdown]
# # Two reverse passes with an external RT factor
#
# In [study 44](44_composition_autograd.ipynb), the methane-nitrogen
# calculation took about 11.3 times as long as teqp when PyTorch
# multiplied the reduced energy by $RT$ outside the equation of state.
# Can the same expression reach a time ratio below ten with the
# default scalar gradient? We test the ten methane-nitrogen states
# and repeat the comparison on all 80 homogeneous states.
#
# ## The quantity returned by the gradient
#
# Let $N=\sum_i n_i$, $c=n/V$, $\rho=N/V$, $x=n/N$ and
# $B=A^r/(RT)=N\alpha^r(T,\rho,x)$. With the molar gas constant $R$
# in J/(mol K), $B$ has units of mol. At fixed temperature and volume,
#
# $$\mu^r = \nabla_n(RT B),\qquad
# D_d\mu^r = RT\,\nabla_n^2 B\,d
# = \nabla_c^2(A^r/V)\,(d/V).$$
#
# The direction $d=(1,-2,3,\ldots)/\|(1,-2,3,\ldots)\|_2$ is in mol
# per step. At $V=1$ m³, $d$ and $d/V$ have equal numerical entries.
# The response is in J/mol per step and excludes the ideal contribution.
# The first example evaluates the timed expression. PyTorch
# supplies the unit gradient for the scalar energy.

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
data = root / "notebooks/performance/results/external_rt"
full = ["before", "after", "after_repeat", "before_repeat"]
focused = ["before_focus", "after_focus", "after_focus2", "before_focus2"]
runs = {k: json.loads((data / f"{k}.json").read_text()) for k in full + focused}
states = runs["after"]["checks"]
sample = states[0]
cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1)
eos = tf.gerg2008(sample["components"])
t = cfg.tensor(sample["T_K"])
volume = cfg.tensor(1.0)
n = (sample["rho_mol_m3"] * cfg.tensor(sample["composition"]) * volume).requires_grad_()
direction = cfg.tensor(sample["direction"])
rt = float(eos.gas_constant) * t
energy = rt * eos.residual_helmholtz_rt(t, volume, n)
(mu,) = torch.autograd.grad(energy, n, create_graph=True)
(response,) = torch.autograd.grad(mu, n, direction)
torch.testing.assert_close(
    response, cfg.tensor(sample["teqp"]["psir_hvp"]), rtol=2e-12, atol=5e-14
)
print("Recorded versions", runs["after"]["versions"])
print("Residual chemical potentials (J/mol)", mu.detach().tolist())
print("Change per step (J/mol)", response.tolist())

# %% [markdown]
# The outer multiplication stays in the PyTorch graph. If temperature
# also requires a gradient, the product rule contributes $RB$ to the
# temperature derivative in addition to $RT\,\partial_T B$. Moving
# $RT$ into a constant gradient seed would omit that term. The
# [regression tests](../../tests/test_helmholtz_external_scale.py)
# include active temperature and volume, variable multipliers and
# derivatives through fourth order.
#
# The [CPU implementation](../../src/native/helmholtz_autograd.hpp)
# allocates the dense results directly and shares a checked reference
# to the coefficient tables between reverse passes. With fixed $T,V$
# and an ordinary contiguous direction, the second pass reads the
# direction from PyTorch and writes the scaled response to its output
# tensor. Pair terms still take $O(C^2)$ work for $C$ species and
# $O(C)$ extra storage. Further differentiation uses the tensor
# equations, which can allocate quadratic pair arrays.
#
# ## Matched states and reference values
#
# This is numerical verification on prescribed homogeneous states.
# The [model comparison](../../scripts/benchmark_helmholtz_kernels.py)
# uses GERG-2008 with 2, 3, 5, 8 and 21 species and EOS-CG-2021 with
# CO₂ and water, hydrogen or both. The teqp references are GERG2008resid
# and a multifluid model with matched coefficients. Both implementations
# use the same coefficients for the CO₂-hydrogen pair, so agreement cannot
# establish their predictive accuracy. The [driver](../../scripts/benchmark_helmholtz_hvp.py)
# checks gas constants, critical constants and reducing functions. Positive
# pressure and isothermal slope do not establish global phase stability.
#
# The reference calculation forms the full Hessian with
# `build_Psir_Hessian_autodiff` and multiplies by $d/V$. Both libraries
# return the same vector. We also check a mixed pressure product with
# a forward derivative of the tensor gradient.

# %%
assert len(states) == 80
assert all(r["components"] == ["methane", "nitrogen"] for r in states[:10])
limits = dict(rtol=2e-12, atol=5e-14, equal_nan=False)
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
tables = {}
for name, run in runs.items():
    size, repeats, calls = (80, 7, 20) if name in full else (10, 15, 60)
    opts = run["inputs"]
    assert opts["warmups_after_first"] == 1
    assert opts["external_rt"] and opts["binary_gerg"] == (name in focused)
    assert (opts["device"], opts["dtype"], opts["threads"]) == ("cpu", "float64", 1)
    assert (opts["repeats"], opts["paired_calls"]) == (repeats, calls)
    assert (opts["rtol"], opts["atol"]) == (limits["rtol"], limits["atol"])
    assert run["versions"] == runs["after"]["versions"]
    for row, state in zip(run["checks"], states[:size], strict=True):
        assert all(row[k] == state[k] for k in identity)
        for key in (
            "torch_flash",
            "external_seeded",
            "second_reverse",
            "matrix",
            "direct",
            "density",
            "seeded",
            "teqp",
        ):
            np.testing.assert_allclose(
                row[key]["psir_hvp"], state["teqp"]["psir_hvp"], **limits
            )
        for key in ("torch_flash", "second_reverse"):
            np.testing.assert_allclose(
                row[key]["pressure_hvp"], state["tensor_jvp"]["pressure_hvp"], **limits
            )
    frame = pd.DataFrame(run["timings"])
    samples = np.stack(frame.samples_us)
    assert samples.shape[1] == repeats and frame.calls_per_repeat.eq(calls).all()
    assert np.isfinite(samples).all() and (samples > 0).all()
    np.testing.assert_array_equal(
        np.median(samples, axis=1), frame.median_us.to_numpy()
    )
    tables[name] = frame.set_index(
        ["operation", "stage", "library", "case"]
    ).sort_index()

for size in (10, 80):
    error = max(row["max_abs_error"]["psir_hvp"] for row in states[:size])
    print(f"Maximum absolute error in {size} states (J/mol per step) = {error:.3g}")


# %% [markdown]
# ## Methane and nitrogen
#
# We used one thread pinned to a logical CPU on a Xeon Silver 4216,
# float64 and a build linked to PyTorch. Separate processes ran the
# previous and current revisions in the order previous, current,
# current, previous. The full series used seven blocks of 20 calls.
# A second series used 15 blocks of 60 calls on the ten binary GERG states.
# Each stage timed its first call and warmed up once more. The two
# libraries alternated order between blocks. Input arrays, $RT$ and the
# direction were prepared before timing. Each call included multiplication
# by $RT$, graph creation and both reverse passes in torch-flash.
#
# The first and warm times below are medians across the ten states.
# The first call of a stage can benefit from earlier stages in the same
# process. For each state we divide its median warm time by the paired
# teqp median. The quartiles describe variation between the ten ratios.

# %%
def times(
    name,
    stage="combined",
    library="torch-flash",
    operation="psir_hvp",
    column="median_us",
):
    values = tables[name].loc[(operation, stage, library), column]
    assert values.index.tolist() == list(range(len(runs[name]["checks"])))
    return values.to_numpy()


def ratio(name, stage="combined"):
    return times(name, stage) / times(name, stage, "teqp")


rows = []
for name in runs:
    r = ratio(name)[:10]
    rows.append(
        [
            name,
            np.median(times(name, column="first_us")[:10]),
            np.median(times(name, library="teqp", column="first_us")[:10]),
            np.median(times(name)[:10]),
            np.median(times(name, library="teqp")[:10]),
            *np.percentile(r, [25, 50, 75]),
            sum(r < 10),
        ]
    )
display(
    pd.DataFrame(
        rows,
        columns=[
            "Run",
            "First (µs)",
            "teqp first (µs)",
            "Warm (µs)",
            "teqp warm (µs)",
            "Q1",
            "Median ratio",
            "Q3",
            "Below 10",
        ],
    )
    .set_index("Run")
    .round(3)
)

# %%
previous = [name for name in runs if name.startswith("before")]
current = [name for name in runs if name.startswith("after")]
blue, orange, grey = "#126479", "#b24719", "#536077"
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
for start, color in [(0, blue), (5, orange)]:
    path = states[start : start + 5]
    rho = [s["rho_mol_m3"] / 1000 for s in path]
    left.plot(
        rho,
        [s["torch_flash"]["psir_hvp"][1] for s in path],
        color=color,
        lw=2,
        label=f"torch-flash, x(CH₄) = {path[0]['composition'][0]:.2f}",
    )
    left.scatter(
        rho,
        [s["teqp"]["psir_hvp"][1] for s in path],
        edgecolor=color,
        facecolor="white",
        label="teqp" if not start else None,
        lw=1.5,
        s=48,
        zorder=4,
    )
left.set(
    title="Nitrogen response along two paths",
    xlabel="Molar density (kmol/m³)",
    ylabel="Change in residual μ of N₂ (J/mol per step)",
)
left.legend(frameon=False)
right.axhline(10, color=grey, ls="--", lw=1.2)
points = np.arange(1, 11)
for names, shift, color, label in [
    (previous, -0.13, orange, "Previous"),
    (current, 0.13, blue, "Current"),
]:
    low, middle, high = np.percentile(
        [ratio(k)[:10] for k in names], [0, 50, 100], axis=0
    )
    right.vlines(points + shift, low, high, lw=2, color=color, alpha=0.65)
    right.scatter(points + shift, middle, s=35, color=color, label=label)
right.axvline(5.5, color="#c7d1d3", lw=1)
right.set(
    xticks=points,
    xlabel="State along the two paths",
    ylabel="torch-flash time / teqp time",
    title="Energy with external RT and default seed",
)
right.margins(y=0.24)
right.legend(frameon=False, ncol=2, loc="lower center")
for ax in (left, right):
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
plt.show()

# %% [markdown]
# **Figure 1.** The lines connect prescribed states at 260, 300, 320,
# 380 and 420 K with molar densities of 0.1, 1, 3, 6 and 8 kmol/m³,
# respectively. States 1 to 5 have a methane mole fraction of 0.90
# and states 6 to 10 have 0.65. The markers on the left show the teqp
# results. On the right, points show medians over four processes per
# revision and bars span the range. The dashed line marks the criterion.

# %% [markdown]
# ## Effect of mixture size and of the scalar seed
#
# We summarize each state by the median across the two full runs for
# each revision. The first panel shows typical times for each group of
# ten states. The second compares the default call with the same
# expression and a preallocated scalar one as `grad_outputs`. The two
# calls differ only in how PyTorch receives the unit gradient.
#
# For comparison we also report the physical density API, which includes
# $RT$ inside the scalar node. At unit volume the numerical result is
# the same. The time for $RT\,n^\mathsf{T}n$ uses a different graph.
# This control shows the cost of two reverse passes without a fluid
# model. Subtracting it would not isolate the cost of the equation of state.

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


def groups(series):
    return np.median(series.reshape(8, 10), axis=1)


old, new = [
    np.median([times(k) for k in keys[:2]], axis=0) for keys in (previous, current)
]
teqp = np.median([times(k, library="teqp") for k in current[:2]], axis=0)
grouped = pd.DataFrame(
    {
        "Mixture": labels,
        "Previous (µs)": groups(old),
        "Current (µs)": groups(new),
        "teqp (µs)": groups(teqp),
        "Speedup": groups(old / new),
        "Below 10, run 1": (ratio("after").reshape(8, 10) < 10).sum(axis=1),
        "Below 10, run 2": (ratio("after_repeat").reshape(8, 10) < 10).sum(axis=1),
    }
)
display(grouped.set_index("Mixture").round(3))
print(
    f"Shorter warm times in {(new < old).sum()} of {len(old)} states. "
    f"Median speedup = {np.median(old / new):.3f}"
)

# %%
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
positions = np.arange(len(labels))
for shift, values, label, color in [
    (-0.22, old, "Previous", orange),
    (0, new, "Current", blue),
    (0.22, teqp, "teqp", grey),
]:
    left.scatter(groups(values), positions + shift, label=label, color=color, s=42)
left.set(
    xscale="log",
    yticks=positions,
    yticklabels=labels,
    title="External RT with the default seed",
    xlabel="Median time (µs)",
)
left.invert_yaxis()
left.legend(frameon=False, loc="upper right")
right.axvline(10, color=grey, ls="--", lw=1.2)
for shift, stage, label, color in [
    (-0.12, "combined", "Default", blue),
    (0.12, "external_seeded", "Supplied one", orange),
]:
    values = np.percentile(
        [ratio(k, stage)[:10] for k in current], [0, 50, 100], axis=0
    )
    right.hlines(points + shift, values[0], values[2], lw=2, color=color, alpha=0.65)
    right.scatter(values[1], points + shift, label=label, color=color, s=35)
right.set(
    yticks=points,
    ylabel="Methane-nitrogen state",
    xlabel="torch-flash time / teqp time",
    title="Two ways to supply the unit gradient",
)
right.set_ylim(12, 0.5)
right.legend(frameon=False, loc="lower center", ncol=2)
for ax in (left, right):
    ax.grid(axis="x", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
plt.show()

# %% [markdown]
# **Figure 2.** Times on the left use a logarithmic scale. The teqp
# timing includes the full residual Hessian for every component count.
# The right panel uses a linear scale with the same state numbering and
# range convention as Figure 1. Both calls multiply by $RT$ externally.

# %%
rows = []
for name in full:
    control = times(name, operation="scaled_dot")
    for stage, label in [
        ("combined", "External RT"),
        ("external_seeded", "External RT, supplied one"),
        ("density", "Energy density"),
        ("direct", "Direct product"),
    ]:
        r = ratio(name, stage)
        rows.append(
            [
                name,
                label,
                np.median(times(name, stage)[:10]),
                np.median(r[:10]),
                sum(r[:10] < 10),
                sum(r < 10),
            ]
        )
    rows.append([name, "RT times dot", np.median(control[:10]), np.nan, np.nan, np.nan])
summary = pd.DataFrame(
    rows,
    columns=[
        "Process",
        "Calculation",
        "CH₄ / N₂ (µs)",
        "Ratio",
        "Below 10 of 10",
        "Below 10 of 80",
    ],
)
display(
    summary.astype({"Below 10 of 10": "Int64", "Below 10 of 80": "Int64"})
    .set_index(["Process", "Calculation"])
    .round(3)
    .astype(object)
    .fillna("—")
)

# %% [markdown]
# The direct product omits construction of an autograd graph. We report
# its cost separately. The quadratic control has no teqp counterpart.
# The last table summarizes all four processes per revision for the ten
# methane-nitrogen states. Each state contributes one median. The last
# column counts individual measurements across states and processes.

# %%
rows = []
for names, revision in [(previous, "Previous"), (current, "Current")]:
    for stage, label in [
        ("combined", "External RT, default"),
        ("external_seeded", "External RT, supplied one"),
        ("density", "Energy density"),
        ("direct", "Direct product"),
    ]:
        elapsed = np.median([times(k, stage)[:10] for k in names], axis=0)
        measurements = np.stack([ratio(k, stage)[:10] for k in names])
        typical = np.median(measurements, axis=0)
        reference_times = np.median(
            [times(k, stage, "teqp")[:10] for k in names], axis=0
        )
        rows.append(
            [
                revision,
                label,
                np.median(elapsed),
                np.median(reference_times),
                *np.percentile(typical, [0, 50, 100]),
                sum(typical < 10),
                np.count_nonzero(measurements < 10),
            ]
        )
display(
    pd.DataFrame(
        rows,
        columns=[
            "Revision",
            "Calculation",
            "Time (µs)",
            "teqp (µs)",
            "Min ratio",
            "Median ratio",
            "Max ratio",
            "Below 10 of 10",
            "Below 10 of 40",
        ],
    )
    .set_index(["Revision", "Calculation"])
    .round(3)
)

# %% [markdown]
# ## What changed in the default call?
#
# For methane and nitrogen the median time fell from 114.4 to 105.0 µs.
# The median ratio to teqp fell from 11.61 to 10.48. The ten state
# medians ranged from 10.14 to 10.85, all above the target. Supplying
# the unit gradient reduced the median ratio to 10.07. Four states
# then had ratios below ten. These are descriptive results from two
# timing protocols on a single CPU.
#
# Across the 80 states, 72 had shorter median times. The median
# speedup was $1.08\times$. The two full runs put 71 and 70 states below ten
# with the default gradient, compared with 68 in each previous run.
# The largest absolute difference from teqp was $1.38\times 10^{-14}$
# J/mol per step. Both runs with the energy density API put all 80
# states below ten. That API uses concentrations as inputs. The
# comparison concerns the same output vector. For large mixtures,
# forming a full Hessian in teqp costs more than computing one product.
#
# The results apply to scalar composition products in float64.
# They do not measure workloads with active temperature, gradients of
# fitted coefficients, higher derivatives or GPU batches.
# See the [reproduction instructions](../../docs/performance.md#reproducing-study-45).
