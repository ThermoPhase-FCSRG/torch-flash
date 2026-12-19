# %% [markdown]
# # Helmholtz gradients and Hessian-vector products with PyTorch autograd
#
# How close does `torch.autograd.grad` come to teqp when we build a fresh
# graph for every evaluation? Do we gain throughput by differentiating
# ten distinct states together? We revisit the 80 homogeneous states in
# [study 46](46_helmholtz_operators.ipynb). The scalar time targets are
# at most 3 times the teqp time for a gradient and 10 times for a
# Hessian-vector product (HVP) with an external $RT$ factor.
#
# ## What the reverse-mode calculations return
#
# Let $c=n/V$ denote the vector of molar concentrations in mol/m³.
# At fixed temperature $T$, the gradient of the residual Helmholtz
# energy density $\Psi^r=A^r/V$ gives residual chemical potentials
# in J/mol.
#
# $$\mu^r=\nabla_c\Psi^r,\qquad H=\nabla_c^2\Psi^r.$$
#
# We also multiply the extensive reduced energy by $RT$ outside the
# model. We time the gradient with respect to mole amounts as a separate
# workload. At fixed $T$ and $V$ this returns the same chemical potentials.
# For the HVP we differentiate twice in mole amounts at fixed
# $T$ and total volume $V$. For an amount direction $d$ in mol per step,
#
# $$\nabla_n^2\!\left[RT\frac{A^r}{RT}\right]d = H(d/V).$$
#
# The product gives a change in residual chemical potentials in J/mol
# per step. We use $V=1$ m³ and the direction $(1,-2,3,\ldots)$ scaled
# to unit Euclidean norm. The numerical entries of $d$ and $d/V$ then
# coincide. The main comparison uses the default scalar seed.
# A separate experiment supplies the unit weights explicitly.
#
# The example uses methane and nitrogen at 320 K and 3000 mol/m³.
# All calls start from the same physical state.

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
data = root / "notebooks/performance/results/helmholtz_generic"
names = ("before", "after", "seed", "seed_repeat", "after_repeat", "before_repeat")
runs = {name: json.loads((data / f"{name}.json").read_text()) for name in names}
states = runs["after"]["checks"]
sample = states[2]
cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1)
model = tf.gerg2008(sample["components"])
t = cfg.tensor(sample["T_K"])
v = cfg.tensor(1.0)
c = cfg.tensor(sample["composition"]) * sample["rho_mol_m3"]
n = (v * c).requires_grad_()
d = cfg.tensor(sample["direction"])
rt = model.gas_constant * t

c.requires_grad_()
(mu,) = torch.autograd.grad(model.residual_helmholtz_density(t, c), c)
energy = rt * model.residual_helmholtz_rt(t, v, n)
(first,) = torch.autograd.grad(energy, n, create_graph=True)
(hvp,) = torch.autograd.grad(first, n, d)

gradient, external, product = (
    "gradient.autograd",
    "gradient.external_rt",
    "hvp.external_rt",
)
limits = dict(rtol=2e-12, atol=5e-14, equal_nan=False)
torch.testing.assert_close(mu, cfg.tensor(sample["teqp"][gradient]), **limits)
torch.testing.assert_close(first, cfg.tensor(sample["teqp"][external]), **limits)
torch.testing.assert_close(hvp, cfg.tensor(sample["teqp"][product]), **limits)
print("Recorded versions", runs["after"]["versions"])
print("Residual chemical potentials (J/mol)", mu.tolist())
print("Change per step (J/mol)", hvp.tolist())

# %% [markdown]
# ## Verification against teqp
#
# The [grid](../../scripts/benchmark_helmholtz_kernels.py) includes
# [GERG-2008](../../src/torch_flash/data/models/multiparameter/gerg-2008.yaml)
# with 2, 3, 5, 8 and 21 components
# ([Kunz and Wagner, 2012](https://doi.org/10.1021/je300655b), Eqs. 10-11,
# 16-18 and Table B3) and
# [EOS-CG-2021](../../src/torch_flash/data/models/multiparameter/eos-cg-2021.yaml)
# with CO₂ and water, hydrogen or both
# ([Neumann et al., 2023](https://doi.org/10.1007/s10765-023-03263-6), Eqs. 3-6,
# 8 and 11). The teqp models are GERG2008resid and multifluid. The
# CO₂-hydrogen pair uses the same supplied coefficients in both packages.
#
# The [benchmark](../../scripts/benchmark_helmholtz_generic.py) checks
# the gas constant, critical constants and reducing functions. We verify
# every scalar and batch entry against the corresponding scalar teqp
# result. The reference HVP uses the full concentration Hessian followed
# by a matrix-vector product. Each prescribed state has positive pressure
# and positive isothermal pressure slope. Those checks alone cannot
# establish phase stability. The comparison tests numerical agreement
# for the selected models and parameter sets.

# %%
tasks = {
    gradient: "Density gradient",
    external: "Gradient with external RT",
    product: "HVP with external RT",
}
goals = {gradient: 3, external: 3, product: 10}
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
)
assert len(states) == 80 and all(
    s["components"] == ["methane", "nitrogen"] for s in states[:10]
)
errors = []
for name, run in runs.items():
    opts = run["inputs"]
    assert (
        run["versions"] == runs["after"]["versions"]
        and run["versions"]["teqp"] == "0.23.2"
    )
    assert opts["unit_seed"] == name.startswith("seed")
    assert (
        opts["volume_m3"] == 1 and not opts["binary_gerg"] and not opts["skip_batches"]
    )
    assert (opts["device"], opts["dtype"], opts["threads"]) == ("cpu", "float64", 1)
    assert (opts["warmups_after_first"], opts["repeats"], opts["paired_calls"]) == (
        1,
        7,
        25,
    )
    assert (opts["batch_size"], opts["batch_repeats"], opts["batch_calls"]) == (
        10,
        5,
        3,
    )
    assert (opts["rtol"], opts["atol"]) == (limits["rtol"], limits["atol"])
    for row, state in zip(run["checks"], states, strict=True):
        assert all(row[k] == state[k] for k in identity)
        assert row["pressure_Pa"] > 0 and row["dp_drho_Pa_m3_mol"] > 0
        expected = 2 * row["R_J_mol_K"] * row["T_K"] * np.array(row["direction"])
        np.testing.assert_array_equal(
            row["control"][gradient], np.ones(row["ncomponents"])
        )
        np.testing.assert_array_equal(row["control"][product], expected)
        np.testing.assert_array_equal(
            row["control"][external],
            np.full(row["ncomponents"], row["R_J_mol_K"] * row["T_K"]),
        )
        np.testing.assert_allclose(
            row["torch_flash"][external], row["torch_flash"][gradient], **limits
        )
    assert len(run["batches"]) == 8
    for task in tasks:
        reference = [s["teqp"][task] for s in states]
        for mode, rows in (("Scalar", run["checks"]), ("Batch", run["batches"])):
            differences = []
            for i, row in enumerate(rows):
                start = row["case"]
                if mode == "Batch":
                    assert start == 10 * i and row["cases"] == list(
                        range(start, start + 10)
                    )
                    target = np.array(reference[start : start + 10])
                else:
                    assert start == i
                    target = np.array(reference[i])
                assert np.isfinite(target).all()
                for library in ("torch_flash", "teqp"):
                    values = np.array(row[library][task])
                    assert values.shape == target.shape
                    np.testing.assert_allclose(values, target, **limits)
                differences.append(
                    abs(np.array(row["torch_flash"][task]) - target).max()
                )
            errors.append([name, mode, tasks[task], max(differences)])

errors = pd.DataFrame(errors, columns=["Run", "Mode", "Quantity", "Max error"])
display(
    errors.pivot(index="Run", columns=["Mode", "Quantity"], values="Max error").loc[
        list(names)
    ]
)

# %% [markdown]
# The table reports maximum absolute errors in J/mol for the gradient
# and J/mol per step for the HVP. The plot shows how the nitrogen
# component of each vector varies along two prescribed paths.

# %%
blue, orange = "#116C81", "#B74715"
fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3), layout="constrained")
for ax, task, title, unit in zip(
    axes,
    (gradient, product),
    ["Residual chemical potential of N₂", "Directional change for N₂"],
    ["J/mol", "J/mol per step"],
    strict=True,
):
    for start, color in [(0, blue), (5, orange)]:
        path = states[start : start + 5]
        densities = [s["rho_mol_m3"] / 1000 for s in path]
        x = path[0]["composition"][0]
        ax.plot(
            densities,
            [s["torch_flash"][task][1] for s in path],
            color=color,
            lw=2,
            label=f"torch-flash, x(CH₄) = {x:.2f}",
        )
        ax.scatter(
            densities,
            [s["teqp"][task][1] for s in path],
            facecolors="white",
            edgecolors=color,
            s=48,
            lw=1.5,
            zorder=3,
            label="teqp" if not start else None,
        )
    ax.set(title=title, xlabel="Molar density (kmol/m³)", ylabel=unit)
    ax.grid(alpha=0.2)
    ax.spines[["right", "top"]].set_visible(False)
axes[0].legend(frameon=False)
description = (
    "Nitrogen residual chemical potential and directional change at methane mole fractions "
    "0.90 and 0.65. Open teqp markers overlay the torch-flash curves."
)
display(fig, metadata={"image/png": {"alt": description}})
plt.close(fig)

# %% [markdown]
# **Figure 1.** Lines connect the scalar torch-flash results for each
# methane mole fraction. Open circles mark teqp results. Temperature
# rises from 260 through 300, 320 and 380 to 420 K as density increases.
# These paths sample both temperature and density effects.
#
# ## Latency for independent scalar calls
#
# For each build we ran two processes with the default seed. Two
# more processes used explicit weights on the current build. All six
# processes used float64, one CPU thread
# on a Xeon Silver 4216 and a CPU extension linked to PyTorch.
# The first call for each task and state may benefit from earlier
# evaluations in the same process. One warmup followed that call.
# Each library then ran seven blocks of 25 scalar
# calls, alternating which library went first. The timed calls include
# graph construction and the reverse passes. We prepared all input
# tensors and NumPy arrays before timing.
#
# Within each process and state, we divide the warm median time of
# torch-flash by the warm median time of teqp. We then take the median
# ratio over the two processes for each build and summarize these
# ratios across states. The ratio of the two overall time medians
# can differ from this statistic.

# %%
records = []
for run_name, run in runs.items():
    for key, repeats, count in [
        ("timings", 7, 25),
        ("controls", 7, 25),
        ("batch_timings", 5, 3),
    ]:
        frame = pd.DataFrame(run[key])
        samples = np.stack(frame.samples_us)
        assert samples.shape[1] == repeats and frame.calls_per_repeat.eq(count).all()
        assert np.isfinite(samples).all() and (samples > 0).all()
        np.testing.assert_array_equal(
            np.percentile(samples, [25, 50, 75], axis=1).T,
            frame[["q25_us", "median_us", "q75_us"]],
        )
        frame["task"] = frame.operation + "." + frame.stage
        frame["run"] = run_name
        frame["mode"] = "Batch" if key == "batch_timings" else "Scalar"
        records.append(frame)

times = pd.concat(records).pivot(
    index=["mode", "task", "run", "case"],
    columns="library",
    values=["first_us", "median_us"],
)
pairs = times["median_us"].copy()
pairs["first"] = times["first_us"]["torch-flash"]
pairs["first_ref"] = times["first_us"]["teqp"]
pairs["ratio"] = pairs["torch-flash"] / pairs["teqp"]
run_names = pairs.index.get_level_values("run")
pairs["build"] = np.select(
    [run_names.str.startswith("after"), run_names.str.startswith("seed")],
    ["Current", "Explicit"],
    default="Previous",
)
scalar = pairs.loc["Scalar"]
batch = pairs.loc["Batch"].drop(columns="torch")
assert (
    len(scalar) == len(names) * len(tasks) * 80
    and len(batch) == len(names) * len(tasks) * 8
)
for frame in (scalar, batch):
    numbers = frame.drop(columns="build").to_numpy()
    assert np.isfinite(numbers).all() and (numbers > 0).all()

# %%
per_state = scalar.groupby(["build", "task", "case"]).median()
current = per_state.loc["Current"]
previous = per_state.loc["Previous"]
rows = []
for task, title in tasks.items():
    for group, selection in [("CH₄ / N₂", range(10)), ("All", range(80))]:
        subset = current.loc[task].loc[selection]
        speedup = (
            previous.loc[task].loc[selection, "torch-flash"] / subset["torch-flash"]
        )
        rows.append(
            [
                title,
                group,
                subset["torch-flash"].median(),
                subset.teqp.median(),
                subset.ratio.min(),
                subset.ratio.median(),
                subset.ratio.max(),
                goals[task],
                (subset.ratio <= goals[task]).sum(),
                speedup.median(),
            ]
        )
summary = pd.DataFrame(
    rows,
    columns=[
        "Task",
        "States",
        "Current µs",
        "teqp µs",
        "Min",
        "Median",
        "Max",
        "Goal",
        "Within goal",
        "Speedup",
    ],
).set_index(["Task", "States"])
display(summary.round(3))

# %% [markdown]
# Min, median and max refer to time ratios in the current build.
# Speedup divides the previous time by the current time at each state.
# The next table separates the six runs. Each row summarizes 80 states.
# The first and warm columns give medians in µs. The first HVP of
# the first state in each process can include one-time initialization.
# We show those six calls separately in ms.
#
# Three controls use the same input shapes and number of reverse passes.
# The gradient of $\sum_i c_i$ is a vector of ones, and every derivative
# of $RT\sum_i n_i$ with respect to one amount equals $RT$. The HVP of
# $RT(c^\mathsf{T} c)$ is $2RTd$. The driver timed these polynomials
# after the scalar comparisons. Their graphs differ from the Helmholtz
# graphs. The controls give context for the cost of automatic
# differentiation, without isolating a fixed overhead.

# %%
run_summary = scalar.groupby(["task", "run"]).median(numeric_only=True)
run_order = pd.MultiIndex.from_product([tasks, names], names=["task", "run"])
run_summary = run_summary.loc[
    run_order, ["first", "first_ref", "torch-flash", "teqp", "torch", "ratio"]
]
run_summary.columns = [
    "First",
    "teqp first",
    "Warm",
    "teqp warm",
    "Control warm",
    "Ratio",
]
display(run_summary.round(3))
first_product = scalar.loc[product].xs(0, level="case").loc[list(names), "first"]
print("First torch-flash HVP in each process (ms)")
display((first_product / 1000).round(3).rename("First HVP"))

# %% [markdown]
# ## Throughput for ten distinct states
#
# Each mixture has ten rows of concentrations, one row per state.
# The [driver](../../scripts/benchmark_helmholtz_generic.py) sums the ten
# scalar objectives into one loss and differentiates with respect to
# the full concentration or amount matrix. Each row has its own
# variables, so this returns ten separate answers. The teqp timing
# includes a Python loop over the same ten states with prepared inputs.
#
# After the first call and one warmup, we timed five paired blocks of
# three batches. We report median times for a whole batch and the mean
# cost per state within that batch. Each batch ratio compares the entire
# torch-flash batch with the full teqp loop. We take the median of
# those ratios over the two processes. Speedup compares previous
# and current torch-flash batch times. The scalar targets apply only
# to individual calls.

# %%
per_batch = batch.groupby(["build", "task", "case"]).median()
new_batches = per_batch.loc["Current"]
old_batches = per_batch.loc["Previous"]
batch_rows = []
for task, title in tasks.items():
    for i, label in enumerate(labels):
        case = i * 10
        result = new_batches.loc[(task, case), :]
        prior = old_batches.loc[(task, case), "torch-flash"]
        batch_rows.append(
            [
                title,
                label,
                result["first"],
                result["first_ref"],
                result["torch-flash"],
                result.teqp,
                result["torch-flash"] / 10,
                result.ratio,
                prior / result["torch-flash"],
            ]
        )
batch_summary = pd.DataFrame(
    batch_rows,
    columns=[
        "Task",
        "Mixture",
        "First µs",
        "teqp first µs",
        "Warm µs",
        "teqp warm µs",
        "µs/state",
        "Ratio",
        "Speedup",
    ],
).set_index(["Task", "Mixture"])
display(batch_summary.round(3))

# %%
fig, axes = plt.subplots(1, 3, figsize=(13.6, 5.1), layout="constrained", sharey=True)
offsets = np.arange(len(labels))
for ax, task, title in zip(axes, tasks, tasks.values(), strict=True):
    group = current.loc[task]
    single = group.groupby(group.index // 10).median()
    together = new_batches.loc[task]
    for key, color, library in [
        ("torch-flash", blue, "torch-flash"),
        ("teqp", orange, "teqp"),
    ]:
        shift = -0.13 if key == "torch-flash" else 0.13
        per_row = together[key].to_numpy() / 10
        ax.hlines(offsets + shift, single[key], per_row, color=color, alpha=0.5)
        ax.scatter(
            single[key],
            offsets + shift,
            s=42,
            facecolors="white",
            edgecolors=color,
            linewidths=1.6,
            label=f"{library} scalar",
        )
        ax.scatter(
            per_row,
            offsets + shift,
            s=38,
            color=color,
            marker="D",
            label=f"{library} batch" if key == "torch-flash" else "teqp loop",
        )
    ax.set(title=title, xscale="log", xlabel="Time per state (µs)")
    ax.set_yticks(offsets, labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.grid(axis="x", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
fig.legend(
    *axes[0].get_legend_handles_labels(),
    ncol=4,
    loc="outside lower center",
    frameon=False,
)
description = (
    "Time per state for gradients and external RT Hessian-vector products across eight "
    "mixtures. Open circles show scalar calls and diamonds show ten-state times divided by ten."
)
display(fig, metadata={"image/png": {"alt": description}})
plt.close(fig)

# %% [markdown]
# **Figure 2.** Each line connects the median scalar latency for ten
# states to the time per state in a batch or loop. The panels use
# logarithmic time axes. The GERG numbers give the component counts.
#
# ## Supplying the unit weights explicitly
#
# A vector of ones gives the same derivatives as summing the independent
# energies. We prepare these weights before timing. In a batch we can
# skip both the sum and its reverse pass. At one state the seed is a
# scalar one. All three calls still construct a fresh graph.
#
# The following example computes a batch of HVPs using the first ten
# states. We verify every entry against the separate scalar reference.

# %%
points = states[:10]
temperature = cfg.tensor([row["T_K"] for row in points])
amounts = (
    cfg.tensor([row["composition"] for row in points])
    * cfg.tensor([row["rho_mol_m3"] for row in points])[:, None]
    * v
)
amounts.requires_grad_()
directions = cfg.tensor([row["direction"] for row in points])
weights = torch.ones_like(temperature)
factor = model.gas_constant * temperature
energies = factor * model.residual_helmholtz_rt(temperature, v, amounts)
(potentials,) = torch.autograd.grad(energies, amounts, weights, create_graph=True)
(changes,) = torch.autograd.grad(potentials, amounts, directions)
torch.testing.assert_close(
    changes, cfg.tensor([row["teqp"][product] for row in points]), **limits
)

# %%
rows = []
for task, title in tasks.items():
    for layout, table in [("Scalar", per_state), ("Batch", per_batch)]:
        default = table.loc["Current"].loc[task]
        explicit = table.loc["Explicit"].loc[task]
        rows.append(
            [
                title,
                layout,
                len(explicit),
                explicit["first"].median(),
                explicit["torch-flash"].median(),
                explicit.teqp.median(),
                (default["torch-flash"] / explicit["torch-flash"]).median(),
                explicit.ratio.median(),
                explicit.ratio.max(),
                (explicit.ratio <= goals[task]).sum(),
            ]
        )
display(
    pd.DataFrame(
        rows,
        columns=[
            "Task",
            "Layout",
            "Cases",
            "First µs",
            "Warm µs",
            "teqp µs",
            "Speedup",
            "Median ratio",
            "Max ratio",
            "Within factor",
        ],
    )
    .set_index(["Task", "Layout"])
    .round(3)
)

# %% [markdown]
# Speedup compares the default and explicit seeds on the current build.
# The last column counts individual states or complete batches within
# the same time factor. Only the scalar rows measure single-state latency.
# The conclusions below use the default seed.
#
# ## Conclusions and scope

# %%
for task, title in tasks.items():
    single = current.loc[task]
    together = new_batches.loc[task]
    within = (single.ratio <= goals[task]).sum()
    print(f"{title} met its scalar target at {within} of 80 states.")
    print(f"Median time ratio for individual states = {single.ratio.median():.2f}")
    speedup = old_batches.loc[task, "torch-flash"] / together["torch-flash"]
    print(f"Median speedup for the same batch workload = {speedup.median():.2f}")
    print(
        f"Median batch-to-loop time ratio over eight mixtures = {together.ratio.median():.2f}"
    )
    throughput = 10 * 1e6 / together["torch-flash"]
    print(f"Median torch-flash batch throughput = {throughput.median():,.0f} states/s")

# %% [markdown]
# Batching changes the workload. For a sequence that needs a result
# before choosing the next state, use the scalar latency. For a known
# grid of independent states, use the batch timings. The number of
# components, composition and thermodynamic model vary together, so the
# differences between groups do not isolate the effect of mixture size.
# These CPU timings exclude parameter fitting, GPU transfers, density
# inversion and phase equilibrium. See the
# [reproduction instructions](../../docs/performance.md#reproducing-study-47).
