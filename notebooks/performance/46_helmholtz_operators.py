# %% [markdown]
# # Differentiable Helmholtz operators and shared property calculations
#
# How much does it cost to keep a scalar Helmholtz result differentiable?
# Can a single call for five properties reduce the time spent evaluating
# the same homogeneous state? We revisit the 80 states of
# [study 45](45_external_rt_autograd.ipynb) and distinguish three tasks.
#
# - A **value** call returns a result for fixed inputs.
# - A **tracked** call also builds a graph for further differentiation.
# - A **pullback** differentiates the result through that graph.
#
# ## A chemical potential and its response
#
# For concentrations $c=n/V$ in mol/m³, let $\rho=\sum_i c_i$ and
# $x=c/\rho$. The residual Helmholtz energy per volume is
# $\Psi^r=RT\rho\alpha^r(T,\rho,x)$ in J/m³. At fixed temperature,
#
# $$\mu^r=\nabla_c\Psi^r,\qquad H=\nabla_c^2\Psi^r,\qquad D_d\mu^r=H d.$$
#
# The Hessian $H$ has units of J m³/mol². We compute the Hessian-vector
# product (HVP) along $d=(1,-2,3,\ldots)/\|(1,-2,3,\ldots)\|_2$ in mol/m³
# per step. The result is a change in residual chemical potentials in
# J/mol per step. The
# [property operator](../../src/torch_flash/eos/multiparameter.py)
# returns $\Psi^r$, total pressure $P$, $\mu^r$, $(\partial P/\partial T)_{\rho,x}$
# and $(\partial P/\partial\rho)_{T,x}$. Only pressure and its slopes
# include the ideal gas contribution.
#
# The following example uses methane and nitrogen at 320 K. We check
# the HVP against teqp and differentiate the pressure at fixed $c$ to
# recover the temperature derivative from the same property call.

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
data = root / "notebooks/performance/results/helmholtz_operators"
order = ("before", "after", "after_repeat", "before_repeat")
runs = {name: json.loads((data / f"{name}.json").read_text()) for name in order}
states = runs["after"]["checks"]
sample = states[2]
cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1)
model = tf.gerg2008(sample["components"])
temperature = cfg.tensor(sample["T_K"]).requires_grad_()
c = (sample["rho_mol_m3"] * cfg.tensor(sample["composition"])).requires_grad_()
direction = cfg.tensor(sample["direction"]).requires_grad_()

properties = model.residual_helmholtz_properties(temperature, c)
response = model.residual_helmholtz_density_hvp(temperature, c, direction)
(dp_dt,) = torch.autograd.grad(properties.pressure, temperature)
limits = dict(rtol=2e-12, atol=5e-14, equal_nan=False)
torch.testing.assert_close(dp_dt, properties.pressure_temperature_derivative, **limits)
torch.testing.assert_close(
    response, cfg.tensor(sample["teqp"]["hvp.tracked"]), **limits
)
print("Recorded versions", runs["after"]["versions"])
print("Pressure (Pa)", properties.pressure.item())
print(
    "Isothermal density slope (Pa m³/mol)",
    properties.pressure_density_derivative.item(),
)
print(
    "Residual chemical potentials (J/mol)",
    properties.chemical_potentials.detach().tolist(),
)
print("Change per step (J/mol)", response.detach().tolist())

# %% [markdown]
# ## Numerical verification and timing protocol
#
# The [state grid](../../scripts/benchmark_helmholtz_kernels.py) covers
# [GERG-2008](../../src/torch_flash/data/models/multiparameter/gerg-2008.yaml)
# (Kunz and Wagner, 2012, Eqs. 10-11 and 16-18, Table B3)
# with 2, 3, 5, 8 and 21 species and
# [EOS-CG-2021](../../src/torch_flash/data/models/multiparameter/eos-cg-2021.yaml)
# (Neumann et al., 2023, Eqs. 3-6, 8 and 11) with CO₂ and water,
# hydrogen or both. The references are teqp's
# GERG2008resid and multifluid models. The CO₂-hydrogen pair uses the
# same supplied coefficients in both implementations. These comparisons
# check numerical agreement on prescribed states. Positive pressure
# and isothermal slope alone do not establish phase stability.
#
# The [driver](../../scripts/benchmark_helmholtz_operators.py) checked
# the gas constants, critical constants and reducing functions. Each
# process used float64, one thread on a Xeon Silver 4216 and a CPU
# extension linked to PyTorch. We ran the two builds in the order
# previous, current, current, previous. The first call
# of each stage can benefit from earlier stages in that process.
# One additional warmup preceded five blocks of five calls per library,
# with the library order alternating. All models, input arrays and
# directions were ready before timing. The teqp HVP includes computing
# the full Hessian and multiplying by the prepared direction.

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
)
assert len(states) == 80 and all(
    s["components"] == ["methane", "nitrogen"] for s in states[:10]
)
tables = {}
for name, run in runs.items():
    opts = run["inputs"]
    assert run["versions"] == runs["after"]["versions"]
    assert opts["volume_m3"] == 1 and not opts["binary_gerg"]
    assert (opts["device"], opts["dtype"], opts["threads"]) == ("cpu", "float64", 1)
    assert (opts["warmups_after_first"], opts["repeats"], opts["paired_calls"]) == (
        1,
        5,
        5,
    )
    assert (opts["rtol"], opts["atol"]) == (limits["rtol"], limits["atol"])
    for row, state in zip(run["checks"], states, strict=True):
        assert all(row[k] == state[k] for k in identity)
        assert row.get("cotangent") == state.get("cotangent")
        p, _, slope = row["torch_flash"]["pressure.value"]
        assert p > 0 and slope > 0
        for task, values in row["torch_flash"].items():
            ref = "tensor" if task == "hvp_vjp.combined" else "teqp"
            target = state[ref][task]
            assert np.isfinite(target).all()
            np.testing.assert_allclose(values, target, **limits)
            np.testing.assert_allclose(row[ref][task], target, **limits)
    frame = pd.DataFrame(run["timings"])
    samples = np.stack(frame.samples_us)
    assert samples.shape[1] == 5 and frame.calls_per_repeat.eq(5).all()
    assert np.isfinite(samples).all() and (samples > 0).all()
    np.testing.assert_array_equal(np.median(samples, axis=1), frame.median_us)
    frame["task"] = frame.operation + "." + frame.stage
    frame["library"] = frame.library.replace(
        {"teqp": "reference", "tensor": "reference"}
    )
    pairs = frame.pivot(
        index=["task", "case"], columns="library", values=["first_us", "median_us"]
    )
    assert pairs.notna().all().all() and (pairs > 0).all().all()
    times = pairs["median_us"].copy()
    times["first"] = pairs["first_us"]["torch-flash"]
    times["first_ref"] = pairs["first_us"]["reference"]
    times["ratio"] = times["torch-flash"] / times["reference"]
    tables[name] = times

for key, unit in [
    ("hvp.tracked", "J/mol per step"),
    ("hessian.tracked", "J m³/mol²"),
    ("gradient.tracked", "J/mol"),
]:
    error = max(
        s["max_abs_error"][key]
        for run in ("after", "after_repeat")
        for s in runs[run]["checks"]
    )
    print(f"{key} maximum absolute error = {error:.3g} {unit}")

# %% [markdown]
# ## Time relative to teqp
#
# We divided warm medians within each state and process, took the
# median of that ratio across the two processes for each build, then
# summarized across states. Times in µs follow the same order of
# aggregation. The first four times and the range of ratios describe
# the ten methane-nitrogen states. The last median covers all 80 states.
# The columns `Of 10` and `Of 80` count ratios at or below the target.
# The targets are design goals for scalar CPU calls.
#
# The pressure and $\alpha^r$ calls return the value and its first
# partials in $T$ and $\rho$ at fixed $x$. Their tracked calls keep
# $T,\rho,x$ active. The tracked gradient call returns $\mu^r$ for
# active $T,n$ at unit volume. The remaining tracked calls use $T,c$
# and, for an HVP, $d$.
# The reference produces numerical outputs only.
#
# Two cases use PyTorch's default scalar seed. `gradient.autograd`
# differentiates $\Psi^r$ once to obtain $\mu^r$. `hvp.external_rt`
# multiplies the reduced extensive energy by $RT$ outside the model
# and performs two reverse passes at $V=1$ m³. Both cases include
# building a fresh graph. Their input temperature is fixed.

# %%
previous_runs = [tables["before"], tables["before_repeat"]]
current_runs = [tables["after"], tables["after_repeat"]]
previous = pd.concat(previous_runs).groupby(level=["task", "case"]).median()
current = pd.concat(current_runs).groupby(level=["task", "case"]).median()
targets = {
    "hvp.value": 2,
    "hvp.tracked": 3,
    "hvp.external_rt": 10,
    "hessian.value": 3,
    "hessian.tracked": 3,
    "gradient.value": 3,
    "gradient.tracked": 3,
    "gradient.autograd": 3,
    "alpha.value": 3,
    "alpha.tracked": 3,
    "pressure.value": 3,
    "pressure.tracked": 3,
    "properties.fused": 3,
    "properties.tracked": 3,
}
rows = []
for task, goal in targets.items():
    series = current.loc[task]
    assert series.index.tolist() == list(range(80))
    binary = series.iloc[:10]
    q = binary.ratio
    rows.append(
        [
            task,
            binary["first"].median(),
            binary.first_ref.median(),
            binary["torch-flash"].median(),
            binary.reference.median(),
            q.min(),
            q.median(),
            q.max(),
            goal,
            (q <= goal).sum(),
            (series.ratio <= goal).sum(),
            series.ratio.median(),
        ]
    )
comparison = pd.DataFrame(
    rows,
    columns=[
        "Calculation",
        "First",
        "teqp first",
        "Warm",
        "teqp warm",
        "Min",
        "Median",
        "Max",
        "Goal",
        "Of 10",
        "Of 80",
        "Median, 80",
    ],
).set_index("Calculation")
display(comparison.round(3))

# %%
blue, orange, grey = "#126479", "#b24719", "#526079"
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
for start, color in [(0, blue), (5, orange)]:
    path = states[start : start + 5]
    rho = [row["rho_mol_m3"] / 1000 for row in path]
    left.plot(
        rho,
        [row["torch_flash"]["properties.fused"][3] for row in path],
        label=f"torch-flash, x(CH₄) = {path[0]['composition'][0]:.2f}",
        color=color,
        lw=2,
    )
    left.scatter(
        rho,
        [row["teqp"]["properties.fused"][3] for row in path],
        label="teqp" if not start else None,
        edgecolor=color,
        facecolor="white",
        s=50,
        lw=1.6,
        zorder=4,
    )
left.set(
    title="Residual chemical potential of nitrogen",
    xlabel="Molar density (kmol/m³)",
    ylabel="Residual μ of N₂ (J/mol)",
)
left.legend(frameon=False)
names = [
    "hvp.value",
    "hvp.tracked",
    "hessian.tracked",
    "gradient.tracked",
    "pressure.tracked",
    "alpha.tracked",
    "properties.tracked",
    "gradient.autograd",
    "hvp.external_rt",
]
points = np.arange(len(names))
selected = comparison.loc[names]
right.hlines(points, selected.Min, selected.Max, color=blue, lw=2)
right.scatter(selected.Median, points, color=blue, label="Median", s=35)
right.scatter(
    selected.Goal, points, marker="|", color=orange, s=170, lw=2, label="Goal"
)
right.set(
    title="Methane and nitrogen",
    yticks=points,
    yticklabels=names,
    xlabel="torch-flash time / teqp time",
)
right.set_xlim(left=0)
right.set_ylim(len(names) + 1, -0.6)
right.legend(frameon=False, ncol=2, loc="lower center")
for ax in (left, right):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.2)
plt.show()

# %% [markdown]
# **Figure 1.** Lines connect the five prescribed states at each methane
# mole fraction, with temperatures of 260, 300, 320, 380 and 420 K in
# order of increasing density. The open circles show teqp values.
# Horizontal bars span the ten state ratios for the current build.
#
# ## What changes when the operators share calculations?
#
# We compare the two builds on the same tracked calls. We also compare
# three separate calls for energy density, pressure with its slopes,
# and residual chemical potentials against one call for all five fields.
# For the two builds, we compare the warm medians of each state across
# the respective processes. For fusion, we divide the two times within
# each current process at fixed inputs, then take the median per state.

# %%
active = ["hvp.tracked", "hessian.tracked", "pressure.tracked", "alpha.tracked"]
rows = []
for task in [*active, "gradient.autograd", "hvp.external_rt"]:
    old, new = previous.loc[task, "torch-flash"], current.loc[task, "torch-flash"]
    gain = old / new
    rows.append(
        [
            task,
            old.iloc[:10].median(),
            new.iloc[:10].median(),
            gain.iloc[:10].median(),
            gain.median(),
            (gain > 1).sum(),
        ]
    )
display(
    pd.DataFrame(
        rows,
        columns=[
            "Calculation",
            "Previous µs, 10",
            "Current µs, 10",
            "Speedup, 10",
            "Speedup, 80",
            "Faster of 80",
        ],
    )
    .set_index("Calculation")
    .round(3)
)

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
speedups = [
    run.loc["properties.separate", "torch-flash"]
    / run.loc["properties.fused", "torch-flash"]
    for run in current_runs
]
gain = pd.concat(speedups, axis=1).median(axis=1)
print(f"Median speedup across 80 states = {gain.median():.3f}")
print(f"Faster in {(gain > 1).sum()} of 80 states")
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
points = np.arange(len(labels))
for shift, series, color, label in [
    (-0.23, previous.loc["hvp.tracked", "torch-flash"], orange, "Previous"),
    (0, current.loc["hvp.tracked", "torch-flash"], blue, "Current"),
    (0.23, current.loc["hvp.tracked", "reference"], grey, "teqp"),
]:
    left.scatter(
        series.groupby(series.index // 10).median(),
        points + shift,
        color=color,
        label=label,
        s=39,
    )
left.set(
    xscale="log",
    xlabel="Median time (µs)",
    title="HVP with graph construction in torch-flash",
)
left.legend(frameon=False, loc="lower center", ncol=3)
intervals = np.percentile(gain.to_numpy().reshape(8, 10), [0, 50, 100], axis=1)
right.axvline(1, color=grey, ls="--", lw=1)
right.hlines(points, intervals[0], intervals[2], color=blue, lw=2)
right.scatter(intervals[1], points, color=blue, s=38)
right.set(title="Five properties in one call", xlabel="Separate time / fused time")
for ax in (left, right):
    ax.set(yticks=points, yticklabels=labels, ylim=(len(labels) + 0.8, -0.6))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.2)
plt.show()

# %% [markdown]
# **Figure 2.** Each group contains ten states. The left panel shows
# warm times on a logarithmic scale. The reference forms a full
# Hessian. The right shows the median and range of speedups on a
# linear scale. Values above one favor the fused call.

# %% [markdown]
# ## Differentiating a Hessian-vector product
#
# For the third state of each group, we timed a fresh HVP and its
# vector-Jacobian product (VJP) together. With $w$ equal to $d$ in
# reverse component order, the result is
#
# $$\nabla_{T,c,d}\left[w^\mathsf{T}H(T,c)d\right].$$
#
# The $T$ and $c$ entries contract third derivatives of $\Psi^r$.
# The current native path computes this contraction directly for
# ordinary CPU inputs. The tensor reference applies forward mode
# to the concentration gradient and then differentiates the product.
# The table compares the two builds with this PyTorch reference.
# Its last column reports the median of the two within-process ratios
# for the current build.
# All times include graph construction and the reverse pass.

# %%
seed = cfg.tensor(sample["cotangent"])
pullback = torch.autograd.grad(response, (temperature, c, direction), seed)
expected = cfg.tensor(sample["tensor"]["hvp_vjp.combined"])
torch.testing.assert_close(
    torch.cat([v.reshape(-1) for v in pullback]), expected, **limits
)

vjp = current.loc["hvp_vjp.combined"]
assert vjp.index.tolist() == list(range(2, 80, 10))
old_vjp = previous.loc["hvp_vjp.combined", "torch-flash"]
tensor_speedup = pd.concat(
    [1 / run.loc["hvp_vjp.combined", "ratio"] for run in current_runs], axis=1
).median(axis=1)
summary = pd.DataFrame(
    {
        "Mixture": labels,
        "T (K)": [states[i]["T_K"] for i in vjp.index],
        "Density (mol/m³)": [states[i]["rho_mol_m3"] for i in vjp.index],
        "Previous (µs)": old_vjp,
        "Current (µs)": vjp["torch-flash"],
        "Tensor (µs)": vjp.reference,
        "Previous / current": old_vjp / vjp["torch-flash"],
        "Tensor / current": tensor_speedup,
    }
)
display(summary.set_index("Mixture").round(3))

# %% [markdown]
# ## Conclusions
#
# All 80 states met the time targets for each direct operator. On the
# ten methane-nitrogen states the tracked HVP took a median of 15.81 µs
# and the tracked Hessian 17.71 µs. Their median ratios to teqp were
# 1.34 and 2.01. For fixed inputs, sharing the five fields in one
# call gave a median speedup of 2.72 over three separate calls
# across the 80 states. For a fresh HVP and its reverse pass, the median over
# eight states was 114 µs with the native operators and 91.7 ms for
# the tensor reference.
#
# Generic reverse passes still cost more than the direct operators.
# One reverse pass for the residual chemical potentials met the target
# ratio of 3 at 20 of 80 states. With the external factor $RT$, two reverse
# passes met the target ratio of 10 at 76 of 80 states, including six
# of the ten methane-nitrogen states. The four above the threshold had
# ratios of at most 10.93. Repeated timings can change these counts.
#
# These timings apply to one homogeneous state at a time. A graph
# construction time alone cannot predict the cost of further derivatives,
# a complete flash, a parameter fit or a device-resident batch.
# See the [reproduction instructions](../../docs/performance.md#reproducing-study-46).
