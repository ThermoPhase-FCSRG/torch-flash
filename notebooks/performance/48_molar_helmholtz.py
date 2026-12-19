# %% [markdown]
# # Eleven properties of one homogeneous Helmholtz state
#
# How much time can we save when we need several properties of the same
# homogeneous state? We compare nine separate calls with one call to
# `molar_helmholtz_properties`. Both return eleven quantities because
# `pressure_and_derivatives` already computes the pressure and two slopes.
# We also measure the cost of differentiating all eleven outputs together.
#
# ## Example at fixed temperature, molar density and composition
#
# The mixture contains 90 mol% methane and 10 mol% nitrogen at 320 K and
# 3000 mol/m³. We request the total molar properties, including the
# ideal contribution. We can then differentiate the enthalpy with respect
# to temperature at fixed density. At fixed composition this slope is
# $(\partial h/\partial T)_\rho=C_v+p_T/\rho$. It differs in general
# from $C_p$, which holds pressure fixed.

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display

import torch_flash as tf

cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1)
model = tf.gerg2008(("methane", "nitrogen"))
t = cfg.tensor(320.0).requires_grad_()
rho = cfg.tensor(3000.0)
x = cfg.tensor([0.9, 0.1])
properties = model.molar_helmholtz_properties(t, rho, x)
(dh_dt,) = torch.autograd.grad(properties.molar_enthalpy, t)
torch.testing.assert_close(
    dh_dt,
    properties.molar_heat_capacity_cv
    + properties.pressure_temperature_derivative / rho,
    rtol=2e-12,
    atol=5e-14,
)
print(f"Pressure = {properties.pressure.item() / 1e6:.5f} MPa")
print(f"Enthalpy slope at fixed density = {dh_dt.item():.5f} J/(mol K)")
print(
    f"Isobaric heat capacity = {properties.molar_heat_capacity_cp.item():.5f} J/(mol K)"
)

# %% [markdown]
# ## Equations and verification grid
#
# At fixed composition, let $a$ be the total molar Helmholtz energy and
# $\rho$ the molar density. Subscripts denote partial derivatives at
# fixed values of the other state variables.
#
# $$s=-a_T,\qquad u=a+Ts,\qquad p=\rho^2 a_\rho,\qquad
# h=u+p/\rho,\qquad g=a+p/\rho.$$
#
# The tensor implementation differentiates $q=a/T$ and computes
# $u=T(q+s)$. This keeps the entropy reference in the graph with
# zero sensitivity in $u$, even when the reference is fitted.
#
# For a batch the tensor implementation propagates two sets of
# weights together. One selects internal energy, the other pressure.
# Each state contributes only to its own derivatives.
#
# The two pressure slopes $p_T$ and $p_\rho$ also enter the heat
# capacities and speed of sound $w$, where $M$ is the molar mass in kg/mol.
#
# $$C_v=-T a_{TT},\qquad C_p=C_v+\frac{T p_T^2}{\rho^2 p_\rho},
# \qquad w^2=\frac{C_p}{C_v}\frac{p_\rho}{M}.$$
#
# See [Kunz and Wagner (2012), Tables B1 and B2](https://doi.org/10.1021/je300655b)
# and [Neumann et al. (2023), Table 1](https://doi.org/10.1007/s10765-023-03263-6).
# The calculations use the bundled
# [GERG-2008](../../src/torch_flash/data/models/multiparameter/gerg-2008.yaml)
# and [EOS-CG-2021](../../src/torch_flash/data/models/multiparameter/eos-cg-2021.yaml)
# parameter sets, including their ideal terms and energy reference states.
#
# We reuse the 80 prescribed states of [study 47](47_generic_helmholtz_autograd.ipynb).
# Each group has two compositions at five pairs of temperature and density.
# Both CPU builds and the GPU run use the same GERG ideal-gas constants
# from Kunz and Wagner (2012), Eq. (12) and Table A1. This keeps the
# reference for entropy and the two free energies fixed across builds.
# The [driver](../../scripts/benchmark_molar_helmholtz.py) checks the
# energy, heat capacity and sound speed identities above. We also check
# the pressure and isothermal slope against the recorded values in study 47.
# Positive pressure, isothermal slope and heat capacities alone do not
# establish phase stability. This is numerical verification within
# torch-flash. It provides no experimental validation of the models.

# %%
root = next(
    p for p in (Path.cwd(), *Path.cwd().parents) if (p / "src/torch_flash").is_dir()
)
results = root / "notebooks/performance/results"
grid = json.loads((results / "helmholtz_generic/after.json").read_text())["checks"]
data = results / "molar_helmholtz"
names = ("before", "after", "after_repeat", "before_repeat")
runs = {name: json.loads((data / f"{name}.json").read_text()) for name in names}
base = runs["before"]
inputs = base["inputs"]
fields = inputs["fields"]
units = [
    "J/mol",
    "J/(mol K)",
    "J/mol",
    "J/mol",
    "J/mol",
    "Pa",
    "Pa/K",
    "Pa m³/mol",
    "J/(mol K)",
    "J/(mol K)",
    "m/s",
]
limits = dict(rtol=2e-12, atol=5e-14, equal_nan=False)
assert (
    len(grid) == 80
    and tuple(fields) == properties._fields
    and len(fields) == len(units)
)
assert (inputs["device"], inputs["dtype"], inputs["threads"]) == ("cpu", "float64", 1)
assert (inputs["smoke"], inputs["warmups"], inputs["repeats"]) == (False, 1, 5)
assert (inputs["rtol"], inputs["atol"]) == (limits["rtol"], limits["atol"])
assert inputs["scales"] == [1e4, 100, 1e4, 1e4, 1e4, 1e7, 1e5, 1e4, 100, 100, 500]
for state, source in zip(base["states"], grid, strict=True):
    assert all(state[k] == source[k] for k in state)
print("Recorded versions", base["versions"])

# %% [markdown]
# The same call accepts ten distinct methane and nitrogen states. Each
# output keeps the leading axis of the temperature and density arrays.

# %%
points = grid[:10]
batch = model.molar_helmholtz_properties(
    cfg.tensor([s["T_K"] for s in points]),
    cfg.tensor([s["rho_mol_m3"] for s in points]),
    cfg.tensor([s["composition"] for s in points]),
)
print("Batch pressure (MPa)", np.round(batch.pressure.numpy() / 1e6, 4))

# %% [markdown]
# ## Numerical agreement with the previous build
#
# We compare each scalar and batch entry with the separate calls in
# the first run of the study 47 build. For each mixture we also use
# one state to test a weighted sum of all eleven fields. Dividing each
# field by its fixed reference magnitude gives a dimensionless sum.
# The reverse pass differentiates that sum with respect to temperature,
# density and all composition inputs, including their normalization.

# %%
previous = {
    (row["task"], row["case"]): row["results"]["separate"] for row in base["records"]
}
scalar_reference = np.array([previous["scalar", i] for i in range(80)])
assert scalar_reference.shape == (80, 11)
np.testing.assert_allclose(
    scalar_reference[:, 5], [s["pressure_Pa"] for s in grid], **limits
)
np.testing.assert_allclose(
    scalar_reference[:, 7], [s["dp_drho_Pa_m3_mol"] for s in grid], **limits
)
np.testing.assert_allclose(
    [field.item() for field in properties], scalar_reference[2], **limits
)
np.testing.assert_allclose(
    torch.stack(batch, dim=-1).numpy(), scalar_reference[:10], **limits
)
assert (scalar_reference[:, [5, 7, 8, 9, 10]] > 0).all()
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
cases = {"scalar": range(80), "batch": range(0, 80, 10), "reverse": range(2, 80, 10)}
errors = {"scalar": [], "batch": [], "reverse": []}
rows = []
for name, run in runs.items():
    assert run["inputs"] == inputs and run["versions"] == base["versions"]
    assert run["states"] == base["states"]
    current = name.startswith("after")
    methods = ["separate", "joint"] if current else ["separate"]
    for task, expected in cases.items():
        assert [r["case"] for r in run["records"] if r["task"] == task] == list(
            expected
        )
    for record in run["records"]:
        task, i = record["task"], record["case"]
        assert set(record["results"]) == set(record["timings"]) == set(methods)
        assert record["calls"] == (5 if task == "scalar" else 1)
        for method in methods:
            values = record["results"][method]
            if task == "reverse":
                expected = previous[task, i]
                assert len(values[2]) == len(grid[i]["composition"])
                errors[task].append(
                    [
                        np.max(np.abs(np.subtract(v, ref)))
                        for v, ref in zip(values, expected, strict=True)
                    ]
                )
            else:
                expected = (
                    scalar_reference[i]
                    if task == "scalar"
                    else scalar_reference[i : i + 10].T
                )
                errors[task].append(
                    np.abs(values - expected).reshape(11, -1).max(axis=1)
                )
            for value, target in zip(values, expected, strict=True):
                assert np.isfinite(value).all() and np.shape(value) == np.shape(target)
                np.testing.assert_allclose(value, target, **limits)

            timing = record["timings"][method]
            samples = np.array(timing["samples_us"])
            assert (
                samples.shape == (5,)
                and np.isfinite(samples).all()
                and (samples > 0).all()
            )
            assert np.median(samples) == timing["median_us"]
            first = timing["first_us"]
            assert np.isfinite(first) and first > 0
            rows.append([name, method, task, i, first, timing["median_us"]])

# %%
print("Maximum absolute differences across runs and call patterns")
display(
    pd.DataFrame(
        {
            "Unit": units,
            "Reference magnitude": inputs["scales"],
            "Scalar": np.max(errors["scalar"], axis=0),
            "Batch": np.max(errors["batch"], axis=0),
        },
        index=fields,
    )
)
display(
    pd.Series(
        np.max(errors["reverse"], axis=0),
        index=["Temperature (1/K)", "Density (m³/mol)", "Composition (1)"],
        name="Gradient",
    )
)

# %% [markdown]
# The [derivative tests](../../tests/test_molar_helmholtz_properties.py)
# also differentiate a weighted property sum twice for all 80 states,
# both separately and in batches. The reference uses molar volume
# in place of density. The second derivatives of the heat capacities
# involve fourth derivatives of the Helmholtz energy.
#
# ## Enthalpy near cancellation
#
# For some states the molar internal energy and $p/\rho$ have opposite
# signs and nearly cancel. We check every enthalpy from the current
# build against [high-precision finite differences](../../scripts/verify_molar_enthalpy.py).
# For fixed amounts $n$ with total $N$ and $V=N/\rho$, define
#
# $$F(\lambda) = A(\lambda T, \lambda V, n)/N,\qquad
# h=F(1)-F'(1).$$
#
# The reference uses the same binary64 coefficients and evaluates the
# scalar energy with mpmath. Central differences with 70 and 100 decimal
# digits used relative steps of $10^{-18}$ and $10^{-28}$. Both refinements
# gave identical values after rounding to float64. This tests the
# numerical derivatives independently of PyTorch and the native kernels.
# It cannot detect a shared coefficient transcription error.

# %%
bank = json.loads((data / "enthalpy_reference.json").read_text())
print("Enthalpy reference generated with mpmath", bank["mpmath"])
assert bank["refinements"] == [
    {"decimal_digits": 70, "step": "1e-18"},
    {"decimal_digits": 100, "step": "1e-28"},
]
for row, source in zip(bank["checks"], grid, strict=True):
    assert all(row[k] == source[k] for k in (*base["states"][0], "R_J_mol_K"))
h_ref = np.array([row["molar_enthalpy_J_mol"] for row in bank["checks"]])
assert np.isfinite(h_ref).all()
enthalpy_errors = []
for name in ("after", "after_repeat"):
    for layout in ("scalar", "batch"):
        records = [row for row in runs[name]["records"] if row["task"] == layout]
        for method in ("separate", "joint"):
            h = np.array([row["results"][method][3] for row in records]).ravel()
            np.testing.assert_allclose(h, h_ref, **limits)
            enthalpy_errors.append(abs(h - h_ref))
near_zero = np.argmin(abs(h_ref))
u = scalar_reference[near_zero, 2]
pv = scalar_reference[near_zero, 5] / grid[near_zero]["rho_mol_m3"]
print(
    f"Largest change upon refinement = {bank['max_absolute_refinement_change_J_mol']:.3e} J/mol"
)
print(f"Largest absolute enthalpy error = {np.max(enthalpy_errors):.3e} J/mol")
print(f"Case {near_zero}, closest to zero enthalpy")
print(
    f"  u = {u:.6f} J/mol, p/rho = {pv:.6f} J/mol, reference h = {h_ref[near_zero]:.6f} J/mol"
)

# %% [markdown]
# ## Heat capacity and sound speed
#
# The two examples below follow paths on which temperature and density
# increase together. The lines connect the five prescribed states for
# each composition. Open circles show the scalar reference.

# %%
joint = np.array(
    [r["results"]["joint"] for r in runs["after"]["records"] if r["task"] == "scalar"]
)
fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.1), layout="constrained")
blue, orange = "#006982", "#be420e"
paths = [
    (0, 9, "CH₄ / N₂", "CH₄", "Isobaric heat capacity (J/(mol K))"),
    (50, 10, "CO₂ / H₂O", "CO₂", "Speed of sound (m/s)"),
]
for ax, (start, col, title, component, unit) in zip(axes, paths, strict=True):
    for offset, color in zip([start, start + 5], [blue, orange], strict=True):
        points = slice(offset, offset + 5)
        temperatures = [s["T_K"] for s in grid[points]]
        fraction = grid[offset]["composition"][0]
        ax.plot(
            temperatures,
            joint[points, col],
            color=color,
            label=f"x({component}) = {fraction:.2f}",
        )
        ax.scatter(
            temperatures,
            scalar_reference[points, col],
            facecolors="white",
            edgecolors=color,
            linewidths=1.5,
            zorder=3,
        )
    ax.set(title=title, xlabel="Temperature (K)", ylabel=unit)
    ax.grid(alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
description = (
    "Heat capacity of methane and nitrogen and sound speed of carbon dioxide and water "
    "along two paths each. The joint results agree with the separate reference points."
)
display(fig, metadata={"image/png": {"alt": description}})
plt.close(fig)

# %% [markdown]
# ## First calls and warmed times
#
# We used float64 on one logical CPU of an Intel Xeon Silver 4216.
# Both builds included the CPU extension linked to PyTorch.
# Each run used a fresh process and prepared the inputs before timing.
# The first call per task and state may benefit from earlier calls in
# that process. One warmup followed it. We then timed five blocks,
# alternating which method ran first in the current build.
#
# - **Scalar** measures one state, with five calls per block.
# - **Batch** measures one call for ten distinct states per block.
# - **Reverse** measures one scalar evaluation and one reverse pass per
#   block, with a fresh graph and the same eleven weights. We used the
#   third state of each group, at 3000 mol/m³.
#
# In the earlier build, entropy, internal energy and enthalpy required
# automatic differentiation even for scalar values. The current CPU
# kernel evaluates the ideal and residual derivatives directly. Comparing
# separate calls between builds measures this change along with the other
# changes to these methods. Comparing the two methods within the current
# build isolates the effect of sharing the state.
#
# The table reports medians across cases in µs per call. We give the first
# scalar call in each process separately in ms. This includes any one-time
# work inside the property methods. It excludes model construction.

# %%
times = pd.DataFrame(rows, columns=["Run", "Method", "Task", "Case", "First", "Warm"])
summary = times.groupby(["Run", "Method", "Task"], sort=False)[
    ["First", "Warm"]
].median()
display(summary.unstack("Task").round(2))
print("First scalar call in each process (ms)")
display((times.groupby("Run", sort=False).first()["First"] / 1000).round(3))

# %% [markdown]
# ## How much does sharing save?
#
# For each case the first comparison divides the median time of the
# previous separate calls by that of the current separate calls.
# The second comparison measures the gain from switching to the joint
# call within each current process. We take the median of those two
# ratios. The overall speedup divides the previous separate time by
# the current joint time after taking each method's median over runs.
# Values above one indicate a reduction in time.

# %%
table = times.pivot(index=["Task", "Case"], columns=["Run", "Method"], values="Warm")
old, new = ("before", "before_repeat"), ("after", "after_repeat")
prior = table.loc[:, (list(old), "separate")].median(axis=1)
separate = table.loc[:, (list(new), "separate")].median(axis=1)
together = table.loc[:, (list(new), "joint")].median(axis=1)
paired = pd.concat(
    [table[name, "separate"] / table[name, "joint"] for name in new], axis=1
)
gains = pd.DataFrame(
    {
        "Separate calls": prior / separate,
        "Sharing": paired.median(axis=1),
        "Overall": prior / together,
    }
)
print("Warmed time per call (µs), median over runs and then cases")
per_case = pd.DataFrame(
    {"Previous separate": prior, "Current separate": separate, "Joint": together}
)
display(per_case.groupby("Task").median().round(2))
print("Median speedup across cases")
display(gains.groupby("Task").median().round(3))
print("Overall speedup across cases")
display(
    gains["Overall"].groupby("Task").describe().drop(columns=["mean", "std"]).round(3)
)

# %%
fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), layout="constrained", sharey=True)
for ax, (task, title) in zip(
    axes,
    [
        ("scalar", "One state"),
        ("batch", "Ten states"),
        ("reverse", "One state and reverse pass"),
    ],
    strict=True,
):
    for values, color, marker, caption, offset in [
        (prior, "#3d4654", "o", "Previous separate", -0.25),
        (separate, orange, "^", "Current separate", 0.0),
        (together, blue, "D", "Current joint", 0.25),
    ]:
        points = values.loc[task]
        typical = points.groupby(points.index // 10).median()
        ax.scatter(
            typical,
            np.arange(8) + offset,
            label=caption,
            color=color,
            marker=marker,
            s=36,
        )
    ax.set(title=title, xlabel="Time (µs)", xscale="log")
    ax.set_yticks(np.arange(8), labels)
    ax.set_ylim(7.5, -0.5)
    ax.grid(axis="x", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
fig.legend(
    *axes[0].get_legend_handles_labels(),
    ncol=3,
    loc="outside lower center",
    frameon=False,
)
description = (
    "Warmed times by mixture on logarithmic axes. Circles and triangles show separate "
    "calls in the two builds. Diamonds show one joint call in the current build."
)
display(fig, metadata={"image/png": {"alt": description}})
plt.close(fig)

# %% [markdown]
# The first panel shows the median of ten scalar states per mixture. The second
# gives the time for the full batch. The third uses one selected state
# per mixture. The numbers after the model names give component counts.
#

# %% [markdown]
# ## Time and peak tensor memory on a GPU
#
# We used one GPU with the current build. A batch holds 128 copies of
# each of the ten distinct states of one mixture. Each of the 1280 rows
# has independent temperature, density and composition inputs. The
# driver checks all copies before storing one result per distinct state.
# The reverse pass uses the same weights as the CPU experiment and
# differentiates the sum over all rows. It runs on the calling thread.
#
# The inputs and coefficients were already on the device. We synchronized
# before and after each call, recorded the first call, ran one warmup
# and timed five more calls in alternating order. For each warm call
# we subtracted the initial allocated bytes from the peak reported by
# PyTorch. This counts live tensor storage above the starting value.
# It excludes memory reserved by the allocator and other GPU processes.
# We report medians across mixtures after taking the median time
# and peak storage across the five warm calls for each mixture.
# We compute the two ratios within each mixture before taking the
# median across mixtures. The batch sizes and
# PyTorch versions differ from those of the CPU study.

# %%
gpu = json.loads((data / "cuda.json").read_text())
print(gpu["versions"])
assert gpu["states"] == base["states"]
assert gpu["inputs"] == dict(inputs, device="cuda", copies=128, batch_size=1280)
gpu_rows = []
for task in ("batch", "reverse"):
    records = [record for record in gpu["records"] if record["task"] == task]
    assert [r["case"] for r in records] == list(range(0, 80, 10))
    for record in records:
        start = record["case"]
        assert record["calls"] == 1
        separate, shared = (record["results"][key] for key in ("separate", "joint"))
        for actual, reference in zip(shared, separate, strict=True):
            np.testing.assert_allclose(actual, reference, **limits)
        if task == "batch":
            np.testing.assert_allclose(
                shared, scalar_reference[start : start + 10].T, **limits
            )
            np.testing.assert_allclose(shared[3], h_ref[start : start + 10], **limits)
        else:
            for gradient, target in zip(
                shared, previous["reverse", start + 2], strict=True
            ):
                np.testing.assert_allclose(gradient[2], target, **limits)
        for key in ("separate", "joint"):
            timing = record["timings"][key]
            samples = np.array(timing["samples_us"])
            peaks = np.array(timing["peak_bytes"])
            assert samples.shape == peaks.shape == (5,) and (peaks > 0).all()
            assert np.median(samples) == timing["median_us"] and (samples > 0).all()
            gpu_rows.append(
                [
                    task,
                    key,
                    labels[start // 10],
                    timing["first_us"] / 1000,
                    np.median(samples) / 1000,
                    np.median(peaks) / 2**20,
                ]
            )
gpu_table = pd.DataFrame(
    gpu_rows,
    columns=["Task", "Method", "Mixture", "First (ms)", "Warm (ms)", "Peak (MiB)"],
)
display(gpu_table.groupby(["Task", "Method"]).median(numeric_only=True).round(3))
by_method = gpu_table.set_index(["Task", "Mixture", "Method"]).unstack("Method")
gpu_gains = pd.DataFrame(
    {
        "Speedup": by_method["Warm (ms)"]["separate"] / by_method["Warm (ms)"]["joint"],
        "Peak reduction (%)": 100
        * (1 - by_method["Peak (MiB)"]["joint"] / by_method["Peak (MiB)"]["separate"]),
    }
)
display(gpu_gains.groupby("Task").median().round(3))

# %% [markdown]
# ## Conclusions and limits

# %%
for task, group in gains.groupby("Task"):
    faster = (group["Sharing"] > 1).sum()
    print(
        f"{task.capitalize()} median overall speedup = {group['Overall'].median():.2f}"
    )
    print(
        f"  Median speedup within the current build = {group['Sharing'].median():.2f}"
    )
    print(f"  Sharing saved time in {faster} of {len(group)} comparisons.")

# %% [markdown]
# These results apply when the application needs all eleven outputs.
# A single property can cost less through a dedicated method. Component
# identities and interaction terms vary with mixture size. The comparison
# cannot isolate the effect of adding one component. The timings exclude
# GPU transfers, density inversion, phase equilibrium and parameter fitting.
# See the [reproduction instructions](../../docs/performance.md#reproducing-study-48).
