# %% [markdown]
# # Scalar Helmholtz kernels for GERG-2008 and EOS-CG-2021
#
# How close is a single call in torch-flash to the corresponding teqp
# calculation? Does computing first derivatives alongside the property
# change the answer? The last section measures the effect on pressure
# inversion, stability and TP flash within torch-flash.
#
# ## Model and derivative conventions
#
# The [driver](../../scripts/benchmark_helmholtz_kernels.py) compares
# homogeneous states at fixed temperature $T$, molar density $\rho$ and
# mole fractions $x$. See [Kunz and Wagner (2012)](https://doi.org/10.1021/je300655b),
# Eqs. (10)-(18) and Tables B2-B3, and
# [Neumann et al. (2023)](https://doi.org/10.1007/s10765-023-03263-6),
# Eqs. (2)-(9), (11)-(12) and Tables 4-5. For a dimensionless molar
# residual Helmholtz energy $\alpha^r$, the [teqp convention](https://pages.nist.gov/teqp-docs/en/latest/derivs/derivs.html)
# gives $A^r_{10}=-T\alpha^r_T$, $A^r_{01}=\rho\alpha^r_\rho$ and
# $P=\rho RT(1+A^r_{01})$. The public torch-flash methods return
# derivatives in physical coordinates. The timing driver includes scaling
# for both routes to the energy derivatives.
#
# * GERG uses the first 2, 3, 5, 8 or 21 components in the model inventory,
#   with 65 or 90 mol% methane. The remaining fractions are equal.
#   The reference is teqp's `GERG2008resid` with $R=8.314472$ J/(mol K).
# * EOS-CG uses CO₂ with water, hydrogen or both. CO₂ accounts for 90 or
#   98 mol%, with equal shares of the balance in the ternary. teqp uses
#   its multifluid formulation and the CODATA gas constant. Its stock
#   CO₂/H₂ pair differs, so the driver supplies that pair from EOS-CG-2021
#   for 20 states. It checks the effective pure, reducing and departure
#   tables. This verifies the implementation with shared coefficients.
#   It gives no independent test of the supplied pair parameters.
#
# Each composition uses five $(T,\rho)$ points. These numerical paths
# need not follow equilibrium branches. We require positive pressure and
# isothermal slope. No equilibrium or experimental accuracy follows from
# this homogeneous comparison.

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
data = root / "notebooks/performance/results/helmholtz"
cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1)


def read(name):
    return json.loads((data / f"{name}.json").read_text(encoding="utf-8"))


before, after, paired = map(read, ("before", "after", "paired"))
print("Benchmark versions", paired["versions"])
print(
    "States by model",
    pd.Series([r["model"] for r in paired["checks"]]).value_counts().to_dict(),
)
models = ("GERG-2008", "EOS-CG-2021")
assert paired["inputs"]["paired_calls"] == 100
assert len(paired["checks"]) == 80
errors = []
for row in paired["checks"]:
    case = row["case"]
    for run in (before, after, paired):
        check = run["checks"][case]
        for name in (
            "case",
            "model",
            "components",
            "composition",
            "T_K",
            "rho_mol_m3",
            "R_J_mol_K",
        ):
            assert check[name] == row[name]
        for task, values in check["torch_flash"].items():
            assert np.isfinite(values).all()
            np.testing.assert_allclose(
                values, row["teqp"][task], rtol=2e-12, atol=5e-14
            )
    values, ref = row["torch_flash"], row["teqp"]
    p, pt, pr = values["pressure_fused"]
    assert p > 0 and pr > 0 and ref["pressure_fused"][2] > 0
    errors.append(
        {
            "Model": row["model"],
            "Energy triple": row["max_abs_error"]["alpha_fused"],
            "P (Pa)": abs(p - ref["pressure_fused"][0]),
            "P_T (Pa/K)": abs(pt - ref["pressure_fused"][1]),
            "P_rho (Pa m³/mol)": abs(pr - ref["pressure_fused"][2]),
            "ln φ": row["max_abs_error"]["log_phi_fused"],
        }
    )
print("Maximum absolute discrepancies for joint and fixed-density calls")
display(pd.DataFrame(errors).groupby("Model").max().style.format("{:.3e}"))

# %% [markdown]
# ## Differentiating the returned pressure slope
#
# At fixed composition and density, differentiate the temperature slope
# once more. The mixed derivatives must agree in either order at this
# regular state. The calls shown here include a graph for the
# derivatives. The fixed-table timings below use plain inputs when no
# further graph is needed.

# %%
row = paired["checks"][62]
model = tf.eoscg2021(tuple(row["components"]))
t = cfg.tensor(row["T_K"]).requires_grad_()
rho = cfg.tensor(row["rho_mol_m3"]).requires_grad_()
feed = cfg.tensor(row["composition"])
p, pt, pr = model.pressure_and_derivatives(t, rho, feed)
alpha, at, ar = model.alpha_residual_and_derivatives(t, rho, feed)
ln_phi = model.log_fugacity_coefficients_at_density(t, rho, feed)
for task, result in (
    ("pressure_fused", torch.stack((p, pt, pr))),
    ("alpha_fused", torch.stack((alpha, -t * at, rho * ar))),
    ("log_phi_fused", ln_phi),
):
    torch.testing.assert_close(
        result, cfg.tensor(row["teqp"][task]), rtol=2e-12, atol=5e-14
    )
ptt, ptr = torch.autograd.grad(pt, (t, rho), retain_graph=True)
(prt,) = torch.autograd.grad(pr, t)
torch.testing.assert_close(ptr, prt, rtol=2e-12, atol=5e-14)
print(
    f"{row['T_K']:.0f} K, {row['rho_mol_m3']:.0f} mol/m³, CO₂/H₂ = {row['composition'][0]:.2f}/0.02"
)
print(
    f"P = {p.item() / 1e6:.6f} MPa, P_TT = {ptt.item():.6g} Pa/K², "
    f"P_Trho = {ptr.item():.6g} J/(mol K)"
)

# %% [markdown]
# The markers cover all 80 states. Both temperature and density increase
# from left to right. Lines connect points for one composition solely to
# distinguish the paths. Overlapping markers indicate coincident values
# at the scale of the plot.

# %%
colors = ("#126b73", "#a54422")
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), layout="constrained")
for ax, name, color in zip(axes, models, colors, strict=True):
    states = [r for r in paired["checks"] if r["model"] == name]
    for i in range(0, len(states), 5):
        path = states[i : i + 5]
        assert all(r["composition"] == path[0]["composition"] for r in path)
        density = [r["rho_mol_m3"] / 1000 for r in path]
        ax.plot(
            density,
            [r["torch_flash"]["pressure"] / 1e6 for r in path],
            ".-",
            color=color,
            lw=1.4,
            ms=4,
            label="torch-flash" if i == 0 else None,
        )
        ax.plot(
            density,
            [r["teqp"]["pressure"] / 1e6 for r in path],
            "o",
            mfc="none",
            color="#192f42",
            ms=7,
            label="teqp" if i == 0 else None,
        )
    ax.set(
        title=f"{name}   ·   {states[0]['T_K']:.0f}-{states[-1]['T_K']:.0f} K",
        xlabel="Molar density (kmol/m³)",
        ylabel="Pressure (MPa)",
    )
    ax.grid(alpha=0.18)
    ax.legend(frameon=False)
plt.show()

# %% [markdown]
# ## Cost per scalar state
#
# The measurements used one pinned core on a dual Xeon Silver 4216
# system, one thread per library and resident float64 tensors or arrays.
# Setup and model construction precede timing. The first call for each
# operation and state can reuse earlier calls to the same model. It does
# not measure a process start. The driver alternates library order,
# discards one further warmup and times seven blocks of 100 calls per
# library. It verifies outputs outside the timed loop. The table reports
# medians across states of the first time and each within-state quartile.
# Ratios pair the medians for the **same state** before summarizing.
#
# `AD` includes a forward call and `torch.autograd.grad`. The teqp pressure
# comparison uses `get_Ar02n` and `get_Ar11`. The energy comparison uses
# `get_Ar01n` and `get_Ar10`. In both cases the reference returns the
# same physical quantities or scaled derivatives. For log fugacity the
# reference returns fugacity coefficients and the driver takes their log.

# %%
labels = {
    "alpha_residual": "Residual energy",
    "pressure": "Pressure",
    "alpha_fused": "Energy + partials",
    "pressure_fused": "Pressure + partials",
    "log_phi_fused": "ln φ at density",
    "alpha_and_derivatives": "Energy + partials (AD)",
    "pressure_and_derivatives": "Pressure + partials (AD)",
    "log_phi": "ln φ (AD)",
}
keys = ["model", "operation", "case"]
times = pd.DataFrame(paired["timings"])
assert (times.calls_per_repeat == 100).all() and len(times) == 80 * 8 * 2
assert all(len(s) == 7 for s in times.samples_us)
times["operation"] = times.operation.map(labels)
summary = times.pivot(index=keys, columns="library", values="median_us")
summary["ratio"] = summary["torch-flash"] / summary["teqp"]
assert np.isfinite(summary.to_numpy()).all()
assert (summary > 0).all().all()
quartiles = times.groupby([*keys[:2], "library"])[
    ["first_us", "q25_us", "median_us", "q75_us"]
].median()
print("Time per call (µs)")
display(quartiles.round(2))
ratios = summary.groupby(keys[:2]).ratio.agg(["median", "max", "count"])
ratios["under 10x"] = (summary.ratio < 10).groupby(keys[:2]).sum()
display(ratios.round(2))

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, layout="constrained")
for ax, name, color in zip(axes, models, colors, strict=True):
    ax.axvline(1, lw=1, color="#82919c")
    ax.axvline(10, lw=1.2, color="#364452", ls="--", label="10x teqp")
    for j, operation in enumerate(labels.values()):
        ratios_at_state = summary.loc[(name, operation), "ratio"].to_numpy()
        ax.scatter(
            ratios_at_state,
            np.full_like(ratios_at_state, j),
            s=15,
            color=color,
            alpha=0.28,
        )
        ax.scatter(
            np.median(ratios_at_state),
            j,
            s=56,
            marker="D",
            color=color,
            edgecolor="white",
            zorder=3,
            label="Median" if j == 0 else None,
        )
    ax.set(
        title=name, xlabel="Time per call / teqp time", xscale="log", xlim=(0.09, 36)
    )
    ax.set_xticks(
        [0.1, 0.2, 0.5, 1, 2, 5, 10, 20],
        ["0.1", "0.2", "0.5", "1", "2", "5", "10", "20"],
    )
    ax.set_yticks(range(len(labels)), list(labels.values()))
    ax.set_ylim(7.65, -0.65)
    ax.grid(axis="y", alpha=0.15)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
plt.show()


# %% [markdown]
# ## Comparison with the implementation in study 38
#
# A separate run keeps the shorter blocks of [study 38](38_gerg_eoscg_verification.ipynb)
# for the five shared tasks. Each torch-flash block contains four calls
# in both versions. The shorter blocks are more sensitive to loop overhead.
# The previous implementation uses the same pressure-root filters.
# No new joint call is compared with a different legacy workload.

# %%
def short_times(run):
    table = pd.DataFrame(run["timings"])
    rows = table.loc[table.library == "torch-flash"].copy()
    assert (rows.calls_per_repeat == 4).all()
    rows["operation"] = rows.operation.map(labels)
    return rows.set_index(keys).median_us


legacy = short_times(before)
current = short_times(after).loc[legacy.index]
speed = pd.DataFrame(
    {"Prior (µs)": legacy, "Current (µs)": current, "Speedup": legacy / current}
)
assert len(speed) == 400 and np.isfinite(speed.to_numpy()).all()
display(speed.groupby(keys[:2]).median().round(2))

# %% [markdown]
# ## Root selection and end-to-end workloads
#
# The [root grid](../../scripts/verify_multifluid.py) covers binary and
# ternary feeds in GERG, its hydrogen variant and EOS-CG at 230-375 K and 1-15 MPa. These
# are stress tests, including extrapolations. We compare every selected
# volume and require positive isothermal slope and total $C_v$. We also
# check all six crossings for 98 mol% CO₂ in water at 250 K using the
# [independent root calculation](../../scripts/verify_eoscg_roots.py).
# An inadmissible intermediate root can have a low Gibbs energy.
# The filters test local thermal and mechanical response at fixed
# composition. They cannot certify global equilibrium or exclude solids.

# %%
old_roots, new_roots = [read(tag + "_roots")["rows"] for tag in ("before", "after")]
assert len(old_roots) == len(new_roots) == 160
volume_errors = []
for previous, current_row in zip(old_roots, new_roots, strict=True):
    for name in ("family", "components", "composition", "T_K", "P_MPa"):
        assert previous[name] == current_row[name]
    for solution in (previous, current_row):
        assert (
            solution["converged"] and abs(solution["relative_pressure_error"]) <= 1e-8
        )
        assert solution["cv"] > 0 and solution["dp_drho"] > 0
    volume_errors.append(abs(previous["volume"] / current_row["volume"] - 1))
assert max(volume_errors) < 1e-12
print(
    f"Largest relative volume change in {len(volume_errors)} solves: {max(volume_errors):.3e}"
)
print(
    "Largest relative pressure residual",
    max(abs(r["relative_pressure_error"]) for r in new_roots),
)
cold = pd.DataFrame(read("eoscg")["rows"])
assert len(cold) == 6 and cold.relative_pressure_error.abs().max() < 1e-8
for field in ("rho_mol_m3", "cv", "dp_drho", "g_res_rt"):
    np.testing.assert_allclose(cold[field], cold["teqp_" + field], rtol=2e-10, atol=0)
assert (cold.selected == ((cold.cv > 0) & (cold.dp_drho > 0))).all()
assert cold[cold.selected].P_MPa.tolist() == [4, 15]
display(cold[["P_MPa", "rho_mol_m3", "cv", "teqp_cv", "dp_drho", "selected"]])

# %% [markdown]
# The [application driver](../../scripts/benchmark_multifluid.py) runs
# the default solvers in both trees. It verifies phase count, convergence,
# decision, composition and property values against the earlier results
# (relative tolerance $10^{-9}$ and absolute tolerance $10^{-13}$).
# It measures a first call, discards a further warmup and times seven
# individual calls. The table includes a 256-state volume control.
#
# * Methane/CO₂ (30/70 mol%) at 320 K. Heat capacity and sound speed
#   use 1,700 mol/m³. Volume, fugacity and the full tangent-plane search
#   use 4 MPa. The batch spans 315-325 K at 4 MPa.
# * CO₂/H₂ (94/6 mol%) at 260 K and 4 MPa. The stability decision and
#   TP flash use an unstable feed. The flash includes its own stability
#   decision. We require two phases, an interior vapor fraction, a maximum
#   log fugacity residual of $10^{-8}$ and a material balance error below
#   $10^{-12}$. [Study 38](38_gerg_eoscg_verification.ipynb) discusses a
#   competing root at the liquid composition for this example.

# %%
applications = []
for family in ("GERG", "EOSCG"):
    for section in ("properties", "equilibrium"):
        original, revised = [
            read(f"{tag}_{family}_{section}") for tag in ("before", "after")
        ]
        assert revised["config"]["checked"]
        for a, b in zip(original["rows"], revised["rows"], strict=True):
            operation = b["operation"]
            assert a["operation"] == operation and a["states"] == b["states"]
            for record in (a, b):
                checks = record["checks"]
                assert len(record["samples_ms"]) == 7
                if operation in ("stable", "vapor"):
                    assert checks["pressure_error"] <= 1e-9
                if operation == "two_phase_flash":
                    assert checks["log_fugacity"] <= 1e-8 and checks["balance"] < 1e-12
                    assert 0 < checks["vapor_fraction"] < 1
            assert b["checks"]["max_error_over_tolerance"] <= 1
            if operation in ("construct", "pressure") or (
                b["states"] > 1 and operation != "stable"
            ):
                continue
            prior = np.median(a["samples_ms"])
            q25, median, q75 = np.percentile(b["samples_ms"], [25, 50, 75])
            applications.append(
                [
                    family,
                    operation,
                    b["states"],
                    prior,
                    b["first_ms"],
                    q25,
                    median,
                    q75,
                    prior / median,
                ]
            )
table = pd.DataFrame(
    applications,
    columns=[
        "Model",
        "Task",
        "States",
        "Prior median",
        "First",
        "Q25",
        "Median",
        "Q75",
        "Speedup",
    ],
)
print("Time per call (ms), speedup = prior median / current median")
display(table.set_index(["Model", "Task", "States"]).round(3))

# %% [markdown]
# ## Which operations benefit from a matrix library?
#
# The [Helmholtz](../../src/native/helmholtz.hpp) and [cubic](../../src/native/cubic.cpp)
# kernels do different work. We compared the implementation using standard
# containers with Eigen 3.4.1 and xtensor 0.25.0 (xtl 0.7.7). We compiled
# the prototypes with GCC 9.4, C++17, `-O2` and `-ffp-contract=off`.
# All used pybind11 3.0.3, one CPU thread and float64.
#
# The Helmholtz prototypes map existing pair matrices and operate on
# composition derivatives. The tests include two binary systems and both
# full inventories. Each model has five tasks at 350 K with normalized
# weights proportional to the component index (starting at one). The
# pressure, pressure gradient, log fugacity and heat capacity calls use
# 1,000 mol/m³. A pressure scan covers 96 densities from 10 to 4,000 mol/m³.
# Calls pass prepared arguments directly to the native bindings. We time
# a first call at the stated inputs, warm up ten times, calibrate the block
# size on the baseline and randomize order across 21 blocks. The separate
# numerical checks vary temperature, density, amounts and zero fractions.
# The finite-value count includes evaluations of live parameter updates.

# %%
arrays = read("arrays_helmholtz")
assert arrays["columns"] == ["helm_baseline", "helm_mapped", "helm_xt"]
assert arrays["finite_values"] == 25765 and arrays["unequal_bits"] == [0, 0]
assert len(arrays["rows"]) == 20
first = np.array([r["first_us"] for r in arrays["rows"]])
samples = np.array([r["us"] for r in arrays["rows"]])
assert samples.shape == (20, 21, 3) and np.isfinite(samples).all()
q25, middle, q75 = np.percentile(samples, [25, 50, 75], axis=1)
timing = pd.DataFrame(
    {
        "First (µs)": np.median(first, axis=0),
        "Q25 (µs)": np.median(q25, axis=0),
        "Median (µs)": np.median(middle, axis=0),
        "Q75 (µs)": np.median(q75, axis=0),
        "Median paired speedup": np.median(middle[:, :1] / middle, axis=0),
    },
    index=["Standard containers", "Eigen map", "xtensor adaptor"],
)
display(timing.round(3))

# %% [markdown]
# The cubic search previously called NumPy for dense solves and symmetric
# eigenvalues from C++. We compared Eigen with two xtensor-blas 0.21.0
# variants, one using its linear algebra API and one calling its LAPACK
# wrappers directly. Both used the environment's MKL libraries. All
# preserved the loop order for the mixing rule.
#
# We timed PR78 on equimolar mixtures of the first 3, 5 or 8 normal
# alkanes (methane through n-octane) with $k_{i,i+1}=k_{i+1,i}=0.005$
# and other binary interactions zero. Only the separate native split
# uses nonzero adjacent covolume coefficients of 0.0075. Public calls
# cover the full tangent-plane search and TP flash at 235 K and 1 MPa
# and at 300 K and 8 MPa. Native tasks also include the split alone
# and the stability decision at the colder state. The public comparison
# fixes the solver selection in Python and changes only the native
# callable. Timings include the first task call, five further warmups
# and 16 rotating blocks of 40 calls. Speedups pair identical tasks.
#
# The stress grid includes PR76, PR78 and SRK. Six calls at 200 K and
# 0.3 MPa differed from the previous minimum curvature beyond the
# regression tolerance ($10^{-9}$ relative, $10^{-11}$ absolute).
# Each of three cases occurs twice, once with and once without the
# stability decision. We checked the lower triangle of each original
# Hessian by a 50-decimal eigensolve for all 24 calls at this condition.
# This isolates eigenvalue accuracy at the supplied matrix precision.
# The new solver refines the Rayleigh quotient when the spectral range
# can obscure the minimum or the decision threshold.

# %%
curvature = pd.DataFrame(read("arrays_curvature"))
assert len(curvature) == 24 and curvature.prior_outside.sum() == 6
np.testing.assert_allclose(curvature.eigen, curvature.reference, rtol=1e-10, atol=1e-12)
print("Largest relative curvature discrepancy against the 50-decimal solve")
print(f"{(curvature.eigen / curvature.reference - 1).abs().max():.3e}")
cubic = read("arrays_cubic")
assert len(cubic) == 30
records = []
for row in cubic:
    for key, variant in (
        ("_baseline", "Prior"),
        ("_eigen", "Eigen"),
        ("_xt", "xtensor"),
        ("_xtlap", "xtensor LAPACK"),
    ):
        observed = row[key]
        assert len(observed["samples_us"]) == 16
        repeat = np.percentile(observed["samples_us"], [25, 50, 75])
        assert np.isfinite(repeat).all() and repeat[0] > 0
        speedup = row["_baseline"]["median_us"] / repeat[1]
        records.append([row["layer"], variant, observed["first_us"], *repeat, speedup])
columns = [
    "Layer",
    "Variant",
    "First (µs)",
    "Q25 (µs)",
    "Median (µs)",
    "Q75 (µs)",
    "Speedup",
]
display(pd.DataFrame(records, columns=columns).groupby(columns[:2]).median().round(3))

# %% [markdown]
# Across 20 Helmholtz tasks the median change was below 1% with either
# library. Explicit loops preserve the term order and use existing
# coefficient views. For the 12 public cubic tasks the median speedups
# were 2.30 for Eigen, 2.10 for xtensor and 2.29 for its LAPACK variant.
# Eigen won 11 of 12 comparisons against the higher-level xtensor API
# and eight against its LAPACK wrappers. The latter was faster in four
# cases. The small difference between aggregate speedups does not
# establish a general ranking. Eigen provides matrix indexing, a dense
# solver and an eigensolver without an additional BLAS or LAPACK link
# in the optional extension. The Python interface remains unchanged.

# %% [markdown]
# ## What the Helmholtz kernels change
#
# With equal block sizes the median ratio to teqp was 4.05 for GERG and
# 4.41 for EOS-CG for energy with both scaled derivatives. For pressure
# with both derivatives it was 2.13 and 2.29. Each joint call and each
# fixed-density log fugacity call stayed below 10 times the corresponding
# teqp median in all 80 states. Energy alone crossed that threshold in
# ten GERG states. Requesting the energy gradients through general reverse
# mode cost 13.04 and 14.80 times the reference at the median.
#
# The scalar pressure search preserved the selected volumes. The full
# tangent-plane search sped up by factors of 6.54 and 7.59 for GERG
# and EOS-CG. The corresponding flash factors were 4.80 and 6.04.
# These numbers compare torch-flash versions on two specific feeds.
# The pressure derivative of volume through `torch.func.grad` and the
# 256-state volume batch showed no material improvement. The specialized
# kernels target eager CPU scalars with fixed coefficients. They leave
# higher-order graphs, trainable parameters and GPU batches on the tensor
# implementation. See the [reproduction commands](../../docs/performance.md#reproducing-study-39)
# for the compiler setup, source selection and full timing runs.
