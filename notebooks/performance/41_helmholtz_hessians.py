# %% [markdown]
# # Hessians of GERG-2008 and EOS-CG-2021
#
# How much does an analytic second reverse pass reduce latency? Can
# torch-flash return a complete Hessian in less than ten times the time
# taken by teqp 0.23.2? We measure ordinary `torch.autograd.grad` and
# the three matrix methods separately. A retained graph and one row of
# a Hessian answer a different timing question from a fresh full matrix.
#
# ## States and observables
#
# The [benchmark](../../scripts/benchmark_helmholtz_hessians.py) uses the
# 80 homogeneous states of [study 40](40_helmholtz_autograd.ipynb). Each
# mixture follows five prescribed pairs $(T,\rho)$ in K and mol/m³.
#
# * GERG-2008 uses the first 2, 3, 5, 8 or 21 species in the model
#   inventory with 65 or 90 mol% methane. The pairs are (260, 100),
#   (300, 1000), (320, 3000), (380, 6000) and (420, 8000). The reference
#   is teqp `GERG2008resid` with $R=8.314472$ J/(mol K).
# * EOS-CG-2021 uses CO₂ with water, hydrogen or both at 90 or 98 mol%
#   CO₂. The pairs are (300, 100), (320, 1000), (350, 3000), (380, 8000)
#   and (390, 14000). The teqp multifluid model uses the CODATA gas constant.
#   We supply the EOS-CG CO₂/H₂ coefficients to teqp for the 20 states
#   containing hydrogen. Agreement can verify the equations with the
#   shared parameters but cannot independently validate this pair.
#
# The remaining species share the balance equally. We check model constants,
# critical data and reductions. The [model setup](../../scripts/benchmark_helmholtz_kernels.py)
# also checks EOS-CG pure and binary tables. See [Kunz and Wagner (2012)](https://doi.org/10.1021/je300655b),
# Eqs. (10)-(18) and Tables B2-B3, and [Neumann et al. (2023)](https://doi.org/10.1007/s10765-023-03263-6),
# Eqs. (2)-(9), (11)-(12) and Tables 4-5.
#
# For the dimensionless molar residual energy $\alpha^r$, the
# [teqp convention](https://pages.nist.gov/teqp-docs/en/latest/derivs/derivs.html)
# defines $A_{ij}=T^{-i}\rho^j\partial_{1/T}^i\partial_\rho^j\alpha^r$ at
# fixed composition. We compare full symmetric matrices in physical variables.
#
# * **Residual energy.** With axes $(T,\rho)$, the upper triangle is
#   $((A_{20}+2A_{10})/T^2,-A_{11}/(T\rho),A_{02}/\rho^2)$.
#   The reference reads `get_deriv_mat2`.
# * **Pressure.** From $P=RT\rho(1+A_{01})$, the upper triangle in the
#   same coordinates is $(R\rho A_{21}/T,R(1+2A_{01}+A_{02}-2A_{11}-A_{12}),
#   RT(2A_{01}+4A_{02}+A_{03})/\rho)$. The reference calls `get_Ar03n`,
#   `get_Ar11`, `get_Ar12` and `get_Ar21`. Both reference timings include
#   the coordinate conversion and matrix assembly.
# * **Component densities.** At fixed $T$ we compare the Hessian of
#   $\Psi^r=A^r/V=RT\rho\alpha^r$ in the independent concentrations
#   $\rho_i=n_i/V$. The unit is J m³/mol². With $V=1$ m³ the amounts have
#   the same numerical values as the concentrations. Both composition and
#   total density vary. The [teqp API](https://pages.nist.gov/teqp-docs/en/latest/api/teqp.html)
#   supplies `build_Psir_Hessian_autodiff`. The ideal contribution is excluded.
#
# No phase split, material balance or root search enters these prescribed
# homogeneous calculations. We verify positive pressure and isothermal
# slope from the corresponding study 40 states before plotting.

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
data = root / "notebooks/performance/results/helmholtz_hessians"
cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1)


def read(tag):
    return json.loads((data / f"{tag}.json").read_text(encoding="utf-8"))


runs = {tag: read(tag) for tag in ("before", "after", "paired")}
paired = runs["paired"]
print("Benchmark versions", paired["versions"])
rows = paired["checks"]
pressure_states = read("../helmholtz_autograd/after")["checks"]
models = ("GERG-2008", "EOS-CG-2021")
tasks = {
    "alpha_hessian": "Residual energy",
    "pressure_hessian": "Pressure",
    "psir_hessian": "Component densities",
}
identity = (
    "case",
    "model",
    "components",
    "composition",
    "T_K",
    "rho_mol_m3",
    "R_J_mol_K",
)
assert len(rows) == len(pressure_states) == 80
for row, state in zip(rows, pressure_states, strict=True):
    assert all(row[k] == state[k] for k in identity)
    for source in ("teqp", "torch_flash"):
        pressure, _, slope = state[source]["pressure_and_derivatives"]
        assert pressure > 0 and slope > 0

# %% [markdown]
# ## Verification against teqp and a high-precision calculation
#
# We retain the elementwise limit $5\times10^{-14}+2\times10^{-12}|h|$
# for a reference entry $h$ in SI units. Both off-diagonal entries count
# in the 6,240 entries per route. A single $P_{TT}$ comparison exceeds
# this limit in each route. The next two cells identify each occurrence
# and check the discrepancy independently.

# %%
rtol, atol = 2e-12, 5e-14
errors, mismatches, checks = [], [], []
for revision, run in runs.items():
    assert run["versions"] == paired["versions"]
    assert (run["inputs"]["rtol"], run["inputs"]["atol"]) == (rtol, atol)
    audit = read(f"{revision}_curvature")
    assert audit["dps"] == [60, 85] and [c["case"] for c in audit["checks"]] == [
        54,
        64,
        74,
    ]
    routes = ["torch_flash", "direct"] if revision == "paired" else ["torch_flash"]
    for route in routes:
        count = 0
        for state, row in zip(run["checks"], rows, strict=True):
            assert all(state[k] == row[k] for k in identity)
            for op in tasks:
                size = row["ncomponents"] if op == "psir_hessian" else 2
                target = np.array(state["teqp"][op])
                matrix = np.array(state[route][op])
                for h in (matrix, target):
                    assert h.shape == (size, size) and np.isfinite(h).all()
                    np.testing.assert_allclose(h, h.T, rtol=rtol, atol=atol)
                np.testing.assert_allclose(
                    matrix[0], state["second_reverse"][op], rtol=rtol, atol=atol
                )
                count += matrix.size
                error = abs(matrix - target)
                for i, j in np.argwhere(error > atol + rtol * abs(target)):
                    mismatches.append((revision, route, row["case"], op, i, j))
                if revision == "paired":
                    if op == "psir_hessian":
                        errors.append(
                            {"route": route, "density block (J m³/mol²)": error.max()}
                        )
                    else:
                        units = (
                            ("1/K²", "m³/(mol K)", "m⁶/mol²")
                            if op == "alpha_hessian"
                            else ("Pa/K²", "Pa m³/(mol K)", "Pa m⁶/mol²")
                        )
                        for unit, diff in zip(
                            units, error[np.triu_indices(2)], strict=True
                        ):
                            errors.append({"route": route, unit: diff})
        assert count == 6240
    assert len(run["strict_failures"]) == len(routes)
    for c in audit["checks"]:
        assert c["precision_check_abs_error"] < 1e-55
        state = run["checks"][c["case"]]
        for route in (*routes, "teqp"):
            result = c[route]
            assert result["value"] == state[route]["pressure_hessian"][0][0]
            ratio = result["error_over_tolerance"]
            if c["case"] != 74 or (revision != "before" and route != "teqp"):
                assert ratio <= 1
            checks.append((revision, c["case"], route, result["abs_error"], ratio))

assert len(mismatches) == 4
assert all(entry[2:] == (74, "pressure_hessian", 0, 0) for entry in mismatches)
print("Maximum absolute errors against teqp")
display(pd.DataFrame(errors).groupby("route").max().T.style.format("{:.3g}"))

# %% [markdown]
# At 390 K and 14,000 mol/m³, the 98/1/1 mol% CO₂/H₂/water mixture
# gives a small $P_{TT}$. The [independent calculation](../../scripts/verify_helmholtz_curvature.py)
# differentiates the residual energy in $T$ and $\rho$ with `mpmath`,
# retaining the binary64 inputs. It repeats the calculation at 60 and
# 85 decimal digits and includes CO₂/water and CO₂/H₂ controls. This
# tests the arithmetic with the same parameter tables.
#
# In physical coordinates $P_{TT}=R\rho^2(2\alpha^r_{T\rho}+T\alpha^r_{TT\rho})$.
# The terms contribute approximately +1030.427
# and -1030.471 Pa/K². The new kernel cancels the common terms
# algebraically using $P_{TT}=R\rho\delta\tau^2\alpha^r_{\delta\tau\tau}/T$.
# The two torch-flash routes use volume and density respectively in the
# pressure calculation. The reciprocal introduces a rounding difference.

# %%
audit = read("paired_curvature")
point = audit["checks"][-1]
print("mpmath", audit["mpmath"], "  P_TT (Pa/K²)", point["P_TT_Pa_K2"])
print(f"Combined error limit at case 74 = {point['allowed']:.5e} Pa/K²")
comparison = pd.DataFrame(
    checks, columns=["run", "case", "route", "error (Pa/K²)", "error / limit"]
)
display(
    comparison.query("run != 'after'")
    .set_index(["case", "run", "route"])
    .sort_index()
    .style.format("{:.4g}")
)

# %% [markdown]
# ## Use the public API
#
# The two calls to `torch.autograd.grad` below build one Hessian row.
# Set `create_graph=True` on the second pass to differentiate it again.
# The matrix methods return all entries directly. In the portable path,
# torch-flash uses tensor differentiation for each independent state.

# %%
for case, factory in ((32, tf.gerg2008), (72, tf.eoscg2021)):
    state = rows[case]
    model = factory(tuple(state["components"]))
    t, rho, x = (cfg.tensor(state[k]) for k in ("T_K", "rho_mol_m3", "composition"))
    matrices = (
        model.alpha_residual_hessian(t, rho, x),
        model.pressure_hessian(t, rho, x),
        model.residual_helmholtz_density_hessian(t, rho * x),
    )
    for op, h in zip(tasks, matrices, strict=True):
        torch.testing.assert_close(
            h, cfg.tensor(state["teqp"][op]), rtol=rtol, atol=atol
        )
    t.requires_grad_()
    rho.requires_grad_()
    pressure = model.pressure(t, rho.reciprocal(), x)
    (slope,) = torch.autograd.grad(pressure, t, create_graph=True)
    tt, mixed = torch.autograd.grad(slope, (t, rho), create_graph=True)
    torch.testing.assert_close(
        torch.stack([tt, mixed]), matrices[1][0], rtol=rtol, atol=atol
    )
    (third,) = torch.autograd.grad(mixed, t)
    print(
        f"{state['model']}  P_TT = {tt.item():.6g} Pa/K²   P_TTrho = {third.item():.6g} J/(mol K²)"
    )

# %% [markdown]
# Each path connects five states of one composition. Both temperature
# and density change along the path. The lower panels give local partial
# derivatives at fixed density, independent of the path slope. Markers
# overlap at this scale, including case 74.

# %%
colors = ("#146a6b", "#b35429")
fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.1), layout="constrained", sharex="col")
for col, (name, color) in enumerate(zip(models, colors, strict=True)):
    subset = [r for r in rows if r["model"] == name]
    axes[0, col].set_title(f"{name}   ·   {len(subset)} states")
    for start in range(0, len(subset), 5):
        path = subset[start : start + 5]
        assert all(s["composition"] == path[0]["composition"] for s in path)
        density = [r["rho_mol_m3"] / 1000 for r in path]
        for source, pen, fmt, label in (
            ("torch_flash", color, ".-", "torch-flash"),
            ("teqp", "#253643", "o", "teqp"),
        ):
            values = (
                [
                    pressure_states[r["case"]][source]["pressure_and_derivatives"][0]
                    / 1e6
                    for r in path
                ],
                [r[source]["pressure_hessian"][0][0] for r in path],
            )
            for ax, series in zip(axes[:, col], values, strict=True):
                ax.plot(
                    density,
                    series,
                    fmt,
                    color=pen,
                    ms=6,
                    mfc="none",
                    lw=1.35,
                    label=label if start == 0 else None,
                )
                ax.grid(alpha=0.15)
    axes[0, col].set_ylabel("Pressure (MPa)")
    axes[0, col].legend(frameon=False)
    axes[1, col].set(xlabel="Molar density (kmol/m³)", ylabel=r"$P_{TT}$ (Pa/K²)")
plt.show()

# %% [markdown]
# ## CPU latency and the second reverse pass
#
# Measurements use one pinned thread on a machine with two Xeon Silver
# 4216 processors. Both checkout extensions use GCC 9.4, C++17, `-O2`,
# `-ffp-contract=off` and PyTorch's C++ libraries. All inputs are float64.
# We exclude model construction and input preparation. The first call
# for a task shares the process with earlier tasks. One additional call
# warms each task before seven timed blocks. Times are per call in µs.
#
# To measure the effect of changing the derivative graph, the original
# and revised kernels each ran one call per block. The generic calculation
# starts with a fresh graph, computes a first gradient with `create_graph=True`
# and forms the entire matrix. The two state coordinates use separate
# reverse passes. For concentrations, one batched identity seed requests
# all rows through `is_grads_batched=True`.
#
# Two additional measurements reuse graphs. The first times construction
# of the first derivative graph. The second times **one row** of the
# Hessian on a retained graph, seeded by the temperature partial or the
# first concentration partial. These times cannot be added to recover the
# full call. Only the full matrices have matched teqp timings.

# %%
frames = []
for tag, report in runs.items():
    frame = pd.DataFrame(report["timings"])
    calls = 20 if tag == "paired" else 1
    assert len(frame) == (1440 if tag == "paired" else 960)
    assert frame.calls_per_repeat.eq(calls).all()
    samples = np.array(frame.samples_us.tolist())
    assert (
        samples.shape == (len(frame), 7)
        and np.isfinite(samples).all()
        and samples.min() > 0
    )
    np.testing.assert_allclose(
        frame[["q25_us", "median_us", "q75_us"]],
        np.percentile(samples, [25, 50, 75], axis=1).T,
        rtol=1e-14,
        atol=0,
    )
    frames.append(frame.assign(revision=tag, output=frame.operation.map(tasks)))
times = pd.concat(frames, ignore_index=True)
group = ["model", "output"]
keys = [*group, "case", "stage"]
internal = times[(times.revision != "paired") & (times.library == "torch-flash")]
latency = internal.pivot(index=keys, columns="revision", values="median_us")
assert latency.notna().all().all() and len(latency) == 720
latency["speedup"] = latency.before / latency.after
print("Median row latency in microseconds and median per-state speedup")
display(
    latency.xs("second_reverse", level="stage")
    .groupby(group)
    .median()[["before", "after", "speedup"]]
    .round(2)
)
print("Median per-state speedups by stage")
display(latency.speedup.groupby([*group, "stage"]).median().unstack("stage").round(2))

# %% [markdown]
# ## Fresh full matrices against teqp
#
# This second experiment uses 20 calls per block. Both routes run
# against the same teqp operations with alternating library order.
# The table shows the median across states of each per-state timing
# statistic. Q25 and Q75 describe the seven warmed blocks. Revisiting
# an operation in a different pair can change the observed teqp time.

# %%
full = times[
    (times.revision == "paired") & times.stage.isin(["combined", "direct"])
].copy()
full["stage"] = full.stage.map({"combined": "autograd.grad", "direct": "Matrix method"})
metrics = ["first_us", "q25_us", "median_us", "q75_us"]
display(
    full.groupby([*group, "stage", "library"], sort=False)[metrics].median().round(2)
)

matched = full.pivot(index=keys, columns="library", values="median_us")
assert len(matched) == 480 and matched.notna().all().all()
ratios = (matched["torch-flash"] / matched["teqp"]).unstack("stage")
summary = ratios.groupby(group).median()
summary["autograd below 10"] = (ratios["autograd.grad"] < 10).groupby(group).sum()
summary["direct below 10"] = (ratios["Matrix method"] < 10).groupby(group).sum()
summary["states"] = ratios.groupby(group).size()
print("Median of per-state time ratios and counts below ten")
display(summary.round(2))
print("Totals below ten")
print((ratios < 10).sum().to_string())

# %% [markdown]
# Each group contains ten states. A ratio below 1 means torch-flash
# took less time. The dashed line marks the practical target of 10.
# Small differences around this threshold depend on system load.
# Both timing routes include every case, including the discrepancy
# examined above.

# %%
fig, axes = plt.subplots(
    3, 1, figsize=(11, 7.3), sharex=True, sharey=True, layout="constrained"
)
for ax, title in zip(axes, tasks.values(), strict=True):
    result = ratios.xs(title, level="output").reset_index().sort_values("case")
    assert result.case.tolist() == list(range(80))
    ax.axvspan(49.5, 79.5, color="#fbecdf", zorder=-3)
    ax.axhline(10, lw=1.2, color="#89333e", linestyle="--", label="Target limit")
    ax.axhline(1, lw=0.85, color="#798396")
    for edge in np.arange(9.5, 79, 10):
        ax.axvline(edge, color="#c2c9ce", lw=0.65, zorder=-1)
    ax.scatter(
        result.case,
        result["autograd.grad"],
        s=18,
        facecolors="none",
        edgecolors="#415673",
        label="autograd.grad",
    )
    ax.scatter(
        result.case,
        result["Matrix method"],
        s=15,
        color=colors[0],
        label="Matrix method",
    )
    ax.set_yscale("log")
    ax.set_yticks([0.02, 0.1, 1, 10, 40], ["0.02", "0.1", "1", "10", "40"])
    ax.set(xlim=(-0.5, 79.5), ylim=(0.012, 65), ylabel="Time ratio")
    ax.set_title(title, loc="left", fontsize=11, weight="bold")
    ax.minorticks_off()
axes[0].legend(ncols=3, loc="lower left", frameon=False)
axes[-1].set_xticks(
    np.arange(4.5, 80, 10), ["2", "3", "5", "8", "21", "Water", "Hydrogen", "Both"]
)
axes[-1].set_xlabel(
    "Number of GERG-2008 species (left)             Species mixed with CO₂ in EOS-CG-2021 (shaded)"
)
fig.suptitle(
    "Time to compute a full Hessian in torch-flash relative to teqp", fontsize=14
)
plt.show()

# %% [markdown]
# ## Cost of a first gradient alone
#
# The first-order benchmark from study 40 ran again with the new kernel.
# Each group uses seven blocks of 100 calls per state. This check looks
# for possible overhead in calls that never request a second derivative.
# Compare the same output and state across revisions. Small differences
# between separate runs can reflect timing variability.

# %%
original = read("../helmholtz_autograd/after")
current = read("first_order")
assert original["versions"] == current["versions"]
for old, new in zip(original["checks"], current["checks"], strict=True):
    assert all(old[k] == new[k] for k in identity)
    for op, value in old["torch_flash"].items():
        np.testing.assert_allclose(new["torch_flash"][op], value, rtol=rtol, atol=atol)
first_keys = ["model", "operation", "case"]
first_times = []
for run in (original, current):
    frame = pd.DataFrame(run["timings"])
    selected = frame[(frame.library == "torch-flash") & (frame.stage == "combined")]
    assert len(selected) == 240 and selected.calls_per_repeat.eq(100).all()
    first_times.append(selected.set_index(first_keys).median_us)
change = first_times[1] / first_times[0] - 1
display(
    (100 * change)
    .groupby(first_keys[:2])
    .median()
    .rename("Median time change (%)")
    .round(2)
    .to_frame()
)

# %% [markdown]
# ## Interpretation and limits
#
# On the matched single-call blocks, the median speedup for a second
# reverse pass ranged from 25.6 to 57.6 across the six groups. For the
# entire generic Hessian calculation, the range was 22.4 to 37.1.
# The analytic kernel now prepares curvature when the first gradient
# needs a graph. Subsequent rows use the same matrix. With $N$ active
# species the amount block requires $O(N^2)$ storage. At fixed composition
# the local matrix has just four entries. A single product with an amount
# vector still incurs the cost of preparing the dense matrix.
# For complete first-order calls, median time changes ranged from
# about -2.1% to +0.7%.
#
# In the paired experiment, all 240 matrix calls met the latency target.
# Median ratios ranged from 0.44 to 2.13. With `autograd.grad`, 150 of
# 240 met the target. EOS-CG residual energy and concentration Hessians
# had median ratios of 10.30 and 19.69. These results include the PyTorch
# graph and seed handling needed by the generic interface. Ratios for
# pressure also depend on the four separate calls to the teqp Python API.
#
# For complete numerical matrices at a fixed state, use the matrix
# methods. Use the gradient API to compose a loss or reuse a derivative
# graph. Recording the second reverse pass for further differentiation
# replays the tensor equations. The [tests](../../tests/test_helmholtz_hessians.py)
# check mixed third derivatives and a fourth derivative. These timings
# do not cover higher orders, trainable coefficients, GPU execution or
# phase equilibrium. See the [reproduction guide](../../docs/performance.md#reproducing-study-41).
