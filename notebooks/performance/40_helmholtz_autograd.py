# %% [markdown]
# # How much time does a scalar Helmholtz gradient take?
#
# Can the ordinary [PyTorch gradient API](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad.html)
# return the same physical outputs as teqp in less than ten times its
# latency? We compare two implementations of the same calls and time the
# forward and reverse passes separately. A second experiment checks whether
# the first gradient can itself be differentiated.
#
# ## Homogeneous states and reference calculations
#
# The [driver](../../scripts/benchmark_helmholtz_autograd.py) reuses the
# [study 39](39_helmholtz_kernels.ipynb) states and reference models.
# Each composition has five prescribed pairs $(T,\rho)$ in K and mol/m³.
#
# * GERG-2008 uses the first 2, 3, 5, 8 or 21 species in the model inventory
#   and 65 or 90 mol% methane. The points are (260, 100), (300, 1000),
#   (320, 3000), (380, 6000) and (420, 8000). The reference is teqp
#   `GERG2008resid` with $R=8.314472$ J/(mol K).
# * EOS-CG-2021 uses 90 or 98 mol% CO₂ with water, hydrogen or both.
#   The points are (300, 100), (320, 1000), (350, 3000), (380, 8000)
#   and (390, 14000). The teqp multifluid model uses the CODATA gas
#   constant. For 20 states containing hydrogen, the driver supplies
#   the EOS-CG CO₂/H₂ coefficients to teqp. This checks the calculation
#   with shared parameters and cannot validate those coefficients independently.
#
# The other components share the balance equally in each mixture. The
# driver checks gas constants, critical data and reducing functions. For
# EOS-CG it also compares pure and binary parameter tables. See
# [Kunz and Wagner (2012)](https://doi.org/10.1021/je300655b), Eqs. (10)-(18)
# and Tables B2-B3, and [Neumann et al. (2023)](https://doi.org/10.1007/s10765-023-03263-6),
# Eqs. (2)-(9), (11)-(12) and Tables 4-5.
#
# The three outputs use the following conventions.
#
# 1. For the dimensionless molar residual Helmholtz energy $\alpha^r$,
#    return $(\alpha^r,-T\alpha^r_T,\rho\alpha^r_\rho)$ following the
#    [teqp derivative convention](https://pages.nist.gov/teqp-docs/en/latest/derivs/derivs.html).
# 2. Return $P=\rho RT(1+\rho\alpha^r_\rho)$, $P_T$ and $P_\rho$ in
#    Pa, Pa/K and Pa m³/mol. Both tasks hold mole fractions fixed. The
#    pressure graph includes conversion from density to molar volume.
# 3. At one mole, differentiate $E=A^r/(RT)$ with respect to $V$
#    and
#    mole numbers $n_i$ at fixed temperature. Table B3 of Kunz and Wagner
#    gives $\ln\phi_i=E_{n_i}-\ln(1-VE_V)$ on this basis. The reference
#    takes the logarithm of teqp fugacity coefficients.
#
# All checks precede the plots. Positive pressure and isothermal slope
# screen the homogeneous states. No root search, phase stability test or
# material balance enters these prescribed-density calculations.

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
data = root / "notebooks/performance/results/helmholtz_autograd"
cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1)
runs = {
    tag: json.loads((data / f"{tag}.json").read_text()) for tag in ("before", "after")
}
before, after = runs.values()
assert before["versions"] == after["versions"] and before["inputs"] == after["inputs"]
print("Benchmark versions", after["versions"])
models = ("GERG-2008", "EOS-CG-2021")
operations = {
    "alpha_and_derivatives": "Residual energy and partials",
    "pressure_and_derivatives": "Pressure and partials",
    "log_phi": "Log fugacity coefficients",
}
rows = after["checks"]
assert len(before["checks"]) == len(rows) == 80
tolerance = dict(rtol=2e-12, atol=5e-14, equal_nan=False)
errors = []
for case, row in enumerate(rows):
    for tag, report in runs.items():
        check = report["checks"][case]
        assert check["case"] == case
        for key in (
            "model",
            "components",
            "composition",
            "T_K",
            "rho_mol_m3",
            "R_J_mol_K",
            "teqp",
        ):
            assert check[key] == row[key]
        for source in ("torch_flash", "teqp", "split"):
            p, _, slope = check[source]["pressure_and_derivatives"]
            assert p > 0 and slope > 0
            for task in operations:
                values = np.array(check[source][task])
                ref = np.array(row["teqp"][task])
                assert np.isfinite(values).all() and np.isfinite(ref).all()
                np.testing.assert_allclose(values, ref, **tolerance)
                residual = abs(values - ref)
                if task == "pressure_and_derivatives":
                    labels = ("P (Pa)", "dP/dT (Pa/K)", "dP/drho (Pa m³/mol)")
                elif task == "alpha_and_derivatives":
                    labels = ("Ar00", "Ar10", "Ar01")
                else:
                    labels = ("ln(phi)",)
                    residual = [max(residual)]
                errors.append(
                    {"revision": tag, **dict(zip(labels, residual, strict=True))}
                )
        high = check["higher_order"]
        assert set(high) == (set(operations) if case in (32, 72) else set())
        for values in high.values():
            for order in ("first", "second"):
                np.testing.assert_allclose(
                    values[order], values[f"tensor_{order}"], **tolerance
                )
print("Maximum absolute differences from teqp over the 80 states")
display(
    pd.DataFrame(errors).groupby("revision", sort=False).max().T.style.format("{:.3g}")
)

# %% [markdown]
# ## Differentiate a live model
#
# Use `create_graph=True` to keep the first gradient differentiable.
# For one state in each family, compare the scaled results to teqp and
# check the two orders of the mixed partial derivative. This example
# also runs with the portable PyTorch implementation.

# %%
for case, factory in ((32, tf.gerg2008), (72, tf.eoscg2021)):
    state = rows[case]
    model = factory(tuple(state["components"]))
    t = cfg.tensor(state["T_K"]).requires_grad_()
    rho = cfg.tensor(state["rho_mol_m3"]).requires_grad_()
    x = cfg.tensor(state["composition"])
    alpha = model.alpha_residual(t, rho, x)
    dt, drho = torch.autograd.grad(alpha, (t, rho), create_graph=True)
    scaled = torch.stack((alpha, -t * dt, rho * drho))
    target = cfg.tensor(state["teqp"]["alpha_and_derivatives"])
    torch.testing.assert_close(scaled, target, rtol=2e-12, atol=5e-14)
    (dtr,) = torch.autograd.grad(dt, rho, retain_graph=True)
    (drt,) = torch.autograd.grad(drho, t)
    torch.testing.assert_close(dtr, drt, rtol=2e-12, atol=1e-18)
    print(f"{state['model']} at {t.item():g} K and {rho.item():g} mol/m³")
    print(f"Mixed partial of residual energy / RT = {dtr.item():.9g} m³/(mol K)")

# %% [markdown]
# The curves connect states at one composition. Temperature increases
# with density along each path. All 80 state pairs are shown. The
# reference markers overlap the predictions at this scale.

# %%
colors = ("#116764", "#af4b22")
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
for ax, name, color in zip(axes, models, colors, strict=True):
    states = [r for r in rows if r["model"] == name]
    for i in range(0, len(states), 5):
        path = states[i : i + 5]
        assert len(path) == 5 and all(
            r["composition"] == path[0]["composition"] for r in path
        )
        density = [r["rho_mol_m3"] / 1000 for r in path]
        for source, marker, pen, label in (
            ("torch_flash", ".-", color, "torch-flash"),
            ("teqp", "o", "#1e293b", "teqp"),
        ):
            ax.plot(
                density,
                [r[source]["pressure_and_derivatives"][0] / 1e6 for r in path],
                marker,
                color=pen,
                mfc="none" if marker == "o" else pen,
                lw=1.4,
                ms=7 if marker == "o" else 4,
                label=label if i == 0 else None,
            )
    ax.set(
        title=f"{name}   ·   {len(states)} states",
        xlabel="Molar density (kmol/m³)",
        ylabel="Pressure (MPa)",
    )
    ax.grid(alpha=0.18)
    ax.legend(frameon=False)
plt.show()

# %% [markdown]
# ## Complete first-order calls
#
# The baseline uses the study 39 extension with a Python autograd function.
# The revised checkout links to the installed PyTorch libraries. It reads
# tensor inputs in C++, omits unneeded composition derivatives and attaches
# the first-order backward operation directly to the output. Both revisions
# use the same public model calls and `torch.autograd.grad` with a unit seed.
#
# Measurements use one pinned CPU thread on a system with two Xeon Silver
# 4216 processors, float64, GCC 9.4, C++17, `-O2` and `-ffp-contract=off`.
# Both libraries start with prepared inputs and models. The complete call
# includes building a fresh graph in torch-flash, differentiating it once
# and assembling the requested outputs. Each timing series starts with
# one call in a shared process and one additional warmup. The driver
# alternates library order across seven blocks of 100 calls per library.
# Revisions run separately. See the
# [reproduction instructions](../../docs/performance.md#reproducing-study-40).
#
# Each table entry below is the median across states of the indicated
# per-state statistic in microseconds. Q25 and Q75 describe variation
# among the seven warmed blocks. The first call excludes initialization
# of the model and interpreter.

# %%
frames = []
for tag, report in runs.items():
    spec = report["inputs"]
    assert spec["paired_calls"] == 100 and spec["repeats"] == 7
    frame = pd.DataFrame(report["timings"])
    assert len(frame) == 972 and (frame.calls_per_repeat == 100).all()
    samples = np.array(frame.samples_us.tolist())
    assert (
        samples.shape == (972, 7) and np.isfinite(samples).all() and samples.min() > 0
    )
    np.testing.assert_allclose(
        frame[["q25_us", "median_us", "q75_us"]],
        np.percentile(samples, [25, 50, 75], axis=1).T,
        rtol=1e-14,
        atol=0,
    )
    frames.append(frame.assign(revision=tag, output=frame.operation.map(operations)))
times = pd.concat(frames, ignore_index=True)
joint = times[times.stage == "combined"]
group = ["model", "output"]
metrics = ["first_us", "q25_us", "median_us", "q75_us"]
display(
    joint.groupby([*group, "revision", "library"], sort=False)[metrics]
    .median()
    .round(2)
)

# %% [markdown]
# Compute each time ratio **within the same state** before taking the
# median across states. A ratio below 1 means torch-flash ran faster.
# We use a ratio below 10 as a practical latency target. It gives no
# statistical guarantee for other mixtures, hardware or workloads.

# %%
keys = [*group, "case"]
matched = joint.pivot(index=[*keys, "revision"], columns="library", values="median_us")
assert len(matched) == 480 and matched.notna().all().all()
ratios = (matched["torch-flash"] / matched["teqp"]).unstack("revision")
summary = ratios.groupby(group).median()[["before", "after"]]
summary["worst after"] = ratios.after.groupby(group).max()
summary["below 10 before"] = (ratios.before < 10).groupby(group).sum()
summary["below 10 after"] = (ratios.after < 10).groupby(group).sum()
summary["states"] = ratios.groupby(group).size()
display(summary.round(2))
print("Calls below 10 times teqp out of 240")
print((ratios[["before", "after"]] < 10).sum().to_string())

# %% [markdown]
# Each panel shows 80 states, ordered by mixture, then composition and
# increasing temperature. Each group has ten states. GERG labels give
# component counts. EOS-CG labels give the species mixed with CO₂.

# %%
fig, axes = plt.subplots(
    3, 1, figsize=(11, 7.5), sharex=True, sharey=True, layout="constrained"
)
labels = ["2", "3", "5", "8", "21", "Water", "Hydrogen", "Both"]
for ax, output in zip(axes, operations.values(), strict=True):
    results = ratios.xs(output, level="output").reset_index().sort_values("case")
    assert results.case.tolist() == list(range(80))
    ax.axvspan(49.5, 79.5, color="#f9ede5", zorder=-3)
    ax.axhline(10, lw=1.25, color="#6e283e", linestyle="--", label="Target limit")
    ax.axhline(1, lw=0.9, color="#838b98")
    for edge in np.arange(9.5, 79, 10):
        ax.axvline(edge, color="#c2c9ce", lw=0.65, zorder=-1)
    ax.scatter(
        results.case,
        results.before,
        s=17,
        facecolors="none",
        edgecolors="#64748b",
        label="Before",
    )
    ax.scatter(results.case, results.after, s=16, color=colors[0], label="After")
    ax.set_yscale("log")
    ax.set_yticks([0.3, 1, 3, 10, 20], ["0.3", "1", "3", "10", "20"])
    ax.set(xlim=(-0.5, 79.5), ylim=(0.22, 30), ylabel="Time ratio")
    ax.set_title(output, loc="left", fontsize=11, weight="bold")
    ax.minorticks_off()
axes[0].legend(ncols=3, loc="lower left", frameon=False)
axes[-1].set_xticks(np.arange(4.5, 80, 10), labels)
axes[-1].set_xlabel(
    "Number of GERG-2008 species (left)             Species mixed with CO₂ in EOS-CG-2021 (shaded)"
)
fig.suptitle("Complete call time in torch-flash relative to teqp", fontsize=14)
plt.show()

# %% [markdown]
# ## Where did the time savings occur?
#
# The forward timing builds a graph for a scalar. The reverse timing
# repeatedly applies a unit seed on one retained graph. It excludes
# scaling and reconstruction of fugacity coefficients. These separate
# measurements have different graph lifetimes and cannot be added to
# recover the complete call. The table reports median paired speedups
# (previous time divided by revised time). Only the complete calls have
# a matched teqp reference.

# %%
stages = times[times.library == "torch-flash"].pivot(
    index=[*keys, "stage"], columns="revision", values="median_us"
)
assert stages.notna().all().all()
stages["speedup"] = stages.before / stages.after
first_order = stages.loc[
    stages.index.get_level_values("stage").isin(["combined", "forward", "reverse"])
]
display(
    first_order.speedup.groupby([*group, "stage"]).median().unstack("stage").round(3)
)

# %% [markdown]
# ## Higher derivatives
#
# At cases 32 and 72, the first reverse pass with `create_graph=True`
# evaluates the tensor equations for active inputs and records a graph.
# The next pass differentiates the first raw partial. This gives the
# temperature row of the Hessian for energy and pressure, and the volume
# row for $E$ in the fugacity calculation. We check these rows against
# forward-over-reverse columns from `torch.func.jvp` of `torch.func.grad`
# on the tensor equations. The fugacity test concerns the generating
# energy $E$, without computing a Hessian of each $\ln\phi_i$.
#
# Each timing below covers a single stage on a retained graph.
# Times are in microseconds. A speedup below one means a slowdown.

# %%
higher = stages.loc[
    stages.index.get_level_values("stage").isin(
        ["first_create_graph", "second_reverse"]
    )
]
assert len(higher) == 12
display(higher[["before", "after", "speedup"]].round(3))

# %% [markdown]
# ## Interpretation
#
# The six median time ratios to teqp ranged from 4.20 to 9.07 after the change.
# Of 240 comparisons, 185 met the latency target, up from 69. The 55
# exceptions comprise 28 binary and 9 ternary GERG calls and 18 CO₂/H₂
# EOS-CG calls. The largest time ratio was 14.76. These counts describe
# this grid, with equal weight for each state and output.
#
# Across the six groups, median speedups were 1.53 to 1.64 for complete
# calls, 2.06 to 2.45 for graph construction and 1.24 to 1.46 for the first
# reverse pass. On the two states checked for higher derivatives, the
# first reverse pass with graph construction sped up by 1.33 to 1.79.
# The next reverse pass had speedups of 0.995 to 1.069. These two states
# give no basis for a general second-order performance claim.
#
# The [regression tests](../../tests/test_helmholtz_autograd.py) also
# compare the first two derivatives with finite differences using
# `gradcheck` and `gradgradcheck`. They check third directional
# derivatives, batched seeds, dependent inputs and reuse of a graph.
# The timings exclude GPU execution, fitted coefficients, phase
# equilibrium and higher derivatives in teqp.
