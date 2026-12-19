# %% [markdown]
# # Stability and scalar TP flash for multicomponent PR78 mixtures
#
# Does a scalar flash with phase stability testing take less than ten times
# as long as ThermoPack on one CPU core? We ask the same question for the
# Boolean stability decision. We time the full tangent-plane distance (TPD)
# minimization separately because a decision can stop at a negative trial.
#
# The three mixtures contain straight-chain alkanes from methane through
# propane, n-pentane or n-octane. We compare 180 states at 235, 270,
# 300, 335 and 370 K and 0.5, 1, 3, 5, 8 and 14 MPa. Each mixture has two
# feeds. The first is equimolar. In the second, methane accounts for 60%
# of the moles and the other species share the remaining 40% equally.
#
# This study verifies the numerical implementation. It does not test
# agreement with experiments.
#
# The [benchmark](../../scripts/benchmark_multicomponent.py) obtains the
# critical constants, acentric factors and the full symmetric interaction
# matrix from ThermoPack. Both models use untranslated PR78 with quadratic
# attraction and linear covolume. All eight acentric factors lie below the
# PR78 switch. The low-acentric correlation, fugacities and mixing rules
# follow [Peng and Robinson (1976)](https://doi.org/10.1021/i160057a011),
# Eqs. (4) and (17) to (22).
#
# The archived measurements used Linux, one pinned core of a Xeon Silver
# 4216, float64, one PyTorch thread and one BLAS thread. The notebook
# reads the individual samples and repeats a differentiable calculation.
# The [performance guide](../../docs/performance.md) explains how to
# regenerate the data, including the optional Numba compilation.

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

directory = Path("notebooks/performance")
if not directory.is_dir():
    directory = Path(".") if Path("results").is_dir() else Path("performance")
data = directory / "results" / "multicomponent_pr78"


def read_report(name):
    return json.loads((data / f"{name}.json").read_text())


grid = read_report("grid")
wheel = read_report("wheel_grid")
compiled = read_report("compiled")
plain = read_report("plain")
general = read_report("general")
oracle = read_report("oracle")
mixtures = grid["inputs"]["mixtures"]
for report in (wheel, compiled, plain, general):
    assert report["inputs"]["mixtures"] == mixtures
assert grid["inputs"]["compiled"] and not plain["inputs"]["compiled"]
assert (
    grid["inputs"]["external_stability"] and not wheel["inputs"]["external_stability"]
)
print("Timing environment", grid["versions"])
print("High-precision arithmetic with mpmath", oracle["mpmath"])
print("Analysis environment", torch.__version__, np.__version__, pd.__version__)
species = mixtures[-1]
display(
    pd.DataFrame(
        {k: species[k] for k in ("components", "Tc_K", "Pc_Pa", "acentric_factor")}
    )
)
display(
    pd.DataFrame(
        species["kij"], columns=species["components"], index=species["components"]
    )
)

# %% [markdown]
# ## From stability to a differentiable split
#
# The normalized TPD is $g=\sum_i w_i d_i$, where
# $d_i=\ln(w_i\phi_i(\mathbf w))-\ln(z_i\phi_i(\mathbf z))$.
# A feasible trial below $-10^{-8}$ establishes instability for the default
# numerical decision. The full minimization uses the feed, two Wilson
# estimates and one component-rich trial per species. The maximum absolute
# difference $|d_i-d_n|$ must be at most $10^{-9}$ at each converged
# stationary point. The selected minimum must have positive curvature
# on the composition simplex.
#
# The flash includes the stability decision. At a split it solves the
# [Rachford and Rice (1952)](https://doi.org/10.2118/952327-G) material
# balance, Eq. (6), and the component fugacity equalities. See Michelsen
# (1982), [Part I](https://doi.org/10.1016/0378-3812%2882%2985001-2),
# Eqs. (11) to (13), and [Part II](https://doi.org/10.1016/0378-3812%2882%2985002-4),
# Eq. (5). The [scalar solver](../../docs/theory/two-phase-flash.md)
# differentiates the converged equations. A sign decision or a change
# in phase count is discrete.
#
# At 235 K and 1 MPa we first test a five-component equimolar feed.
# The gradient of the vapor fraction includes the effect of normalizing the
# input amounts. A symmetric change in $k_{12}$ perturbs both raw entries.

# %%
config = tf.configure(device="cpu", dtype=torch.float64, num_threads=1)
tensor = config.tensor
case = mixtures[1]
components = tf.ComponentSet(
    tuple(case["components"]),
    tensor(case["Tc_K"]),
    tensor(case["Pc_Pa"]),
    tensor(case["acentric_factor"]),
    tensor(case["molar_mass_kg_mol"]),
)
model = tf.peng_robinson_1978(components, kij=tensor(case["kij"]), trainable=True)
temperature = tensor(235.0).requires_grad_()
pressure = tensor(1e6).requires_grad_()
amounts = tensor([0.2] * 5).requires_grad_()
state = tf.ChemicalState(temperature, pressure, amounts)
minimum = tf.tangent_plane_stability(model, state)
result = tf.two_phase_flash(model, state, check_stability=True, raise_on_failure=True)
assert minimum.converged and not minimum.stable and not tf.is_stable_tp(model, state)
assert result.converged and result.nphases == 2 and result.residual_norm <= 1e-12
beta = result.phase_fractions[1]
dt, dp, dn, dk = torch.autograd.grad(
    beta, (temperature, pressure, amounts, model.mixing.raw_kij)
)
archived = next(
    r
    for r in grid["checks"]
    if r["ncomponents"] == 5
    and r["T_K"] == 235
    and r["P_Pa"] == 1e6
    and r["feed"] == "equimolar"
)
np.testing.assert_allclose(beta.item(), archived["beta_vapor"], rtol=0, atol=1e-12)
np.testing.assert_allclose(
    minimum.minimum_tpd.item(), archived["minimum_tpd"], rtol=0, atol=1e-12
)
np.testing.assert_allclose(
    [dt.item(), dp.item()], archived["grad_beta"][:2], rtol=1e-9, atol=0
)
np.testing.assert_allclose(dn.tolist(), archived["grad_beta"][2], rtol=1e-9, atol=1e-12)
print(
    f"Minimum TPD = {minimum.minimum_tpd.item():.8f}, vapor fraction = {beta.item():.8f}"
)
print(f"d(beta)/dT = {dt.item():.6g} / K, d(beta)/dP = {dp.item():.6g} / Pa")
print(f"d(beta)/dk12 = {(dk[0, 1] + dk[1, 0]).item():.6g}")

# %% [markdown]
# ## Matching the reference calculations
#
# We used the [native stability test](https://github.com/thermotools/thermopack/blob/c8f9c11db1986538f395b9925f6f390227022ccb/src/stability.f90#L17-L76)
# in a separate ThermoPack build from the revision containing the 2.2.3
# Linux wheel. The [wrapper](../../scripts/thermopack_stability.py) exposes
# one additional symbol. The routine tests up to two Wilson starts and
# allows early termination. It reports a Boolean result. Its modified TPD,
# thresholds and number of starts differ from those in torch-flash.
# Both timed reference operations use this build. We check its TP results
# against the original wheel independently.

# %%
keys = ["ncomponents", "T_K", "P_Pa", "feed"]


def checks(report):
    frame = pd.DataFrame(report["checks"]).set_index(keys).sort_index()
    assert frame.index.is_unique
    assert frame.converged.all()
    assert (frame.nphases == frame.thermopack_nphases).all()
    assert frame.max_balance_error.max() < 2e-13
    return frame


states = checks(grid)
original = checks(wheel)
assert len(states) == 180 and states.index.equals(original.index)
assert original.tpd_converged.all() and (original.stable == states.stable).all()
assert states.tpd_converged.all() and (states.solver == "multicomponent-pr78").all()
for col in ("decision", "stable", "thermopack_stable"):
    assert (states[col] == (states.nphases == 1)).all()
assert (states.thermopack_phase == original.thermopack_phase).all()
assert states.max_log_fugacity_error.max() < 1e-12
assert states.max_log_phi_abs_error.max() < 1e-12
splits = states[states.nphases == 2]
assert (splits.phase_kinds.map(lambda labels: len(set(labels))) == 1).sum() == 4
reference_gap = []
for key, row in splits.iterrows():
    fractions = np.array([1 - row.beta_vapor, row.beta_vapor])
    xy = np.array([row.x, row.y])
    assert xy.min() > 0 and fractions.min() > 0 and row.x[0] < row.y[0]
    np.testing.assert_allclose(xy.sum(1), 1.0, atol=2e-13, rtol=0)
    np.testing.assert_allclose(fractions @ xy, row.z, atol=2e-13, rtol=0)
    other = original.loc[key]
    for field in ("thermopack_x", "thermopack_y", "thermopack_beta_vapor"):
        reference_gap.append(np.max(np.abs(np.subtract(row[field], other[field]))))
display(states.groupby(["ncomponents", "nphases"]).size().unstack(fill_value=0))
print(
    f"Largest fraction difference between reference builds = {max(reference_gap):.3g}"
)
metrics = [
    "max_fraction_abs_error",
    "max_composition_abs_error",
    "max_balance_error",
    "max_log_fugacity_error",
    "thermopack_max_log_fugacity_error",
    "max_log_phi_abs_error",
]
display(
    pd.DataFrame(
        {
            "Source comparison": states[metrics].max(),
            "Wheel comparison": original[metrics].max(),
        }
    )
)

# %% [markdown]
# The figure includes every two-phase state. The empty regions contain
# homogeneous states or unsampled conditions. A vapor fraction from a
# two-phase split is undefined for a homogeneous result. We show discrete
# pressures without interpolating the phase boundaries.

# %%
palette = {
    235: "#244D81",
    270: "#008080",
    300: "#B15409",
    335: "#963C72",
    370: "#6247A8",
}
fig, axes = plt.subplots(
    3, 2, sharex=True, sharey=True, figsize=(10, 7.5), layout="constrained"
)
for i, n in enumerate((3, 5, 8)):
    for j, feed in enumerate(("equimolar", "methane-rich")):
        ax = axes[i, j]
        subset = splits.xs((n, feed), level=("ncomponents", "feed")).reset_index()
        for temp, group in subset.groupby("T_K"):
            p = group.P_Pa / 1e6
            ax.scatter(
                p,
                group.thermopack_beta_vapor,
                s=68,
                facecolors="none",
                edgecolors=palette[temp],
                linewidths=1.4,
            )
            ax.scatter(p, group.beta_vapor, s=14, color=palette[temp])
        ax.set(xscale="log", title=f"{n} components, {feed}", ylim=(-0.04, 1.05))
        ax.set_xticks([0.5, 1, 3, 5, 8, 14], ["0.5", "1", "3", "5", "8", "14"])
        ax.set_xlim(0.4, 17)
        ax.grid(alpha=0.2)
handles = [
    Line2D([], [], color=c, marker="o", ls="", label=f"{t} K")
    for t, c in palette.items()
]
handles += [
    Line2D(
        [], [], color="0.25", marker="o", ls="", mfc="none", ms=9, label="ThermoPack"
    ),
    Line2D([], [], color="0.25", marker="o", ls="", ms=4, label="torch-flash"),
]
fig.legend(
    handles=handles,
    loc="outside upper center",
    frameon=False,
    ncols=7,
    columnspacing=1.2,
)
fig.supxlabel("Pressure (MPa)")
fig.supylabel("Vapor mole fraction")
plt.show()

# %% [markdown]
# ## Investigating discrepancies
#
# We flag absolute differences above $10^{-8}$ in any component fraction
# or phase amount and log-fugacity mismatches above $10^{-8}$ in either
# returned split. We evaluate both sets of fugacity coefficients at the same
# reference compositions. The last row of the preceding error table gives
# the largest difference in $\ln\phi_i$ at these common inputs.
#
# The [independent calculation](../../scripts/verify_multicomponent.py)
# rechecks all flagged states from the source comparison using 70 decimal
# digits of working precision. It differentiates the residual Helmholtz
# energy with respect to mole numbers at fixed temperature and volume.
# It imposes both pressure equations, equal chemical potentials and the
# component balances. The initial compositions and phase fraction come
# from torch-flash. This procedure checks the selected branch only.

# %%
flagged = states[states.issues.map(bool)]
independent = pd.DataFrame(oracle["checks"]).set_index(keys).sort_index()
assert flagged.index.equals(independent.index)
assert independent.residual.max() < 1e-55
assert independent.max_abs_error.max() < 1e-12
display(
    flagged[
        [
            "issues",
            "max_composition_abs_error",
            "max_fraction_abs_error",
            "thermopack_max_log_fugacity_error",
        ]
    ]
)
display(
    independent[["beta_vapor", "max_abs_error", "thermopack_max_abs_error", "residual"]]
)
print(f"Max. fraction error for torch-flash = {independent.max_abs_error.max():.3g}")
print(
    f"Max. fraction error for ThermoPack = {independent.thermopack_max_abs_error.max():.3g}"
)

# %% [markdown]
# ## Derivative checks across the grid
#
# For every split, the benchmark differentiates the vapor fraction with
# respect to temperature, pressure and all feed amounts. The coordinates
# are $T/(300\,\mathrm K)$, $P/(1\,\mathrm{MPa})$ and mole numbers divided by
# one mole. A centered difference perturbs each coordinate by $10^{-5}$.
# We check that both perturbed flashes converge on the two-phase branch.
# The absolute and relative tolerances are $10^{-8}$ and $10^{-6}$.

# %%
count = 0
for _, row in splits.iterrows():
    dt, dp, dn = row.grad_beta
    scaled = np.array([300 * dt, 1e6 * dp, *dn])
    np.testing.assert_allclose(scaled, row.fd_beta_scaled, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(np.dot(row.z, dn), 0, atol=1e-11, rtol=0)
    count += scaled.size
print(f"{count} derivatives at {len(splits)} two-phase states")
display(
    splits.groupby("ncomponents").max_scaled_gradient_difference.agg(["median", "max"])
)


# %% [markdown]
# ## First calls and warmed timings
#
# Each operation starts with a timed first call and one additional warmup.
# Each following sample is the average elapsed time per call in a serial
# block. The timer excludes construction of the equation of state and
# the input state, finite differences and accuracy checks. The forward
# timing with automatic differentiation (AD) records a fresh graph for
# each call. The reverse timing reports the additional cost of obtaining
# the vapor fraction gradient. Both use one call per sample. The external
# operations use 100 calls per sample. Timing blocks run sequentially in
# a fixed order, so the quartiles describe within-run variation.
#
# The control disables the specialized solver on the same source revision.
# At 300 K and 3 MPa the eight-component control reaches its iteration
# limit in the standalone TPD calculation. Its TP flash still converges.
# We keep the failed search in the data and omit it from comparisons of
# converged minima. The first flash in each run uses the ternary mixture
# at 235 K and 1 MPa.

# %%
def timings(report):
    records = pd.DataFrame(report["timings"])
    for r in records.itertuples():
        assert len(r.samples_us) == report["inputs"]["repeats"]
        np.testing.assert_allclose(
            [r.q25_us, r.median_us, r.q75_us],
            np.percentile(r.samples_us, [25, 50, 75]),
            rtol=1e-13,
            atol=0,
        )
    frame = records.set_index([*keys, "library", "operation"]).sort_index()
    assert frame.index.is_unique
    return frame


def operation(frame, label, library="torch-flash", metric="median_us"):
    return frame.xs((library, label), level=("library", "operation"))[metric]


compiled_times, plain_times, control_times, grid_times = map(
    timings, (compiled, plain, general, grid)
)
control_checks = checks(general)
eligible = control_checks.tpd_converged
assert len(eligible) == 9 and eligible.sum() == 8
for report in (plain, compiled):
    current = checks(report)
    assert current.tpd_converged.all()
    np.testing.assert_allclose(
        current.minimum_tpd[eligible],
        control_checks.minimum_tpd[eligible],
        rtol=0,
        atol=1e-10,
    )
    assert (current.nphases == control_checks.nphases).all()

protocol = []
for label, report in zip(
    ("General", "Default", "Numba", "Grid"),
    (general, plain, compiled, grid),
    strict=True,
):
    flash_call = next(
        r
        for r in report["timings"]
        if r["operation"] == "TP flash" and r["library"] == "torch-flash"
    )
    protocol.append(
        [
            label,
            report["inputs"]["repeats"],
            flash_call["calls_per_repeat"],
            flash_call["first_us"] / 1000,
            flash_call["median_us"] / 1000,
        ]
    )
display(
    pd.DataFrame(
        protocol,
        columns=[
            "Run",
            "Samples",
            "Calls per sample",
            "First flash (ms)",
            "Warm flash (ms)",
        ],
    )
)
print("The Numba run began with an empty cache. The grid reused it.")
print(
    "First reverse pass in the compiled run (ms)",
    round(
        operation(compiled_times, "backward (beta)", metric="first_us").iloc[0] / 1000,
        2,
    ),
)


# %%
def summary_table(label):
    table = pd.DataFrame(
        {
            "General (ms)": operation(control_times, label) / 1e3,
            "Default (us)": operation(plain_times, label),
            "Numba Q1 (us)": operation(compiled_times, label, metric="q25_us"),
            "Numba median (us)": operation(compiled_times, label),
            "Numba Q3 (us)": operation(compiled_times, label, metric="q75_us"),
        }
    )
    if label == "TPD":
        table.loc[~eligible, "General (ms)"] = np.nan
    else:
        table["ThermoPack (us)"] = operation(compiled_times, label, "ThermoPack")
    return table.droplevel("feed").round(2)


print("TP flash with stability")
display(summary_table("TP flash"))
print("Full TPD minimization")
display(summary_table("TPD"))

# %% [markdown]
# ## Stability and flash latency across 180 states
#
# The latency ratio at each state is the median torch-flash time divided
# by the median ThermoPack time for the same operation. The comparison of
# the AD forward pass with ThermoPack is a measure of extra cost. The
# external call does not record a differentiation graph. Each state has
# equal weight. The ratios describe this machine and this grid.

# %%
decision = "stability decision"
external_flash = operation(grid_times, "TP flash", "ThermoPack")
external_decision = operation(grid_times, decision, "ThermoPack")
latency = pd.DataFrame(
    {
        "Decision": operation(grid_times, decision),
        "TPD minimum": operation(grid_times, "TPD"),
        "TP flash": operation(grid_times, "TP flash"),
        "AD forward": operation(grid_times, "forward (grad)"),
        "AD reverse": operation(grid_times, "backward (beta)"),
        "Reference decision": external_decision,
        "Reference flash": external_flash,
    }
)
assert len(latency) == 180 and latency["AD reverse"].count() == len(splits)
assert latency.drop(columns="AD reverse").notna().all().all()
print("Median time per call across states (microseconds)")
display(latency.groupby("ncomponents").median().round(2))
ratios = pd.DataFrame(
    {
        "Stability decision": latency["Decision"] / external_decision,
        "TP flash": latency["TP flash"] / external_flash,
        "TP flash with AD": latency["AD forward"] / external_flash,
    }
)
table = ratios.quantile([0.5, 0.95, 1.0]).T
table.columns = ["Median", "95th percentile", "Maximum"]
table["States above 10"] = (ratios > 10).sum()
display(table.round(3))
display(ratios.groupby("ncomponents").median().round(3))
print("Median of the per-state medians (microseconds)")
display(latency.median().round(2).to_frame("Median"))
print("The reverse pass covers splits only.")

# %%
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained", sharey=True)
for ax, label in zip(axes, ratios.columns, strict=True):
    for size, color in zip((3, 5, 8), ("#244D81", "#008080", "#B15409"), strict=True):
        values = np.sort(ratios.xs(size, level="ncomponents")[label])
        cdf = 100 * np.arange(1, len(values) + 1) / len(values)
        ax.step(
            values, cdf, where="post", lw=2, color=color, label=f"{size} components"
        )
    ax.axvline(10, linestyle="--", color="0.4", lw=1.2)
    ax.set(title=label, ylim=(0, 103), xlim=(0, max(11, 1.05 * ratios[label].max())))
    ax.grid(axis="y", alpha=0.2)
axes[0].set_ylabel("Cumulative share of states (%)")
fig.supxlabel("Median time ratio (torch-flash / ThermoPack)")
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="outside upper center",
    ncols=3,
    frameon=False,
)
plt.show()

# %% [markdown]
# ## What the measurements support
#
# All 180 flash phase counts and stability decisions agreed with ThermoPack.
# Four of the 84 splits received identical volume-to-covolume labels for
# the two phases. Those labels describe the phases heuristically. We used
# phase count, root order and the component balances to check the splits.
# One comparison with the source build exceeded $10^{-8}$ in a fraction.
# In six states its reference split exceeded $10^{-8}$ in log-fugacity
# mismatch. On those six branches the largest absolute fraction errors
# against the 70-digit calculation were $3.28\times10^{-13}$ for torch-flash
# and $3.27\times10^{-8}$ for ThermoPack.
#
# With Numba and a warm cache, median time ratios across states were 3.14
# for the stability decision and 3.40 for the TP flash. Every state met the
# factor-of-ten target for both operations. Recording the derivative graph
# raised the median flash ratio to 6.00. It exceeded ten at 27 states.
# The median reverse pass took a further 5.50 ms across the 84 splits.
# The full TPD minimum took a median of 202 microseconds. ThermoPack's
# Boolean interface does not provide a timing for the same minimization.
#
# Set `TORCH_FLASH_NUMBA=1` before the first multicomponent calculation
# to enable the compiled search. The first flash with an empty cache took
# 15.09 s. In the nine control states, median flash times ranged from
# 1.20 to 4.91 ms without compilation and from 0.29 to 0.44 ms after
# compilation. A short calculation may finish sooner without compiling.
# These timings describe this processor and these alkanes. The local
# searches do not establish global stability. The derivative checks
# concern smooth branches away from phase disappearance.
