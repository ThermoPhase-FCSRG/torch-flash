# %% [markdown]
# # Scalar cubic equilibria and reuse across thermodynamic models
#
# How close are the PR76, PR78 and SRK implementations to ThermoPack for
# a stability decision and a TP flash? We use a factor of ten in the
# ratio of median call times as a descriptive target. We also measure
# the cost of derivatives, the effect of reusing thermodynamic properties,
# and strong and weak scaling for ternary PPR78 on CPU and GPU.
#
# This is numerical verification. The 96 comparisons use eight states for
# each combination of three equations of state and four mixtures.
# The binary contains methane and n-butane. The other mixtures contain
# the first three, five or eight straight-chain alkanes. In a methane-rich
# feed, methane accounts for 60% of the moles and the remaining species
# share the rest equally.
#
# The [scalar benchmark](../../scripts/benchmark_cubic_families.py) takes
# critical constants, acentric factors and binary interactions from
# ThermoPack 2.2.3 for each model. Both packages use quadratic attraction,
# linear covolume and no volume shift. The SRK interactions differ from
# the PR values. The largest acentric factor in the grid is below the PR78
# switch, so both PR models use the same alpha correlation. These
# cases exercise both code paths but cannot distinguish the high-acentric
# branch. A separate test uses methane, n-butane and 1-octanol for that branch.
#
# See [Soave (1972)](https://doi.org/10.1016/0009-2509%2872%2980096-4),
# Eqs. (4), (13), (15) and (21), and
# [Peng and Robinson (1976)](https://doi.org/10.1021/i160057a011),
# Eqs. (4) and (17) to (22). The [solver notes](../../docs/theory/two-phase-flash.md)
# describe the composition derivatives and the stability tests. The
# [performance guide](../../docs/performance.md) gives the run commands.

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display

import torch_flash as tf

directory = Path("notebooks/performance")
if not directory.is_dir():
    directory = Path(".") if Path("results").is_dir() else Path("performance")
data = directory / "results" / "cubic_families"


def read(name):
    return json.loads((data / f"{name}.json").read_text())


compiled = read("compiled")
plain = read("plain")
keys = ["family", "ncomponents", "T_K", "P_Pa", "feed"]
families = ["PR76", "PR78", "SRK"]
assert compiled["inputs"]["compiled"] and not plain["inputs"]["compiled"]
assert compiled["inputs"]["external_stability"] and compiled["inputs"]["gradients"]
assert len(compiled["checks"]) == len(plain["checks"]) == 96
assert compiled["inputs"]["mixtures"] == plain["inputs"]["mixtures"]
print("Scalar benchmark versions", compiled["versions"])
print(
    "Live calculation uses torch-flash",
    tf.__version__,
    "and PyTorch",
    torch.__version__,
)
states = pd.DataFrame(compiled["checks"])
assert not states.duplicated(keys).any()
display(states[keys[2:]].drop_duplicates().reset_index(drop=True))


# %% [markdown]
# ## Equilibrium and sensitivity checks
#
# A feasible trial with normalized tangent-plane distance (TPD) below
# $-10^{-8}$ establishes instability. The full minimum uses the feed,
# two Wilson starts and one component-rich start per species. The
# stationary-point tolerance is $10^{-9}$. At a split, the maximum
# absolute difference in log fugacities must be below $10^{-12}$.
# The multicomponent scalar solver also checks the projected TPD Hessian
# of each final phase. Positive curvature tests local stability only.
#
# The [reference wrapper](../../scripts/thermopack_stability.py) exposes
# the native Boolean test in a separate build of the revision containing
# the 2.2.3 wheel. This routine has its own starts and stopping criteria.
# It returns no minimum. The reference timings for both operations use
# this build. The wheel provides a second numerical check.

# %%
def validated(report, oracle_name):
    frame = pd.DataFrame(report["checks"]).set_index(keys).sort_index()
    assert frame.converged.all() and frame.tpd_converged.all()
    assert (frame.nphases == frame.thermopack_nphases).all()
    assert (frame.stable == (frame.nphases == 1)).all()
    assert (frame.stable == frame.decision).all()
    if "thermopack_stable" in frame:
        assert (frame.stable == frame.thermopack_stable).all()
    splits = frame.query("nphases == 2")
    assert splits.max_log_phi_abs_error.max() < 1e-12
    assert splits.max_log_fugacity_error.max() <= 1e-12
    assert frame.max_balance_error.max() <= 2e-13
    assert (
        splits.loc[
            splits.index.get_level_values("ncomponents") > 2, "minimum_phase_curvature"
        ]
        .gt(1e-10)
        .all()
    )
    for row in splits.itertuples():
        x, y, beta = np.array(row.x), np.array(row.y), row.beta_vapor
        assert 0 < beta < 1 and y[0] > x[0] and min(x.min(), y.min()) > 0
        np.testing.assert_allclose([x.sum(), y.sum()], 1.0, rtol=0, atol=2e-13)
        np.testing.assert_allclose((1 - beta) * x + beta * y, row.z, rtol=0, atol=2e-13)
    flags = frame.issues.map(bool)
    assert all(
        set(v) <= {"thermopack_fugacity", "split_difference"} for v in frame.issues
    )
    oracle = read(oracle_name)
    assert oracle["oracle_digits"] == 70
    high = pd.DataFrame(oracle["checks"]).set_index(keys).sort_index()
    assert high.index.equals(frame.index[flags])
    assert high.residual.max() < 1e-60 and high.max_abs_error.max() < 1e-12
    print(oracle_name, "maximum absolute error in composition or vapor fraction")
    display(high[["max_abs_error", "thermopack_max_abs_error"]])
    return frame


checked = validated(compiled, "oracle")
wheel = validated(plain, "oracle_wheel")
assert checked.index.equals(wheel.index)
for column in ("minimum_tpd", "beta_vapor"):
    np.testing.assert_allclose(
        checked[column], wheel[column], rtol=0, atol=1e-13, equal_nan=True
    )
print("Maximum log fugacity mismatch", checked.max_log_fugacity_error.max())
print("Maximum material balance error", checked.max_balance_error.max())

# %% [markdown]
# The reference build exceeded the $10^{-8}$ fugacity check in five
# eight-component cases. The wheel exceeded it in one SRK ternary case.
# The [70-digit check](../../scripts/verify_multicomponent.py) solves
# the material balance and fugacity equations on those branches using
# derivatives of residual Helmholtz energy. It resolves the discrepancies
# on the selected branches without establishing the global phase count.
# The symbols below show all two-phase solutions. Their horizontal
# positions are the eight rows of the state table above.

# %%
ink, teal, orange = "#16324F", "#007C79", "#B74921"
split = states.query("nphases == 2").copy()
split["case"] = split.index % 8
assert len(split) == 53
fig, axes = plt.subplots(
    3, 4, figsize=(11, 6), sharex=True, sharey=True, layout="constrained"
)
for i, family in enumerate(families):
    for j, count in enumerate((2, 3, 5, 8)):
        ax = axes[i, j]
        sample = split[(split.family == family) & (split.ncomponents == count)]
        ax.scatter(
            sample.case,
            sample.thermopack_beta_vapor,
            s=72,
            label="ThermoPack",
            facecolors="none",
            edgecolors=ink,
            linewidths=1.3,
        )
        ax.scatter(
            sample.case,
            sample.beta_vapor,
            marker="+",
            color=orange,
            s=36,
            label="torch-flash",
            linewidths=1.4,
        )
        ax.set(
            xlim=(-0.5, 7.5), ylim=(-0.065, 1.065), xticks=range(8), yticks=[0, 0.5, 1]
        )
        ax.grid(axis="y", alpha=0.2)
        if i == 0:
            ax.set_title(f"{count} components")
        if j == 0:
            ax.set_ylabel(family + r"   $\beta$")
        if i == 2:
            ax.set_xlabel("State index")
fig.legend(
    *axes[0, 0].get_legend_handles_labels(),
    ncols=2,
    loc="outside upper center",
    frameon=False,
)
plt.show()

# %% [markdown]
# For each split we differentiate the vapor fraction with respect to
# $T/(300\,\mathrm{K})$, $P/(1\,\mathrm{MPa})$ and each feed amount in mol.
# Each displacement is $10^{-5}$ in the scaled coordinates. The feed is
# renormalized after each displacement. The independent check uses
# centered differences and requires the same phase count on both sides.

# %%
derivatives = 0
for row in split.itertuples():
    dt, dp, dn = row.grad_beta
    ad = np.array([300 * dt, 1e6 * dp, *dn])
    np.testing.assert_allclose(ad, row.fd_beta_scaled, rtol=1e-6, atol=1e-8)
    derivatives += ad.size
assert derivatives == 347
print(derivatives, "partial derivatives verified across", len(split), "splits")
print("Maximum absolute discrepancy", split.max_scaled_gradient_difference.max())

# %% [markdown]
# This short replay uses the bundled ternary component set and synthetic
# interactions to exercise temperature-dependent attraction and a
# nonzero covolume interaction. The thermodynamic state differs from
# the external benchmark. Both differentiation modes use the implicit
# equilibrium equations.

# %%
components = tf.component_set(
    ("methane", "n_butane", "ethane"), dtype=torch.float64, device="cpu"
)
pairs = 1 - torch.eye(3, device="cpu", dtype=torch.float64)


def equilibrium(point):
    temperature, cross = point.unbind()
    model = tf.soave_redlich_kwong(
        components, kij_a=0.01 * pairs, kij_b=pairs, lij=cross * pairs
    )
    state = tf.ChemicalState(temperature, pairs.new_tensor(3e6), pairs.new_ones(3))
    minimum = tf.tangent_plane_stability(model, state, tolerance=1e-11)
    flash = tf.two_phase_flash(model, state, tolerance=1e-12, raise_on_failure=True)
    assert flash.stable and flash.nphases == 2 and flash.residual_norm <= 1e-12
    assert minimum.converged and not minimum.stable
    return torch.stack((minimum.minimum_tpd, flash.phase_fractions[1]))


point = pairs.new_tensor([270.0, 0.012])
jacobian = torch.func.jacrev(equilibrium)(point)
torch.testing.assert_close(
    jacobian, torch.func.jacfwd(equilibrium)(point), rtol=1e-10, atol=1e-11
)
display(
    pd.DataFrame(
        jacobian.numpy(),
        index=["Minimum TPD", "Vapor fraction"],
        columns=["d/dT (1/K)", "d/dl (common off-diagonal value)"],
    )
)


# %% [markdown]
# ## Elapsed time on one CPU core
#
# The scalar runs used Linux, a Xeon Silver 4216, float64, one pinned
# physical core and one thread each for PyTorch and BLAS. Each operation
# has a first call and one further warm-up. The compiled search used
# nine blocks of five calls. Each reference block contained 100 calls.
# Gradient recording and the reverse pass each used one call per block.
# The uncompiled run used seven blocks of two calls. Numba applies only
# to the multicomponent numerical search. The cache was populated before
# this run. A first call here includes loading cached code when needed.
#
# The ratio uses per-state medians. The reference denominator for a
# gradient-recording forward pass is a value-only TP flash. The time to
# propagate the vapor fraction gradient is additional. The TPD minimum
# and the reverse pass have no timings from the reference implementation.

# %%
def medians(report):
    table = pd.DataFrame(report["timings"])
    for row in table.itertuples():
        assert len(row.samples_us) == report["inputs"]["repeats"]
        np.testing.assert_allclose(np.median(row.samples_us), row.median_us, rtol=1e-14)
    return table.pivot(index=keys, columns=["library", "operation"], values="median_us")


timing = medians(compiled)
native = timing["torch-flash"]
external = timing["ThermoPack"]
ratios = pd.DataFrame(
    {
        "Decision": native["stability decision"] / external["stability decision"],
        "Flash": native["TP flash"] / external["TP flash"],
        "Flash recording AD": native["forward (grad)"] / external["TP flash"],
    }
)
assert ratios.shape == (96, 3) and np.isfinite(ratios).all().all()
display(ratios.groupby("family").median().round(2))
display(
    ratios.quantile([0.5, 0.95, 1.0]).T.assign(below_ten=(ratios < 10).sum()).round(2)
)
calls = pd.DataFrame(compiled["timings"])
calls = calls[calls.library == "torch-flash"]
first = calls[calls.ncomponents == 3].groupby("operation").first()
latency = native.quantile([0.25, 0.50, 0.75]).T
latency["First ternary call"] = first.first_us
print("Microseconds per call, quartiles across state medians and first ternary call")
display(latency.round(1))

# %%
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), layout="constrained")
for label, color, style in zip(
    ratios, (teal, ink, orange), ("-", "--", "-."), strict=True
):
    ordered = np.sort(ratios[label])
    axes[0].step(
        ordered,
        np.arange(1, len(ordered) + 1) / len(ordered),
        where="post",
        color=color,
        label=label,
        linestyle=style,
        linewidth=2,
    )
axes[0].axvline(10, color="0.4", linestyle=":")
axes[0].set(
    xlabel="Time ratio to ThermoPack",
    ylabel="Cumulative fraction of cases",
    ylim=(0, 1.04),
)
axes[0].legend(frameon=False, fontsize=9, loc="lower right")
without_jit = medians(plain)["torch-flash"]
for operation, color, marker in zip(
    ["stability decision", "TP flash", "TPD"],
    (teal, ink, orange),
    ("o", "s", "^"),
    strict=True,
):
    speed = (without_jit[operation] / native[operation]).groupby("ncomponents").median()
    axes[1].plot(speed.index, speed, marker=marker, color=color, label=operation)
axes[1].axhline(1, color="0.4", linestyle=":")
axes[1].set(
    xlabel="Components", ylabel="Median uncompiled / compiled time", xticks=[2, 3, 5, 8]
)
axes[1].legend(frameon=False, fontsize=9, loc="center right", bbox_to_anchor=(1, 0.23))
for ax in axes:
    ax.grid(axis="y", alpha=0.2)
plt.show()


# %% [markdown]
# ## Which operations benefited?
#
# The control is the source tree immediately before the generalization.
# It already included the PR78 specializations for binary and larger
# mixtures. PR76 and SRK still used the general tensor solver. We timed
# that implementation in three blocks of one call per operation. The
# earlier PR78 solver used the same nine-block protocol as the current
# compiled solver. Each process used one pinned physical core. The
# PR76 and SRK controls ran in 28 independent processes with disjoint
# cases. The reference and current solver timings in the preceding section
# were paired in one process. Background load and clock speed may vary
# between runs, especially for the slower controls.
# A ratio above one in the next tables means a shorter time in the new run.
#
# The checks apply to each operation separately. A flash must converge
# to the same phase count and match fractions and compositions to $10^{-8}$.
# The full stability search must converge and reproduce the minimum
# TPD to $10^{-8}$. The Boolean decision must agree. The last table flags
# rejected or missing comparisons. A false entry means no rejection.
# The controls and unfiltered observations remain in the data files.

# %%
def compare_control(report):
    old = pd.DataFrame(report["checks"]).set_index(keys).sort_index()
    new = checked.loc[old.index]
    before = medians(report)["torch-flash"].reindex(old.index)
    current = native.loc[old.index, before.columns]
    valid = old.converged & (old.nphases == new.nphases)
    valid &= old.max_balance_error <= 2e-13
    valid &= old.max_log_fugacity_error.fillna(0) <= 1e-8
    for field in ("x", "y", "beta_vapor"):
        for index in old.index[valid & (old.nphases == 2)]:
            if not np.allclose(
                old.at[index, field], new.at[index, field], rtol=0, atol=1e-8
            ):
                valid.at[index] = False
    usable = pd.DataFrame({name: valid for name in before})
    usable["TPD"] = (
        old.tpd_converged
        & (old.stable == new.stable)
        & ((old.minimum_tpd - new.minimum_tpd).abs() <= 1e-8)
    )
    usable["stability decision"] = old.decision == new.decision
    ratios = (before / current).where(usable)
    return ratios, current.notna() & (~usable | before.isna())


controls = [compare_control(read(name)) for name in ("baseline", "pr78_before")]
speedups = pd.concat([item[0] for item in controls])
rejected = pd.concat([item[1] for item in controls])
assert speedups.index.is_unique and len(speedups) == len(checked)
print("Accepted timings by model and operation")
display(speedups.groupby("family").count())
print("Median previous / current time")
display(speedups.groupby("family").median().round(2).fillna(""))
if rejected.any().any():
    display(rejected[rejected.any(axis=1)])


# %% [markdown]
# The previous solver reached its 40-iteration TPD limit in six
# methane-rich cases, three per family for PR76 and SRK. Its decision
# routine raised a convergence error in the same cases. Those controls
# contribute only to the flash comparison. No gradient timings were
# requested from the PR76 and SRK controls, hence the empty entries.
# All current TPD searches and decisions succeeded.
#
# ## Homogeneous properties and batch calculations
#
# A shared density root supplies the volume and fugacity coefficients
# used to differentiate residual Gibbs energy. Thermal properties use
# one joint Jacobian for enthalpy and volume. In a batch of cubic states
# the phase iterations reuse pure parameters at fixed temperature.
# Predictive PR78 also reuses the unlike attractions.
#
# The [reuse benchmark](../../scripts/benchmark_reuse.py) evaluates one
# homogeneous state per model. It uses a Poling ideal-gas reference,
# except for the CPA example, which uses synthetic constant heat
# capacities of 35 and 45 J/(mol K) for water and methanol. The CPA
# comparison tests computational cost with the same reference on both
# runs. Each mixture-enthalpy call evaluates either one or 64 compositions.
#
# Each batch follows a linear ramp from 260 K and 2.75 MPa to 280 K and
# 3.2 MPa. PR78 uses equimolar methane and n-butane. SRK and PPR78 use
# methane, ethane and n-butane with mole fractions (0.45, 0.20, 0.35).
# The split calculation assumes a two-phase state. The batch stability
# test is timed separately. The benchmark compares every returned field
# with the prior version before saving the report. It synchronizes GPU
# calls and measures peak live tensor storage separately from wall time.

# %%
def reuse_table(device, series="reuse"):
    frames = []
    index = ["family", "operation", "states"]
    for version in ("before", "after"):
        report = read(f"{series}_{device}_{version}")
        cfg = report["config"]
        assert cfg["dtype"] == "float64" and cfg["threads"] == 1
        assert cfg["repeats"] == 7 and cfg["warmups_after_first"] == 2
        if version == "after":
            assert cfg["checked"]
            print(series, device, cfg["python"], cfg["torch"], cfg["gpu"])
            for row in report["rows"]:
                checks = row["checks"]
                assert checks["max_error_over_tolerance"] <= 1
                if row["section"] == "batch":
                    assert checks["max_error_over_tolerance"] == 0
                    assert checks.get("max_tpd", -1) < -1e-8
                    assert checks.get("max_balance", 0) < 1e-12
                    assert checks.get("max_log_fugacity", 0) <= 1e-8
        frame = pd.DataFrame(report["rows"]).set_index(index)
        frame["ms"] = frame.samples_ms.map(np.median)
        frames.append(frame)
    old, new = frames
    assert old.index.equals(new.index)
    return pd.DataFrame(
        {
            "previous ms": old.ms,
            "first ms": new.first_ms,
            "median ms": new.ms,
            "speedup": old.ms / new.ms,
            "previous MiB": old.peak_bytes / 2**20,
            "peak MiB": new.peak_bytes / 2**20,
        }
    )


cpu, gpu = reuse_table("cpu"), reuse_table("cuda")
display(cpu.drop(columns=["previous MiB", "peak MiB"]).round(3))
display(gpu.round(3))

# %% [markdown]
# We repeated the comparison in separate processes. The second CPU
# measurement of the new implementation overlapped the parallel control
# runs. The two speedups indicate sensitivity to machine load and are
# not confidence limits. Each pair compares the same numerical outputs.

# %%
for device, first_run in (("cpu", cpu), ("cuda", gpu)):
    second_run = reuse_table(device, "pair")
    paired = pd.concat([first_run.speedup, second_run.speedup], axis=1)
    paired.columns = ["First run", "Repeat"]
    print(device.upper(), "previous / current time")
    display(paired.round(2))

# %% [markdown]
# ## Strong and weak scaling of predictive PR78
#
# We use the same ternary ramp in the
# [scaling benchmark](../../scripts/benchmark_scaling.py). Strong scaling
# holds the work fixed at 4,096 states on CPU or 16,384 on GPU. We report
# $S_p=t_1/t_p$ at the same batch size. Weak scaling fixes 512 states per
# CPU thread or 8,192 per GPU and reports $E_p=t_1(N)/t_p(pN)$. A value of
# one means the elapsed time stayed constant as the batch grew.
#
# One CPU process uses one to eight PyTorch threads. Each RTX A5000
# (24 GiB) uses a separate process with one CPU thread. Timings start with
# inputs on the device. For two GPUs the interval runs from the earliest
# start to the latest synchronized finish. The timing excludes process
# creation and transfers. Each run records the first call and seven timed
# calls after two additional warm-ups. Peak tensor allocations on one resource
# exclude allocator reserves and process memory.

# %%
parallel = []
for device, counts in (("cpu", [1, 2, 4, 8]), ("gpu", [1, 2])):
    for p in counts:
        report = read(f"parallel/{device}{p}")
        cfg = report["config"]
        assert cfg["predictive"] and cfg["full"] and cfg["repeats"] == 7
        assert (cfg["gpus"] or cfg["threads"]) == p
        for row in report["rows"]:
            error = row["errors"]
            if row["operation"] == "stability":
                assert error["max_tpd"] < -1e-8 and error["residual"] <= 1e-7
            else:
                assert error["balance"] < 1e-12 and error["log_fugacity"] <= 1e-8
            parallel.append(
                dict(device=device, p=p, **row, ms=np.median(row["samples_ms"]))
            )
runs = pd.DataFrame(parallel)
groups = ["device", "operation"]
scaling = {}
for kind in ["strong", "weak"]:
    tab = runs.loc[runs[kind]].sort_values([*groups, "p"]).copy()
    workload = tab.states if kind == "strong" else tab.states / tab.p
    assert workload.groupby([tab.device, tab.operation]).nunique().eq(1).all()
    tab["ratio"] = tab.groupby(groups).ms.transform("first") / tab.ms
    scaling[kind] = tab.set_index([*groups, "p"])[["states", "first_ms", "ms", "ratio"]]
display(pd.concat(scaling, axis=1).round(3))

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
for ax, device in zip(axes, ["cpu", "gpu"], strict=True):
    one = runs[(runs.device == device) & (runs.p == 1)]
    for name, color, marker in [("stability", teal, "o"), ("known split", ink, "s")]:
        curve = one[one.operation == name].sort_values("states")
        ax.loglog(
            curve.states,
            curve.peak_bytes / 2**20,
            marker=marker,
            color=color,
            label=name,
        )
    ax.set(
        title=device.upper(), ylabel="Peak live tensor storage (MiB)", xlabel="States"
    )
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
plt.show()

# %% [markdown]
# ## Interpretation
#
# With Numba enabled, all 96 value-only comparisons met the factor-of-ten
# target. The median time ratios to ThermoPack were 3.22 for the decision
# and 4.09 for the flash. Recording derivatives raised the median flash
# ratio to 7.52 and 25 cases exceeded ten. The reverse pass cost a further
# 4.38 ms at the median across 53 splits. The default NumPy path for three
# or more components did not meet the target at the median.
#
# The median ratio of earlier to current flash times was 212 for PR76
# and 240 for SRK. These comparisons include replacing an iterative
# tensor implementation with a compiled scalar search. The differences
# in machine load limit the precision of these ratios.
#
# Compared with the earlier PR78 implementation, the median time for
# a Boolean decision fell by 26%. The median new-to-previous flash time ratio
# was 1.08 with the generalization and local curvature checks.
# The comparison does not isolate the cost of any one change.
#
# Speedups for thermal properties ranged from 1.86 to 3.70 across both runs.
# For PPR78 the stability and split batches were faster on both devices.
# The state derivative calls took longer in the repeat under heavier load.
# Several short CPU batch calls were faster in only one run.
#
# At fixed work, eight CPU threads gave a speedup of 1.80 for PPR78
# stability and 0.90 for the known split. Weak efficiencies were 0.35 and
# 0.40. For 16,384 states two GPUs were slower than one on both tasks.
# The two-GPU weak efficiencies were 0.65 and 0.66. These results concern
# device-resident inputs at the measured batch sizes.
#
# For a fixed component count and iteration budget, the batch algorithms
# store a bounded set of tensors per state. Live storage grows approximately
# linearly with batch size over the larger measured batches. With $n$
# components, dense pair matrices use $O(n^2)$ storage per scalar solve.
# The full TPD search tries $n+3$ starts, each with $O(n^2)$ products and
# up to $O(n^3)$ work per dense Newton step. The implicit linear solve
# has order $4n+8$ for multicomponent states. Its cost depends on the
# requested sensitivities. These operation counts do not predict the
# crossover between CPU and GPU execution.
