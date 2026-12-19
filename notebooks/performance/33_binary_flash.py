# %% [markdown]
# # Scalar stability and TP flash for methane and n-butane
#
# How long does a differentiable binary PR78 flash take relative to
# ThermoPack on one CPU core? We compare elapsed times at four pressures,
# then vary temperature, pressure and feed composition over 750 states.
# We use a factor of ten as
# a descriptive target for the ratio of median forward times at each state.
# The reverse pass and the standalone stability calculation have separate
# timings. Neither has a matching external benchmark in this study.
#
# The [measurement script](../../scripts/benchmark_scalar_flash.py) uses
# float64 on a single core of a Xeon Silver 4216, with one PyTorch thread.
# Both packages use the same gas constant, pure-component parameters,
# untranslated PR78 equation of state and quadratic mixing rule with
# $k_{12}=0.0133$ and $\ell_{12}=0$. We use each package's stopping tests
# and examine residuals independently. See the
# [performance guide](../../docs/performance.md) for reproduction commands.

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display
from thermopack.cubic import PengRobinson78

import torch_flash as tf

directory = Path("notebooks/performance")
if not directory.is_dir():
    directory = Path(".") if Path("results").is_dir() else Path("performance")
data = directory / "results" / "binary_pr78"


def read_report(name):
    return json.loads((data / f"{name}.json").read_text())


scalar = read_report("scalar")
general = read_report("tensor")
verification = read_report("verification")
case = scalar["inputs"]
for report in (general, verification):
    for field in (
        "model",
        "components",
        "Tc_K",
        "Pc_Pa",
        "acentric_factor",
        "k12",
        "l12",
        "dtype",
    ):
        assert report["inputs"][field] == case[field]
print(scalar["versions"])
display(
    pd.DataFrame(
        {k: case[k] for k in ("components", "Tc_K", "Pc_Pa", "acentric_factor")}
    )
)

# %% [markdown]
# ## What happens near the bubble point?
#
# We first solve the equimolar case at 270 K. A negative minimum
# tangent-plane distance (TPD) below the numerical threshold establishes
# instability. The public stability calculation searches from the feed,
# two Wilson estimates and two component-rich compositions. The flash can
# proceed directly to a split if it finds a sufficiently negative trial.
# An inconclusive trial triggers the full search. A local search alone
# cannot certify global stability.
#
# The pure-component and interaction parameters come from ThermoPack 2.2.3.
# Both acentric factors use the low-acentric branch in
# [Peng and Robinson (1976)](https://doi.org/10.1021/i160057a011), Eqs. (4)
# and (17) to (22). The TPD and fugacity conditions follow Michelsen (1982),
# [Part I](https://doi.org/10.1016/0378-3812%2882%2985001-2), Eqs. (11) to (13),
# and [Part II](https://doi.org/10.1016/0378-3812%2882%2985002-4), Eq. (5).
# The flash requires a maximum absolute log-fugacity mismatch of at most
# $10^{-12}$ on the binary path. The TPD slope tolerance is $10^{-9}$ and
# the default instability threshold is $-10^{-8}$.
#
# The [binary solver](../../docs/theory/two-phase-flash.md) works with the
# two independent methane mole fractions $x_1$ and $y_1$. At a split, it
# solves both fugacity equalities and recovers $\beta=(z_1-x_1)/(y_1-x_1)$.
# The homogeneous state at 14 MPa has one phase with unit fraction. We
# compare its molar volume and leave the two-phase vapor fraction undefined.

# %%
cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1)
t = cfg.tensor
components = tf.ComponentSet(
    tuple(case["components"]),
    t(case["Tc_K"]),
    t(case["Pc_Pa"]),
    t(case["acentric_factor"]),
    t(case["molar_mass_kg_mol"]),
)
model = tf.peng_robinson_1978(
    components, kij=t([[0.0, case["k12"]], [case["k12"], 0.0]]), trainable=True
)
reference = PengRobinson78("C1,NC4", mixing="vdW", volume_shift=False)
assert reference.get_kij(1, 2) == case["k12"]
checks = pd.DataFrame(scalar["checks"])
baseline = pd.DataFrame(general["checks"])
np.testing.assert_array_equal(checks.P_Pa, baseline.P_Pa)
np.testing.assert_allclose(checks.minimum_tpd, baseline.minimum_tpd, atol=2e-13, rtol=0)
np.testing.assert_allclose(
    checks.trial_composition.tolist(),
    baseline.trial_composition.tolist(),
    atol=2e-10,
    rtol=0,
)
assert checks.converged.all() and checks.tpd_converged.all()
assert (checks.solver == "binary-pr78").all() and (baseline.solver == "tensor").all()
assert (checks.stable == (checks.nphases == 1)).all()

reference_beta = []
for row in checks.itertuples():
    state = tf.ChemicalState(t(case["T_K"]), t(row.P_Pa), t(case["z"]))
    with torch.no_grad():
        stability = tf.tangent_plane_stability(model, state)
        flash = tf.two_phase_flash(
            model, state, check_stability=True, raise_on_failure=True
        )
    other = reference.two_phase_tpflash(case["T_K"], row.P_Pa, case["z"])
    assert flash.nphases == row.nphases and stability.stable == row.stable
    np.testing.assert_allclose(
        stability.minimum_tpd.item(), row.minimum_tpd, atol=2e-13, rtol=0
    )
    if flash.nphases == 2:
        assert other.phase == reference.TWOPH
        reference_beta.append(other.betaV)
        np.testing.assert_allclose(
            flash.phase_fractions[1].item(), other.betaV, atol=1e-8, rtol=0
        )
        np.testing.assert_allclose(
            [phase.composition.tolist() for phase in flash.phases],
            [other.x, other.y],
            atol=1e-8,
            rtol=0,
        )
    else:
        assert other.phase in (reference.SINGLEPH, reference.LIQPH)
        volume = reference.specific_volume(
            case["T_K"], row.P_Pa, case["z"], reference.LIQPH
        )[0]
        np.testing.assert_allclose(
            flash.phases[0].molar_volume.item(), volume, atol=0, rtol=1e-12
        )
assert checks.residual_norm.max() <= 1e-12
assert checks.max_balance_error.max() < 2e-15
assert checks.max_log_fugacity_error.max() < 1e-12
assert all(
    abs(x[0] - y[0]) > 1e-6 for x, y in zip(checks.x[:3], checks.y[:3], strict=True)
)
display(
    checks[["P_Pa", "minimum_tpd", "stable", "nphases", "beta_vapor", "residual_norm"]]
)

# %%
blue, orange, green = "#135F8A", "#BC5015", "#137969"
labels = [f"{p:g}" for p in checks.P_Pa / 1e6]
split = checks[checks.nphases == 2]
fig, (left, right) = plt.subplots(1, 2, figsize=(9.4, 3.5), layout="constrained")
left.scatter(labels, checks.minimum_tpd, s=42, color=blue)
left.axhline(0, lw=0.9, color="0.45")
left.set_yscale("symlog", linthresh=1e-5)
left.set(ylabel="Minimum dimensionless TPD", title="Stability search")
right.scatter(
    labels[:3],
    reference_beta,
    s=112,
    facecolor="none",
    edgecolor=orange,
    linewidth=1.7,
    label="ThermoPack",
)
right.scatter(labels[:3], split.beta_vapor, color=blue, s=25, label="torch-flash")
right.set(yscale="log", ylabel="Vapor mole fraction", title="Two-phase states")
right.legend(frameon=False)
for ax in (left, right):
    ax.set_xlabel("Pressure (MPa, discrete states)")
    ax.margins(x=0.16, y=0.15)
    ax.grid(axis="y", alpha=0.2)
plt.show()

# %% [markdown]
# ## Vapor fraction derivatives
#
# The solver implicitly differentiates the equations on the selected branch.
# Temperature, pressure, the two unnormalized feed amounts and the symmetric
# interaction parameter are independent inputs. Both off-diagonal entries
# change when $k_{12}$ changes. We compare 15 derivatives of $\beta$ with
# centered differences on the same branch, with a flash tolerance of
# $10^{-12}$. The steps are 0.001 K, 25 Pa and $10^{-5}$ for each remaining
# input. These derivatives apply away from phase changes and root coalescence.

# %%
temperature = t(case["T_K"]).requires_grad_()
state = tf.ChemicalState(temperature, t(3e6), t(case["z"]))
answer = tf.two_phase_flash(model, state, check_stability=True, raise_on_failure=True)
beta = answer.phase_fractions[1]
d_beta_d_temperature, dk = torch.autograd.grad(
    beta, (temperature, model.mixing.raw_kij)
)
np.testing.assert_allclose(
    [d_beta_d_temperature.item(), (dk[0, 1] + dk[1, 0]).item()],
    np.array(split.grad_beta.iloc[0])[[0, 4]],
    rtol=1e-10,
    atol=0,
)
gradients = np.stack(split.grad_beta)
finite = np.stack(split.fd_beta)
np.testing.assert_allclose(gradients, finite, rtol=1e-7, atol=0)
display(pd.DataFrame(gradients, columns=case["gradient_order"], index=split.P_Pa))
print(
    f"Maximum relative error vs. centered differences = {abs(gradients / finite - 1).max():.3g}"
)


# %% [markdown]
# ## Latency at four pressures
#
# AD denotes automatic differentiation. The table gives the first call
# at each pressure and the warmed median and quartiles, in microseconds.
# Only the first invocation
# of a given operation in a process can include its one-time startup cost.
# We exclude model and state construction, check each solution outside
# the timer and discard one additional warmup.
#
# The specialized run has 21 samples. For flash and standalone TPD, each
# sample averages 100 serial calls. In the control run the script disables
# the two binary dispatch decisions on the same revision and times seven
# single calls per operation. ThermoPack uses 100 calls per sample in both
# runs. We use the ThermoPack samples from the specialized run for the
# ratios. Both gradient timings use one call per sample. Each reverse
# pass uses a fresh graph and differentiates the vapor fraction alone.

# %%
def time_table(report):
    table = pd.DataFrame(report["timings"])
    for row in table.itertuples():
        assert len(row.samples_us) == report["inputs"]["repeats"]
        np.testing.assert_allclose(
            np.percentile(row.samples_us, [25, 50, 75]),
            [row.q25_us, row.median_us, row.q75_us],
            rtol=1e-13,
        )
    table["MPa"] = table.P_Pa / 1e6
    return table.set_index(["library", "operation", "MPa"]).sort_index()


times, control = time_table(scalar), time_table(general)
cols = ["first_us", "q25_us", "median_us", "q75_us"]
display(times[cols].round(2))
comparison = times.loc["torch-flash", cols].copy()
comparison["general_first_us"] = control.loc["torch-flash", "first_us"]
comparison["general_median_us"] = control.loc["torch-flash", "median_us"]
comparison["speedup"] = comparison.general_median_us / comparison.median_us
display(
    comparison[["general_first_us", "general_median_us", "median_us", "speedup"]].round(
        2
    )
)

# %%
plain = times.loc[("torch-flash", "TP flash"), :]
tracked = times.loc[("torch-flash", "forward (grad)"), :]
external = times.loc[("ThermoPack", "TP flash"), :]
ratios = pd.DataFrame(
    {
        "Forward / ThermoPack": plain.median_us / external.median_us,
        "Forward with AD / ThermoPack": tracked.median_us / external.median_us,
    }
)
display(ratios.round(2))
fig, ax = plt.subplots(figsize=(9, 3.7), layout="constrained")
positions = np.arange(len(labels))
for offset, rows, color, label in [
    (-0.22, external, orange, "ThermoPack"),
    (0, plain, blue, "torch-flash"),
    (0.22, tracked, green, "torch-flash with AD"),
]:
    errors = [rows.median_us - rows.q25_us, rows.q75_us - rows.median_us]
    ax.errorbar(
        positions + offset,
        rows.median_us,
        yerr=errors,
        fmt="o",
        color=color,
        capsize=5,
        label=label,
    )
ax.set_xticks(positions, labels)
ax.set(
    xlabel="Pressure (MPa, discrete states)",
    ylabel="Time per flash (µs)",
    ylim=(0, None),
)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3, frameon=False)
ax.grid(axis="y", alpha=0.2)
plt.show()

# %% [markdown]
# The error bars span the interquartile range. The standalone TPD timing
# includes all five starts. It cannot be added to the flash timing, which
# already includes a stability decision. The general solver repeatedly
# differentiates the TPD objective during minimization. The binary
# solver reduces that search to one composition coordinate. The first reverse
# pass remains expensive even when the forward solve is short.

# %% [markdown]
# ## Phase counts and independent checks
#
# The [grid verification](../../scripts/verify_binary_pr_flash.py) uses the
# Cartesian product of ten temperatures, fifteen pressures and five methane
# mole fractions. The comparisons test the numerical implementation of the
# specified model. They do not measure its agreement with experiments.
# We check phase count separately from the physical phase labels assigned
# by the volume-to-covolume ratio.

# %%
summary = verification["summary"]
grid = verification["grid"]
for coordinate, values in grid.items():
    print(coordinate, np.array(values))
states = pd.DataFrame(verification["timings"])
assert (
    len(states)
    == summary["states"]
    == np.prod([len(values) for values in grid.values()])
)
assert not states.duplicated(["T_K", "P_Pa", "z1"]).any()
assert summary["phase_matches"] == summary["stability_matches"] == len(states)
assert (states.solver == "binary-pr78").sum() == summary["fast_path"]
assert summary["max_log_fugacity_error"] < 1e-12
assert summary["max_balance_error"] < 2e-15
print(f"{summary['single_phase']} homogeneous states and {summary['two_phase']} splits")
print(f"{summary['same_phase_labels']} splits have two identical physical phase labels")
print(f"Maximum log-fugacity mismatch = {summary['max_log_fugacity_error']:.3g}")
print(f"Maximum absolute material imbalance = {summary['max_balance_error']:.3g}")
discrepancies = pd.DataFrame(verification["discrepancies"])
assert len(discrepancies) == summary["differences_over_1e_8"]
coordinates = ["T_K", "P_Pa", "z1"]
errors = ["max_log_fugacity_error", "thermopack_max_log_fugacity_error"]
display(discrepancies[[*coordinates, "max_abs_difference", *errors]])

# %% [markdown]
# Each row above has an absolute difference greater than $10^{-8}$ in
# $x_1$, $y_1$ or $\beta$. The threshold flags a discrepancy for inspection.
# For the three largest differences, we solved four equations with 70
# decimal digits of working precision. Both phases must satisfy the given
# pressure, and the chemical potential of each component must agree across
# phases. The independent calculation differentiates residual Helmholtz
# energy with respect to mole numbers at fixed temperature and volume.
# It starts from the torch-flash compositions and compressibility factors,
# so it checks those branches only. The first two error columns below
# report the largest absolute difference from this solution across the
# three fractions. The last column is the maximum absolute dimensionless
# residual of the high-precision calculation.

# %%
oracle = pd.DataFrame(verification["oracle"])
np.testing.assert_array_equal(oracle[coordinates], discrepancies[coordinates].iloc[:3])
assert oracle.residual.max() < 1e-55
assert oracle.max_abs_error.max() < 1e-12
display(oracle[[*coordinates, "max_abs_error", "thermopack_max_abs_error", "residual"]])

# %% [markdown]
# ## How often does the forward time exceed ten times the reference?
#
# At each state we use seven single calls per operation after the verification
# calls. Autograd is disabled. The two packages alternate the order of
# execution. The standalone TPD search follows each pair. We divide the
# median torch-flash time by the median ThermoPack time at each state.
# The graph gives each state equal weight. Individual calls can cross the
# threshold even when the ratio of medians stays below it.

# %%
native_us, reference_us, tpd_us = (
    np.stack(states[column]) for column in ("native_us", "thermopack_us", "tpd_us")
)
for samples in (native_us, reference_us, tpd_us):
    assert samples.shape == (len(states), 7) and (samples > 0).all()
states["ratio"] = np.median(native_us, axis=1) / np.median(reference_us, axis=1)
states["tpd_median_us"] = np.median(tpd_us, axis=1)
individual = native_us / reference_us
print(
    f"Individual pairs with a ratio above 10 = {(individual > 10).sum()} of {individual.size}"
)
print(f"States with a ratio above 10 = {(states.ratio > 10).sum()} of {len(states)}")
print(
    f"Ratio across states, median / 95th percentile / maximum = "
    f"{np.percentile(states.ratio, [50, 95, 100]).round(3)}"
)
display(
    states.groupby("nphases")[["ratio", "tpd_median_us"]]
    .agg(["min", "median", "max"])
    .round(3)
)
fig, ax = plt.subplots(figsize=(8.5, 3.6), layout="constrained")
for count, color, label in [(1, blue, "One phase"), (2, orange, "Two phases")]:
    values = np.sort(states.loc[states.nphases == count, "ratio"])
    ax.step(
        values,
        100 * np.arange(1, len(values) + 1) / len(values),
        where="post",
        color=color,
        linewidth=2,
        label=f"{label} (n = {len(values)})",
    )
ax.axvline(10, color="0.35", linestyle="--", linewidth=1.1, label="Target ratio of 10")
ax.set(
    xlabel="Median flash time ratio (torch-flash / ThermoPack)",
    ylabel="Cumulative share of states (%)",
    ylim=(0, 103),
)
ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(0.88, 0.03))
ax.grid(axis="y", alpha=0.2)
plt.show()

# %% [markdown]
# ## Interpretation
#
# In the saved run, the median of the 750 time ratios was 5.32, the 95th
# percentile was 7.74 and the largest ratio was 9.96. The maximum lies
# close to the target. Of 5,250 individual pairs, 202 exceeded 10.
# Timing variation matters, and this grid does not represent a production
# workload. At the four equimolar states, recording the gradient graph
# raised the forward ratios to 6.26 to 9.08. A warmed reverse pass took
# 4.02 to 4.21 ms. The first took 406 ms.
#
# The phase counts agreed at all 750 states. In 16 of the 208 splits the
# volume-to-covolume criterion assigned the same label to both phases
# despite distinct compositions and volumes. Eight splits exceeded the
# discrepancy threshold. Across the three rechecked splits, maximum
# absolute deviations from the high-precision solution were
# $1.37\times10^{-15}$ for torch-flash and $1.13\times10^{-7}$ for
# ThermoPack. These results apply to the specified binary model, hardware
# and inputs. They do not establish global stability or comparable latency
# for other mixtures, equations of state or devices.
