# %% [markdown]
# # Scalar latency for properties, derivatives and phase equilibrium
#
# How close does one float64 CPU call come to a matched reference? We use a
# factor of ten in warmed median latency as the decision threshold. This
# is numerical verification and a timing study. No experimental data enter
# the comparison.
#
# The saved flash timings predate the scalar binary PR78 solver. See
# [study 33](33_binary_flash.ipynb) for its timing and accuracy checks.
#
# We compare two revisions of torch-flash against the same Python entry
# points in ThermoPack and chemicals. The baseline is Git revision
# `a65b099`. The [measurement script](../../scripts/benchmark_thermopack.py)
# writes the individual samples used here. The [performance guide](../../docs/performance.md)
# gives the commands to repeat the experiment. Running this notebook alone
# analyzes the saved measurements and repeats selected numerical checks.

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display
from thermopack.cubic import PengRobinson78

from torch_flash import (
    ChemicalState,
    ComponentSet,
    configure,
    peng_robinson_1978,
    two_phase_flash,
)

directory = Path("notebooks/performance")
if not directory.is_dir():
    directory = Path(".") if Path("results").is_dir() else Path("performance")
data = directory / "results"
before = json.loads((data / "base_scalar.json").read_text())
after = json.loads((data / "new_scalar.json").read_text())
assert before["versions"] == after["versions"] and before["inputs"] == after["inputs"]
case = after["inputs"]
print("Measurement versions", after["versions"])
print("Scalar measurements used CPython 3.13.14 on Linux.")
print(
    "Two Xeon Silver 4216 CPUs, one pinned physical core, one PyTorch thread, float64"
)
print("Compiler: GCC 10.5, TorchInductor, fresh cache directory for the compiled run")
print("Analysis versions", pd.__version__, np.__version__, torch.__version__)

# %% [markdown]
# ## Match the equations and the states
#
# Both libraries use untranslated Peng–Robinson with the 1978 alpha option
# and quadratic mixing. The two acentric factors lie below the high-acentric
# branch. [Peng and Robinson (1976)](https://doi.org/10.1021/i160057a011),
# Eqs. (4), (17)–(22), give the pressure, low-acentric alpha function,
# fugacity and mixing rules. The script reads the pure-component parameters
# and interaction coefficients from ThermoPack and checks the gas constant,
# covolumes and critical attraction constants before timing.
#
# At 270 K, the equimolar methane/n-butane mixture has a specified molar
# volume of 0.001 m³/mol for pressure and its two partial derivatives. The
# liquid-root volume, homogeneous properties and derivatives instead use
# 3 MPa. The prescribed volume need not solve the latter pressure equation.
# The three TP flashes use the same feed. Their vapor fractions span three
# orders of magnitude.

# %%
display(
    pd.DataFrame(
        {
            "Component": case["components"],
            "Tc (K)": case["Tc_K"],
            "Pc (Pa)": case["Pc_Pa"],
            "Acentric factor": case["acentric_factor"],
            "Molar mass (kg/mol)": case["molar_mass_kg_mol"],
        }
    )
)
print(f"k12 = {case['k12']}, l12 = {case['l12']}")
cfg = configure(device="cpu", dtype=torch.float64, num_threads=1)
components = ComponentSet(
    tuple(case["components"]),
    cfg.tensor(case["Tc_K"]),
    cfg.tensor(case["Pc_Pa"]),
    cfg.tensor(case["acentric_factor"]),
    cfg.tensor(case["molar_mass_kg_mol"]),
)
k12 = case["k12"]
model = peng_robinson_1978(components, kij=cfg.tensor([[0.0, k12], [k12, 0.0]]))
state = ChemicalState(
    cfg.tensor(case["T_K"]), cfg.tensor(case["P_Pa"]), cfg.tensor(case["z"])
)
split = two_phase_flash(model, state, check_stability=True, raise_on_failure=True)
assert split.converged and split.phase_kinds == ("liquid", "vapor")
np.testing.assert_allclose(
    float(split.phase_fractions[1]),
    after["checks"]["flashes"][0]["beta_vapor"],
    atol=1e-8,
    rtol=0,
)
print(f"Vapor fraction at 3 MPa: {float(split.phase_fractions[1]):.9f}")

# %% [markdown]
# ## Check the solutions before comparing latency
#
# Each package must produce positive, normalized phases, enrich methane
# in the vapor, close the material balance within 2 × 10⁻¹³, and satisfy
# $\max_i |\ln(f_i^L/f_i^V)|\leq10^{-8}$. We compare phase compositions
# and fractions at absolute tolerance 10⁻⁸. These common acceptance checks
# allow different internal algorithms and stopping rules.

# %%
for run in (before, after):
    checks = run["checks"]
    assert checks["max_property_rel_error"] <= 1e-12
    assert checks["fixed_K_max_abs_error"] <= 2e-14
    for result in checks["flashes"]:
        assert (
            max(result["max_fraction_abs_error"], result["max_composition_abs_error"])
            <= 1e-8
        )
        assert (
            max(result["max_balance_error"], result["thermopack_max_balance_error"])
            <= 2e-13
        )
        assert (
            max(
                result["max_log_fugacity_error"],
                result["thermopack_max_log_fugacity_error"],
            )
            <= 1e-8
        )

assert after["checks"]["compiled_max_rel_error"] <= 1e-12
for key in ("Cp_J_mol_K", "Cv_J_mol_K", "dG_dP_m3_mol"):
    np.testing.assert_allclose(
        after["checks"][key], before["checks"][key], rtol=1e-11, atol=0
    )
for old, new in zip(
    before["checks"]["homogeneous"], after["checks"]["homogeneous"], strict=True
):
    for key in ("log_phi", "volume"):
        np.testing.assert_allclose(old[key], new[key], rtol=1e-10, atol=1e-12)
    assert new["pressure_relative_error"] < 1e-9

flash = pd.DataFrame(after["checks"]["flashes"])
display(
    pd.DataFrame(
        {
            "P (MPa)": flash.P_Pa / 1e6,
            "Vapor fraction": flash.beta_vapor,
            "x methane": flash.x.str[0],
            "y methane": flash.y.str[0],
            "Max |Δ fraction|": flash.max_fraction_abs_error,
            "Max |Δ composition|": flash.max_composition_abs_error,
            "Max |Δ ln f|": flash.max_log_fugacity_error,
            "Iterations": flash.iterations,
        }
    )
    .style.format(precision=8, subset=["Vapor fraction", "x methane", "y methane"])
    .format(
        "{:.2e}", subset=["Max |Δ fraction|", "Max |Δ composition|", "Max |Δ ln f|"]
    )
)
print(
    f"Maximum relative error against ThermoPack for pressure, both derivatives and volume: "
    f"{after['checks']['max_property_rel_error']:.2e} eager, "
    f"{after['checks']['compiled_max_rel_error']:.2e} compiled."
)

# %%
# Recompute the reference fractions independently of the archived timings.
thermopack = PengRobinson78("C1,NC4", mixing="vdW", volume_shift=False)
reference_beta = []
for pressure in flash.P_Pa:
    other = thermopack.two_phase_tpflash(case["T_K"], pressure, np.asarray(case["z"]))
    assert other.phase == thermopack.TWOPH
    reference_beta.append(other.betaV)
np.testing.assert_allclose(reference_beta, flash.beta_vapor, atol=1e-8, rtol=0)
fig, ax = plt.subplots(figsize=(7.4, 3.1), layout="constrained")
ax.scatter(
    flash.index,
    reference_beta,
    s=112,
    facecolors="none",
    edgecolors="#bc4b18",
    linewidths=2,
    label="ThermoPack",
)
ax.scatter(flash.index, flash.beta_vapor, s=17, color="#135580", label="torch-flash")
ax.set_xticks(flash.index, [f"{p / 1e6:g}" for p in flash.P_Pa])
ax.set(
    yscale="log",
    xlabel="Pressure case (MPa)",
    ylabel="Vapor mole fraction",
    xlim=(-0.3, 2.3),
)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.2)
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# ## Separate first use from repeated calls
#
# The first call for each operation excludes imports, model construction and
# input preparation. It can include lazy initialization and graph compilation.
# Two further calls warm each operation. We report the median and interquartile
# range of seven timed blocks. The block mean is elapsed time divided by the
# number of calls. The quartiles describe variation across blocks on one host.
#
# The pressure gradient includes the value, $\partial P/\partial T$ at fixed
# volume and $\partial P/\partial v$ at fixed temperature. The compiled
# gradient uses `torch.func.grad_and_value`. The separate chemicals comparison
# solves only the Rachford–Rice material balance at fixed $K=(4,0.1)$ and
# $z=(0.4,0.6)$. It runs no phase-stability test or EOS calculation.

# %%
timings = pd.DataFrame(after["timings"])
assert timings.samples_us.map(len).eq(7).all()
np.testing.assert_allclose(timings.samples_us.map(np.median), timings.median_us)
table = timings.set_index(["operation", "library"])[
    ["calls_per_repeat", "first_us", "q25_us", "median_us", "q75_us"]
].copy()
table.columns = ["Calls/block", "First (µs)", "Q1 (µs)", "Median (µs)", "Q3 (µs)"]
display(table.round(2))

# %%
native = timings.pivot(index="operation", columns="library", values="median_us")
reference = native["ThermoPack"].combine_first(native["chemicals"]).dropna()
ratios = native.loc[reference.index, ["torch-flash", "torch-flash compiled"]].div(
    reference, axis=0
)
ratios.columns = ["Eager", "Compiled"]
ratios = ratios.sort_values("Eager")
fig, ax = plt.subplots(figsize=(9.4, 4.1), layout="constrained")
for mode, color, marker in (("Eager", "#135580", "o"), ("Compiled", "#c45520", "D")):
    ax.scatter(
        ratios[mode],
        ratios.index,
        s=54,
        color=color,
        marker=marker,
        label=mode,
        zorder=3,
    )
ax.axvline(1, color="#505967", lw=1)
ax.axvline(10, color="#505967", ls="--", lw=1.2, label="10x threshold")
ax.set(xscale="log", xlabel="Warmed median time / reference time", xlim=(0.7, None))
ax.grid(axis="x", alpha=0.22)
ax.spines[["right", "top"]].set_visible(False)
ax.legend(frameon=False, loc="lower right")
ax.set_title("Scalar CPU latency relative to ThermoPack or chemicals", loc="left")
plt.show()
display(ratios.round(2).fillna("—"))

# %% [markdown]
# ## Which operations benefited?
#
# In the revised implementation, homogeneous property calls share the root for volume,
# compressibility and fugacity. They exclude caloric properties. GERG-2008
# uses the bundled hydrogen/methane parameters at 310 K and 4 MPa on the vapor
# root. CPA uses the Folas water/methanol parameters at 330 K and 2 MPa on
# the liquid root. Both use mole fractions (0.4, 0.6). These two measurements
# compare revisions of the same implementation.
#
# The PR78 state derivative call forms the complete composition, pressure and
# temperature Jacobians. The thermal call uses the bundled Poling ideal-gas
# terms. Neither workload has an external timing comparator here.

# %%
old_times = (
    pd.DataFrame(before["timings"])
    .query("library == 'torch-flash'")
    .set_index("operation")
)
comparison = pd.DataFrame(
    {
        "Baseline (ms)": old_times.median_us / 1000,
        "Revised (ms)": native["torch-flash"] / 1000,
    }
)
comparison["Speedup"] = comparison["Baseline (ms)"] / comparison["Revised (ms)"]
display(comparison.sort_values("Speedup", ascending=False).round(3))

# %% [markdown]
# A negative tangent-plane distance at a feasible trial proves instability
# ([Michelsen, 1982, Part I](https://doi.org/10.1016/0378-3812(82)85001-2),
# Eqs. (5) and (11)). A single substitution from Eq. (13) supplies a second
# trial. The solver tests its distance explicitly. At 3 MPa the first test
# suffices. At 8.4 MPa the second trial detects instability. At 8.47 MPa
# both tests are inconclusive and the solver minimizes the distance from
# multiple starting points. The shortcut does not determine the phase
# fractions or replace the subsequent fugacity solve.
#
# These three pressures test specific solver paths at one feed composition.
# Their relative frequencies in a process simulation remain unknown.
# The summary below applies to repeated calls with the same argument shapes.

# %%
for mode in ratios:
    observed = ratios[mode].dropna()
    print(
        f"{mode}: {int((observed <= 10).sum())} of {len(observed)} matched operations within 10x."
    )
print(
    f"Full state derivative speedup: {comparison.at['state derivatives', 'Speedup']:.1f}x."
)
for name in comparison.index[comparison.index.str.startswith("TP flash")]:
    print(
        f"{name}: {comparison.at[name, 'Speedup']:.1f}x speedup, "
        f"{ratios.at[name, 'Eager']:.0f}x the ThermoPack time."
    )

# %% [markdown]
# The compiled medians were 6.0×, 7.4× and 9.96× the ThermoPack times for
# pressure, pressure with derivatives and liquid volume, respectively.
# The volume result is marginal. Its upper quartile (116.31 µs) exceeds
# ten times the ThermoPack median (11.52 µs). The first calls took 2.6 to
# 13.6 s including compilation. Reuse of a compiled graph therefore matters.
#
# None of the seven eager comparisons met the threshold. The stability-tested
# flash fell from 5.61 s to 38.4 ms at 3 MPa, yet it still took 618 times
# the ThermoPack median. At 8.47 MPa the vapor fraction was about 0.00025
# and the full stability search remained necessary. Even with prescribed
# equilibrium ratios, the tensor material balance took 200 µs compared
# with 1.51 µs for chemicals. This last comparison isolates the balance
# from the cost of evaluating the equation of state.
