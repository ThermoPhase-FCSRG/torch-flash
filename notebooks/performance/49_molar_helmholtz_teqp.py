# %% [markdown]
# # Eleven homogeneous properties compared with teqp
#
# Can one call to `molar_helmholtz_properties` return the same eleven
# values as teqp in less than ten times its execution time **at each of
# 80 prescribed states**? We also time calls for a single quantity, the
# pressure with its two slopes, and the joint call that builds a PyTorch
# graph. The comparison covers GERG-2008 and EOS-CG-2021 in float64 on
# one CPU thread. It measures the Python interfaces.
#
# ## An example at fixed density
#
# At 320 K and 3000 mol/m³ the first mixture contains 90 mol% methane
# and 10 mol% nitrogen. One call returns the molar Helmholtz energy,
# entropy, internal energy, enthalpy and Gibbs energy, the pressure and
# its slopes with respect to temperature and molar density, the two
# molar heat capacities and the speed of sound. Composition stays fixed
# in both slopes. A second differentiation of the enthalpy illustrates
# how to use the returned tensors.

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
state = model.molar_helmholtz_properties(t, rho, x)
(dh_dt,) = torch.autograd.grad(state.molar_enthalpy, t, create_graph=True)
(d2h_dt2,) = torch.autograd.grad(dh_dt, t)
assert torch.isfinite(d2h_dt2)
print(f"Pressure = {state.pressure.item() / 1e6:.5f} MPa")
print(f"Enthalpy = {state.molar_enthalpy.item():.5f} J/mol")
print(f"Enthalpy curvature at fixed density = {d2h_dt2.item():.6f} J/(mol K²)")

# %% [markdown]
# ## How the two calculations correspond
#
# We use the [GERG-2008](../../src/torch_flash/data/models/multiparameter/gerg-2008.yaml)
# and [EOS-CG-2021](../../src/torch_flash/data/models/multiparameter/eos-cg-2021.yaml)
# parameters and the grid from [study 48](48_molar_helmholtz.ipynb).
# Each of eight mixtures has two compositions and five pairs of temperature
# and molar density. The first component is methane for GERG (90 or 65 mol%)
# and CO₂ for EOS-CG (98 or 90 mol%). The other components share the balance
# equally. The comparison spans 260 to 420 K and 100 to 8000 mol/m³ for GERG,
# and 300 to 390 K and 100 to 14 000 mol/m³ for EOS-CG.
#
# The [driver](../../scripts/benchmark_molar_teqp.py) uses the residual
# model `GERG2008resid` or a multifluid model with the EOS-CG parameters.
# For CO₂/H₂ this includes the binary reducing and departure coefficients
# in [Neumann et al. (2023), Tables 4 and 5](https://doi.org/10.1007/s10765-023-03263-6).
# The two implementations share model inputs and molar masses. We check
# the gas constant, critical coordinates and reducing functions before timing.
#
# The joint teqp call obtains the six residual entries with $i+j\leq2$
# from [get_deriv_mat2](https://pages.nist.gov/teqp-docs/en/main/api/teqp.html)
# and three ideal entries from `get_Ar20n`. These are
# [scaled derivatives](https://pages.nist.gov/teqp-docs/en/latest/derivs/derivs.html)
# of the reduced Helmholtz energy $\alpha=a/(RT)$ with respect to $1/T$
# and $\rho$. For example, with $Z=1+A^r_{01}$,
#
# $$h=RT(A^0_{10}+A^r_{10}+Z),\qquad
# p_T=\rho R(Z-A^r_{11}),\qquad
# p_\rho=RT(1+2A^r_{01}+A^r_{02}).$$
#
# The remaining properties follow [Kunz and Wagner (2012), Tables B1 and B2](https://doi.org/10.1021/je300655b)
# and [Neumann et al. (2023), Table 1](https://doi.org/10.1007/s10765-023-03263-6).
# We use $R=8.314472$ for GERG and $8.31446261815324$ J/(mol K) for EOS-CG.
# The [ideal model](https://pages.nist.gov/teqp-docs/en/latest/models/IdealGas.html)
# supplies dimensionless derivatives. Only its thermal coefficients carry
# the source-to-model gas constant ratio. The density and mixing logarithms
# have unit coefficients.
#
# ## Verification before comparing times
#
# Each absolute difference must be at most $5\times10^{-14}+
# 2\times10^{-12}|y_{\mathrm{teqp}}|$ in the indicated SI unit. We check
# both enthalpies against the separate high-precision calculation of
# study 48, including case 37 with substantial cancellation. We require
# positive pressure, isothermal slope, heat capacities and sound speed.
# These checks do not establish phase stability.

# %%
root = next(
    p for p in (Path.cwd(), *Path.cwd().parents) if (p / "src/torch_flash").is_dir()
)
results = root / "notebooks/performance/results"
grid = json.loads((results / "molar_helmholtz/enthalpy_reference.json").read_text())[
    "checks"
]
data = results / "molar_teqp"
tags = ("before", "after", "repeat", "before_repeat")
runs = {tag: json.loads((data / f"{tag}.json").read_text()) for tag in tags}
report = runs["after"]
rows = report["checks"]
fields = report["protocol"]["fields"]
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
assert tuple(fields) == state._fields and len(fields) == len(units) == 11
assert len(rows) == 80 and sum(row["model"] == "GERG-2008" for row in rows) == 50
assert report["versions"]["teqp"] == "0.23.2"
print("Recorded versions", report["versions"])
native = np.array([row["torch_flash"] for row in rows])
external = np.array([row["teqp"] for row in rows])
for run in runs.values():
    assert (
        run["protocol"] == report["protocol"] and run["versions"] == report["versions"]
    )
    for case, (row, point) in enumerate(zip(run["checks"], grid, strict=True)):
        assert row["case"] == case
        for key in (
            "model",
            "components",
            "T_K",
            "rho_mol_m3",
            "composition",
            "R_J_mol_K",
        ):
            assert row[key] == point[key]
        assert row["molar_masses_kg_mol"] == rows[case]["molar_masses_kg_mol"]
        for library in ("torch_flash", "teqp"):
            values = np.array(row[library])
            assert np.isfinite(values).all() and (values[[5, 7, 8, 9, 10]] > 0).all()
            np.testing.assert_allclose(values, external[case], **limits)
            np.testing.assert_allclose(
                values[3], point["molar_enthalpy_J_mol"], **limits
            )
np.testing.assert_allclose(torch.stack(state).detach().numpy(), external[2], **limits)
error = np.abs(native - external)
fraction = error / (limits["atol"] + limits["rtol"] * np.abs(external))
print(f"Case 37 enthalpy = {native[37, 3]:.12f} J/mol")
display(
    pd.DataFrame(
        {
            "SI unit": units,
            "Max absolute error": error.max(axis=0),
            "Max fraction of tolerance": fraction.max(axis=0),
            "Case at max fraction": fraction.argmax(axis=0),
        },
        index=fields,
    )
)

# %% [markdown]
# ## Why the caloric reference matters
#
# The default teqp `GERG2008idealgas` gives essentially zero ideal molar
# enthalpy and entropy for each pure gas at 298.15 K and 101325 Pa. The
# driver checks this for all 21 gases. For the timed comparison it
# expresses the [bundled ideal coefficients](../../docs/model-scope.md)
# in teqp's temperature basis before evaluating any state. It uses no
# fitted offset. EOS-CG retains the reference terms of each pure fluid.
#
# Changing the reference adds constants to $h$ and $s$ at fixed
# composition. It leaves the pressure, its slopes, the heat capacities
# and the speed of sound unchanged. We keep the original teqp GERG
# results alongside the matched values to show the size of this effect.

# %%
stock = np.array([row["stock_gerg"] for row in rows[:50]])
np.testing.assert_allclose(stock[:, 5:], external[:50, 5:], **limits)
print(
    f"Largest GERG enthalpy difference with the stock reference = "
    f"{np.abs(stock[:, 3] - external[:50, 3]).max():.3f} J/mol"
)
print(f"Largest difference with matched references = {error[:50, 3].max():.3e} J/mol")

fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), layout="constrained")
for ax, start, label in zip(
    axes,
    (45, 75),
    ("GERG-2008 · 21 components · 65% CH₄", "EOS-CG-2021 · 90% CO₂, 5% H₂, 5% H₂O"),
    strict=True,
):
    cases = np.arange(start, start + 5)
    temperatures = [rows[i]["T_K"] for i in cases]
    ax.plot(
        temperatures,
        native[cases, 3] / 1000,
        lw=2.3,
        color="#006764",
        label="torch-flash",
    )
    ax.scatter(
        temperatures,
        external[cases, 3] / 1000,
        facecolors="white",
        edgecolors="#24446d",
        s=42,
        linewidth=1.6,
        zorder=3,
        label="teqp · matched",
    )
    if start == 45:
        ax.scatter(
            temperatures,
            stock[cases, 3] / 1000,
            color="#bb521a",
            marker="x",
            s=45,
            zorder=3,
            label="teqp · stock ideal",
        )
    ax.set(title=label, xlabel="Temperature (K)", ylabel="Molar enthalpy (kJ/mol)")
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, fontsize=9)
display(
    fig,
    metadata={
        "image/png": {
            "alt": "Matched enthalpies coincide on both paths. "
            "The stock ideal reference shifts the 21-component GERG curve down by 4.93 kJ/mol."
        }
    },
)
plt.close(fig)

# %% [markdown]
# The lines connect five prescribed pairs of temperature and density
# at each composition. Density increases from 100 to 8000 mol/m³ on
# the left and from 100 to 14 000 mol/m³ on the right. Neither path
# holds pressure or density constant.

# %% [markdown]
# ## A separate check with ThermoPack
#
# Which ideal-gas reference does GERG-2008 use? The ideal-gas equation
# in [Kunz and Wagner (2012), Eq. (12) and Table A1](https://doi.org/10.1021/je300655b)
# specifies two integration constants for each pure fluid. For some
# components, these give appreciable values of $h^0$ and $s^0$ at
# 298.15 K and 101325 Pa. The zero convention in
# [ISO 20765-2:2015, Annex B.1](https://www.iso.org/standard/59222.html)
# instead imposes $h^0=s^0=0$ there for each pure ideal gas.
# [teqp 0.23.2](https://github.com/usnistgov/teqp/blob/v0.23.2/include/teqp/models/GERG/GERG.hpp#L360-L366)
# computes constants for that zero.
#
# We checked the [ideal terms in ThermoPack 2.2.3](https://github.com/thermotools/thermopack/blob/1884204a45e2a229bdec6728fc34a0c93e391580/src/gergdatadb.f90#L675-L680)
# at the same pure-gas point and at all 50 GERG mixture states.
# For ThermoPack, the [verification script](../../scripts/verify_gerg_ideal_reference.py)
# requests only the ideal contribution with `property_flag="I"` and
# $V=1/\rho$ for one mole. Both `DEFAULT` and `IDGAS` select the
# published constants for GERG in this version. Its
# [initialization routine](https://github.com/thermotools/thermopack/blob/1884204a45e2a229bdec6728fc34a0c93e391580/src/eoslibinit.f90#L1306-L1342)
# applies the reference override to MEOS.
#
# Several pure enthalpies and entropies are close to zero. To check the
# ideal terms before cancellation, the script compares $A^0_{00}$ and
# $A^0_{10}$ with the same tolerances as above. It also checks $h^0$
# and $s^0$ directly in the mixtures. We report the absolute differences
# for the pure gases separately. Equation (9) includes the ideal entropy of mixing.

# %%
tp = json.loads((data / "ideal_reference.json").read_text())
assert tp["versions"]["thermopack"] == "2.2.3" and len(tp["pure"]) == 21
assert [point["case"] for point in tp["mixtures"]] == list(range(50))
assert (tp["T0_K"], tp["P0_Pa"]) == (298.15, 101325.0)
for group, records in (
    ("Pure gases", list(tp["pure"].values())),
    ("Mixtures", [point["values"] for point in tp["mixtures"]]),
):
    tf_values, default, idgas = (
        np.array([item[k] for item in records])
        for k in ("torch_flash", "DEFAULT", "IDGAS")
    )
    np.testing.assert_array_equal(default, idgas)
    if group == "Mixtures":
        np.testing.assert_allclose(tf_values, default, **limits)
    dh, ds = np.abs(tf_values - default).max(axis=0)
    print(f"{group} · max |Δh⁰| = {dh:.3e} J/mol, max |Δs⁰| = {ds:.3e} J/(mol K)")
pure_values = pd.DataFrame.from_dict(
    {name: item["DEFAULT"] for name, item in tp["pure"].items()},
    orient="index",
    columns=["ThermoPack h⁰ (J/mol)", "ThermoPack s⁰ (J/(mol K))"],
)

# %% [markdown]
# ## How close is the NeqSim zero?
#
# The standard [NeqSim 3.16.0 GERG kernel](https://github.com/equinor/neqsim/blob/v3.16.0/src/main/java/neqsim/thermo/util/gerg/GERG2008.java#L3173-L3209)
# uses precomputed ideal constants. The
# [probe](../../scripts/GergReferenceProbe.java) evaluates `Alpha0GERG`
# at the ideal density $101325/(R\,298.15)$ mol/m³ for each pure gas.
# It also calls `PropertiesGERG` at the 50 specified mixture densities.
# The probe converts mol/m³ to mol/L and kPa to Pa. We use the component
# order of each implementation and the same mole fractions.
#
# For the next comparison we use the unmodified teqp ideal reference.
# We compare total mixture enthalpy, entropy and pressure with the same
# numerical limits as before. These separate diagnostics do not enter
# the matched timing ratios.

# %%
assert tp["versions"]["neqsim"] == "3.16.0"
nq_pure = pd.DataFrame.from_dict(
    {name: item["neqsim"] for name, item in tp["pure"].items()},
    orient="index",
    columns=["NeqSim h⁰ (J/mol)", "NeqSim s⁰ (J/(mol K))"],
)
print("Largest absolute residuals at the pure ideal-gas zero")
display(nq_pure.abs().max())
display(pure_values.join(nq_pure).loc[["methane", "n_pentane", "water", "n_decane"]])
nq = np.array([point["neqsim_total"] for point in tp["mixtures"]])
stock_values = stock[:, [3, 1, 5]]
assert np.isfinite(nq).all()
np.testing.assert_allclose(nq[:, 2], stock_values[:, 2], **limits)
passed = np.isclose(nq, stock_values, **limits)
display(
    pd.DataFrame(
        {
            "Max absolute difference": np.abs(nq - stock_values).max(axis=0),
            "Within tolerance (of 50)": passed.sum(axis=0),
        },
        index=tp["neqsim_total_fields"],
    )
)

# %% [markdown]
# The NeqSim and stock teqp pure-gas zeros agree approximately. Even
# with this common convention, all 50 mixture enthalpies and entropies
# differ by more than the specified limits. Pressure meets the limit
# at every state. We retain these differences in the report. The ideal
# zero applies to a pure ideal gas. A real mixture also has a residual
# contribution and an ideal entropy of mixing.

# %% [markdown]
# ## Choosing the GERG-2008 reference
#
# At case 49, methane accounts for 65 mol% of a 21-component mixture.
# We evaluate this same state twice. The default database uses Table A1.
# The [ISO database](../../src/torch_flash/data/models/multiparameter/gerg-2008-iso.yaml)
# sets the ideal-gas zero for each pure component as specified in
# [ISO 20765-2:2015, Annex B.1, after Eq. (B.4)](https://www.iso.org/standard/59222.html).
# Both models include the ideal entropy of mixing and the residual terms.
# We compare the default with teqp using Table A1 and the ISO result
# with the unmodified teqp model.

# %%
point = rows[49]
names = tuple(point["components"])
article = tf.gerg2008(names)
iso = tf.gerg2008(names, parameter_set="GERG-2008-ISO")
inputs = [cfg.tensor(point[key]) for key in ("T_K", "rho_mol_m3", "composition")]
article_values = torch.stack(article.molar_helmholtz_properties(*inputs)).numpy()
iso_values = torch.stack(iso.molar_helmholtz_properties(*inputs)).numpy()
np.testing.assert_allclose(article_values, external[49], **limits)
np.testing.assert_allclose(iso_values, stock[49], **limits)
np.testing.assert_allclose(iso_values[5:], article_values[5:], **limits)
print(f"T = {point['T_K']} K, density = {point['rho_mol_m3']} mol/m³")
display(
    pd.DataFrame(
        {
            "Table A1": article_values,
            "ISO": iso_values,
            "ISO - Table A1": iso_values - article_values,
        },
        index=[f"{name} ({unit})" for name, unit in zip(fields, units, strict=True)],
    ).iloc[[3, 1, 5, 8, 9, 10]]
)

# %% [markdown]
# ## First calls and steady execution
#
# Each run starts in a fresh process on one logical CPU of an Intel
# Xeon Silver 4216, Linux x86-64. The linked torch-flash extension and
# teqp receive prepared inputs. Their timings include the calls and
# construction of the requested results. For pressure alone the input
# to torch-flash is the molar volume, prepared from the same density.
# We exclude imports, model construction, parameter conversion, input
# allocation and numerical checks.
#
# The first observation is one call per method and state. Earlier work
# in that process may already have initialized the model. After one more
# warmup, we time seven blocks of 25 calls per method and library. The
# library that runs first alternates between blocks and adjacent cases.
# Each block's last result is checked outside the timer.
#
# We ran the previous build, the current build twice and the previous
# build again, with Table A1 throughout. For each state the warmed ratio
# divides the median time per call in torch-flash by the corresponding
# median in teqp. The ratio of two column medians need not equal the
# median of these paired ratios.
#
# The **tracked** forward call builds a fresh graph for temperature,
# density and composition. Its teqp comparator returns the same values.
# Neither timer includes a backward pass. The two pressure slopes share
# a single call with pressure in both libraries.

# %%
protocol = report["protocol"]
assert (
    protocol["device"],
    protocol["dtype"],
    protocol["threads"],
    protocol["linked"],
) == (
    "cpu",
    "float64",
    1,
    True,
)
assert (protocol["warmups"], protocol["repeats"], protocol["paired_calls"]) == (
    1,
    7,
    25,
)
assert (protocol["rtol"], protocol["atol"]) == (limits["rtol"], limits["atol"])
methods = ["joint", "tracked", *fields[:6], "pressure_and_derivatives", *fields[8:]]
records = []
for tag, run in runs.items():
    for row in run["checks"]:
        assert set(row["timings"]) == set(methods)
        for method in methods:
            pair = row["timings"][method]
            first, warm = [], []
            for key in ("torch_flash", "teqp"):
                sample = np.array(pair[key]["samples_us"])
                assert (
                    sample.shape == (7,)
                    and (sample > 0).all()
                    and np.isfinite(sample).all()
                )
                first.append(pair[key]["first_us"])
                warm.append(np.median(sample))
            records.append([tag, row["model"], row["case"], method, *first, *warm])
times = pd.DataFrame(
    records,
    columns=["Run", "Model", "Case", "Call", "First TF", "First teqp", "TF", "teqp"],
)
times["First ratio"] = times["First TF"] / times["First teqp"]
times["Ratio"] = times["TF"] / times["teqp"]
current = times[times.Run.isin(["after", "repeat"])]
print("Median times in µs per call. TF denotes torch-flash.")
joint = current[current.Call.isin(["joint", "tracked"])]
groups = joint.groupby(["Run", "Model", "Call"], sort=False)
table = groups[["First TF", "First teqp", "TF", "teqp", "Ratio"]].median()
table["Max ratio"] = groups.Ratio.max()
display(table.round(3))

# %% [markdown]
# The next table reports warmed times and the interquartile range of the
# paired ratios in the first current run. The two rightmost columns
# include both current runs, with 160 observations per method. The
# threshold applies to warmed calls. The counts for first calls show
# how often a single observation reached or exceeded that threshold.

# %%
by_method = current[current.Run == "after"].groupby("Call", sort=False)
summary = by_method[["TF", "teqp"]].median()
summary[["P25", "Median ratio", "P75"]] = by_method.Ratio.quantile(
    [0.25, 0.5, 0.75]
).unstack()
both = current.groupby("Call", sort=False)
summary["Worst warm ratio"] = both.Ratio.max()
summary["First ratios ≥ 10"] = current["First ratio"].ge(10).groupby(current.Call).sum()
display(summary.round(3))
for tag, frame in current.groupby("Run", sort=False):
    passed = frame.Ratio.lt(10).groupby(frame.Case).all()
    print(
        f"{tag} · all {len(methods)} ratios below 10 in {passed.sum()} of {len(passed)} states"
    )
print(
    f"First observations at or above 10 = {current['First ratio'].ge(10).sum()} of {len(current)}"
)
print(f"Largest first ratio = {current['First ratio'].max():.2f}")

# %%
fig, ax = plt.subplots(figsize=(10.5, 4.1), layout="constrained")
for method, color, marker, label in [
    ("pressure", "#ad481a", "^", "Pressure alone"),
    ("tracked", "#3b5288", "s", "Eleven fields with graph"),
    ("joint", "#007261", "o", "Eleven fields"),
]:
    points = current[current.Call == method].pivot(
        index="Case", columns="Run", values="Ratio"
    )
    ax.vlines(
        points.index, points.min(axis=1), points.max(axis=1), color=color, alpha=0.6
    )
    ax.scatter(
        points.index, points["repeat"], marker=marker, s=19, color=color, alpha=0.32
    )
    ax.scatter(
        points.index, points["after"], label=label, marker=marker, s=21, color=color
    )
ax.axhline(1, color="#333333", lw=0.8, zorder=0)
ax.axhline(10, color="#595959", ls="--", lw=1.1)
ax.text(79, 10.4, "Ratio of 10", ha="right", va="bottom", fontsize=9)
ax.axvline(49.5, color="#a5a5a5", lw=1)
ax.text(24, 6.4, "GERG-2008", ha="center")
ax.text(64, 6.4, "EOS-CG-2021", ha="center")
ax.set(
    xlim=(-1, 80),
    ylim=(0.5, 14),
    yscale="log",
    xlabel="Prescribed state index",
    ylabel="Warmed time ratio (torch-flash / teqp)",
)
ax.set_yticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
ax.set_xticks([0, 10, 20, 30, 40, 50, 60, 70, 79])
ax.spines[["right", "top"]].set_visible(False)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
display(
    fig,
    metadata={
        "image/png": {
            "alt": "Both warmed runs stay below the 10 times threshold in all states. "
            "Joint calls cluster near parity. Pressure alone has the largest ratios."
        }
    },
)
plt.close(fig)

# %% [markdown]
# Dark and light markers show the first and second current runs.
# Vertical segments connect the two observations for the same state.
# A ratio below one favors torch-flash. State indices 0 to 49 group GERG
# mixtures with 2, 3, 5, 8 and 21 components. Indices 50 to 79 group
# CO₂/H₂O, CO₂/H₂ and CO₂/H₂/H₂O. Composition changes after five
# temperature and density pairs in each group of ten.
#
# ## Cost of pressure alone
#
# When no input needs a gradient, the current build passes scalar
# pressure requests through the same tensor interface as the joint
# properties. The previous build converted the inputs to Python numbers
# and the result back to a tensor. We compare each state across the
# two builds and use the reverse run order for the second comparison.

# %%
pressure = times[times.Call == "pressure"].pivot(
    index="Case", columns="Run", values="TF"
)
for old, new in (("before", "after"), ("before_repeat", "repeat")):
    gain = pressure[old] / pressure[new]
    print(
        f"{new} · median pressure speedup = {gain.median():.2f}, "
        f"faster in {gain.gt(1).sum()} of 80 states"
    )
medians = joint[joint.Call == "joint"].groupby("Run").Ratio.median()
print(f"Joint median ratio in each run = {medians.round(3).tolist()}")
print(f"Largest fraction of numerical tolerance = {fraction.max():.3f}")

# %% [markdown]
# ## Does the reference affect execution time?
#
# The [paired benchmark](../../scripts/benchmark_gerg_reference.py) times the
# two databases on the same 50 GERG states. Two fresh processes use the
# same CPU, thread count, precision, warmup and alternating blocks as above.
# Only the parameters loaded at construction differ. The timer covers
# evaluation of all eleven properties, with or without recording a fresh
# graph. It excludes loading either database and evaluating gradients.
# The first-call columns are medians of the first observations per state.
# Each warmed ratio divides the ISO median by the Table A1 median at one
# state. The percentiles describe variation across states.

# %%
paired = []
for run_id, file in enumerate(
    ("reference_timings.json", "reference_repeat.json"), start=1
):
    comparison = json.loads((data / file).read_text())
    assert comparison["grid"] == "after.json"
    assert all(report["versions"][k] == v for k, v in comparison["versions"].items())
    assert all(protocol[k] == v for k, v in comparison["protocol"].items())
    for item in comparison["timings"]:
        record = {
            "Run": run_id,
            "Graph": item["mode"] == "tracked",
            "Case": item["case"],
        }
        assert item["mode"] in ("joint", "tracked")
        for key, label in (("article", "A1"), ("iso", "ISO")):
            timing = item[key]
            assert 0 <= timing["max_error_fraction"] <= 1
            assert len(timing["samples_us"]) == protocol["repeats"]
            record[f"{label} first (µs)"] = timing["first_us"]
            record[f"{label} warm (µs)"] = np.median(timing["samples_us"])
        record["ISO / A1"] = record["ISO warm (µs)"] / record["A1 warm (µs)"]
        paired.append(record)
timings = pd.DataFrame(paired)
groups = timings.groupby(["Run", "Graph"])
assert groups.size().tolist() == groups.Case.nunique().tolist() == [50] * 4
assert set(timings.Case) == set(range(50))
percentiles = groups["ISO / A1"].quantile([0.1, 0.5, 0.9]).unstack()
percentiles.columns = ["Ratio P10", "Ratio P50", "Ratio P90"]
display(groups.median().drop(columns=["Case", "ISO / A1"]).join(percentiles).round(4))

# %% [markdown]
# The four median ratios range from 0.9991 to 1.0012. In each run the 10th
# percentile is below one and the 90th percentile is above one.
# We found no consistent timing penalty for the ISO reference on this CPU.

# %% [markdown]
# ## Interpretation
#
# Across the 80 states, the median warmed ratio for the joint call
# was 1.02 in each run. The largest warmed ratio was 4.54 for pressure
# alone. Twelve of 1920 first observations reached or exceeded ten.
# These measurements cannot guarantee a latency bound for a new call.
# The comparison covers the specified homogeneous states, with consistent
# ideal references. It excludes root selection, phase equilibrium,
# gradient evaluation and GPU execution. It verifies numerical agreement
# between implementations. Experimental validation requires independent
# measurements. See the [reproduction instructions](../../docs/performance.md#reproducing-study-49).
