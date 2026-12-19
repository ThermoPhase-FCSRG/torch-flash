# %% [markdown]
# # GERG-2008 against teqp and the EOS-CG pressure roots at 250 K
#
# How closely do two implementations agree at prescribed temperature,
# molar density and composition? What does that agreement imply for local
# equilibrium calculations? Why did two CO₂-rich states in
# [study 36](36_multifluid_performance.ipynb) return a negative isochoric heat capacity?
#
# These are numerical verification tests. Neither implementation serves as
# experimental evidence. The [GERG driver](../../scripts/benchmark_gerg_teqp.py)
# uses the native GERG-2008 residual models with $R=8.314472$ J/(mol K).
# The [external data](../../tests/data/teqp_0.23.2_gerg2008.csv) also support
# offline tests. For Helmholtz pressure and chemical potentials see
# [Kunz and Wagner (2012)](https://doi.org/10.1021/je300655b), Eq. (18)
# and Tables B2 and B3. We use SI units throughout the calculations.
#
# ## Homogeneous properties at 50 states
#
# Each component count uses the corresponding prefix of the GERG inventory.
# Methane makes up 65 or 90 mol% and the other components share the balance
# equally. Temperature and density increase together along five prescribed
# points from 260 K and 100 mol/m³ to 420 K and 8,000 mol/m³.
# The connected points below trace those paths, not isotherms.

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
data = root / "notebooks/performance/results/adjoints"
cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1)


def read(name):
    return json.loads((data / f"{name}.json").read_text(encoding="utf-8"))


gerg = read("gerg")
print(gerg["versions"])
records = gerg["checks"]
assert len(records) == 50
errors = pd.DataFrame([row["max_abs_error"] for row in records])
display(errors.max().to_frame("Maximum absolute difference"))
for row in records:
    assert row["teqp"]["pressure_and_derivatives"][2] > 0
    assert (
        max(abs(row["relative_pressure_closure"]), abs(row["relative_density_error"]))
        < 1e-10
    )
    for name, value in row["teqp"].items():
        np.testing.assert_allclose(
            row["torch_flash"][name], value, rtol=2e-12, atol=5e-14
        )
example = records[20]
model = tf.gerg2008(tuple(example["components"]))
pressure = model.pressure(
    cfg.tensor(example["T_K"]),
    cfg.tensor(1 / example["rho_mol_m3"]),
    cfg.tensor(example["composition"]),
)
torch.testing.assert_close(
    pressure, cfg.tensor(example["teqp"]["pressure"]), rtol=2e-14, atol=1e-7
)

# %%
points = pd.DataFrame(
    dict(
        n=r["ncomponents"],
        methane=r["composition"][0],
        rho=r["rho_mol_m3"] / 1000,
        pressure=r["torch_flash"]["pressure"] / 1e6,
        reference=r["teqp"]["pressure"] / 1e6,
    )
    for r in records
)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained", sharey=True)
palette = ["#116a84", "#d87132", "#775094", "#269570", "#4b5561"]
for ax, (fraction, part) in zip(axes, points.groupby("methane"), strict=True):
    for color, (n, group) in zip(palette, part.groupby("n"), strict=True):
        ax.plot(group.rho, group.pressure, color=color, label=f"{n} species", lw=1.5)
        ax.scatter(group.rho, group.reference, color=color, marker="x", s=35)
    ax.set(title=f"{fraction:.0%} methane", xlabel="Molar density (kmol/m³)")
axes[0].set_ylabel("Pressure (MPa)")
axes[0].legend(frameon=False, loc="upper left", fontsize=9)
fig.suptitle(
    "Pressure along the five-state paths • lines for torch-flash, crosses for teqp"
)
plt.show()

# %% [markdown]
# The maximum pressure discrepancy was below $3\times10^{-8}$ Pa and the
# largest absolute difference in $\ln\phi_i$ was below $10^{-14}$. The
# inverse-density check uses the vapor branch. No timed property call
# includes a density search. Both libraries receive prepared inputs.
# The torch-flash pressure derivatives use reverse-mode differentiation
# and teqp evaluates scaled Helmholtz derivatives. Each returns pressure
# and both partial derivatives at fixed composition.
#
# ## Latency on one Xeon Silver 4216 core
#
# All paired measurements use float64. The first call and one subsequent
# warmup precede seven blocks with alternating backend order. The table
# gives medians of per-state timings in microseconds and ratios of warm
# medians by state. The plot shows all ten states per component count.

# %%
timing = pd.DataFrame(gerg["timings"])
metrics = ["first_us", "q25_us", "median_us", "q75_us"]
display(timing.groupby(["operation", "library"])[metrics].median().round(2))
ratios = timing.pivot(
    index=["case", "ncomponents", "operation"], columns="library", values="median_us"
).reset_index()
ratios["ratio"] = ratios["torch-flash"] / ratios["teqp"]
display(ratios.groupby("operation").ratio.agg(["min", "median", "max"]).round(2))
titles = {
    "alpha_residual": "Residual Helmholtz energy",
    "pressure": "Pressure",
    "pressure_and_derivatives": "Pressure and derivatives",
    "log_phi": "Log fugacity coefficients",
}
fig, axes = plt.subplots(
    2, 2, sharex=True, sharey=True, figsize=(9, 5.5), layout="constrained"
)
for ax, (name, label) in zip(axes.flat, titles.items(), strict=True):
    for i, (_, part) in enumerate(
        ratios[ratios.operation == name].groupby("ncomponents")
    ):
        ax.scatter(
            i + np.linspace(-0.21, 0.21, len(part)), part.ratio, color="#146886", s=16
        )
        ax.hlines(part.ratio.median(), i - 0.27, i + 0.27, color="#142f43", lw=2.3)
    ax.axhline(10, ls=":", lw=1.6, color="#bd5120")
    ax.set(title=label, yscale="log", xticks=range(5), xticklabels=[2, 3, 5, 8, 21])
fig.supxlabel("Components")
fig.supylabel("torch-flash time / teqp time")
plt.show()

# %% [markdown]
# The median ratios range from 96 for log fugacity coefficients to 166
# for pressure. Only the ten 21-component log fugacity calls fall below
# the tenfold reference line. The time ratios alone cannot distinguish
# Python dispatch, tensor creation and numerical work.
#
# ## Two seeded equilibrium problems
#
# The direct teqp 0.23.2 call to `mix_VLE_Tp` returned an unset status
# without a success flag for both pairs. We therefore compare the two
# thermodynamic backends under [one SciPy driver](../../scripts/benchmark_gerg_equilibrium.py).
# It solves a local vapor-liquid equilibrium (VLE) problem and a local
# tangent-plane distance (TPD) stationarity problem. Both runs use the
# same log-density variables, residuals, starting points and hybrid solver
# with relative step tolerance $10^{-12}$ and at most 100 evaluations.
# The timings include conversion between NumPy and each backend.
#
# In the VLE problem both phases must reproduce the pressure and agree
# in every fugacity. In the TPD problem we start the feed density from
# the vapor estimate and the trial from the liquid estimate. See
# Michelsen (1982), [Part I](https://doi.org/10.1016/0378-3812(82)85001-2),
# Eqs. (11)-(13), and [Part II](https://doi.org/10.1016/0378-3812(82)85002-4),
# Eq. (5). The public flash and multistart TPD search have different
# initialization and branch selection. Their timings appear separately.

# %%
local = read("local")
print(local["versions"], local["inputs"]["solver"])
assert not any(case["teqp_solver_success"] for case in gerg["equilibrium"])
results = []
for label, case in zip(["CO₂ + H₂", "N₂ + CO₂"], local["checks"], strict=True):
    for kind, field in (("local_vle", "beta_vapor"), ("local_tpd", "tpd")):
        left, right = (case[kind][name] for name in ("torch-flash", "teqp"))
        np.testing.assert_allclose(left[field], right[field], rtol=0, atol=1e-12)
        assert max(left["nfev"], right["nfev"]) <= local["inputs"]["options"]["maxfev"]
    for split in [*case["local_vle"].values(), case["public_tp_flash"]]:
        assert split["max_balance_error"] < 1e-12 and 0 < split["beta_vapor"] < 1
        assert split["teqp_max_log_fugacity_error"] < 1e-10
        assert split["teqp_max_relative_pressure_error"] < 1e-10
    results.append(
        dict(
            pair=label,
            T_K=case["T_K"],
            P_MPa=case["P_Pa"] / 1e6,
            x1=case["z"][0],
            beta=case["local_vle"]["teqp"]["beta_vapor"],
            seeded_tpd=case["local_tpd"]["teqp"]["tpd"],
            public_tpd=case["public_tpd"]["tpd"],
        )
    )
display(pd.DataFrame(results).set_index("pair"))
cost = pd.DataFrame(local["timings"])
cost["pair"] = cost.case.map({0: "CO₂ + H₂", 1: "N₂ + CO₂"})
display(cost.set_index(["pair", "operation", "library"])[metrics].round(2))
pairs = cost[cost.paired].pivot(
    index=["pair", "operation"], columns="library", values="median_us"
)
pairs["ratio"] = pairs["torch-flash"] / pairs["teqp"]
display(pairs.round(2))
display(pd.DataFrame(local["checks"][0]["liquid_roots"]).T)

# %% [markdown]
# The common solver took 15 evaluations per VLE case on each backend.
# It took 31 for CO₂ + H₂ stationarity on both. For N₂ + CO₂ it took
# 30 evaluations with torch-flash and 24 with teqp. The latter timing
# therefore includes a difference in iteration count. The local VLE
# ratios were 136 and 116 and the local TPD ratios were 99 and 78,
# respectively. Absolute differences in vapor fraction and stationary
# TPD stayed below $4\times10^{-14}$.
#
# CO₂ + H₂ at 260 K and 4 MPa illustrates why a stationary point is
# insufficient to establish global equilibrium. The seeded calculation
# finds a feed density of 3.370 kmol/m³. Homogeneous Gibbs selection gives
# 10.818 kmol/m³. The corresponding TPD values are -0.2282 and -2.4676.
# Both indicate instability relative to the chosen feed.
#
# At the liquid composition of that same VLE solution, the intermediate
# crossing has a lower $g/(RT)$ by 0.319 than the requested liquid branch.
# Both have positive pressure slope and heat capacity. The unusually large
# heat capacity of the intermediate root warrants scrutiny. Agreement
# on the local VLE solution does not resolve which branches are physically
# meaningful. No speed ratio is assigned to global phase discovery.
#
# ## EOS-CG-2021 at 98 mol% CO₂ and 2 mol% water
#
# The [root audit](../../scripts/verify_eoscg_roots.py) checks pure-component
# coefficients, reducing parameters and all eight binary departure terms
# against the data distributed with teqp 0.23.2. It separately brackets
# pressure roots using teqp and checks the pressure slope, residual Gibbs
# energy and total heat capacity. The implementations share numerical
# input data, so agreement cannot rule out a shared parameter error.
#
# [Neumann et al. (2023)](https://doi.org/10.1007/s10765-023-03263-6)
# give the Helmholtz formulation in Eqs. (1)-(10), the pressure in Eq. (11)
# and the pure and binary parameters in Tables 3-5. The first two terms
# inside the heat capacity expression in Eq. (12) give $C_v/R$.
# Their supplementary Table S7 lists CO₂ + water VLE observations starting
# at 251 K and pressure-density-temperature data starting at 278 K.
# The 250 K calculation extrapolates below those observations.
#
# Thermal and mechanical stability require positive total $C_v$ and
# positive $(\partial P/\partial\rho)_{T,x}$ at a regular pressure root.
# See [Liu (2019)](https://www.im.ufrj.br/images/documentos/editora-im/eBook_Liu_CM.pdf#page=80),
# Eq. (9.27) and pp. 74-76. The stable-root selector now compares Gibbs
# energy only among candidates satisfying both conditions. A residual-only
# model without an ideal contribution can check only the pressure slope.

# %%
audit = read("eoscg")
roots = pd.DataFrame(audit["rows"])
assert len(roots) == 6 and roots.relative_pressure_error.abs().max() < 1e-8
for field in ("rho_mol_m3", "cv", "dp_drho", "g_res_rt"):
    np.testing.assert_allclose(roots[field], roots["teqp_" + field], rtol=2e-10, atol=0)
assert (roots.selected == ((roots.cv > 0) & (roots.dp_drho > 0))).all()
selected = roots[roots.selected]
assert selected.P_MPa.tolist() == [4, 15]
display(
    roots[["P_MPa", "rho_mol_m3", "g_res_rt", "dp_drho", "cv", "teqp_cv", "selected"]]
)
display(
    roots[roots.cv < -1e6][
        [
            "P_MPa",
            "cv_ideal",
            "cv_pure_co2",
            "cv_pure_water",
            "cv_departure",
            "cv_gaussian_co2",
        ]
    ]
)
cg = tf.eoscg2021(tuple(audit["components"]))
t = cfg.tensor(audit["T_K"])
x = cfg.tensor(audit["composition"])
p = cfg.tensor([4e6, 15e6])
v = cg.molar_volume(t, p, x, "stable")
torch.testing.assert_close(cg.pressure(t, v, x), p, rtol=1e-11, atol=0)
cv = cg.molar_heat_capacity_cv(t, v.reciprocal(), x)
torch.testing.assert_close(cv, cfg.tensor(selected.cv.to_list()), rtol=1e-11, atol=0)

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained", sharey=True)
for ax, (pressure, part) in zip(axes, roots.groupby("P_MPa"), strict=True):
    ax.axhline(0, ls="--", color="#526470", lw=1)
    ax.scatter(
        part.rho_mol_m3 / 1e3,
        part.cv,
        facecolor="none",
        edgecolor="#146886",
        s=120,
        lw=2,
        label="torch-flash",
    )
    ax.scatter(
        part.teqp_rho_mol_m3 / 1e3,
        part.teqp_cv,
        marker="+",
        s=64,
        color="#ba4718",
        label="teqp",
    )
    pick = part[part.selected].iloc[0]
    ax.annotate(
        "Selected",
        (pick.rho_mol_m3 / 1e3, pick.cv),
        xytext=(-66, 17),
        textcoords="offset points",
        arrowprops=dict(arrowstyle="->"),
    )
    ax.set(
        title=f"{pressure:g} MPa",
        xlabel="Molar density (kmol/m³)",
        ylim=(-6e7, 450),
        xlim=(9.5, 27),
    )
    ax.set_yscale("symlog", linthresh=50)
    ax.set_yticks(
        [-1e7, -1e5, -1e3, -50, 0, 50, 200],
        ["$-10^7$", "$-10^5$", "$-10^3$", "$-50$", "0", "50", "200"],
    )
axes[0].set_ylabel("Isochoric heat capacity (J mol⁻¹ K⁻¹)")
axes[0].legend(frameon=False, loc="lower right")
plt.show()

# %% [markdown]
# The vertical axis is linear between -50 and 50 J/(mol K) and logarithmic
# outside that interval. At 4 MPa the lowest-density crossing gives
# $C_v\approx-1.074\times10^7$ J/(mol K). The weighted CO₂ contribution
# is about $-1.056\times10^7$ and the departure term contributes only
# -0.54 J/(mol K). The Gaussian terms in the CO₂ equation account for
# most of the anomaly. Their contribution is already included in the pure
# component total. See [Span and Wagner (1996)](https://doi.org/10.1063/1.555991),
# Eq. (6.5), Table 31,
# terms 35-39. The intermediate crossing has negative pressure slope at
# both pressures. Selecting the sole locally admissible crossing gives
# 41.67 and 42.15 J/(mol K). We found an error in root selection and no
# evidence of a distinct CO₂ + water parameter transcription error.
#
# ## Coverage and cost of the root checks

# %%
prior, current = (read(tag + "_roots")["rows"] for tag in ("before", "after"))
assert len(prior) == len(current) == 160
changed = []
for a, b in zip(prior, current, strict=True):
    assert all(
        a[k] == b[k] for k in ("components", "composition", "family", "T_K", "P_MPa")
    )
    assert b["converged"] and abs(b["relative_pressure_error"]) < 1e-8
    assert min(b["cv"], b["dp_drho"]) > 0
    if a["volume"] != b["volume"]:
        changed.append(b)
assert len(changed) == 2
display(pd.DataFrame(changed)[["family", "T_K", "P_MPa", "volume", "cv", "dp_drho"]])
rows = []
for family in ("GERG", "EOSCG"):
    for section in ("properties", "equilibrium"):
        old, new = (read(f"{tag}_{family}_{section}") for tag in ("before", "after"))
        assert new["config"]["checked"]
        for a, b in zip(old["rows"], new["rows"], strict=True):
            name = b["operation"]
            if name not in (
                "stable",
                "dV_dP",
                "two_phase_flash",
                "tangent_plane_stability",
            ):
                continue
            assert a["operation"] == name
            q1, median, q3 = np.percentile(b["samples_ms"], [25, 50, 75])
            rows.append(
                dict(
                    model=family,
                    task=name,
                    states=b["states"],
                    previous_ms=np.median(a["samples_ms"]),
                    first_ms=b["first_ms"],
                    q1_ms=q1,
                    median_ms=median,
                    q3_ms=q3,
                )
            )
display(pd.DataFrame(rows).set_index(["model", "task", "states"]).round(2))

# %% [markdown]
# The CPU volume and TPD cases use 30 mol% methane in CO₂ at 320 K and
# 4 MPa, spanning 315-325 K for 256 states. The flash uses CO₂ + H₂ at
# 260 K and 4 MPa. In seven warm measurements the new median scalar
# stable-volume time increased from 4.15 to 13.43 ms for GERG and from
# 6.18 to 17.86 ms for EOS-CG. The gate requires an additional pressure
# derivative and a second temperature derivative of Helmholtz energy.
# The two flash medians changed by less than 2%.
#
# Only the two cold volumes changed in the 160-state audit. This finite
# set does not bound errors elsewhere. In a separate GERG hydrogen
# regression at 60 K and 0.1 MPa, a 75 mol% methane feed in hydrogen
# has a liquid crossing with $C_v=-53.94$ J/(mol K). The selector raises
# a convergence error because the scan finds no locally admissible root.
# Phase splitting, solids, or other
# unphysical roots can still affect interpretation. See the [performance
# guide](../../docs/performance.md) for environment and reproduction commands.
