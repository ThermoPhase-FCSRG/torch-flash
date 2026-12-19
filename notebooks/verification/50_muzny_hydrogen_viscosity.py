# %% [markdown]
# # Dynamic viscosity of normal hydrogen
#
# Does `torch-flash` reproduce the three published check values at 40 K?
# How closely does it agree with CoolProp and NeqSim at the same temperature
# $T$ and mass density $\rho$?
#
# [Muzny, Huber and Kazakov (2013)](https://doi.org/10.1021/je301273j)
# give the dilute, linear and higher-order terms in Eqs. (3)-(7) and (9),
# with coefficients in Tables 2-4. Their sum gives the dynamic viscosity
# $\eta(T,\rho)=\eta_0(T)+\eta_1(T)\rho+\Delta\eta_h(T,\rho)$.
# We use the [2022 erratum](https://doi.org/10.1021/acs.jced.2c00523)
# for the viscosity virial coefficient, the powers $(T^*)^{-i}$ and the
# density scale $\rho_{\rm sc}=90.909090909$ kg/m³.
# The check values and software outputs provide numerical verification.
# The comparisons cover fluid states within the published range from the
# triple point to 1000 K at pressures up to 200 MPa.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display
from matplotlib.colors import LogNorm

import torch_flash as tf

cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1)
model = tf.load_model_parameters("transport.muzny-2013-normal-hydrogen")
print(model.identifier, model.version)
print(
    f"torch-flash {tf.__version__}, PyTorch {torch.__version__}, {cfg.device}, {cfg.dtype}"
)

# %% [markdown]
# ## Check the dilute limit and two dense states
#
# The function takes $T$ in K and $\rho$ in kg/m³ and returns viscosity in Pa·s.
# One temperature applies to all three densities. We convert to µPa·s and
# allow half a unit in the last digit of each
# [published value](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=934278).

# %%
density = cfg.tensor([0.0, 50.0, 100.0])
eta = tf.evaluate_muzny_normal_hydrogen_viscosity(cfg.tensor(40.0), density)
published = np.array([1.9772, 5.9905, 49.034])
difference = 1e6 * eta.numpy() - published
assert np.all(np.abs(difference) <= [5e-5, 5e-5, 5e-4])
display(
    pd.DataFrame(
        {
            "Density (kg/m³)": density.numpy(),
            "Erratum (µPa·s)": [f"{value:.5g}" for value in published],
            "torch-flash (µPa·s)": 1e6 * eta.numpy(),
            "Difference (µPa·s)": difference,
        }
    )
)

# %% [markdown]
# ## Compare the three implementations at identical states
#
# The [generator](../../scripts/generate_muzny_reference.py) obtains each
# density from CoolProp (`HEOS::Hydrogen`) at specified $T,P$. It rejects
# two-phase states and checks that $P(T,\rho)$ reproduces the input pressure
# within $10^{-10}$ relative tolerance. A [Java adapter](../../scripts/MuznyReferenceProbe.java)
# supplies that same density to NeqSim's `MuznyViscosityMethod`. This isolates
# the viscosity calculation from differences between density solvers.
#
# To regenerate the [reference data](../../tests/data/muzny_hydrogen_viscosity.csv),
# run `pixi run -e benchmarks python scripts/generate_muzny_reference.py`
# from the repository root.

# %%
root = next(
    p for p in (Path.cwd(), *Path.cwd().parents) if (p / "src/torch_flash").is_dir()
)
bank = pd.read_csv(
    root / "tests/data/muzny_hydrogen_viscosity.csv", float_precision="round_trip"
)
temperature = bank["temperature_K"]
rho = bank["mass_density_kg_m3"]
pressure = bank["pressure_Pa"]
residual = bank["pressure_residual_Pa"].abs() / pressure
assert len(bank) == 276 and temperature.nunique() == 23
assert (residual <= 1e-10).all()
print(
    f"CoolProp {bank.coolprop_version.unique().item()}, "
    f"NeqSim {bank.neqsim_version.unique().item()}"
)
print(
    f"{len(bank)} states, {temperature.min():g} to {temperature.max():g} K, "
    f"{pressure.min() / 1e6:g} to {pressure.max() / 1e6:g} MPa"
)
print(f"Maximum relative HEOS pressure residual = {residual.max():.3e}")

# %%
t = cfg.tensor(temperature.to_numpy())
density_ref = cfg.tensor(rho.to_numpy())
eta = tf.evaluate_muzny_normal_hydrogen_viscosity(t, density_ref)
viscosity = pd.DataFrame(
    {
        "torch-flash": eta.numpy(),
        "CoolProp": bank["coolprop_viscosity_Pa_s"],
        "NeqSim": bank["neqsim_viscosity_Pa_s"],
    }
)
assert (np.isfinite(viscosity) & (viscosity > 0)).all().all()

# %% [markdown]
# ## When the input is pressure
#
# For the same 276 states, we select the stable molar-volume root of the
# [Leachman et al. (2009)](https://doi.org/10.1063/1.3160306) equation of
# state for normal hydrogen and convert molar volume to mass density.
# We check pressure closure and compare with the reference densities before
# evaluating the viscosity. The plots below retain the common input densities.

# %%
eos = tf.leachman_normal_hydrogen(dtype=cfg.dtype, device=cfg.device)
p = cfg.tensor(pressure.to_numpy())
volume = eos.molar_volume(t, p, phase="stable")
density_tp = eos.molar_mass / volume
p_check = eos.pressure(t, volume)
torch.testing.assert_close(p_check, p, rtol=1e-10, atol=0)
torch.testing.assert_close(density_tp, density_ref, rtol=1e-10, atol=0)
eta_tp = tf.evaluate_muzny_normal_hydrogen_viscosity(t, density_tp)
torch.testing.assert_close(eta_tp, eta, rtol=1e-10, atol=0)
print(
    f"Maximum relative Leachman pressure residual = {((p_check - p) / p).abs().max():.3e}"
)
print(
    f"Maximum relative density difference = {(density_tp / density_ref - 1).abs().max():.3e}"
)
print(f"Maximum relative viscosity difference = {(eta_tp / eta - 1).abs().max():.3e}")

# %% [markdown]
# ## Viscosity along four isotherms
#
# The curves span the sampled density range of each isotherm. At 20 K
# the curve covers only the liquid states from 0.1 to 10 MPa. The vapor
# state at 0.01 MPa enters the statistics below. Drawing a continuous line
# between vapor and liquid would cross the two-phase region.

# %%
isotherms = [20, 40, 300, 1000]
selected = temperature.isin(isotherms) & ((temperature != 20) | (pressure >= 1e5))
bounds = rho[selected].groupby(temperature).agg(["min", "max"]).loc[isotherms]
grid = np.linspace(bounds["min"], bounds["max"], 200, axis=1)
curves = tf.evaluate_muzny_normal_hydrogen_viscosity(
    cfg.tensor(isotherms)[:, None], cfg.tensor(grid)
)
assert torch.isfinite(curves).all() and (curves > 0).all()

fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), layout="constrained")
for i, (ax, temp) in enumerate(zip(axes.flat, isotherms, strict=True)):
    rows = selected & (temperature == temp)
    ax.plot(
        grid[i], 1e6 * curves[i].numpy(), color="#193c59", lw=2, label="torch-flash"
    )
    ax.scatter(
        rho[rows],
        1e6 * viscosity.loc[rows, "CoolProp"],
        facecolors="white",
        edgecolors="#007965",
        s=40,
        lw=1.5,
        label="CoolProp",
        zorder=3,
    )
    ax.scatter(
        rho[rows],
        1e6 * viscosity.loc[rows, "NeqSim"],
        marker="x",
        color="#bb4916",
        s=32,
        lw=1.5,
        label="NeqSim",
        zorder=4,
    )
    ax.set_title("20 K, liquid" if temp == 20 else f"{temp} K")
    ax.grid(alpha=0.2)
    ax.set_axisbelow(True)
    ax.set_xlabel("Mass density (kg/m³)")
    ax.set_ylabel("Dynamic viscosity (µPa·s)")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
plt.show()

# %% [markdown]
# ## Relative differences over all 276 states
#
# For each reference $j$, we report
# $d_j=(\eta-\eta_j)/\eta_j$, where $\eta$ is the torch-flash result.
# The left panel shows parts per million and the right panel shows percent.
# Each marker represents one homogeneous state.

# %%
references = viscosity[["CoolProp", "NeqSim"]]
delta = references.rsub(viscosity["torch-flash"], axis=0) / references
fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
for ax, name, factor, unit in zip(
    axes, references.columns, (1e6, 100), ("ppm", "%"), strict=True
):
    ax.axhline(0, color="#728197", lw=0.9, zorder=0)
    points = ax.scatter(
        rho,
        factor * delta[name],
        c=temperature,
        norm=LogNorm(),
        cmap="viridis",
        s=21,
        edgecolors="#223447",
        linewidths=0.25,
    )
    ax.set(
        title=f"Relative to {name}",
        xlabel="Mass density (kg/m³)",
        ylabel=f"Relative difference ({unit})",
    )
colorbar = fig.colorbar(points, ax=axes, label="Temperature (K)")
colorbar.set_ticks([15, 30, 100, 300, 1000], labels=["15", "30", "100", "300", "1000"])
plt.show()

# %%
display(
    pd.DataFrame(
        {
            "Mean absolute relative difference (%)": 100 * delta.abs().mean(),
            "Maximum absolute relative difference (%)": 100 * delta.abs().max(),
        }
    ).style.format("{:.5g}")
)
worst = delta["NeqSim"].abs().idxmax()
assert worst == delta["CoolProp"].abs().idxmax()
print(
    f"Both maximum absolute relative differences occur at "
    f"{temperature[worst]:g} K and {pressure[worst] / 1e6:g} MPa."
)
display((1e6 * viscosity.loc[worst]).to_frame("Dynamic viscosity (µPa·s)"))

# %% [markdown]
# ## Which term accounts for the difference?
#
# In Eqs. (5)-(7), the linear contribution is
# $\eta_0 B_\eta^* N_A \sigma^3 \rho/M$ for $\sigma$ in meters and $M$ in
# kg/mol. The erratum specifies $N_A=6.022137\times10^{23}$ mol⁻¹.
# [CoolProp 8.0.0](https://github.com/CoolProp/CoolProp/blob/v8.0.0/src/Backends/Helmholtz/TransportRoutines.cpp#L134)
# uses $6.02214129\times10^{23}$ mol⁻¹.
# [NeqSim 3.16.0](https://github.com/equinor/neqsim/blob/v3.16.0/src/main/java/neqsim/physicalproperties/methods/commonphasephysicalproperties/viscosity/MuznyViscosityMethod.java#L60-L67)
# uses the numerical product of $\sigma^3$ in nm³ and $\rho$ in kg/m³.
# If the two conventions differ only in how they scale the linear term,
# the ratio $(\eta_{\rm NeqSim}-\eta) / (\eta_1\rho)_{\rm CoolProp}$
# should be constant across temperatures and densities.

# %%
linear = bank["coolprop_initial_density_Pa_s"]
assert (linear != 0).all()
ratio = (viscosity["NeqSim"] - viscosity["torch-flash"]) / linear
print(f"Ratio range across all states = {ratio.min():.10f} to {ratio.max():.10f}")

# %% [markdown]
# At 40 K, `torch-flash` reproduced all three values in the erratum to the
# last reported digit. Both absolute relative differences peaked at 15 K
# and 0.1 MPa, reaching 0.188 ppm for CoolProp and 162.6% for NeqSim.
# The ratio rounded to 2.347448 at all 276 states, consistent with a
# difference in how the implementations scale the linear term.
#
# Using the native Leachman density instead changed the viscosity by less
# than $10^{-10}$ in relative terms. Both checks compare implementations.
# The companion validation study compares predictions with measurements.
# Muzny et al. omit critical enhancement, so the state at 33.15 K and
# 1.3 MPa tests numerical agreement only.
