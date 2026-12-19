# %% [markdown]
# # Normal hydrogen viscosity against four experimental series
#
# How well does the [Muzny, Huber and Kazakov correlation](https://doi.org/10.1021/je301273j)
# predict viscosity at the measured temperatures and pressures? We use
# Eqs. (3)-(7) and (9), Tables 2-4 and the [2022 erratum](https://doi.org/10.1021/acs.jced.2c00523).
# The [Leachman et al. equation of state](https://doi.org/10.1063/1.3160306)
# supplies the mass density. All four series postdate the 2013 regression.
# We compare six torch-flash predictions without fitting any coefficients.
#
# - [Sakoda et al. (2015)](https://trc.nist.gov/ThermoML/10.1016/j.jct.2015.04.028.html),
#   vibrating wire, all 20 hydrogen measurements from NIST ThermoML.
# - [Betken et al. (2024)](https://doi.org/10.1007/s10765-023-03328-6),
#   two capillaries, Table 10. The unstarred viscosities use the authors'
#   measured hydrogen-to-helium ratio. Their slip correction uses a viscosity
#   correlation, so this comparison is partly model dependent.
# - [Owuna et al. (2024)](https://doi.org/10.1007/s10765-024-03394-4),
#   capillary tube, Table 6. We keep all printed rows, including three at the
#   same reported temperature and pressure.
# - [Betken et al. (2025)](https://doi.org/10.1007/s10765-024-03492-3),
#   rotating body, Table 8. The authors used correlation sensitivities to
#   propagate measurement uncertainty. We exclude zero-density extrapolations.
#
# The Springer tables are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
# We selected pure hydrogen and converted the tabulated values to SI.
# We assume normal hydrogen for commercial samples without a specified spin ratio.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display

import torch_flash as tf

cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1)
eos = tf.leachman_normal_hydrogen()
parameters = tf.load_model_parameters("muzny")
print(
    f"torch-flash {tf.__version__}, PyTorch {torch.__version__}, {cfg.device}, {cfg.dtype}"
)
print(eos.metadata.model, parameters.identifier, parameters.version)

# %% [markdown]
# ## Measurements and uncertainties
#
# The [Springer extractor](../../scripts/extract_hydrogen_viscosity.py) and
# [ThermoML extractor](../../scripts/extract_thermoml_hydrogen_viscosity.py)
# preserve the reported order. We use the authors' expanded uncertainties $U$
# with coverage factor $k=2$. For Sakoda et al., $U=0.014\eta_{\rm exp}$.
# The archive compiler's separate 95% estimate is retained in the input.

# %%
root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "pixi.toml").is_file())
data = root / "tests/data"
measurements = pd.concat(
    [
        pd.read_csv(data / file, float_precision="round_trip")
        for file in (
            "hydrogen_viscosity_experiments.csv",
            "nist_thermoml_hydrogen_viscosity.csv",
        )
    ],
    ignore_index=True,
)
labels = {
    "sakoda2015": "Sakoda et al. (2015)",
    "betken2024": "Betken et al. (2024)",
    "owuna2024": "Owuna et al. (2024)",
    "betken2025": "Betken et al. (2025)",
}
observed = measurements["viscosity_Pa_s"]
uncertainty = measurements["expanded_uncertainty_Pa_s"]
assert (observed > 0).all() and (uncertainty > 0).all()
assert measurements.groupby("source").size().reindex(labels).tolist() == [
    20,
    21,
    57,
    97,
]
display(
    measurements.groupby("source")[["temperature_K", "pressure_Pa"]].agg(["min", "max"])
)

# %% [markdown]
# ## Predict from temperature and pressure
#
# The inputs are temperature in K and absolute pressure in Pa. We select
# the stable molar-volume root and require relative pressure closure within
# $10^{-10}$. All measured temperatures exceed the critical temperature of
# normal hydrogen. The viscosity function takes mass density in kg/m³ and
# returns Pa·s. The tabulated densities are calculated quantities and do
# not enter the prediction.

# %%
temperature = cfg.tensor(measurements["temperature_K"].to_numpy())
pressure = cfg.tensor(measurements["pressure_Pa"].to_numpy())
volume = eos.molar_volume(temperature, pressure, phase="stable")
assert torch.all(temperature > eos.critical_temperature) and torch.all(volume > 0)
closure = (eos.pressure(temperature, volume) / pressure - 1).abs()
assert closure.max() <= 1e-10
rho = eos.molar_mass / volume
eta = tf.evaluate_muzny_normal_hydrogen_viscosity(
    temperature, rho, parameter_set=parameters
)
assert torch.isfinite(eta).all() and (eta > 0).all()
print(f"Maximum relative pressure residual = {closure.max():.3e}")

# %% [markdown]
# ## Viscosity along the measured isotherms
#
# Markers show measured values and bars show $U$. Each line uses the mean
# temperature of one experimental isotherm over its measured pressure range.
# We use the individual temperatures for all error calculations.

# %%
measurements["isotherm"] = measurements["temperature_K"].round()
groups = measurements.groupby(["source", "isotherm"])
isotherms = groups.agg(
    temperature=("temperature_K", "mean"),
    lower=("pressure_Pa", "min"),
    upper=("pressure_Pa", "max"),
)
curve_t = cfg.tensor(isotherms.temperature.to_numpy())[:, None]
curve_p = cfg.tensor(np.linspace(isotherms.lower, isotherms.upper, 48, axis=1))
curve_v = eos.molar_volume(curve_t, curve_p, phase="stable")
torch.testing.assert_close(eos.pressure(curve_t, curve_v), curve_p, rtol=1e-10, atol=0)
curve_eta = tf.evaluate_muzny_normal_hydrogen_viscosity(
    curve_t, eos.molar_mass / curve_v
)
assert torch.isfinite(curve_eta).all() and (curve_eta > 0).all()

# %%
colors = ["#174973", "#008477", "#c15c16", "#7753a2", "#ae3657", "#6c7214", "#286eac"]
fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), layout="constrained", dpi=140)
for ax, (source, label) in zip(axes.flat, labels.items(), strict=True):
    for color, key in zip(colors, isotherms.loc[source].index, strict=False):
        series = groups.get_group((source, key))
        j = isotherms.index.get_loc((source, key))
        ax.plot(
            curve_p[j].numpy() / 1e6,
            curve_eta[j].numpy() * 1e6,
            color=color,
            label=f"{curve_t[j, 0]:.2f} K",
            lw=1.7,
        )
        ax.errorbar(
            series.pressure_Pa / 1e6,
            1e6 * series.viscosity_Pa_s,
            yerr=1e6 * series.expanded_uncertainty_Pa_s,
            fmt="o",
            ms=4,
            mfc="white",
            color=color,
            capsize=2,
            elinewidth=0.9,
        )
    ax.set_title(label, loc="left", fontweight="bold")
    ax.set(xlabel="Pressure (MPa)", ylabel="Dynamic viscosity (µPa·s)")
    ax.grid(alpha=0.2)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False, fontsize=9)
fig.suptitle(
    "Muzny predictions (lines) and measurements with expanded uncertainty (k = 2)"
)
plt.show()

# %% [markdown]
# ## How large are the deviations relative to the reported uncertainty?
#
# The shaded band covers $|\eta-\eta_{\rm exp}|\leq U$. This is a
# descriptive comparison. The denominator accounts for measurement
# uncertainty only. Values outside the band are listed below.

# %%
relative = 100 * (eta.numpy() / observed - 1)
scaled = (eta.numpy() - observed) / uncertainty
fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), layout="constrained", dpi=140)
for ax, (source, label) in zip(axes.flat, labels.items(), strict=True):
    subset = measurements.source == source
    x, y = measurements.loc[subset, "pressure_Pa"] / 1e6, scaled[subset]
    ax.axhspan(-1, 1, color="#e4f2ef", zorder=0)
    ax.axhline(0, color="#63867e", lw=0.9)
    ax.scatter(
        x,
        y,
        c=np.where(y.abs() > 1, "#b6401b", "#174973"),
        s=26,
        edgecolors="white",
        linewidths=0.5,
        zorder=3,
    )
    ax.set_title(f"{label}   ·   {(y.abs() <= 1).sum()}/{len(y)} within U", loc="left")
    ax.set(
        xlabel="Pressure (MPa)", ylabel=r"$(\eta-\eta_{\rm exp})/U$", ylim=(-1.48, 1.48)
    )
    ax.grid(alpha=0.2)
plt.show()

# %%
comparison = measurements[["source", "temperature_K", "pressure_Pa"]].copy()
comparison["observed_µPa_s"] = 1e6 * observed
comparison["predicted_µPa_s"] = 1e6 * eta.numpy()
comparison["deviation_percent"] = relative
comparison["within_U"] = scaled.abs() <= 1
display(comparison.loc[~comparison.within_U].round(5))

# %% [markdown]
# ## Relative deviations by study
#
# The signed deviation is $100(\eta/\eta_{\rm exp}-1)$. Each row has equal
# weight, including repeat measurements. The mean of the absolute deviations
# is the average absolute relative deviation (AARD), in percent.
# [Frozen software predictions](../../scripts/generate_muzny_reference.py)
# use CoolProp HEOS densities for both external viscosity calculations.
# Their order, state inputs and densities are checked before comparison.

# %%
reference = pd.read_csv(
    data / "muzny_experimental_states.csv", float_precision="round_trip"
)
assert reference[["temperature_K", "pressure_Pa"]].equals(
    measurements[["temperature_K", "pressure_Pa"]]
)
np.testing.assert_allclose(
    reference.mass_density_kg_m3, rho.numpy(), rtol=1e-10, atol=0
)
predictions = pd.DataFrame(
    {
        "torch-flash": eta.numpy(),
        f"CoolProp {reference.coolprop_version.unique().item()}": reference.coolprop_viscosity_Pa_s,
        f"NeqSim {reference.neqsim_version.unique().item()}": reference.neqsim_viscosity_Pa_s,
    }
)
errors = 100 * (predictions.div(observed, axis=0) - 1)
summary = errors.abs().groupby(measurements.source).mean().reindex(labels)
summary.loc["All rows"] = errors.abs().mean()
display(summary.rename_axis("AARD (%)").round(5))
display(
    comparison.groupby("source")
    .agg(
        count=("within_U", "size"),
        bias_percent=("deviation_percent", "mean"),
        max_abs_percent=("deviation_percent", lambda s: s.abs().max()),
        within_U=("within_U", "sum"),
    )
    .round(5)
)
main = measurements.is_reproducibility_check.ne(1)
print(f"Without 11 flagged repeats, AARD = {relative[main].abs().mean():.4f}%")
other = measurements.source != "betken2024"
print(f"Without Betken (2024), AARD = {relative[other].abs().mean():.4f}%")
print(f"Within reported U = {comparison.within_U.sum()}/{len(comparison)}")

# %% [markdown]
# ## Which torch-flash model best represents these measurements?
#
# We use the same 195 temperatures and pressures and keep the published
# coefficients fixed. Only Muzny was developed specifically for normal
# hydrogen. The other predictions test extrapolation to this fluid.
#
# - [Lohrenz, Bray and Clark](https://doi.org/10.2118/915-PA) use molar
#   density, while [Lee, Gonzalez and Eakin](https://doi.org/10.2118/1340-PA)
#   use mass density. Both densities come from the same Leachman volume.
# - [One-parameter friction theory](https://doi.org/10.1016/S0378-3812%2800%2900474-X)
#   uses its own stable SRK or PR76 root and the default n-alkane estimate
#   of characteristic viscosity (Eq. 21). For both variants and LBC we
#   supply $V_c=1/15508$ m³/mol from Leachman et al., Table 7.
# - [Pedersen corresponding states](https://doi.org/10.1016/0009-2509%2884%2987009-8)
#   uses the vapor root of the methane reference equation. The mapped
#   temperatures exceed the 423 K upper limit of the
#   [methane correlation](https://doi.org/10.1016/0011-2275%2875%2990010-7).
#   The heavy-oil blend reduces to this same prediction here.

# %%
components = tf.component_set(("hydrogen",))
vc = eos.critical_density.reciprocal().reshape(1)
keys = [("owuna2024", 283), ("betken2025", 373)]
rows = [isotherms.index.get_loc(key) for key in keys]
at_measurements = {"Muzny": eta}
lines = {"Muzny": curve_eta[rows]}
# Evaluate each model at the measured states and on two plotting grids.
for t, p, molar_volume, models in (
    (temperature, pressure, volume, at_measurements),
    (curve_t[rows], curve_p[rows], curve_v[rows], lines),
):
    z = torch.ones_like(p)[..., None]
    for name, factory in (
        ("Friction (PR76)", tf.peng_robinson_1976),
        ("Friction (SRK)", tf.soave_redlich_kwong),
    ):
        cubic = factory(components)
        v = cubic.molar_volume(t, p, z, phase="stable")
        torch.testing.assert_close(cubic.pressure(t, v, z), p, rtol=1e-10, atol=0)
        models[name] = tf.friction_theory_viscosity(
            t, p, z, cubic, phase="stable", critical_volume=vc
        )
    models["LBC"] = tf.lbc_viscosity(
        t, molar_volume.reciprocal(), z, components, critical_volume=vc
    )
    models["Pedersen"] = tf.corresponding_states_viscosity(
        t, p, z, components, phase="vapor"
    )
    models["Lee"] = tf.lee_gas_viscosity(
        t, eos.molar_mass / molar_volume, eos.molar_mass
    )
    torch.testing.assert_close(
        tf.heavy_oil_corresponding_states_viscosity(t, p, z, components, phase="vapor"),
        models["Pedersen"],
        atol=0,
        rtol=0,
    )
    assert all(torch.isfinite(mu).all() and (mu > 0).all() for mu in models.values())
native = pd.DataFrame({name: mu.numpy() for name, mu in at_measurements.items()})

# %%
all_mu = pd.concat([native, predictions.iloc[:, 1:]], axis=1)
deviations = 100 * (all_mu.div(observed, axis=0) - 1)
within = all_mu.sub(observed, axis=0).abs().le(uncertainty, axis=0)
metrics = pd.DataFrame(
    {
        "Bias (%)": deviations.mean(),
        "AARD (%)": deviations.abs().mean(),
        "Max. abs. (%)": deviations.abs().max(),
        "Within U": within.sum(),
    }
)
display(metrics.round(5))
by_study = deviations.abs().groupby(measurements.source).mean().reindex(labels)
display(by_study.rename(index=labels).T.rename_axis("AARD (%)").round(4))

# %% [markdown]
# The curves use the mean temperature of each isotherm. Filled symbols
# identify the models. The triangles alternate along the two friction
# curves so that both remain visible where they overlap. Open circles and
# error bars show measurements and expanded uncertainties. The lower panels
# enlarge the same isotherms with the Lee curve outside the vertical range.

# %%
fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), layout="constrained", dpi=150)
styles = {
    "Muzny": ("D", "-", 3),
    "Friction (PR76)": ("^", "-", 1),
    "Friction (SRK)": ("v", "--", 7),
    "LBC": ("s", "-.", 4),
    "Pedersen": ("P", ":", 9),
    "Lee": ("X", "-", 5),
}
for column, key in enumerate(keys):
    series = groups.get_group(key).sort_values("pressure_Pa")
    x = series.pressure_Pa / 1e6
    y = series.viscosity_Pa_s * 1e6
    u = series.expanded_uncertainty_Pa_s * 1e6
    for ax in axes[:, column]:
        for j, (name, (symbol, style, offset)) in enumerate(styles.items()):
            ax.plot(
                curve_p[rows[column]].numpy() / 1e6,
                1e6 * lines[name][column].numpy(),
                color=colors[j],
                ls=style,
                lw=1.8,
                marker=symbol,
                ms=7.8 if symbol in "^vPX" else 6.4,
                mec="white",
                mew=0.75,
                markevery=(offset, 12),
                label=name,
            )
        ax.errorbar(
            x,
            y,
            yerr=u,
            fmt="o",
            ms=4.5,
            color="#283447",
            mfc="white",
            capsize=2,
            elinewidth=1,
            label="Measured ± U",
            zorder=5,
        )
        ax.grid(alpha=0.18)
        ax.set_ylabel("Dynamic viscosity (µPa·s)")
    axes[0, column].set_title(
        f"{labels[key[0]]}   ·   {series.temperature_K.mean():.2f} K", loc="left"
    )
    lower = 1e6 * native.drop(columns="Lee").loc[series.index].min().min()
    axes[1, column].set(
        xlabel="Pressure (MPa)", ylim=(lower - 0.12, (y + u).max() + 0.12)
    )
handles, names = axes[0, 0].get_legend_handles_labels()
fig.legend(
    handles,
    names,
    loc="outside upper center",
    ncols=7,
    frameon=False,
    fontsize=10,
    columnspacing=1.3,
    handlelength=2.6,
    handletextpad=0.55,
)
plt.show()

# %% [markdown]
# ## Interpretation
#
# Among the six torch-flash predictions, Muzny had the lowest AARD in each
# series. Friction theory with PR76 had the next lowest pooled AARD
# (6.4511%) and fell within $U$ for 27 of 195
# measurements. The corresponding count for Muzny was 191. Lee predicted
# higher viscosities than measured at every state. LBC and Pedersen predicted
# lower values throughout. These results concern pure hydrogen only.
#
# The Leachman-Muzny calculation gave an AARD of 0.2713% across 195 rows
# at 213.08-573.48 K and 0.0989-28.73 MPa. The four deviations outside the
# authors' expanded uncertainty came from Sakoda et al. at 296.26 and
# 573.48 K. The largest absolute deviation was 1.7783% at 573.48 K and
# 0.503 MPa. Excluding the 11 designated checks gave an AARD of 0.2769%.
#
# The average depends on the number of observations per series. The
# comparison does not establish accuracy in liquid hydrogen, near the
# critical point or above 28.73 MPa. The
# [verification study](../verification/50_muzny_hydrogen_viscosity.ipynb)
# examines the density dependence of the software results separately.
