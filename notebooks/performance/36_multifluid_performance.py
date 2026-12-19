# %% [markdown]
# # GERG and EOS-CG performance from a single root to two GPUs
#
# Which parts of a Helmholtz mixture calculation benefit from reusing work?
# We compare two versions of torch-flash at identical inputs and precision.
# The baseline includes the earlier cubic and property optimizations in
# study 35. The two models use their own coefficients throughout. Independent
# teqp reference values check the thermodynamic kernels. The timing ratios
# compare only the two torch-flash versions.
#
# For the 320 K methane and CO₂ feed, the scalar stable-volume
# calculation sped up by a factor of 23 to 25 on one CPU thread. The magnitude depends on the
# operation. The larger mixtures benefited most in the pressure test,
# while binary pressure became slower for some inputs.
#
# The [benchmark](../../scripts/benchmark_multifluid.py) measures complete
# calls in float64 on one CPU thread or one NVIDIA RTX A5000 (24 GiB).
# The [scaling runs](../../scripts/benchmark_scaling.py) use up to eight
# physical cores on one of two Xeon Silver 4216 processors or both GPUs.
# The [performance guide](../../docs/performance.md) gives the commands.
# We report warm medians with interquartile ranges (IQR). The raw files
# retain the first call, including any lazy initialization inside it.
# Synchronized GPU times exclude transfers of the resident inputs.

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display

import torch_flash as tf
from torch_flash.initialization import wilson_k_values

root = next(
    p for p in (Path.cwd(), *Path.cwd().parents) if (p / "src/torch_flash").is_dir()
)
data = root / "notebooks/performance/results/multifluid"
cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1)
models = {"GERG": tf.gerg2008, "EOSCG": tf.eoscg2021}
labels = {"GERG": "GERG-2008", "EOSCG": "EOS-CG-2021"}
colors = {"GERG": "#125877", "EOSCG": "#ab411d"}
plt.rcParams.update(
    {"axes.spines.top": False, "axes.spines.right": False, "font.size": 10}
)


def read(stem):
    return json.loads((data / f"{stem}.json").read_text())


setup = read("gpu1")["config"]
print("Timed runs", {k: setup[k] for k in ["python", "torch", "cuda", "dtype"]})
print("Live checks", tf.__version__, "with PyTorch", torch.__version__)

# %% [markdown]
# ## 1. Check the thermodynamic kernels
#
# [Kunz and Wagner (2012)](https://doi.org/10.1021/je300655b),
# Eqs. (10), (14) to (18), and [Neumann et al. (2023)](https://doi.org/10.1007/s10765-023-03263-6),
# Eqs. (3) to (9) and Table 1, define the mixture terms and pressure.
# At fixed composition, reduced temperature $\tau=T_r/T$ stays constant
# throughout a density solve. The residual Helmholtz energy and pressure obey
#
# $$\alpha^r=\sum_i x_i\alpha_i^r+
# \sum_{i<j} x_i x_j F_{ij}\alpha_{ij}^r,\qquad
# p=\rho RT(1+\delta\alpha^r_\delta),\qquad\delta=\rho/\rho_r.$$
#
# The implementation prepares temperature powers and pair weights once per
# solve. It evaluates the density-dependent factors at each candidate root.
# For fixed departure coefficients in eager execution, it skips all-zero
# rows. A zero coefficient can have a nonzero derivative. The trainable and
# compiled paths therefore retain all upper-triangular pairs.
#
# We compare a ternary GERG state with the
# [independent regression point](../../tests/test_named_multiparameter.py)
# and 36 EOS-CG states with the
# [teqp 0.23.2 reference table](../../tests/data/eoscg2021_co2_h2_teqp_reference.csv).
# The reference uses EOS-CG-2021 coefficients. The curves represent
# homogeneous states and can include unstable portions of an isotherm.

# %%
for key, factory in models.items():
    full = factory()
    rows = full.departure_n.ne(0).any(-1).triu(1)
    print(
        labels[key], len(full.names), "species,", int(rows.sum()), "nonzero upper pairs"
    )

gerg = tf.gerg2008(("carbon_dioxide", "nitrogen", "methane"))
z = cfg.tensor([0.7, 0.1, 0.2])
t, rho = cfg.tensor(280.0), cfg.tensor(5000.0)
torch.testing.assert_close(
    gerg.alpha_residual(t, rho, z),
    cfg.tensor(-0.4537589230201591),
    rtol=2e-14,
    atol=1e-15,
)
torch.testing.assert_close(
    gerg.pressure(t, rho.reciprocal(), z),
    cfg.tensor(6999416.730999984),
    rtol=2e-14,
    atol=1e-7,
)
ref = pd.read_csv(
    root / "tests/data/eoscg2021_co2_h2_teqp_reference.csv",
    float_precision="round_trip",
)
assert len(ref) == 36
cg = tf.eoscg2021(("carbon_dioxide", "hydrogen"))
t, rho, co2 = (
    cfg.tensor(ref[k].to_numpy())
    for k in ("temperature_K", "molar_density_mol_m3", "co2_mole_fraction")
)
feed = torch.stack([co2, 1 - co2], dim=-1)
computed = cg.pressure(t, rho.reciprocal(), feed)
target = cfg.tensor(ref.pressure_Pa.to_numpy())
torch.testing.assert_close(computed, target, rtol=3e-14, atol=2e-7)
torch.testing.assert_close(
    cg.alpha_residual(t, rho, feed),
    cfg.tensor(ref.alpha_residual.to_numpy()),
    rtol=3e-14,
    atol=2e-15,
)
print(
    f"Maximum absolute EOS-CG pressure difference {(computed - target).abs().max():.3g} Pa"
)
print(f"Maximum relative pressure difference {(computed / target - 1).abs().max():.3g}")

# %% [markdown]
# We plot the 300 and 350 K isotherms on a common linear scale.
# The checks above also include 250 K. For 90 mol% CO₂ at 250 K and
# 10 kmol/m³, both codes predict an unphysical pressure of about
# -24.5 GPa. Agreement at this point tests the implementation only.

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.7, 3.8), sharey=True, layout="constrained")
densities = torch.linspace(250, 10000, 160, **cfg.tensor_options)
for ax, (temperature, group) in zip(
    axes, ref[ref.temperature_K >= 300].groupby("temperature_K"), strict=True
):
    for color, (fraction, part) in zip(
        ["#125877", "#00856d", "#ab411d"],
        group.groupby("co2_mole_fraction"),
        strict=True,
    ):
        pressure = cg.pressure(
            cfg.tensor(temperature),
            densities.reciprocal(),
            cfg.tensor([fraction, 1 - fraction]),
        )
        ax.plot(
            densities / 1000, pressure / 1e6, color=color, label=f"{fraction:.0%} CO₂"
        )
        ax.scatter(
            part.molar_density_mol_m3 / 1000,
            part.pressure_Pa / 1e6,
            facecolors="white",
            edgecolors=color,
            s=28,
            zorder=3,
        )
    ax.set(
        title=f"{temperature:.0f} K",
        xlabel="Molar density (kmol/m³)",
        xticks=[0, 2, 4, 6, 8, 10],
    )
    ax.grid(axis="y", alpha=0.2)
axes[0].set_ylabel("Pressure (MPa)")
axes[0].legend(frameon=False)
fig.suptitle(
    "EOS-CG-2021 for CO₂ + H₂    /    lines from torch-flash, circles from teqp",
    fontsize=13,
)
plt.show()

# %% [markdown]
# ## 2. Check branch selection and derivatives
#
# The [root audit](../../scripts/verify_multifluid.py) covers 160 binary
# and ternary states at 230 to 375 K and 1 to 15 MPa. It includes the hydrogen
# update to GERG. The scalar solver evaluates 96 points on a logarithmic
# grid together, refines sign changes with safeguarded secant steps and
# bisects unresolved brackets. If no root passes, a second scan halves
# the grid spacing. The acceptance limit on relative pressure error
# remains $10^{-8}$. A finite grid can still miss close crossings.
#
# Scalar stable-root selection compares residual Gibbs energies at the
# accepted crossings. The batch solver compares the outer roots found by
# its seeds and retries failed states individually. These choices can
# differ for extrapolated states with additional interior roots.

# %%
audit = []
for old, new in zip(
    read("before_roots")["rows"], read("after_roots")["rows"], strict=True
):
    identity = ["family", "T_K", "P_MPa", "components", "composition"]
    assert all(old[k] == new[k] for k in identity)
    assert new["converged"] and abs(new["relative_pressure_error"]) <= 1e-8
    change = abs(new["volume"] / old["volume"] - 1) if old["converged"] else np.nan
    audit.append({**new, "relative_volume_change": change})
roots = pd.DataFrame(audit)
assert len(roots) == 160
common = roots.relative_volume_change.dropna()
assert len(common) == 159 and common.max() < 3e-12
print(
    f"Maximum relative volume change over {len(common)} paired roots {common.max():.3g}"
)
print(
    f"Maximum relative pressure error {roots.relative_pressure_error.abs().max():.3g}"
)
display(
    roots.loc[
        roots.relative_volume_change.isna() | (roots.cv <= 0) | (roots.dp_drho <= 0),
        [
            "family",
            "components",
            "composition",
            "T_K",
            "P_MPa",
            "volume",
            "cv",
            "dp_drho",
            "relative_pressure_error",
        ],
    ].reset_index(drop=True)
)

# %% [markdown]
# The refined grid recovered a dense root for equimolar CO₂ + water
# at 300 K and 4 MPa. Two CO₂-rich EOS-CG states at 250 K, 4 and 15 MPa
# have negative $C_v$ in both versions. These roots fail a local
# thermal stability condition even though they close pressure. We keep
# them visible in the audit. A root labeled **stable** here is a Gibbs
# comparison among the candidates. It does not certify a physical phase
# or establish global stability.
#
# The following live check differentiates the same simple root in both
# directions and compares it with the reciprocal isothermal pressure slope.
# Two differentiable Newton corrections recover the local first and
# second derivatives after the numerical search. A root switch or a
# vanishing pressure slope invalidates the simple-root argument.

# %%
for key, factory in models.items():
    model = factory(("methane", "carbon_dioxide"))
    t, p, z = cfg.tensor(320.0), cfg.tensor(4e6), cfg.tensor([0.3, 0.7])

    def volume(p, model=model, t=t, z=z):
        return model.molar_volume(t, p, z)

    def pressure(v, model=model, t=t, z=z):
        return model.pressure(t, v, z)

    reverse = torch.func.jacrev(volume)(p)
    forward = torch.func.jacfwd(volume)(p)
    inverse = 1 / torch.func.grad(pressure)(volume(p))
    for derivative in (forward, inverse):
        torch.testing.assert_close(derivative, reverse, rtol=3e-12, atol=0)
    print(f"{labels[key]}   dV/dP = {reverse:.10e} m³/(mol Pa)")


# %% [markdown]
# ## 3. Scalar equilibrium and properties
#
# We separate two questions at 4 MPa. For 94 mol% CO₂ in H₂ at 260 K,
# one negative tangent-plane distance (TPD) establishes instability.
# The flash includes this check, phase splitting and phase properties.
# For 30 mol% methane in CO₂ at 320 K we request the full TPD minimum
# from five starts. The recorded iteration count refers only to the
# winning start. The binary CPU solver searches for a stationary point in
# log composition ratios, checks the sign of the slope on each side,
# and falls back to the tensor solver for unresolved starts. See the
# [stability solver](../../src/torch_flash/flash/_binary_tpd.py).
#
# We time the public defaults with five repeats after two warmups.
# For each split we check the material balance, the log-fugacity residual,
# and the phase fractions against a second solve with explicit Wilson
# initialization. That choice requests the general tensor solver. Both
# solvers must also agree when the stopping tolerance is $10^{-12}$.
# The equations of state are shared, so this checks the solution method.

# %%
def timing_rows(section, devices):
    for key in models:
        for device in devices:
            tag = f"{section}_{device}_{key}"
            old, new = (read(f"{phase}_{tag}") for phase in ("before", "after"))
            for field in (
                "torch",
                "python",
                "device",
                "threads",
                "dtype",
                "model",
                "repeats",
                "warmups",
                "gpu",
            ):
                assert old["config"][field] == new["config"][field]
            if section == "properties":
                assert new["config"]["checked"]
            for a, b in zip(old["rows"], new["rows"], strict=True):
                for field in (
                    "operation",
                    "states",
                    "components",
                    "T_K",
                    "P_Pa",
                    "composition",
                    "rho",
                ):
                    assert a.get(field) == b.get(field)
                before, after = [
                    np.quantile(run["samples_ms"], [0.25, 0.5, 0.75]) for run in (a, b)
                ]
                if section == "properties":
                    assert b["checks"]["max_error_over_tolerance"] <= 1
                yield dict(
                    model=labels[key],
                    key=key,
                    device=device,
                    operation=b["operation"],
                    n=len(b["components"]),
                    B=b["states"],
                    old_ms=before[1],
                    new_ms=after[1],
                    old_IQR=before[2] - before[0],
                    new_IQR=after[2] - after[0],
                    speedup=before[1] / after[1],
                    old_MiB=(a["peak_bytes"] or np.nan) / 2**20,
                    new_MiB=(b["peak_bytes"] or np.nan) / 2**20,
                )


equilibrium = pd.DataFrame(timing_rows("equilibrium", ["cpu"]))
time_columns = [
    "model",
    "operation",
    "old_ms",
    "old_IQR",
    "new_ms",
    "new_IQR",
    "speedup",
]
display(equilibrium[time_columns].round(3))
checks = []
for key, factory in models.items():
    model = factory(("carbon_dioxide", "hydrogen"))
    state = tf.ChemicalState(
        cfg.tensor(260.0), cfg.tensor(4e6), cfg.tensor([0.94, 0.06])
    )
    wilson = wilson_k_values(model, state.temperature, state.pressure)
    tensor = tf.two_phase_flash(
        model, state, initial_k_values=wilson, tolerance=1e-12, raise_on_failure=True
    )
    direct = tf.two_phase_flash(model, state, tolerance=1e-12, raise_on_failure=True)
    assert tensor.nphases == direct.nphases == 2
    assert direct.diagnostics["solver"] == "binary-multifluid"
    for result in (tensor, direct):
        liquid, vapor = result.phases
        torch.testing.assert_close(
            liquid.log_fugacities, vapor.log_fugacities, rtol=0, atol=1e-12
        )
    torch.testing.assert_close(
        tensor.phase_fractions, direct.phase_fractions, rtol=0, atol=1e-12
    )
    for phase in ("before", "after"):
        rows = read(f"{phase}_equilibrium_cpu_{key}")["rows"]
        flash = rows[1]["checks"]
        assert flash["balance"] < 1e-12 and flash["log_fugacity"] <= 1e-8
        delta = abs(flash["vapor_fraction"] - float(tensor.phase_fractions[1]))
        assert delta < 1e-9
        if phase == "after":
            assert delta < 1e-12
        minimum = rows[2]["checks"]["minimum_tpd"]
        assert abs(minimum) < 1e-11
        checks.append(
            dict(
                model=labels[key],
                version=phase,
                **flash,
                absolute_fraction_error=delta,
                stable_feed_TPD=minimum,
            )
        )
display(
    pd.DataFrame(checks).style.format(
        precision=3,
        formatter={
            "balance": "{:.2e}",
            "log_fugacity": "{:.2e}",
            "absolute_fraction_error": "{:.2e}",
            "stable_feed_TPD": "{:.2e}",
            "vapor_fraction": "{:.9f}",
        },
    )
)

# %% [markdown]
# On the stable methane and CO₂ feed the full TPD search took 0.408 s
# with GERG and 0.540 s with EOS-CG. The earlier solver took 60.6 s
# and 103.2 s. The stable feed itself was the winning start in the new
# calculation. The earlier solver selected a numerically indistinguishable
# minimum after more iterations. This large gain is specific to this
# convergence history. For the unstable feed the complete flash sped up
# by factors of 3.30 and 2.65, respectively. Neither a negative trial
# nor a converged two-phase split certifies a global phase count.
#
# The property study uses seven repeats after two warmups. We compare
# outputs on the same device against the previous implementation with
# relative and absolute tolerances of $10^{-9}$ and $10^{-13}$.
# Constructor checks compare serialized tensors byte for byte, including
# missing acentric factors. Warm construction starts with parsed parameter
# documents in memory. The property calls exclude model construction.
#
# The binary property inputs are 30 mol% methane in CO₂ at 320 K.
# The volume, fugacity and volume derivative use 4 MPa. Heat capacity
# and sound speed use a density of 1700 mol/m³. Pressure uses equimolar
# mixtures at 1000 mol/m³. The five-species mixture adds nitrogen,
# hydrogen and oxygen to methane and carbon dioxide. For batches the
# temperature increases linearly from 315 to 325 K.

# %%
properties = pd.DataFrame(timing_rows("properties", ["cpu", "cuda"]))
scalar = properties.query("device == 'cpu' and B == 1")
display(scalar[["model", "n", *time_columns[1:]]].round(3).reset_index(drop=True))
print(
    "Speedup divides the prior median by the current median. A ratio below one is slower."
)

# %%
selection = [
    "stable",
    "log_phi",
    "dV_dP",
    "speed_of_sound",
    "molar_heat_capacity_cp",
    "vapor",
    "pressure",
]
names = [
    "Stable volume",
    "Log fugacity coefficients",
    "Volume derivative",
    "Speed of sound",
    "Heat capacity at fixed P",
    "Vapor volume",
    "Pressure",
]
fig, axes = plt.subplots(1, 2, figsize=(10.3, 3.9), sharey=True, layout="constrained")
y = np.arange(len(names))
for ax, device in zip(axes, ["cpu", "cuda"], strict=True):
    part = properties.query("device==@device and B==1 and n==2")
    for key, offset in zip(models, [-0.14, 0.14], strict=True):
        rows = part.query("key==@key").set_index("operation").loc[selection]
        ax.scatter(rows.speedup, y + offset, label=labels[key], color=colors[key], s=35)
    ax.axvline(1, color="#777777", linestyle="--", linewidth=1)
    ax.set(
        xscale="log",
        xlabel="Time ratio (prior / current)",
        title="One CPU thread" if device == "cpu" else "One GPU",
        xlim=(0.5, 40),
    )
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 40], ["0.5", "1", "2", "5", "10", "20", "40"])
    ax.grid(axis="y", alpha=0.2)
axes[0].set_yticks(y, names)
axes[0].invert_yaxis()
axes[0].legend(loc="lower right", frameon=False)
fig.suptitle("Binary methane + CO₂    /    time per scalar call", fontsize=13)
plt.show()

# %% [markdown]
# ## 4. Component count, batch size and memory
#
# Let $B$ be the number of states, $C$ the number of species, $K$ the
# number of retained pairs, and $L_p,L_d$ the padded widths of the pure
# and departure series. For $B$ distinct feeds, the reducing functions
# still require $O(BC^2)$ work and temporary storage. They broadcast from
# a single feed in the pressure benchmark. The coefficient tables remain
# dense and require $O(C^2L_d+CL_p)$ storage. Inspecting fixed departure
# coefficients costs $O(C^2L_d)$ once per preparation.
#
# Regular residual evaluation uses $O(B(CL_p+KL_d))$ work and temporary
# storage per density candidate. Previously the departure part used
# $O(BC^2L_d)$ even for zero rows. The general worst case remains
# quadratic in $C$. The model inventories have different term widths,
# so time differences between the two inventories alone cannot identify
# a scaling exponent.
#
# With $S$ simultaneous density seeds and $I$ steps the regular term
# work scales with $IS$ and the candidate storage with $S$. Blocking
# bounds the extra seed workspace. The batch solver shares ten restart
# seeds between branches. Evaluating the three centered-difference
# samples together trades a larger live set for fewer calls. The stable
# batches below use two primary branches. A scalar call instead pays for
# the scan and for each bracket refinement.
#
# CPU peaks come from allocation and release events in a separate
# PyTorch profiler pass. CUDA peaks use the increment in maximum allocated
# bytes over resident allocations. Both include results and exclude
# model and input storage, allocator reserves and non-tensor memory.

# %%
batch = properties.query("B>1").copy()
batch["peak_ratio"] = batch.old_MiB / batch.new_MiB
display(
    batch.loc[
        (batch.B == 256) | (batch.B == 1024),
        [
            "model",
            "device",
            "operation",
            "n",
            "B",
            "old_ms",
            "new_ms",
            "speedup",
            "old_MiB",
            "new_MiB",
            "peak_ratio",
        ],
    ]
    .round(3)
    .reset_index(drop=True)
)

# %%
fig, axes = plt.subplots(2, 2, figsize=(10.3, 6.0), sharex=True, layout="constrained")
for column, device in enumerate(("cpu", "cuda")):
    grid = batch.query("operation=='pressure' and B==1024 and device==@device")
    for key in models:
        part = grid.query("key==@key").sort_values("n")
        for row, unit in enumerate(("ms", "MiB")):
            ax = axes[row, column]
            for version, style in (("old", "--"), ("new", "-")):
                ax.plot(
                    part.n,
                    part[f"{version}_{unit}"],
                    ls=style,
                    color=colors[key],
                    marker="o",
                    ms=4,
                    label=f"{labels[key]} {version}",
                )
            ax.set_yscale("log")
            ax.grid(axis="y", alpha=0.2)
            ax.set_xticks([2, 5, 16, 21])
            if column == 0:
                ax.set_ylabel(
                    "Wall time (ms)" if row == 0 else "Extra live storage (MiB)"
                )
    axes[0, column].set_title("One CPU thread" if device == "cpu" else "One GPU")
    axes[1, column].set_xlabel("Number of species")
fig.legend(
    *axes[0, 0].get_legend_handles_labels(),
    loc="outside lower center",
    ncols=4,
    frameon=False,
)
fig.suptitle(
    "Pressure for 1,024 states    /    binary, five-species and full mixtures",
    fontsize=13,
)
plt.show()

# %% [markdown]
# Full-inventory pressure benefits most from omitting zero departure
# rows. The 1,024-state binary pressure call on GPU takes longer after
# the change. A single pair offers little work to offset the extra preparation.
# For 256 states, the GPU volume search also holds more live tensor storage.
# It finishes sooner. A memory budget based on
# the pressure kernel alone would miss this cost.

# %% [markdown]
# The next table measures how an eightfold batch increase changes time
# and storage with each full inventory. A ratio near eight indicates
# approximately linear growth over these two sizes.

# %%
large = batch.query("n>=16 and operation=='pressure'").set_index(
    ["model", "device", "B"]
)
growth = (
    large.xs(1024, level="B")[["old_ms", "new_ms", "old_MiB", "new_MiB"]]
    / large.xs(128, level="B")[["old_ms", "new_ms", "old_MiB", "new_MiB"]]
)
display(
    growth.rename(
        columns=lambda name: name.replace("_ms", " time ratio").replace(
            "_MiB", " memory ratio"
        )
    ).round(2)
)

# %% [markdown]
# ## 5. Strong and weak scaling
#
# We use two workloads. Full-inventory pressure uses the equimolar feed.
# Binary stable volume uses the same methane and CO₂ feed as the scalar
# property test. Each run spans 315 to 325 K. Each GPU owns a disjoint shard
# of a global ramp. The timed interval starts with the earliest worker and
# ends when the last device finishes. CPU runs use PyTorch intra-op
# threads in a single process. The temperature ramp is redrawn as the
# global size increases, so the weak study holds the number of states per
# resource fixed, while the exact density iteration workload may change.
#
# | Workload | CPU fixed total | CPU per thread | GPU fixed total | GPU per device |
# |---|---:|---:|---:|---:|
# | Full pressure | 8,192 | 1,024 | 65,536 | 32,768 |
# | Binary volume | 512 | 64 | 8,192 | 4,096 |
#
# For $p$ resources, strong speedup is $t_1(B)/t_p(B)$ and strong
# efficiency divides this ratio by $p$. Weak efficiency is
# $t_1(b)/t_p(pb)$, where $b$ is the local state count. Each time is
# a median of seven calls. The baselines differ between devices.

# %%
records = []
for device, counts in (("cpu", [1, 2, 4, 8]), ("gpu", [1, 2])):
    for count in counts:
        report = read(f"{device}{count}")
        config = report["config"]
        assert config["multifluid"] and config["full"] and config["dtype"] == "float64"
        assert (config["gpus"] or config["threads"]) == count
        for row in report["rows"]:
            assert row["errors"]["endpoint_relative"] <= 2e-12
            assert row["errors"].get("pressure_relative", 0) <= 1e-11
            lo, mid, hi = np.quantile(row["samples_ms"], [0.25, 0.5, 0.75])
            for mode in ["strong", "weak"]:
                if row[mode]:
                    records.append(
                        dict(
                            model=row["family"],
                            device=device,
                            operation=row["operation"],
                            mode=mode,
                            p=count,
                            B=row["states"],
                            ms=mid,
                            IQR=hi - lo,
                            rate=row["states"] * 1000 / mid,
                        )
                    )
scales = pd.DataFrame(records)
groups = ["model", "device", "operation", "mode"]
baseline = scales.query("p==1").set_index(groups)
scales = scales.join(
    baseline[["B", "ms"]], on=groups, rsuffix="_1", validate="many_to_one"
)
strong = scales["mode"].eq("strong")
assert np.all(scales.B == scales.B_1 * np.where(strong, 1, scales.p))
scales["ratio"] = scales.ms_1 / scales.ms
scales["efficiency"] = scales.ratio / np.where(strong, scales.p, 1)
last = scales.p == scales.groupby(groups).p.transform("max")
display(
    scales.loc[last, [*groups, "p", "B", "ms", "IQR", "rate", "ratio", "efficiency"]]
    .round(3)
    .reset_index(drop=True)
)

# %%
fig, axes = plt.subplots(2, 2, figsize=(10.3, 6.2), layout="constrained")
for col, device in enumerate(("cpu", "gpu")):
    for row, mode in enumerate(("strong", "weak")):
        ax = axes[row, col]
        grid = scales[(scales.device == device) & (scales["mode"] == mode)]
        counts = sorted(grid.p.unique())
        ax.plot(
            counts,
            counts if mode == "strong" else np.ones(len(counts)),
            color="#888888",
            ls=":",
            lw=1.3,
        )
        for key, family in (("GERG", "GERG2008"), ("EOSCG", "EOSCG2021")):
            for op, style, marker in (
                ("pressure", "-", "o"),
                ("stable volume", "--", "s"),
            ):
                part = grid[
                    (grid.model == family) & (grid.operation == op)
                ].sort_values("p")
                ax.plot(
                    part.p,
                    part.ratio,
                    ls=style,
                    marker=marker,
                    color=colors[key],
                    ms=5,
                    label=f"{labels[key]} {op}",
                )
        ax.set_xticks(counts)
        ax.set_ylim(
            0, max(1.12 * grid.ratio.max(), 1.05 * max(counts) if row == 0 else 1.1)
        )
        ax.grid(axis="y", alpha=0.18)
        if col == 0:
            ax.set_ylabel("Strong speedup" if row == 0 else "Weak efficiency")
        if row == 0:
            ax.set_title("CPU threads" if col == 0 else "GPUs")
fig.legend(
    *axes[0, 0].get_legend_handles_labels(),
    loc="outside lower center",
    ncols=2,
    frameon=False,
)
fig.suptitle(
    "Parallel scaling    /    dotted lines indicate ideal behavior", fontsize=13
)
plt.show()

# %% [markdown]
# Two GPUs gave strong speedups of 1.95 to 1.98 and weak efficiencies
# of 98.7% to 100.1%. With eight CPU threads, strong speedup reached
# 5.78 for GERG pressure and 3.72 for EOS-CG pressure. The corresponding
# gains for binary stable volume were 1.51 and 1.31. Weak efficiency
# for volume dropped below 21% for both models. The smaller local batches
# may limit how well each thread amortizes the coordination overhead.
# This experiment does not isolate that cost.
# The measurements describe resident independent states on this hardware.
# They exclude host transfers, model construction and distributed
# communication between dependent states. They do not establish a
# crossover size for a different device or a nonlinear solver that
# repeatedly exchanges host and device data.
