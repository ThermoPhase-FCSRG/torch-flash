# %% [markdown]
# # Scalar cubic equilibria without Numba and the cost of derivatives
#
# Can a CPU search compiled ahead of time keep a stability decision and a TP
# flash within a factor of ten of ThermoPack? How much work does the reverse
# pass require when we differentiate the equilibrium equations directly?
# This study verifies numerical solutions and measures latency. It does not
# validate the equations of state against experimental data.
#
# We repeat the 96 cases in [study 35](35_cubic_families.ipynb). Both packages
# use the same critical data, acentric factors and interaction matrices from
# ThermoPack 2.2.3, quadratic attraction, linear covolume and no volume shift.
# Each PR76, PR78 and SRK case contains 2, 3, 5 or 8 species. Methane and
# n-butane form the binary. The other feeds contain the first straight-chain
# alkanes through propane, pentane or octane. The acentric factors in this
# matrix fall below the PR78 switch.
#
# The [driver](../../scripts/benchmark_cubic_families.py) uses a source
# build of ThermoPack that exposes the Boolean stability routine. A negative
# TPD is sufficient for a negative decision. Only torch-flash returns the
# minimum and its composition in the timed TPD task. The stability and
# split equations follow Michelsen (1982), [Part I](https://doi.org/10.1016/0378-3812(82)85001-2),
# Eqs. (11)-(13), and [Part II](https://doi.org/10.1016/0378-3812(82)85002-4),
# Eq. (5). See the [theory guide](../../docs/theory/two-phase-flash.md) for
# the adjoint systems and branch restrictions.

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


native, baseline = read("native"), read("numpy")
print(native["versions"], native["inputs"]["search_backend"])
assert native["inputs"]["search_backend"] == "_torch_flash_cubic_v1"
assert native["inputs"]["mixtures"] == baseline["inputs"]["mixtures"]
keys = ["family", "ncomponents", "T_K", "P_Pa", "feed"]
cases = pd.DataFrame(native["checks"])
before = pd.DataFrame(baseline["checks"])
assert len(cases) == 96 and cases[keys].equals(before[keys])
assert cases.converged.all() and cases.tpd_converged.all()
assert (cases.stable == cases.thermopack_stable).all() and (
    cases.stable == cases.decision
).all()
assert (cases.nphases == cases.thermopack_nphases).all()
assert (cases.nphases == before.nphases).all()
two = cases.loc[cases.nphases == 2].copy()
assert len(two) == 53 and two.beta_vapor.between(0, 1, inclusive="neither").all()
assert two.max_balance_error.max() < 1e-13 and two.max_log_fugacity_error.max() < 1e-12
assert all(
    np.max(np.abs(np.subtract(x, y))) > 1e-7 for x, y in zip(two.x, two.y, strict=True)
)
oracle = pd.DataFrame(read("oracle")["checks"])
flagged = cases[cases.issues.astype(bool)]
assert len(oracle) == len(flagged) == len(oracle.merge(flagged, on=keys)) == 5
assert oracle.max_abs_error.max() < 1e-12
display(oracle[[*keys, "max_abs_error", "thermopack_max_abs_error"]].set_index(keys))

# %% [markdown]
# The five flagged splits have a larger log-fugacity mismatch in the
# ThermoPack result. An [independent solution](../../scripts/verify_multicomponent.py)
# with 70 decimal digits checks each of those five cases. The table gives
# the largest absolute error among vapor fraction and phase mole fractions.
# All five remain in the latency comparison.

# %%
fig, ax = plt.subplots(figsize=(9, 3.5), layout="constrained")
for label, color, marker in zip(
    ["PR76", "PR78", "SRK"], ["#166781", "#b64612", "#624690"], "os^", strict=True
):
    group = two[two.family == label]
    ax.scatter(
        group.thermopack_beta_vapor,
        group.beta_vapor,
        label=label,
        marker=marker,
        edgecolors=color,
        facecolors="none",
        s=54,
    )
ax.plot([0, 1], [0, 1], color="#344657", lw=1, ls="--", zorder=0)
ax.set(
    xlabel="ThermoPack vapor mole fraction",
    ylabel="torch-flash vapor mole fraction",
    title="All 53 two-phase solutions • coincident PR markers overlap",
)
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# ## Scalar latency
#
# One physical core of a Xeon Silver 4216 ran float64 calculations with one
# thread. Seven blocks follow warmup. First calls include any initialization
# inside each call and exclude compilation of the separate extension.
# The table reports medians across states. Each time ratio pairs two warm
# medians for the same state. The figure shows every ratio and its median
# for each component count. The dotted line marks the descriptive target.
# The binary always uses the Python scalar kernel.

# %%
times = pd.DataFrame(native["timings"])
comparison = times.pivot(
    index=[*keys, "operation"], columns="library", values="median_us"
)
comparison = comparison.dropna().reset_index()
comparison["ratio"] = comparison["torch-flash"] / comparison["ThermoPack"]
assert len(comparison) == 192
display(
    times.groupby(["operation", "library"])[
        ["first_us", "q25_us", "median_us", "q75_us"]
    ]
    .median()
    .round(1)
)
display(comparison.groupby("operation").ratio.agg(["count", "median", "max"]).round(2))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained", sharey=True)
for ax, task in zip(axes, ["stability decision", "TP flash"], strict=True):
    group = comparison[comparison.operation == task]
    for i, (_, rows) in enumerate(group.groupby("ncomponents")):
        spread = np.linspace(-0.23, 0.23, len(rows))
        ax.scatter(i + spread, rows.ratio, color="#157378", s=19, alpha=0.72)
        ax.hlines(rows.ratio.median(), i - 0.29, i + 0.29, color="#182f45", lw=2.5)
    ax.axhline(10, color="#b64612", ls=":", lw=2)
    ax.set(
        xticks=range(4),
        xticklabels=[2, 3, 5, 8],
        xlabel="Components",
        ylim=(0, 11),
        title=task[0].upper() + task[1:],
    )
axes[0].set_ylabel("torch-flash time / ThermoPack time")
plt.show()

# %%
portable = pd.DataFrame(baseline["timings"])
paired = times.merge(
    portable, on=[*keys, "operation", "library"], suffixes=("", "_before")
)
multi = paired[(paired.ncomponents > 2) & (paired.library == "torch-flash")].copy()
multi["speedup"] = multi.median_us_before / multi.median_us
display(
    multi.groupby("operation")[["median_us_before", "median_us", "speedup"]]
    .median()
    .round(2)
)

# %% [markdown]
# For the 72 multicomponent states, replacing the NumPy search reduced
# median paired times by factors of 11.5 for the decision, 11.2 for full
# TPD and 6.4 for flash. Across all 96 states, the largest time ratios to
# ThermoPack were 6.03 for the decision and 7.53 for the flash. This result
# requires the [C++17 extension](../../src/native/README.md). The tensor-only build
# uses NumPy when the extension is absent. No run in this comparison used
# Numba. The separate derivative change also affects the last two rows.
#
# ## Differentiate a known two-phase branch
#
# At 270 K and 3 MPa the equimolar methane and n-butane feed separates.
# The following live calculation uses the package constants, so its vapor
# fraction can differ from the ThermoPack parameterization above. Force
# Newton from the first pass to exercise the branch where the previous
# implementation detached the converged equilibrium ratios.

# %%
model = tf.peng_robinson_1978(tf.component_set(("methane", "n_butane")))
t = cfg.tensor([270.0]).requires_grad_()
state = tf.ChemicalState(t, cfg.tensor([3.0e6]), cfg.tensor([0.5, 0.5]))
split = tf.batched_two_phase_flash(
    model, state, substitution_iterations=0, tolerance=1e-12
)
assert split.converged.all() and split.residual_norm.max() < 1e-12
slope = torch.autograd.grad(split.vapor_fraction.sum(), t, create_graph=True)[0]
curvature = torch.autograd.grad(slope.sum(), t)[0]
print(
    f"Vapor fraction {split.vapor_fraction.item():.8f}, dβ/dT {slope.item():.8g} K⁻¹, "
    f"d²β/dT² {curvature.item():.8g} K⁻²"
)
assert torch.isfinite(curvature).all() and slope.item() > 0

# %% [markdown]
# ## Forward and reverse passes
#
# The [adjoint benchmark](../../scripts/benchmark_adjoints.py) differentiates
# vapor fraction or minimum TPD with respect to temperature. For Rachford-Rice
# it differentiates vapor fraction with respect to the five K values. A sum
# of independent outputs yields all per-state gradients in one reverse pass.
# Each measurement uses a fresh graph. Seven blocks of three calls follow
# a correctness check and two warmups. The CPU uses PyTorch 2.12.1. One
# RTX A5000 (24 GiB) uses PyTorch 2.9.1 with CUDA 12.8 and synchronization
# at timing boundaries. Compare versions within each device.
#
# For comparable gradients the 128-state flash uses substitution alone
# (up to 60 passes). The previous Newton path cannot supply the reference
# derivative. The binary and ternary feeds span 260-280 K and 2.75-3.20 MPa
# together. The JSON files retain the full input specification. Scalar PR78
# timings include phase discovery. The single GERG-2008 split uses 94 mol%
# CO₂ in hydrogen at 260 K and 4 MPa.

# %%
rows = []
for device in ["cpu", "cuda"]:
    old, new = (read(f"{tag}_{device}")["rows"] for tag in ("before", "after"))
    for a, b in zip(old, new, strict=True):
        assert all(
            a.get(k) == b.get(k)
            for k in ("operation", "composition", "T_K", "P_Pa", "K")
        )
        for field, bound in (("value", 2e-14), ("derivative", 3e-12)):
            for key in ("min", "mean", "max"):
                assert abs(a["checks"][field][key] - b["checks"][field][key]) < bound
        ta, tb = a["times_us"], b["times_us"]
        row = dict(
            device=device,
            model=b.get("model", "RR"),
            n=len(b["composition"]),
            states=b["states"],
            operation=b["operation"].replace("batched_", ""),
            old_us=ta["backward"]["median"],
            new_us=tb["backward"]["median"],
            q1_us=tb["backward"]["q1"],
            q3_us=tb["backward"]["q3"],
            total_gain=ta["total"]["median"] / tb["total"]["median"],
        )
        if device == "cuda":
            row.update(old_MiB=a["peak_bytes"] / 2**20, new_MiB=b["peak_bytes"] / 2**20)
        rows.append(row)
ad = pd.DataFrame(rows)
ad["backward_gain"] = ad.old_us / ad.new_us
labels = ["device", "model", "states", "n", "operation"]
display(
    ad.set_index(labels)[
        ["old_us", "new_us", "q1_us", "q3_us", "backward_gain", "total_gain"]
    ].round(2)
)
display(ad[ad.device == "cuda"].set_index(labels)[["old_MiB", "new_MiB"]].round(3))

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), layout="constrained", sharey=True)
for ax, device in zip(axes, ["cpu", "cuda"], strict=True):
    sample = ad[(ad.device == device) & (ad.states == 128)]
    pos = np.arange(len(sample))
    ax.barh(pos + 0.18, sample.backward_gain, 0.34, label="Backward", color="#166781")
    ax.barh(
        pos - 0.18, sample.total_gain, 0.34, label="Forward + backward", color="#dc843d"
    )
    ax.axvline(1, lw=0.8, color="#333333")
    ax.set(xlim=(0, 17), xlabel="Previous time / current time", title=device.upper())
axes[0].set_yticks(
    pos,
    ["Binary flash", "Binary TPD", "Ternary flash", "Ternary TPD", "Five-species RR"],
)
axes[0].invert_yaxis()
axes[1].legend(frameon=False, fontsize=9, loc="lower right")
plt.show()

# %% [markdown]
# The scalar PR78 backward pass sped up by 2.76-4.49x. For the binary GERG
# flash it sped up by 4.00x, but the complete call improved by only 1.31x.
# For batched PR78 the complete calculation sped up by 1.95-2.13x. The peak
# additional live tensor memory for ternary TPD fell from 21.71 to 0.60 MiB.
# These peaks exclude resident inputs, the CUDA context and reserved blocks.
#
# The cubic adjoint uses quadratic storage and a dense factorization with
# cubic cost in component count. A batch of B independent systems requires
# O(B n²) matrix storage. The implicit graph for a regular solution has
# fixed depth with respect to search iterations. Changes of phase count,
# singular roots and competing minima can invalidate these derivatives.
# The archived extrema and means check summary agreement. The [derivative
# tests](../../tests/test_equilibrium_adjoint.py) also check Hessians, forward
# mode and finite differences. See the [reproduction instructions](../../docs/performance.md).
