# %% [markdown]
# # What do two reverse passes cost for a binary mixture?
#
# [Study 42](42_helmholtz_hvp.ipynb) found 20 states where a fresh scalar
# graph and two calls to PyTorch's gradient engine cost at least ten
# times as much as the calculation in teqp. Ten were methane-nitrogen
# states in GERG-2008 and ten were CO₂-hydrogen states in EOS-CG-2021.
# We repeat the comparison on all 80 states. We also test what changes
# for phase properties, TP flash and fitting under the default settings.
#
# ## One scalar objective
#
# Write $c_i=n_i/V$, $\rho=\sum_i c_i$, and $x_i=c_i/\rho$. At fixed $T$,
#
# $$\Psi^r=RT\rho\alpha^r(T,\rho,x),\quad
# \boldsymbol{\mu}^r=\nabla_c\Psi^r,\quad
# D_d\boldsymbol{\mu}^r = \nabla_c^2\Psi^r\,d.$$
#
# The scalar is the residual energy in J/m³. A unit step changes the
# concentrations in mol/m³ along $d=(1,-2,3,\ldots)/\|(1,-2,3,\ldots)\|_2$.
# Both density and composition change. The output is in J/mol per step.
# See [Kunz and Wagner (2012)](https://doi.org/10.1021/je300655b),
# Eqs. (10)-(11) and (16)-(18), and
# [Neumann et al. (2023)](https://doi.org/10.1007/s10765-023-03263-6),
# Eqs. (3)-(6) and (11), for the mixture functions.
#
# The new scalar method applies the factor $RT$ inside the same node.
# Temperature remains differentiable. The first gradient shares its
# saved inputs with the scalar. Its pullback contracts each pair with the
# supplied direction. With $C$ components, the native calculation uses
# $O(C)$ extra storage and $O(C^2)$ pair work. The fixed coefficient
# tables are separate. A request for another derivative builds a graph
# from the tensor equations, whose pair arrays can take quadratic space.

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
data = root / "notebooks/performance/results/automatic_defaults"


def read(label):
    return json.loads((data / f"{label}.json").read_text(encoding="utf-8"))


runs = {k: read(k) for k in ("before", "after", "after_repeat", "before_repeat")}
states = runs["after"]["checks"]
cfg = tf.get_config()
model = tf.gerg2008(states[0]["components"])
t = cfg.tensor(states[0]["T_K"])
c = (cfg.tensor(states[0]["composition"]) * states[0]["rho_mol_m3"]).requires_grad_()
d = cfg.tensor(states[0]["direction"])
energy = model.residual_helmholtz_density(t, c)
(mu,) = torch.autograd.grad(energy, c, create_graph=True)
(product,) = torch.autograd.grad(mu, c, d, create_graph=True)
(third,) = torch.autograd.grad(product, c, d)
torch.testing.assert_close(
    product, cfg.tensor(states[0]["teqp"]["psir_hvp"]), rtol=2e-12, atol=5e-14
)
assert torch.isfinite(third).all()
print("Recorded CPU versions", runs["after"]["versions"])
print("First state, D_d μʳ and D²_d μʳ", product.detach().tolist(), third.tolist())

# %% [markdown]
# ## Matched states and measurement protocol
#
# The [driver](../../scripts/benchmark_helmholtz_hvp.py) checks the gas
# constant, critical constants and reducing functions before timing.
# The 50 GERG states cover 2, 3, 5, 8 and 21 components. The 30 EOS-CG
# states contain CO₂ with water, hydrogen or both. All are prescribed
# homogeneous states. A positive pressure and isothermal slope do not
# establish global stability. The teqp multifluid model uses the same
# CO₂-H₂ coefficients as torch-flash. Agreement tests the implementation
# with those values and says nothing about their accuracy against data.
#
# The CPU measurements used one thread on a Xeon Silver 4216, float64
# and a build linked to PyTorch. The order was previous, current,
# current, previous. Each state has a first call, one additional warmup
# and seven blocks of 20 calls. The libraries alternate order between
# blocks. Every ratio divides the two warm medians for the same stage
# and state. The comparison uses a strict ratio below 10. Both sessions
# are shown because several states lie close to this threshold.
#
# * Original expression computes RT times the reduced extensive energy
#   at unit volume. Density uses the new scalar. Both include a fresh
#   graph and two calls to `torch.autograd.grad` with an implicit unit seed.
# * Explicit seed supplies a preallocated scalar one to the first call.
#   Direct requests the product alone. Neither timing replaces the
#   default density measurement.
# * teqp 0.23.2 forms the residual Hessian and multiplies it by the
#   direction. This comparison includes the cost of its full matrix.
#   All input tensors and NumPy arrays are prepared outside the timers.

# %%
labels = [
    "CH₄ / N₂",
    "GERG 3",
    "GERG 5",
    "GERG 8",
    "GERG 21",
    "CO₂ / H₂O",
    "CO₂ / H₂",
    "EOS-CG 3",
]
focus = np.r_[0:10, 60:70]
assert len(states) == 80
assert {tuple(states[i]["components"]) for i in focus} == {
    ("methane", "nitrogen"),
    ("carbon_dioxide", "hydrogen"),
}
identity = (
    "case",
    "model",
    "components",
    "reference",
    "T_K",
    "rho_mol_m3",
    "composition",
    "direction",
)
limits = dict(rtol=2e-12, atol=5e-14)
tables = {}
for tag, run in runs.items():
    assert run["inputs"]["repeats"] == 7 and run["inputs"]["paired_calls"] == 20
    for current, row in zip(states, run["checks"], strict=True):
        assert all(row[k] == current[k] for k in identity)
        target = current["teqp"]["psir_hvp"]
        for key in (
            "teqp",
            "torch_flash",
            "direct",
            "matrix",
            "second_reverse",
            "density",
            "seeded",
        ):
            if key in row:
                np.testing.assert_allclose(row[key]["psir_hvp"], target, **limits)
        for key in ("torch_flash", "second_reverse"):
            np.testing.assert_allclose(
                row[key]["pressure_hvp"], row["tensor_jvp"]["pressure_hvp"], **limits
            )
    raw = pd.DataFrame(run["timings"])
    assert raw.samples_us.map(len).eq(7).all()
    tables[tag] = raw.set_index(["operation", "stage", "library", "case"]).sort_index()


def times(tag, stage, library="torch-flash", operation="psir_hvp", column="median_us"):
    series = tables[tag].loc[(operation, stage, library), column]
    assert series.index.tolist() == list(range(80))
    return series.to_numpy()


def ratio(tag, stage):
    return times(tag, stage) / times(tag, stage, "teqp")


comparisons = [
    ("before", "combined", "Previous"),
    ("after", "combined", "Original expression"),
    ("after", "density", "Density"),
    ("after", "seeded", "Explicit seed"),
    ("after", "direct", "Direct"),
]
summary = []
for suffix in ("", "_repeat"):
    for tag, stage, name in comparisons:
        tag += suffix
        q = ratio(tag, stage)
        v = times(tag, stage)[focus]
        summary.append(
            {
                "Session": 1 + bool(suffix),
                "Method": name,
                "All <10 /80": (q < 10).sum(),
                "Target <10 /20": (q[focus] < 10).sum(),
                "Target median µs": np.median(v),
                "Target Q1 µs": np.quantile(v, 0.25),
                "Target Q3 µs": np.quantile(v, 0.75),
                "Target max ratio": q[focus].max(),
            }
        )
display(pd.DataFrame(summary).round(2).set_index(["Session", "Method"]))
print(
    "Largest absolute density product difference, J/mol per step",
    max(row["max_abs_error"]["density"] for row in states),
)

# %%
colors = ["#657580", "#b45a20", "#006a70", "#7156a1", "#357538"]
fig, axes = plt.subplots(2, 2, figsize=(11.8, 6.8), sharex="col", layout="constrained")
for col, offset in enumerate((0, 60)):
    top, bottom = axes[:, col]
    for j, color in enumerate(("#006a70", "#b45a20")):
        indices = range(offset + 5 * j, offset + 5 * j + 5)
        group = [states[i] for i in indices]
        rho = [r["rho_mol_m3"] / 1000 for r in group]
        y = [r["density"]["psir_hvp"][0] for r in group]
        other = [r["teqp"]["psir_hvp"][0] for r in group]
        top.plot(
            rho, y, "-", color=color, label=f"x₁ = {group[0]['composition'][0]:.2f}"
        )
        top.scatter(rho, other, facecolors="white", edgecolors=color, zorder=3)
        for k in (0, 2, 4):
            tag, stage, name = comparisons[k]
            bottom.plot(
                rho,
                ratio(tag, stage)[list(indices)],
                "o-" if j == 0 else "s--",
                ms=4,
                lw=1.4,
                color=colors[k],
                label=name if j == 0 else None,
            )
    top.set_title(labels[offset // 10], loc="left", weight="bold")
    top.legend(frameon=False, ncols=2)
    bottom.axhline(10, color="#924134", lw=1, ls=":")
    bottom.set(xlabel="Molar density (kmol/m³)", ylim=(0, 15))
    bottom.legend(
        frameon=False, ncols=3, fontsize=9, loc="lower left", bbox_to_anchor=(0, 0.23)
    )
    for ax in (top, bottom):
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
axes[0, 0].set_ylabel("Change in μ₁ʳ (J/mol per step)")
axes[1, 0].set_ylabel("Time ratio to teqp")
plt.show()

# %% [markdown]
# **Figure 1.** Lines in the upper panels give the first component of
# the product. Circles show teqp. Temperature rises along each path, so
# the curves do not represent isotherms. In the lower panels solid lines
# denote the higher mole fraction of component 1 in each mixture and
# dashed lines the lower fraction. The horizontal dotted line marks the tenfold threshold in session 1.
#
# As a control, we differentiate the dot product of the concentration
# vector with itself twice using the same gradient calls. Its graph
# differs from the energy graph. The timing indicates the cost scale
# of a small PyTorch computation and cannot be subtracted as a fixed cost.

# %%
cpu_times = {
    "Previous": times("before", "combined"),
    "Original": times("after", "combined"),
    "Density": times("after", "density"),
    "Unit seed": times("after", "seeded"),
    "Direct": times("after", "direct"),
    "teqp": times("after", "density", "teqp"),
    "Dot": times("after", "combined", operation="quadratic"),
}
print("Session 1, median across ten state medians in µs")
display(
    pd.DataFrame(
        {k: np.median(v.reshape(8, 10), axis=1) for k, v in cpu_times.items()},
        index=labels,
    ).round(2)
)
print("Median first call and warm block quartiles across the 20 target states in µs")
display(
    pd.DataFrame(
        {
            name: [
                np.median(times(tag, stage, column=k)[focus])
                for k in ("first_us", "q25_us", "median_us", "q75_us")
            ]
            for tag, stage, name in comparisons
        },
        index=["First", "Q1", "Median", "Q3"],
    ).T.round(2)
)

# %% [markdown]
# The density graph meets the target in all ten CO₂-hydrogen
# states in both sessions. Methane-nitrogen meets it in two states
# in session 1 and none in session 2. The median ratios there are
# 10.49 and 10.46. A prepared scalar seed helps but leaves failures in
# both sessions. Across the 20 states the median time for the new scalar
# was 109 and 107 µs, close to 103 and 104 µs for the quadratic control.
# The direct product met the target at all 80 states. Only the generic
# timings include differentiation of a user-defined scalar expression.
#
# ## Phase properties and response derivatives
#
# For independent states the derivative of a sum gives one gradient
# per state. The implementation reuses pressure partials when computing
# the phase identification parameter (PIP) and response derivatives.
# For CPA it also reuses site interactions and batches root evaluations.
# We measure [five binary states](../../scripts/benchmark_property_defaults.py)
# with pressure recovery checked to relative tolerance $10^{-9}$. The
# table reports the first current call and quartiles of seven warm
# calls. Here and below, speedup is the previous median divided by the
# current median. A value below one indicates a slower current call.

# %%
properties = []
earlier, current = (read(f"{tag}_property") for tag in ("before", "after"))
for a, b in zip(earlier["cases"], current["cases"], strict=True):
    metadata = ("family", "components", "T_K", "P_Pa", "phase", "composition")
    assert all(a[key] == b[key] for key in metadata)
    assert max(a["relative_pressure_error"], b["relative_pressure_error"]) <= 1e-9
    assert a["operations"].keys() == b["operations"].keys()
    for op, old in a["operations"].items():
        new = b["operations"][op]
        assert old["values"].keys() == new["values"].keys()
        for k, expected in old["values"].items():
            np.testing.assert_allclose(new["values"][k], expected, rtol=2e-12, atol=0)
        properties.append(
            {
                "Model": b["family"],
                "Operation": op,
                "First µs": new["first_us"],
                "Previous µs": old["median_us"],
                "Q1 µs": new["q25_us"],
                "Median µs": new["median_us"],
                "Q3 µs": new["q75_us"],
                "Speedup": old["median_us"] / new["median_us"],
            }
        )
props = pd.DataFrame(properties).set_index(["Model", "Operation"])
display(props.round(2))

# %% [markdown]
# ## TP flash on CPU and GPU
#
# The [flash study](../../scripts/benchmark_flash_defaults.py) uses an
# equimolar methane-n-butane feed. Temperature and pressure increase
# together from 264 K and 2.5 MPa to 279 K and 3.1 MPa. Batch size is
# 128 on CPU and 1024 on a single RTX A5000 with PyTorch 2.9.1+cu128.
# Both devices use float64. The GPU timer synchronizes at block boundaries.
# Different batch sizes and runtime versions preclude a device comparison.
# Scalar calculations use 270 K and 3 MPa with either default initialization
# or supplied equilibrium ratios of 3 and 0.15.
#
# The batch solver checks convergence before constructing a further
# Jacobian. General solvers reuse the accepted fugacities or residuals.
# The specialized binary solver already avoids much of that work.
# Each row includes the convergence test. Quartiles span nine warm
# blocks of three solves each, or 100 for fast default scalar calls.
# We check convergence, two distinct phases and component balances in
# the driver. Below we compare saved summary diagnostics across versions.

# %%
flash = []
for tag in ("flash", "gpu"):
    previous, result = (read(f"{k}_{tag}") for k in ("before", "after"))
    assert previous["inputs"] == result["inputs"]
    for a, b in zip(previous["rows"], result["rows"], strict=True):
        assert all(a[k] == b[k] for k in a if not k.endswith("_us"))
        assert b["balance"] < 1e-12 and b["residual"] <= 1e-8
        flash.append(
            {
                "Device": result["inputs"]["device"].upper(),
                "Model": b["family"],
                "Call": b["operation"],
                "Iterations": b["iterations"],
                "First ms": b["first_us"] / 1e3,
                "Previous ms": a["median_us"] / 1e3,
                "Q1 ms": b["q1_us"] / 1e3,
                "Median ms": b["median_us"] / 1e3,
                "Q3 ms": b["q3_us"] / 1e3,
                "Speedup": a["median_us"] / b["median_us"],
            }
        )
flash_table = pd.DataFrame(flash).set_index(["Device", "Model", "Call"])
display(flash_table.round(3))

# %% [markdown]
# ## Fitting deterministic objectives
#
# [Four synthetic fits](../../scripts/benchmark_fitting_defaults.py)
# use 16 Adam steps at a learning rate of 0.005. The first minimizes
# fugacity residuals at six fixed PR78 bubble points. Each pressure fit
# uses 64 states. The eight-component PR78 fit estimates 56 coefficients.
# The ternary fits estimate three symmetric temperature reduction
# parameters. These workloads measure optimizer cost at fixed iteration
# count. They do not establish parameter identifiability or performance
# on experimental data.
#
# A deterministic objective evaluated after a step already provides
# the graph needed for the next gradient. The default implementation
# keeps this graph until the next backward pass and still records a
# separate initial evaluation. For a stochastic or stateful closure,
# pass `reuse_loss=False` to request fresh evaluations. L-BFGS retains
# its own line search. For phase-transition sensitivities the default
# seed block contains at most 128 outputs. These four fits do not time
# the sensitivity calculation.

# %%
old_fit, new_fit = (read(f"{tag}_fitting") for tag in ("before", "after"))
assert new_fit["checked"] and old_fit["iterations"] == new_fit["iterations"] == 16
fits = []
for a, b in zip(old_fit["rows"], new_fit["rows"], strict=True):
    for k in ("case", "components", "states", "losses", "parameters", "final_loss"):
        assert a[k] == b[k]
    assert b["final_loss"] == min(b["losses"])
    assert (a["calls"], b["calls"]) == (33, 18)
    q1, median, q3 = np.quantile(b["samples_ns"], [0.25, 0.5, 0.75]) / 1e6
    fits.append(
        {
            "Objective": b["case"],
            "States": b["states"],
            "Parameters": len(b["parameters"]),
            "Previous ms": a["median_ns"] / 1e6,
            "Q1 ms": q1,
            "Median ms": median,
            "Q3 ms": q3,
            "Speedup": a["median_ns"] / b["median_ns"],
        }
    )
fit_table = pd.DataFrame(fits).set_index("Objective")
display(fit_table.round(2))

# %%
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
names = ["PR78 VLE", "PR78 pressure", "GERG pressure", "EOS-CG pressure"]
for a, b, color, name in zip(
    old_fit["rows"], new_fit["rows"], colors[1:], names, strict=True
):
    steps = np.arange(len(a["losses"]))
    left.semilogy(steps, a["losses"], color=color, lw=1.8, label=name)
    left.scatter(
        steps, b["losses"], edgecolors=color, facecolors="white", s=16, zorder=3
    )
left.set(xlabel="Adam step", ylabel="Mean squared residual", xticks=np.arange(0, 17, 4))
left.legend(frameon=False, fontsize=9, ncols=2)
left.set_title("Loss by optimizer step", loc="left", weight="bold")
elapsed = fit_table[["Previous ms", "Median ms"]].to_numpy()
y = np.arange(len(names))
right.barh(y + 0.18, elapsed[:, 0], height=0.32, color="#a4afb9", label="Previous")
right.barh(y - 0.18, elapsed[:, 1], height=0.32, color="#006a70", label="Current")
for i, row in enumerate(fit_table.itertuples()):
    right.text(elapsed[i, 0] + 3, i, f"{row.Speedup:.2f}\u00d7", va="center")
right.set(
    yticks=y,
    yticklabels=names,
    xlim=(0, elapsed.max() * 1.3),
    xlabel="Elapsed time for 16 steps (ms)",
)
right.invert_yaxis()
right.legend(frameon=False, loc="lower right")
right.set_title("Median time across seven fits", loc="left", weight="bold")
for ax in (left, right):
    ax.spines[["right", "top"]].set_visible(False)
plt.show()

# %% [markdown]
# **Figure 2.** Previous losses (lines) coincide with the current values
# (circles) at every step. Each fit returns the parameters at the lowest
# observed loss, which can precede the last step. The pressure fits use
# relative residuals. The VLE residual has a different scale.
#
# ## Scope of the gains
#
# The five binary states gave speedups of 6.2-13.8 for PIP and 10.8-23.5
# for response derivatives. CPA phase properties became 2.17 times as
# fast. Several other individual property calls took longer. For TP flash
# the measured batch speedups were 1.18-1.31 on CPU and 1.16-1.20 on GPU.
# Scalar PR78 with default initialization changed little. Fitting used
# 18 objective calls instead of 33 and gave the same loss histories and
# selected parameters. The timing ranges describe these workloads and
# do not give confidence intervals for other states or hardware.
#
# See the [reproduction commands](../../docs/performance.md#reproducing-study-43)
# for how to regenerate the data. This notebook reads the recorded runs
# and executes a higher-derivative example without requiring teqp.
