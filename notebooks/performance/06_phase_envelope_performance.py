# %% [markdown]
# # Phase envelopes and performance characteristics
#
# How does an isopleth compare with a grid of independent flashes and
# six methods for labeling the phases? We use an equimolar mixture of
# methane and n-butane, PR78, the packaged pure-component constants,
# quadratic mixing and zero binary interactions. We compare with the
# frozen ThermoPack pressure series for numerical verification. The cubic
# root timings at the end measure a separate operation.
#
# Sources
#
# - saturation-point and phase-envelope formulation: Michelsen and Mollerup,
#   *Thermodynamic Models*, 2nd ed. (2007), chapter 12,
#   <https://books.google.com/books?id=qjmeOgAACAAJ>
# - Peng–Robinson equation: <https://doi.org/10.1021/i160057a011>
# - external reference implementation:
#   <https://github.com/thermotools/thermopack/releases>

# %%
import platform
import time
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import pandas as pd
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

import torch_flash as tf
from torch_flash import component_set, peng_robinson_1978, phase_envelope

tf.configure(device="cpu", dtype=torch.float64, num_threads=1)
torch.set_default_dtype(torch.float64)
repo_root = next(
    candidate
    for candidate in (Path.cwd(), *Path.cwd().parents)
    if (candidate / "pyproject.toml").is_file()
)
print(
    {
        "platform": platform.platform(),
        "CPU": platform.processor() or platform.machine(),
        "torch-flash": tf.__version__,
        "dtype": torch.get_default_dtype(),
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "CUDA available": torch.cuda.is_available(),
    }
)

# %% [markdown]
# ## Isopleth bubble and dew branches

# %%
components = component_set(("methane", "n_butane"))
model = peng_robinson_1978(components)
composition = torch.tensor([0.5, 0.5])
temperatures = torch.linspace(235.0, 300.0, 8)
envelope = phase_envelope(model, temperatures, composition)

records = []
for kind, points in envelope.items():
    for point in points:
        records.append(
            {
                "kind": kind,
                "T [K]": point.temperature.item(),
                "P [MPa]": point.pressure.item() / 1.0e6,
                "converged": point.converged,
                "residual": point.residual_norm.item(),
            }
        )
envelope_frame = pd.DataFrame(records)
assert envelope_frame.converged.all() and envelope_frame.residual.max() <= 1.0e-8
assert all(
    (point.incipient_composition - composition).abs().max() > 0.1
    for points in envelope.values()
    for point in points
)
envelope_frame

# %%
thermopack_wide = pd.read_csv(
    repo_root / "tests" / "data" / "thermopack_pr_phase_envelope.csv"
)
thermopack_records = []
for row in thermopack_wide.itertuples(index=False):
    thermopack_records.extend(
        (
            {
                "kind": "bubble",
                "T [K]": row.temperature_K,
                "P ThermoPack [MPa]": row.bubble_pressure_Pa / 1.0e6,
                "incipient methane ThermoPack": row.bubble_y_methane,
            },
            {
                "kind": "dew",
                "T [K]": row.temperature_K,
                "P ThermoPack [MPa]": row.dew_pressure_Pa / 1.0e6,
                "incipient methane ThermoPack": row.dew_x_methane,
            },
        )
    )
thermopack_frame = pd.DataFrame(thermopack_records)
comparison = pd.merge_asof(
    envelope_frame.sort_values(["T [K]", "kind"]),
    thermopack_frame.sort_values(["T [K]", "kind"]),
    on="T [K]",
    by="kind",
    direction="nearest",
    tolerance=1.0e-6,
)
if comparison["P ThermoPack [MPa]"].isna().any():
    raise RuntimeError("a torch-flash envelope point has no ThermoPack match")
comparison["pressure relative difference [%]"] = (
    100.0
    * (comparison["P [MPa]"] - comparison["P ThermoPack [MPa]"])
    / comparison["P ThermoPack [MPa]"]
)
assert comparison["pressure relative difference [%]"].abs().max() < 5.0
comparison

# %%
fig, ax = plt.subplots(figsize=(6.3, 4.0))
for kind, group in envelope_frame.groupby("kind"):
    reference = thermopack_frame.query("kind == @kind")
    ax.plot(
        group["T [K]"],
        group["P [MPa]"],
        "o-",
        label=f"torch-flash {kind}",
    )
    ax.plot(
        reference["T [K]"],
        reference["P ThermoPack [MPa]"],
        "x--",
        label=f"ThermoPack {kind}",
    )
ax.set(xlabel="Temperature [K]", ylabel="Pressure [MPa]")
ax.set_yscale("log")
ax.grid(alpha=0.25)
ax.legend()
plt.show()

# %% [markdown]
# ## Parity and residual diagnostics
#
# The two implementations use independent pure-component databases. The
# resulting smooth, systematic offset is therefore assessed with an
# engineering tolerance instead of being presented as bitwise agreement.

# %%
fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.1), constrained_layout=True)
for kind, group in comparison.groupby("kind"):
    axes[0].scatter(
        group["P ThermoPack [MPa]"],
        group["P [MPa]"],
        label=kind,
    )
limits = [
    comparison["P ThermoPack [MPa]"].min() * 0.8,
    comparison["P ThermoPack [MPa]"].max() * 1.2,
]
axes[0].plot(limits, limits, "k--", linewidth=1, label="1:1")
axes[0].set(
    xscale="log",
    yscale="log",
    xlim=limits,
    ylim=limits,
    xlabel="ThermoPack pressure [MPa]",
    ylabel="torch-flash pressure [MPa]",
)
axes[0].grid(alpha=0.25, which="both")
axes[0].legend()

for kind, group in comparison.groupby("kind"):
    axes[1].plot(
        group["T [K]"],
        group["pressure relative difference [%]"],
        "o-",
        label=kind,
    )
axes[1].axhline(0.0, color="k", linewidth=1)
axes[1].set(
    xlabel="Temperature [K]",
    ylabel="Pressure difference vs ThermoPack [%]",
)
axes[1].grid(alpha=0.25)
axes[1].legend()
plt.show()

# %%
pd.Series(
    {
        "points compared": len(comparison),
        "all torch-flash points converged": comparison.converged.all(),
        "max nonlinear residual": f"{comparison.residual.max():.3e}",
        "max |pressure difference| [%]": (
            comparison["pressure relative difference [%]"].abs().max()
        ),
    }
)


# %% [markdown]
# ## Continuation through the turn and an independent TP grid
#
# The temperature grid covers the reference calculations from the separate
# implementation. To follow the rest of the curve, we change the independent
# variable to a log equilibrium ratio, following the saturation equations of
# [Michelsen (1980), Eq. (18)](https://doi.org/10.1016/0378-3812(80)80001-X).
# Each branch stops at a finite separation. A separate critical-point solve
# sets the second and third composition derivatives of the reduced Gibbs
# energy to zero. We retain the order of continuation through the temperature
# maximum. A maximum in temperature need not be the critical point.
#
# Each timing starts after constructing the inputs. The first call is timed
# separately for each operation, then we report the median of three repeats
# in the same process. These CPU times exclude figure generation. The grid
# flash has no access to the envelope or the phase labels.

# %%
def measure(label, operation, repeats=3):
    """Record first and repeated wall times for this CPU study."""
    start = time.perf_counter()
    result = operation()
    first_ms = 1e3 * (time.perf_counter() - start)
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = operation()
        samples.append(1e3 * (time.perf_counter() - start))
    timings.append((label, first_ms, median(samples), min(samples), max(samples)))
    return result


timings = []
trace_t = torch.linspace(235.0, 300.0, 32)
branches = measure(
    "Envelope · 2 branches (32 T + 69 log K each)",
    lambda: tf.trace_phase_envelope_set(
        model,
        composition,
        trace_t,
        vapor_liquid_closure_points=69,
        vapor_liquid_closure_log_k=0.002,
    ),
).vapor_liquid
for points in branches.values():
    assert len(points) == 101
    assert all(point.converged and point.residual_norm <= 1e-8 for point in points)
    for point in points:
        other = point.incipient_composition
        assert (other > 0).all() and (other - composition).abs().max() > 1e-4
        torch.testing.assert_close(
            other.sum(), other.new_tensor(1.0), rtol=0, atol=1e-14
        )
end = branches["dew"][-1]
critical = tf.binary_critical_point(
    model,
    composition,
    initial_temperature=end.temperature,
    initial_pressure=end.pressure,
)
assert critical.converged and critical.residual_norm <= 1e-9
for points in branches.values():
    assert abs(points[-1].temperature - critical.temperature) < 0.1
    assert abs(points[-1].pressure - critical.pressure) < 1e4
print(
    f"Critical point   {critical.temperature:.4f} K   {critical.pressure / 1e6:.5f} MPa"
)
print(
    f"Maximum sampled dew temperature   {max(float(p.temperature) for p in branches['dew']):.3f} K"
)

# %%
pressure_axis = torch.linspace(1e5, 12e6, 48)
temperature_axis = torch.linspace(235.0, 420.0, 48)
pressure, temperature = torch.meshgrid(pressure_axis, temperature_axis, indexing="ij")
state = tf.ChemicalState(temperature, pressure, composition)
grid = measure("TP flash · 48 by 48", lambda: tf.flash_grid(model, state))
assert grid.converged.all()
assert grid.fugacity_residual.max() <= 1e-8
assert grid.material_balance_residual.max() <= 5e-11
present = torch.arange(3)[None, :] < grid.phase_counts[:, None]
assert (grid.phase_fractions[present] > 0).all()
phase_x = grid.phase_compositions[present]
assert (phase_x > 0).all()
torch.testing.assert_close(
    phase_x.sum(-1), torch.ones_like(phase_x[:, 0]), rtol=0, atol=1e-12
)
two = grid.phase_counts == 2
assert (grid.phase_compositions[two, 0] - grid.phase_compositions[two, 1]).abs().amax(
    -1
).min() > 1e-6
identity = measure(
    "Identification · six criteria", lambda: tf.identify_grid_phases(model, grid)
)
print(f"Maximum log-fugacity mismatch   {grid.fugacity_residual.max():.3e}")
print(f"Maximum material imbalance     {grid.material_balance_residual.max():.3e}")
pd.DataFrame(
    timings, columns=["Workload", "First [ms]", "Median [ms]", "Min [ms]", "Max [ms]"]
)

# %% [markdown]
# A label describes a supplied phase. It does not determine how many phases
# minimize Gibbs energy. The right panel uses the phase identification parameter
# (PIP) of [Venkatarathnam and Oellrich, Eq. (17)](https://doi.org/10.1016/j.fluid.2010.12.001). Dots mark cells with at
# least one ambiguous phase. Different criteria may assign different labels
# in the vicinity of the critical region.

# %%
pip = identity.methods.index("venkatarathnam-oellrich-phase-identification-parameter")
ambiguous = (identity.ambiguous[pip] & present).any(-1).reshape(grid.grid_shape)
fig, axes = plt.subplots(
    1, 2, figsize=(11.5, 4.8), sharey=True, constrained_layout=True
)
for ax, codes, colors, names, title in (
    (
        axes[0],
        grid.phase_counts.reshape(grid.grid_shape) - 1,
        ["#e5edf5", "#81c8ba", "#da946e"],
        ["One", "Two", "Three"],
        "Equilibrium phase count",
    ),
    (
        axes[1],
        identity.region_codes[pip],
        ["#e4eef8", "#b0bece", "#81c8ba", "#eab677", "#aa688d", "#656565"],
        tf.GRID_PHASE_REGION_LABELS,
        "PIP classification",
    ),
):
    ax.pcolormesh(
        temperature_axis,
        pressure_axis / 1e6,
        codes,
        cmap=ListedColormap(colors),
        vmin=-0.5,
        vmax=len(colors) - 0.5,
        shading="nearest",
    )
    legend = [Patch(color=colors[i], label=names[i]) for i in codes.unique().tolist()]
    for kind, points in branches.items():
        ax.plot(
            [p.temperature.item() for p in points],
            [p.pressure.item() / 1e6 for p in points],
            color="#143b53" if kind == "bubble" else "#ac3e25",
            lw=1.8,
            label=kind.title(),
        )
    ax.scatter(
        critical.temperature,
        critical.pressure / 1e6,
        marker="*",
        s=115,
        color="#222832",
        edgecolor="white",
        linewidth=0.6,
        zorder=4,
        label="Critical",
    )
    if ax is axes[1]:
        ax.scatter(
            temperature[ambiguous],
            pressure[ambiguous] / 1e6,
            s=3,
            color="#43405e",
            label="Ambiguous",
        )
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(
        handles=legend + handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncols=3,
        frameon=False,
        fontsize=9,
    )
    ax.set(xlabel="Temperature [K]", title=title, xlim=(235, 420), ylim=(0.1, 12))
axes[0].set_ylabel("Pressure [MPa]")
plt.show()

# %%
pd.DataFrame(
    {
        "Criterion": identity.methods,
        "Ambiguous active phases": (identity.ambiguous & present)
        .sum(dim=(1, 2))
        .tolist(),
        **{
            label: (identity.region_codes == i).sum(dim=(1, 2)).tolist()
            for i, label in enumerate(tf.GRID_PHASE_REGION_LABELS)
        },
    }
)

# %% [markdown]
# The low-pressure section below 0.1 MPa appears in the reference comparison
# above. The sampled grid cannot resolve boundaries within a cell. Compare
# the two branches with the phase count before interpreting the change in
# label between two liquids (LL) and a liquid and a vapor (LV).

# %% [markdown]
# ## Batched cubic-root throughput

# %%
batch_size = 20_000
t_batch = torch.linspace(240.0, 380.0, batch_size)
p_batch = torch.linspace(1.0e5, 8.0e6, batch_size)
x0 = torch.linspace(0.05, 0.95, batch_size)
x_batch = torch.stack((x0, 1.0 - x0), dim=-1)

z_batch = measure("Batched roots", lambda: model.z_factors(t_batch, p_batch, x_batch))
scalar_count = 500
z_scalar = measure(
    "Scalar roots",
    lambda: torch.stack(
        [
            model.z_factors(t_batch[i], p_batch[i], x_batch[i])
            for i in range(scalar_count)
        ]
    ),
)
torch.testing.assert_close(z_scalar, z_batch[:scalar_count], rtol=1e-11, atol=1e-13)
batch_seconds = 1.0e-3 * timings[-2][2]
scalar_seconds = 1.0e-3 * timings[-1][2]

pd.Series(
    {
        "batch states": batch_size,
        "batch first [ms]": timings[-2][1],
        "scalar loop first [ms]": timings[-1][1],
        "batch median [s]": batch_seconds,
        "scalar loop median [s]": scalar_seconds,
        "batch states/s": batch_size / batch_seconds,
        "scalar-loop states": scalar_count,
        "scalar-loop states/s": scalar_count / scalar_seconds,
        "vectorization speed ratio": (
            (batch_size / batch_seconds) / (scalar_count / scalar_seconds)
        ),
        "all finite": torch.isfinite(z_batch).all().item(),
    }
)

# %%
if torch.cuda.is_available():
    cuda_components = components.to(device="cuda")
    cuda_model = peng_robinson_1978(cuda_components)
    t_cuda, p_cuda, x_cuda = t_batch.cuda(), p_batch.cuda(), x_batch.cuda()
    torch.cuda.synchronize()
    gpu_seconds = []
    for _ in range(4):
        started = time.perf_counter()
        z_cuda = cuda_model.z_factors(t_cuda, p_cuda, x_cuda)
        torch.cuda.synchronize()
        gpu_seconds.append(time.perf_counter() - started)
    torch.testing.assert_close(z_cuda.cpu(), z_batch, rtol=1e-9, atol=1e-12)
    print(
        {
            "GPU": torch.cuda.get_device_name(),
            "first [s]": gpu_seconds[0],
            "median states/s": batch_size / median(gpu_seconds[1:]),
        }
    )
else:
    print("CUDA comparison skipped on this host.")

# %% [markdown]
# The pressure comparison covers 16 saturation points from 235 to 300 K.
# The continuation reaches the temperature maximum and approaches the
# independently solved critical point from both sides. The assertions bound
# the endpoint differences by 0.1 K and 10 kPa. A grid cell contains a single
# equilibrium result even when the six labeling methods disagree. The root
# benchmark measures only the algebraic step and cannot predict flash throughput.
