# High-performance setup

For a single homogeneous state, request only the properties you need.
For repeated fixed-shape calls, measure the first compilation separately.
For independent states, measure throughput at the batch sizes your
application actually uses.

## Scalar latency and batch scaling

The studies in `notebooks/performance` use float64. The measurements
used two Xeon Silver 4216 processors and up to two RTX A5000 GPUs with
24 GiB each. Unless marked as first calls, times below are warmed medians. The notebooks
also report first calls and quartiles.

### Automatic selection and scalar gradients

The main platform wheel bundles the cubic and Helmholtz CPU modules.
The loader checks the installed PyTorch version and C++ ABI before
selecting a linked Helmholtz module. When the bridge is absent or
incompatible, the portable C++ module supplies derivatives to a Python
autograd node. No compiler runs at import time. Source builds can use
the tensor equations alone. Trainable tables, mapped states, unsupported
precisions and CUDA also use the tensor implementation.

For a residual Helmholtz energy density, call
`model.residual_helmholtz_density(t, c)` with component densities in
mol/m³. Its gradient with respect to `c` gives the residual chemical
potentials. This scalar includes the temperature factor and its
derivatives in the same node. Two calls to `torch.autograd.grad`
share saved inputs. Additional derivatives use the tensor equations.

### Which calculations share work automatically?

For PR76, PR78 and SRK, the built-in fugacity calculation reuses
pure-component parameters and volume translations at the same temperature
and pressure. With temperature-dependent quadratic mixing, PPR78 or
E-PPR78, it also reuses the matrix of unlike attraction parameters.
The solver calls a custom fugacity method separately for each phase.

| Calculation | Scope of reuse |
| --- | --- |
| Batched stability | The feed and all trial compositions share one set of parameters per state. |
| Two-phase and multiphase flash | All phases and iterations share the parameters at fixed temperature and pressure. |
| Bubble and dew points, phase boundaries and binary three-phase invariants | At each trial temperature and pressure, all phases share the same parameters. |
| Fitting to observed phase compositions | Each phase pair shares one evaluation. Each objective call uses the current fitted parameters. |

For `molar_enthalpy_of_mixing`, all compositions at the supplied temperature
and pressure share the pure-component reference enthalpies. Cubic models
evaluate the mixtures and the pure components together. GERG-2008 and
EOS-CG do the same for batched compositions and retain the scalar density
solver for a single mixture. CPA solves for one composition at a time.
These operations preserve the PyTorch graph for the supplied state and
trainable parameters. They require no runtime option.

### Envelopes, grid flashes and phase identification

[Study 06](https://github.com/ThermoPhase-FCSRG/torch-flash/blob/main/notebooks/performance/06_phase_envelope_performance.ipynb)
compares a methane/n-butane envelope with independent TP flashes.
It times the envelope, the equilibrium calculation and the six phase
identification methods separately. The grid returns phase counts before
any method assigns a liquid or vapor label. A difference between labels
near a critical point need not imply a different equilibrium.

For a smooth cubic branch, `phase_envelope` reuses the previous solutions
to predict the next pressure and equilibrium ratios. At a temperature
turn, `continue_saturation_branch` can prescribe one log equilibrium ratio
instead. The equations follow
[Michelsen (1980), Eq. (18)](https://doi.org/10.1016/0378-3812(80)80001-X).
On CPU, the float64 corrector uses the same derivatives of log fugacity
for phase boundaries and three-phase grid refinement. Fixed quadratic
interactions permit an entire branch to run in one native call.
Temperature-dependent interactions are evaluated at each new temperature.
Differentiable inputs keep the tensor equations. A collapsed solution
with equal compositions on a single root cannot establish coexistence.
The local directional curvature check on short tie lines does not
establish global stability.

For binary Helmholtz models, the bubble solver reuses residual Helmholtz
derivatives at the two trial volumes. During pressure continuation, a
sudden collapse of the tie line or an exchange of phase compositions
triggers refinement. Inspect the convergence flags before plotting.
Use a separate criticality test to interpret the highest accepted pressure.

#### CPU verification

The following float64 measurements use one Xeon Silver 4216 core and
PyTorch 2.12.1. Each row compares the same inputs with the implementation
at `91e9a38`. The first call to each workload precedes seven timed repeats.
The input model and arrays already exist at the start of each call.

| Envelope workload | First, reference / current (ms) | Median, reference / current (ms) | Speedup |
| --- | ---: | ---: | ---: |
| PR78 methane/n-butane, 32 bubble and 32 dew | 1022 / 3.05 | 1019 / 2.87 | 355× |
| PR78 methane/ethane/n-butane, 32 bubble and 32 dew | 1015 / 2.89 | 1013 / 2.91 | 348× |
| PR78 CO₂/N₂, 48 bubble | 1492 / 3.43 | 689 / 1.71 | 403× |
| PR78 CO₂/N₂, 59 log-ratio steps | 915 / 1.26 | 913 / 1.47 | 621× |
| GERG-2008 N₂/H₂, 70.4 K | 1578 / 797 | 786 / 342 | 2.30× |
| GERG with 2021 H₂ terms, CO₂/H₂, 235 K | 546 / 248 | 548 / 249 | 2.20× |
| EOS-CG-2021 CO₂/H₂, 260 K | 351 / 67 | 352 / 65.5 | 5.37× |
| GERG with 2021 H₂ terms, methane/H₂, fixed composition | 787 / 486 | 804 / 487 | 1.65× |

The hydrocarbon feeds were (0.5, 0.5) and (0.3, 0.2, 0.5) at 235–300 K
with zero interactions. The CO₂/N₂ case uses the translated 90/10 PR78
parameters in `tests/test_co2_pr78_study.py`, first from 250 to 296.4 K
then to ln K(CO₂) = 0.03. Across the 235 cubic points all solves
converged with the same iteration counts. Maximum absolute differences
were 0.174 Pa, 9.4 × 10⁻⁷ K and 1.7 × 10⁻¹³ in incipient mole fraction.
The largest absolute residual was below 10⁻⁸. The sampled maximum
temperature was 297.19425 K at 8.53922 MPa.

For the first two Helmholtz isotherms, the H₂ grid was
`0.002 + 0.978 * linspace(0, 1, n)**2.5`, with 61 and 31 starting
compositions. Pressure continuation used 10 and 4 points, with 0 and
20 refinement steps, respectively. The pressure limits were 105 and
315 MPa. EOS-CG used 31 equally spaced H₂ fractions from 0.02 to 0.12.
The equimolar methane/H₂ calculation used seven temperatures from 155 to
60 K and a 70 MPa reporting limit. The four traces retained their
convergence masks, including rejected trials. The largest absolute
differences on accepted states were 2.33 × 10⁻¹⁰ Pa and 1.12 × 10⁻¹⁶
in mole fraction. These timings characterize regular traces. They do
not predict the cost of a restart or of tracing a different branch.

#### Grid equilibrium and phase labels

`flash_grid` compacts the remaining stability trials when fewer than half
are active in a large CPU batch with constant quadratic mixing. The
three-phase corrector rechecks the log-fugacity equations in PyTorch.
The topology audit uses neighboring states as initial estimates and
accepts a replacement only after testing the target state.

The grid timings below include phase discovery, refinement and topology
checks. Each pair shows the reference followed by the current solver,
with three repeats after the first call. For CUDA, both implementations
ran in alternating order in one process, with synchronization before
and after each measurement.

| Grid | Device | First (s) | Median (s) | Speedup |
| --- | --- | ---: | ---: | ---: |
| PR78 methane/n-butane, 48 × 48 | CPU | 3.16 / 2.05 | 2.23 / 1.17 | 1.91× |
| PR78 methane/n-butane, 96 × 96 | CPU | 6.39 / 3.65 | 5.85 / 3.52 | 1.66× |
| SRK methane/CO₂, 24 × 24 | CPU | 3.52 / 1.55 | 3.60 / 1.54 | 2.34× |
| PR78 North Ward Estes, 12 × 12 | CPU | 4.71 / 1.36 | 4.97 / 1.35 | 3.68× |
| PR78 North Ward Estes, 32 × 32 | CPU | 7.16 / 2.68 | 7.34 / 2.44 | 3.01× |
| PR78 North Ward Estes, 64 × 64 | CPU | 16.86 / 7.94 | 15.54 / 8.53 | 1.82× |
| PR78 methane/n-butane, 96 × 96 | CUDA | 12.78 / 5.53 | 10.56 / 5.66 | 1.86× |
| PR78 North Ward Estes, 12 × 12 | CUDA | 27.10 / 21.01 | 27.42 / 21.21 | 1.29× |

The methane/n-butane grids used the equimolar feed at 200–420 K and
0.1–10 MPa. The SRK grid used 180 K, 0.05–7 MPa and methane fractions
from 0.001 to 0.999, with the nearest pressure set to the three-phase
invariant. The seven-component North Ward Estes grids used 301.48 K,
5–20 MPa and injection fractions from 0.001 to 0.999. The mixture
parameters, invariant and feed streams are defined in
`tests/conftest.py` and `tests/test_grid.py`. All axes were linear.

All 17,360 CPU cells converged with the same phase counts and maximum
differences below 1.4 × 10⁻¹¹ in phase fraction and 1.8 × 10⁻¹² in
component mole fraction. The 32 × 32 oil grid retained 17 three-phase
cells. Independent Gibbs minimization confirmed all 17. One cell needed
16 independent refinements and 32 random starts to resolve the third
phase. The CUDA grids shown here were slower than the corresponding
CPU grids, especially when only a few states remained for refinement.

For a separate measurement of `identify_grid_phases`, both versions
received the same equilibrium compositions. The table reports the
elapsed time for all six methods together, with nine repeats after the
first call. CPU conditions match the envelope study. CUDA used one
RTX A5000 with PyTorch 2.9.1+cu128 and device synchronization.

| Grid | Device | First, reference / current (ms) | Median, reference / current (ms) |
| --- | --- | ---: | ---: |
| SRK methane/CO₂, 24 × 24 | CPU | 891 / 18.9 | 31.5 / 17.3 |
| PR78 North Ward Estes, 32 × 32 | CPU | 39.5 / 24.0 | 40.8 / 22.6 |
| PR78 methane/n-butane, 96 × 96 | CPU | 233 / 136 | 230 / 137 |
| SRK methane/CO₂, 24 × 24 | CUDA | 1511 / 459 | 36.8 / 22.3 |
| PR78 North Ward Estes, 32 × 32 | CUDA | 40.8 / 24.5 | 38.5 / 23.2 |
| PR78 methane/n-butane, 96 × 96 | CUDA | 206 / 112 | 206 / 113 |

The inputs comprise 17,103 active phases per device. Identities, ambiguity
flags and region codes matched for every criterion. The maximum absolute
difference in the dimensionless phase identification parameter was
3.02 × 10⁻¹⁴. See the [phase identification guide](theory/phase-identification.md)
for definitions and limitations.

### Differentiable Helmholtz operators

For GERG-2008 and EOS-CG-2021, use the operator that matches the
coordinates of the problem. With component densities `c` in mol/m³,
`model.residual_helmholtz_density_hvp(t, c, dc)` returns the change in
residual chemical potentials along `dc`. With mole amounts `n` and total
volume `v`, use `model.residual_helmholtz_hvp(t, v, n, dn)`. The second
form uses `c = n / v` and `dc = dn / v` at fixed volume. If the objective
also needs the pressure response, a joint call shares the evaluation of
the residual terms.

```python
import torch
import torch_flash as tf

cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1)
model = tf.gerg2008(("methane", "nitrogen"))
t = cfg.tensor(320.0).requires_grad_()
c = cfg.tensor([2700.0, 300.0]).requires_grad_()
state = model.residual_helmholtz_properties(t, c)
(dp_dt,) = torch.autograd.grad(state.pressure, t, create_graph=True)
torch.testing.assert_close(dp_dt, state.pressure_temperature_derivative)
```

The five results are residual energy density, total pressure, residual
chemical potentials and the two pressure slopes at fixed composition.
On a linked CPU build, one autograd node serves all five outputs.
The terminal reverse pass combines the weights of the requested
fields. For a Hessian-vector product with direction `d` and incoming
weight `w`, the gradient of `w.T @ H @ d` in temperature and
concentrations is the mixed directional derivative of the energy
gradient along `d` and `w`. The gradient in `d` is `H @ w`. Computing these
contractions takes quadratic pair work and linear temporary storage
in the number of components, excluding the model tables. A dense Hessian
requires quadratic output storage. Further differentiation with
`create_graph=True` uses the tensor equations, as do trainable tables,
batches, function transforms and CUDA.

### Total molar properties at a prescribed density

When several properties refer to the same homogeneous state, call
`model.molar_helmholtz_properties` once. Temperature is in K and molar
density is in mol/m³. A mixture takes relative amounts or mole fractions
on the last axis. A pure-fluid wrapper takes only temperature and density.

```python
import torch
import torch_flash as tf

cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1)
model = tf.gerg2008(("methane", "nitrogen"))
t = cfg.tensor(320.0).requires_grad_()
rho = cfg.tensor(3000.0)
x = cfg.tensor([0.9, 0.1])
state = model.molar_helmholtz_properties(t, rho, x)
(dh_dt,) = torch.autograd.grad(state.molar_enthalpy, t, create_graph=True)
torch.testing.assert_close(
    dh_dt,
    state.molar_heat_capacity_cv + state.pressure_temperature_derivative / rho,
    rtol=2e-12,
    atol=5e-14,
)
```

The slope in this example holds density fixed. The isobaric heat
capacity `state.molar_heat_capacity_cp` holds pressure fixed. All
eleven outputs share one evaluation of the ideal and residual terms.
The reference for energy and entropy comes from the ideal coefficients.
For an externally specified caloric standard state at fixed pressure,
use `thermal_properties`. The density-based call does not select a
phase or reject a negative heat capacity.

On an eligible scalar CPU state, the kernel evaluates the ideal and
residual terms once. One autograd node replays the tensor equations for
the requested reverse pass. For batches, CUDA and fitted parameters,
the tensor implementation differentiates the molar Helmholtz energy
divided by temperature. It forms the internal energy as
`T * (a / T + s)`. This preserves the zero derivative with respect to
the fitted entropy reference. A vectorized reverse pass gives the heat
capacity at constant volume and the two pressure slopes without forming
a Jacobian between different batch entries. The model does not retain
a graph across calls or optimizer steps.

[Study 48](#reproducing-study-48) compares one joint call with nine
separate calls. The pressure call already returns both slopes. The CPU
experiment covers 80 prescribed states of GERG-2008 and EOS-CG-2021
with two to 21 components. It measures a single state, ten states in a
batch and a scalar evaluation with one weighted reverse pass. Use a
dedicated method when you need just one field.

On an RTX A5000, for 1280 device-resident rows, the median speedup
across eight mixtures was 5.03× for the values and 4.65× for the values
and their weighted gradient. The median reduction in peak additional
tensor storage was 0.16% and 72.9%, respectively. These ratios compare
the two call patterns within the same build, with float64 inputs and a
fresh graph for every gradient. They exclude input transfers, density
solves and phase equilibrium. The notebook reports first calls, warmed
times and numerical agreement separately.

### Reference states and teqp timings

[Study 49](#reproducing-study-49) compares eleven scalar properties with
teqp 0.23.2 at 50 GERG-2008 and 30 EOS-CG-2021 states. The timed teqp
calculation uses the [same ideal reference](model-scope.md#multiparameter-mixture-equations-of-state)
as the default bundled tables. It combines six residual and three ideal entries
from the [scaled derivative API](https://pages.nist.gov/teqp-docs/en/latest/derivs/derivs.html).
The comparison includes the Python calls, arithmetic and construction
of the results. No flash or density solve is involved.

In two runs on one logical CPU of a Xeon Silver 4216, the median
torch-flash to teqp time ratio for the joint call was 1.02 in both
runs. Each state contributes the ratio of its two warmed median times.
The table shows the first run. Times are medians in microseconds per call.

| Model | States | torch-flash | teqp | Median ratio | Maximum ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| GERG-2008 | 50 | 23.47 | 22.70 | 1.037 | 1.304 |
| EOS-CG-2021 | 30 | 20.75 | 20.58 | 1.013 | 1.207 |

The maximum warmed ratio across both runs was 1.74 or less when
torch-flash also built a fresh graph for all three inputs. The teqp
timer measures values only. Neither timer includes a reverse pass.
Across all twelve call patterns the largest warmed ratio was 4.54 for
pressure alone. Twelve of 1920 individual first observations reached
or exceeded 10. The first observation for a method and state can include
initialization and may benefit from earlier calls in the same process.

The linked CPU extension passes eligible pressure and residual energy
inputs and results as tensors, including when gradients are disabled.
The median speedup for pressure alone over the same code with Python
scalar conversion was 1.62 and 1.55 in the two comparisons.

All 880 fields agreed with matched teqp to `rtol=2e-12` and
`atol=5e-14` in SI units. A separate comparison retains unmodified
reference states. At 298.15 K and 101325 Pa, the ideal contributions
from [ThermoPack 2.2.3](https://github.com/thermotools/thermopack/blob/1884204a45e2a229bdec6728fc34a0c93e391580/src/gergdatadb.f90#L675-L680)
follow Table A1. Its [reference option](https://github.com/thermotools/thermopack/blob/1884204a45e2a229bdec6728fc34a0c93e391580/src/eoslibinit.f90#L1306-L1342)
gave identical values for `DEFAULT` and `IDGAS` in GERG-2008.
[teqp 0.23.2](https://github.com/usnistgov/teqp/blob/v0.23.2/include/teqp/models/GERG/GERG.hpp#L360-L366)
sets the two pure ideal quantities to zero.
[NeqSim 3.16.0](https://github.com/equinor/neqsim/blob/v3.16.0/src/main/java/neqsim/thermo/util/gerg/GERG2008.java#L3173-L3209)
uses precomputed constants for approximately the same zero.
For the 50 mixtures the maximum absolute differences between NeqSim
and stock teqp were 0.000036 J/mol for enthalpy and
0.000000037 J/(mol K) for entropy. Neither quantity met the above
tolerances in any of the 50 states. Pressure met them at all 50.

We also compared the [two GERG databases](parameters.md#gerg-2008-reference-states)
directly. All 550 ISO values agreed with the unmodified teqp model at the
same tolerances. The median warmed ISO to Table A1 time ratios for all
eleven properties were 1.0000 and 0.9991 in two runs. With a fresh graph
they were 1.0012 and 1.0001. Across the four comparisons the 10th and
90th percentiles lay between 0.958 and 1.049. The timings exclude model
construction and backward passes. Each call uses the same code for both
references.

### Gradients and Hessian-vector products with torch.autograd.grad

Study 47 in `47_generic_helmholtz_autograd.ipynb` measures fresh graphs
at the same 80 homogeneous states as study 46. It uses the default
scalar seed. The density gradient differentiates the residual Helmholtz
energy per unit volume with respect to component concentrations. The
other two calls differentiate `rt * model.residual_helmholtz_rt(t, v, n)`
with respect to mole amounts at fixed temperature and volume. The
multiplier stays outside the model. Both gradients give the same
residual chemical potentials. At 1 m³ the directions in concentration
and amount coordinates also coincide numerically.

For independent states of one mixture, put the components on the
last axis and sum the energies before calling autograd. This example
uses the model and configuration above.

```python
t = cfg.tensor([300.0, 320.0])
v = cfg.tensor(1.0)
n = cfg.tensor([[900.0, 100.0], [2700.0, 300.0]]).requires_grad_()
direction = cfg.tensor([[1.0, -2.0], [0.2, 0.1]])
rt = model.gas_constant * t
energy = rt * model.residual_helmholtz_rt(t, v, n)
(mu,) = torch.autograd.grad(energy.sum(), n, create_graph=True)
(product,) = torch.autograd.grad(mu, n, direction)
```

Each row has its own variables. The gradient of the sum therefore
contains all the individual gradients in J/mol. The products give
the change in these potentials in J/mol per step for amount directions
in mol per step. A shared amount vector broadcast over temperatures
instead gives the sum of the responses.

The linked CPU extension selects the batch implementation automatically
for float64 inputs with fixed tables, temperature and volume. It retains
the slopes for each row and contracts the pair contributions with the
incoming direction. For B states and C components, pair work grows
as O(B C²) for dense interactions. The saved slopes and product require
O(B C) storage in addition to the model tables. This bound applies to
the native product. Requesting a graph of the product reconstructs
the tensor equations for further differentiation. The tensor path also
handles fitted tables, active temperatures or volumes, transforms of
the inputs and CUDA.

The table gives warmed ratios of torch-flash to teqp 0.23.2 time
on one CPU thread. For each state we took the median of the two
within-process ratios, then the median across states. The counts
use factors of three for either gradient and ten for the product.

| Calculation | Default ratio | States within target | Explicit unit weights | States within target |
| --- | ---: | ---: | ---: | ---: |
| Density gradient | 5.87 | 20/80 | 5.51 | 30/80 |
| Amount gradient with external RT | 7.62 | 20/80 | 7.29 | 20/80 |
| HVP with external RT | 4.10 | 70/80 | 4.00 | 78/80 |

In the ten methane–nitrogen cases the default HVP took 107.8 µs
and the teqp product took 10.5 µs. All ten missed the scalar target.
The time ratio for the slowest case relative to teqp was 10.93.
With a unit seed prepared before timing, that maximum fell to 10.25.
For those ten states the gradient of the linear objective `rt * n.sum()`
took 55.3 µs, compared with 68.6 µs for the amount gradient and
4.68 µs for the teqp reference. This control puts the cost of
autograd in context. The timing depends on the graph and the PyTorch
build.

For eight batches of ten independent states the median ratios to
a Python loop over teqp were 1.63 for the density gradient, 1.74 for
the amount gradient and 0.95 for the product. For identical batches,
the median speedups over the study 46 build were 20.43, 18.40 and
32.21, respectively. Scalar speedups ranged from 1.00 to 1.02 across
the three task medians. All eight batches were
within the same time factors after aggregating both processes. One
process exceeded a factor of three for both gradients in the smallest
GERG mixture. With `weights = torch.ones_like(t)`, passing the vector
to `torch.autograd.grad(energy, n, weights, create_graph=True)` directly
avoids the sum and its reverse pass. The corresponding median ratios
were 1.45, 1.60 and 0.77. These throughput measurements apply to
known groups of states. A sequential solver that must choose each
state from the preceding result pays the scalar latency.

The maximum absolute differences from teqp were 1.46 × 10⁻¹¹ J/mol
for the gradients and 1.49 × 10⁻¹⁴ J/mol per step for the products.
The driver checks each entry with `rtol=2e-12` and `atol=5e-14`.
The teqp product forms the full Hessian and multiplies it by the
direction. These measurements exclude phase equilibrium and fitting.

Repeated composition derivatives can cancel large terms in the
reducing functions. For normalized mole fractions the tensor equations
use the identity
`sum_i x_i² q_i = sum_i x_i q_i - sum_{i<j} x_i x_j (q_i + q_j)`,
where each pure value is a critical temperature or critical molar
volume. The correction combines with the pair coefficient in
[Kunz and Wagner (2012), Eqs. 16–17](https://doi.org/10.1021/je300655b)
and [Neumann et al. (2023), Eqs. 5–6](https://doi.org/10.1007/s10765-023-03263-6).
The regression checks 120 third- and fourth-order entries against
mixed finite differences of the original expressions. Refining the
arithmetic from 115 to 150 decimal digits and reducing the relative
step from 10⁻¹⁴ to 10⁻²¹ gave identical results rounded to float64.
Both calculations use the model tables, so this checks differentiation
and leaves the transcription of the parameters outside its scope.

### Timings of the differentiable property operators

Study 46 in `46_helmholtz_operators.ipynb` compares one-thread CPU
calls against teqp 0.23.2. The table gives warmed medians for ten
methane–nitrogen states in µs. Each ratio is computed within a state
and process, then aggregated over two processes and ten states. The
last column counts states meeting the target across all 80 states
in eight mixture groups. A tracked result retains a graph for further
derivatives. The teqp call returns values and forms the full Hessian
before multiplying by the direction.

| Calculation | torch-flash | teqp | Ratio | Target | Met out of 80 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Concentration HVP, fixed inputs | 13.69 | 11.41 | 1.18 | ≤2 | 80 |
| Concentration HVP, tracked | 15.81 | 11.67 | 1.34 | ≤3 | 80 |
| Concentration Hessian, tracked | 17.71 | 8.86 | 2.01 | ≤3 | 80 |
| Residual chemical potentials, tracked | 13.28 | 5.29 | 2.52 | ≤3 | 80 |
| Pressure and both slopes, tracked | 15.89 | 9.90 | 1.54 | ≤3 | 80 |
| Reduced residual energy and both slopes, tracked | 15.23 | 7.31 | 2.11 | ≤3 | 80 |
| Five fields, tracked | 19.34 | 15.27 | 1.27 | ≤3 | 80 |
| Potentials via one generic reverse pass | 59.33 | 5.72 | 10.99 | ≤3 | 20 |
| HVP via two reverse passes with external RT | 123.01 | 12.44 | 9.82 | ≤10 | 76 |

The joint call for fixed inputs took less time than three separate
calls at all 80 states. The median speedup was 2.72, with a range
of 2.33–3.09. The ratios for the HVP with external RT
ranged from 9.40 to 10.93 for methane and nitrogen. Six of the ten
states met the target. These timings include the outer multiplication
and both calls to `torch.autograd.grad`.

The maximum absolute difference from teqp for the concentration HVP
was 1.49 × 10⁻¹⁴ J/mol per step. The checks used `rtol=2e-12` and
`atol=5e-14` for each value. In a separate comparison at eight states,
computing a fresh HVP and its reverse pass took a median of 114 µs
with the linked operators and 91.7 ms using automatic differentiation
of the PyTorch equations. This comparison includes contractions of
third derivatives. The timings describe homogeneous states and do
not include a density root, phase split or parameter fit.

### Multiplying the reduced energy by RT

Study 45 in `45_external_rt_autograd.ipynb` measures
`rt * model.residual_helmholtz_rt(t, volume, n)` with the default
unit gradient. Each call includes the outer multiplication, construction
of the gradient graph and two calls to `torch.autograd.grad`. At fixed
temperature and unit volume this gives the same directional change in
residual chemical potentials as the teqp 0.23.2 residual Helmholtz
Hessian followed by a matrix-vector product.

With fixed temperature and volume, the linked CPU kernel reads a
contiguous direction and writes the product into the result tensor.
The outer multiplication stays in the graph, so differentiating with
respect to temperature includes the derivative of the factor itself.
The implementation uses the same contraction for any component count.

Each time and ratio below is a median across ten methane-nitrogen
states. We computed the ratios within each state using seven paired
blocks of 20 calls per library. The last column covers all 80 GERG-2008
and EOS-CG-2021 states. The two builds ran on one CPU thread.

| Revision and run | torch-flash (µs) | teqp (µs) | Ratio | Below 10 out of 10 | Below 10 out of 80 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous 1 | 116.3 | 10.33 | 11.38 | 0 | 68 |
| Current 1 | 108.7 | 10.49 | 10.35 | 1 | 71 |
| Current 2 | 110.8 | 10.42 | 10.40 | 1 | 70 |
| Previous 2 | 114.7 | 10.01 | 11.59 | 0 | 68 |

Two additional runs per revision used 15 blocks of 60 calls on the
ten methane-nitrogen states. Taking each state's median over all four
runs per revision, the median ratio across states fell from 11.61 to
10.48. All ten ratios remained above ten. Supplying a unit gradient
explicitly gave a median of 10.07. The energy density API with its
default gradient gave 8.60. The largest absolute error in the default
external calculation across all 80 states was 1.38 × 10⁻¹⁴ J/mol per
step at `rtol=2e-12` and `atol=5e-14`.

### Composition derivatives at fixed state coordinates

Study 44 in `44_composition_autograd.ipynb` repeats the comparison for
GERG-2008 and EOS-CG-2021 with the default scalar seed. When only the
amounts or concentrations require gradients, a single edge carries the
composition vector. The kernel differentiates the normalization by
total amount and contracts each species pair with the direction.
This applies to residual energy density, reduced extensive energy,
reduced molar residual energy, its reduced-density derivative and
pressure. Activating temperature or the other state coordinate retains
the mixed derivatives.

For each run, the time columns give medians in µs across the ten
methane-nitrogen states. The ratio column gives the median of the
ten state ratios to teqp, each based on seven warm blocks of 20 calls.
The last column counts all 80 states. Both builds use the linked
extension on a single CPU thread.

| Revision and run | torch-flash (µs) | teqp (µs) | Ratio | Below 10 out of 10 | Below 10 out of 80 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous 1 | 105.1 | 10.32 | 10.20 | 2 | 72 |
| Previous 2 | 108.9 | 10.43 | 10.41 | 0 | 70 |
| Current 1 | 96.2 | 10.29 | 9.34 | 9 | 79 |
| Current 2 | 99.7 | 10.49 | 9.46 | 10 | 80 |

The exception in the first run was the state with methane mole
fraction 0.65, temperature 320 K and density 3000 mol/m³. Its ratios
were 10.01 and 9.40. Two more processes per revision measured only
these ten states with 15 blocks of 60 calls. Over all four processes
per revision, the ten state medians ranged from 10.09 to 10.59 before
and from 9.23 to 9.70 after the change. Two of the 40 current
measurements exceeded ten, with a maximum of 10.022.

For methane and nitrogen, multiplying the reduced energy by `RT`
outside the scalar node gave median ratios of 11.35 and 11.34 in the
full runs. The direct product took 17.8 and 18.9 µs. This last timing
excludes construction of a gradient graph and both reverse passes.

The direct kernel requested 1,680 bytes of live heap storage at its
peak for 21 components, compared with 34,944 bytes for the dense Hessian.
These figures exclude the fixed tables, PyTorch graph and allocator
overhead. Higher derivatives evaluated with tensor equations can still
require quadratic storage.

### Earlier measurements with automatic selection

Study 43 in `43_automatic_defaults.ipynb` repeats the 80-state product
comparison from study 42. The table counts states with a ratio below
10 to teqp 0.23.2. Times are medians of the 20 state medians for the
previously slow methane-nitrogen and CO₂-hydrogen cases, in µs. Each
column lists two independent runs in the same order. The teqp call
forms a full Hessian and multiplies it by the direction.

| Calculation | Below 10 out of 80 | Below 10 out of 20 | Median time for the 20 (µs) |
| --- | ---: | ---: | ---: |
| Previous, reduced energy times RT | 60, 61 | 0, 1 | 129.9, 132.1 |
| Current, reduced energy times RT | 66, 62 | 6, 2 | 127.4, 124.5 |
| Current, density with automatic seed | 72, 70 | 12, 10 | 109.4, 107.3 |
| Current, density with supplied unit seed | 77, 78 | 17, 18 | 103.2, 101.5 |
| Current, direct product | 80, 80 | 20, 20 | 20.9, 20.1 |

The first four rows include graph creation and two reverse passes.
The last row requests just the directional derivative. With the default
seed, the remaining ratios above ten were all for methane-nitrogen.
For comparison, two reverse passes through `torch.dot(c, c)` took 102.6
and 104.2 µs. This control has a different graph. Its cost cannot be
subtracted from the energy timings. The results above use the linked
CPU build and do not predict the latency of a portable wheel.

The same study reports previous-to-current speedups for other workloads.

* Pressure partials are reused for the phase identification parameter
  (6.2 to 13.8 times as fast) and response derivatives (10.8 to 23.5)
  across five binary states. These derivatives assume independent states.
  CPA phase properties took 46% of their previous time at the tested
  water-methanol state. Some individual property calls took longer.
* The TP flash avoids a final Jacobian when a batch has already converged.
  Four models gave speedups of 1.18 to 1.31 for 128 states on CPU and
  1.16 to 1.20 for 1024 states on a single GPU. The default scalar PR78
  time changed little.
* For deterministic Adam, AdamW and SGD fits, the next backward pass
  reuses the evaluated loss. Use `reuse_loss=False` for a stochastic
  closure or one with side effects. L-BFGS uses its own line search.
  Four synthetic Adam fits took 18 objective calls instead of 33 over
  16 iterations. Loss histories and selected parameters matched exactly.
  Median speedups ranged from 1.47 to 3.01. Phase-transition sensitivity
  calculations separately limit seed blocks to 128 outputs by default.

### Hessian-vector products

At fixed temperature, `residual_helmholtz_density_hvp` returns the
directional change in all residual chemical potentials in J/mol per
step. Both input vectors follow model order. Supply the component
densities and their changes per unit step in mol/m³. The direction
may change total density. The ideal term is excluded.

```python
import torch
import torch_flash as tf

cfg = tf.configure(device="cpu", dtype=torch.float64)
model = tf.eoscg2021(("carbon_dioxide", "hydrogen", "water"))
t = cfg.tensor(350.0)
c = cfg.tensor([2940.0, 30.0, 30.0])
d = cfg.tensor([1.0, -2.0, 3.0])
product = model.residual_helmholtz_density_hvp(t, c, d)

# Differentiate the same function as part of a larger objective.
c.requires_grad_()
energy = model.residual_helmholtz_density(t, c)
(mu,) = torch.autograd.grad(energy, c, create_graph=True)
(hd,) = torch.autograd.grad(mu, c, d)
torch.testing.assert_close(hd, product, rtol=2e-12, atol=5e-14)
```

The checkout build records the first partials and the slopes needed to
differentiate them. Each pair contributes directly to the product once
its direction is known. With \(C\) components, an ordinary scalar CPU
product uses \(O(C)\) additional storage and \(O(C^2)\) pair work.
Fixed composition requires only three independent second partials.
Use `retain_graph=True` on intermediate products to reuse a gradient.
Use `create_graph=True` on the second reverse pass to differentiate
the result further. That pass uses the tensor equations. The public
product uses a forward derivative of the gradient for tracked arguments,
fitted parameters, batches and CUDA. Pairwise tensor intermediates and
the model tables can still take quadratic space. Use the documented
domain for compiled or mapped calls, where scalar input checks may be
unavailable.

Study 42 in `42_helmholtz_hvp.ipynb` compares the checkout builds before
and after the change on 80 homogeneous states. The table gives the median
time in µs across state medians from the first CPU session. Both generic
measurements include a fresh graph and two reverse passes.

| Species | States | Concentration product before | After | Direct product | Mixed pressure before | After |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 or 3 | 50 | 177.1 | 132.7 | 22.0 | 299.5 | 220.4 |
| 5 or 8 | 20 | 193.2 | 156.1 | 30.0 | 326.9 | 243.8 |
| 21 | 10 | 374.3 | 187.1 | 57.0 | 591.8 | 280.8 |

The teqp 0.23.2 comparison forms the complete residual energy density
Hessian and multiplies it by the supplied direction. In both orders of
execution the direct product took less than ten times the paired teqp
time in 80 of 80 cases. The generic route met that threshold in 60 of
80 cases, up from 50. The remaining cases were the methane/nitrogen and
CO₂/hydrogen binaries. The pressure products use tensor differentiation
as a numerical reference only.

At 21 species, the median additional heap per retained first gradient
fell from 8,027 to 2,680 bytes relative to detached gradients on shared
inputs. This estimate includes tensor storage. The corresponding live
tensor bytes fell from 4,408 to 168. In a separate allocation check with
21 species, the C++ curvature kernel requested at most 3,416 bytes at
once for one product and 34,944 bytes for the full matrix, including
the respective outputs. The notebook separates first and
repeated products and reports controls for full matrices and first
derivatives. Preparing the second partials can increase the cost of a
first derivative alone. For example, median time for pressure with first
derivatives at two or three species rose from 81.2 to 83.4 µs.

### Hessians of homogeneous states

Study 41 in `41_helmholtz_hessians.ipynb` compares full Hessians with
teqp 0.23.2. For a numerical matrix on a fixed state, use the following
methods. Their final two axes are the matrix axes. Leading state dimensions
broadcast. The first two methods hold composition fixed and use temperature
in K and density in mol/m³. The last method holds temperature fixed and
varies each component concentration independently.

```python
import torch
import torch_flash as tf

cfg = tf.configure(device="cpu", dtype=torch.float64)
model = tf.eoscg2021(("carbon_dioxide", "hydrogen", "water"))
t, rho = cfg.tensor(350.0), cfg.tensor(3000.0)
x = cfg.tensor([0.98, 0.01, 0.01])
energy = model.alpha_residual_hessian(t, rho, x)
pressure = model.pressure_hessian(t, rho, x)
concentrations = model.residual_helmholtz_density_hessian(t, rho * x)
```

The last matrix contains second derivatives of residual Helmholtz energy
per unit volume in J m³/mol². The ideal contribution is excluded.
At two simultaneously absent species the reducing function can lack a
unique limiting Hessian. The implementation follows the tensor equations'
zero-pair convention there. Critical terms can have singular derivatives.

These measurements describe the study 41 implementation, which
stored a dense Hessian for active compositions. Study 42 above describes
the current product implementation. Explicit full matrices still require
quadratic output storage.

On one pinned CPU thread, the median speedup for a single Hessian row
on a retained graph ranged from 25.6 to 57.6 across the six groups
relative to study 40. The full generic calculation sped up by factors
of 22.4 to 37.1. These comparisons used seven single-call blocks.

Separate paired timings used seven blocks of 20 calls on each of 80
states. The table reports the median per-state time ratio to teqp.
Both routes return complete matrices. The generic route includes a fresh
graph and two reverse passes for the two state rows or one batched
identity seed for the concentration block after computing the gradient.

| Model | Hessian | `autograd.grad` | Matrix method |
| --- | --- | ---: | ---: |
| GERG-2008 | Dimensionless residual energy | 9.57 | 1.48 |
| GERG-2008 | Pressure | 4.98 | 0.54 |
| GERG-2008 | Component densities | 3.93 | 0.44 |
| EOS-CG-2021 | Dimensionless residual energy | 10.30 | 1.47 |
| EOS-CG-2021 | Pressure | 6.54 | 0.66 |
| EOS-CG-2021 | Component densities | 19.69 | 2.13 |

All 240 matrix calls and 150 of 240 generic calls took less than ten
times the corresponding teqp time. The pressure reference uses four
calls to the Python API. Its timing includes scaling the derivatives
and assembling the matrix. These ratios apply to the specified interfaces.

For each route, 6,239 of 6,240 entries agreed with teqp at relative
tolerance 2 × 10⁻¹² and absolute tolerance 5 × 10⁻¹⁴ in SI units.
At 390 K and 14,000 mol/m³ for 98/1/1 mol% CO₂/H₂/water, the second
temperature derivative of pressure differed. Independent differentiation
of the same EOS-CG coefficients at 60 and 85 decimal digits gave
−0.0446139655669057 Pa/K². The absolute errors were 1.18 × 10⁻¹³
for the generic calculation, 6.24 × 10⁻¹⁴ for the matrix method and
3.12 × 10⁻¹³ Pa/K² for teqp. The limit was 1.39 × 10⁻¹³ Pa/K².
The study keeps the external discrepancy and both binary controls.

### Generic reverse differentiation

Study 40 in `40_helmholtz_autograd.ipynb` measures ordinary
`torch.autograd.grad` on scalar float64 CPU states. The checkout build
uses the installed PyTorch C++ libraries to attach an autograd node to
the scalar output. The node applies analytic first derivatives to the
incoming gradient. The public model calls and gradient API stay the same.

```bash
pixi run --locked -e benchmarks build-native
pixi run --locked -e benchmarks python -c "import torch, _torch_flash_helmholtz_v1 as h; assert hasattr(h.Kernel, 'hessian')"
```

Restart Python after building. Rebuild after changing Python, PyTorch
or the C++ ABI. Platform wheels use the bundled C++ kernels with
the matching LibTorch bridge when present. The Python bridge also
calls the native first and second derivatives.
Trainable coefficient tables, CUDA, state batches and `torch.func`
transforms use the tensor equations.

```python
import torch
import torch_flash as tf

cfg = tf.configure(device="cpu", dtype=torch.float64)
model = tf.gerg2008(("methane", "nitrogen"))
t = cfg.tensor(320.0).requires_grad_()
rho = cfg.tensor(3000.0).requires_grad_()
x = cfg.tensor([0.90, 0.10])
alpha = model.alpha_residual(t, rho, x)
dT, drho = torch.autograd.grad(alpha, (t, rho), create_graph=True)
(mixed,) = torch.autograd.grad(dT, rho)
```

Omit `create_graph=True` for first derivatives alone. With this flag,
the backward pass builds a differentiable graph for the active inputs.
Tests cover mixed partials,
dependent arguments, batched seeds and third directional derivatives.

The table gives the median of per-state time ratios to teqp 0.23.2.
Each torch-flash call builds a fresh graph, runs the first reverse pass
and returns the requested physical or scaled outputs. Both revisions
ran on the same 80 states as study 39, with new timings for each.

| Output | GERG before | GERG after | EOS-CG before | EOS-CG after |
| --- | ---: | ---: | ---: | ---: |
| Residual energy and two scaled derivatives | 13.03 | 8.74 | 14.95 | 9.07 |
| Pressure and two derivatives | 10.17 | 6.55 | 11.55 | 7.20 |
| Log fugacity coefficients | 6.56 | 4.20 | 13.81 | 8.83 |

Of 240 state and output combinations, 185 took less than ten times the
teqp time, up from 69. The 55 exceptions involved GERG mixtures with
two or three components and the EOS-CG CO₂/H₂ binary. The median speedup
across states ranged from 1.53 to 1.64 across the six groups. For the
reverse pass alone on a retained graph it ranged from 1.24 to 1.46.
On one state per family, building the derivative graph took less time.
The second reverse pass in study 40 showed no consistent gain. Study 41
above measures the subsequent optimization of this step.

### Scalar Helmholtz kernels

Study 39 in `39_helmholtz_kernels.ipynb` compares the scalar CPU kernels
with teqp 0.23.2. The C++17 extension evaluates residual terms,
reducing functions and the required derivatives together. The Python
package supplies the coefficient tables. Build for the interpreter that
runs the model and restart Python after installation.

```bash
# From the repository root
pixi run --locked -e benchmarks build-native
pixi run --locked -e benchmarks python -c "import torch, _torch_flash_helmholtz_v1"
```

For a regular installation the platform wheel includes the CPU
extensions. Numba and teqp are unnecessary for model evaluation.

At a prescribed positive molar density, the following calls avoid a
pressure inversion. Both sets of partials hold composition fixed.
Each temperature derivative holds density fixed and each density
derivative holds temperature fixed.

```python
import torch
import torch_flash as tf

cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1)
model = tf.eoscg2021(("carbon_dioxide", "hydrogen"))
temperature = cfg.tensor(350.0)          # K
density = cfg.tensor(3000.0)             # mol/m³
feed = cfg.tensor([0.98, 0.02])
alpha, alpha_T, alpha_rho = model.alpha_residual_and_derivatives(temperature, density, feed)
p, p_T, p_rho = model.pressure_and_derivatives(temperature, density, feed)
ln_phi = model.log_fugacity_coefficients_at_density(temperature, density, feed)
```

Residual molar Helmholtz energy is divided by RT. The pressure outputs
use Pa, Pa/K and Pa m³/mol. The separate `pressure` method takes **molar
volume** as its second argument. Log fugacity coefficients require
positive compressibility factor. These homogeneous calls do not select
an equilibrium phase.

The study 39 table gives the median of per-state time ratios (torch-flash / teqp)
on one CPU thread with resident float64 inputs. Each library ran seven
blocks of 100 calls per state after a first call and one warmup. The study
covers 50 GERG states with 2–21 species and 30 EOS-CG states with 2–3
species. The teqp multifluid implementation used matching pure and binary
parameters. For mixtures with hydrogen in the EOS-CG set we supplied the
CO₂/H₂ pair to teqp. This comparison cannot independently validate those
coefficients.

| Output at fixed temperature, density and composition | GERG-2008 | EOS-CG-2021 |
| --- | ---: | ---: |
| Residual Helmholtz energy | 6.66 | 7.62 |
| Pressure | 5.83 | 6.52 |
| Residual energy and two scaled derivatives, one call | 4.05 | 4.41 |
| Pressure and two derivatives, one call | 2.13 | 2.29 |
| Log fugacity coefficients, one call | 1.11 | 2.16 |
| Residual energy and two scaled derivatives via `autograd.grad` | 13.04 | 14.80 |
| Pressure and two derivatives via `autograd.grad` | 9.95 | 11.38 |

The two joint calls and the fixed-density log fugacity call each took
less than ten times the corresponding teqp time in every state. Residual energy alone
exceeded this threshold in ten GERG states. The largest pressure
difference across these calls was below 8.2 × 10⁻⁸ Pa. The largest
absolute difference in log fugacity coefficients was below 1.8 × 10⁻¹⁴.

The scalar CPU path supports ordinary reverse differentiation of residual
energy and pressure through analytic first derivatives with respect to
state inputs, including amounts. Study 41 describes the native second
reverse pass. Requests to differentiate the joint outputs, trainable
tables, batched inputs, other dtypes, CUDA and `torch.func` transforms use
PyTorch. For example, the measured `torch.func.grad` of stable volume
with respect to pressure showed no speedup.

With the same admissibility checks as study 38, the full scalar
tangent-plane search took 91.8 ms for GERG and 93.2 ms for EOS-CG at
320 K and 4 MPa with 30 mol% methane in CO₂. At 260 K and 4 MPa with
94 mol% CO₂ in hydrogen, the default TP flash took 62.2 and 68.6 ms.
These are application timings within torch-flash. The teqp comparison
above covers homogeneous properties only.

### GERG and EOS-CG in studies 36 and 38

Study 36 in `36_multifluid_performance.ipynb` compares the same
Helmholtz models before and after changes to coefficient assembly,
density inversion and equilibrium. The 320 K, 4 MPa feed contains
30 mol% methane and 70 mol% carbon dioxide. With one CPU thread, the
median time to select a stable volume fell from 134.7 to 5.42 ms for
GERG-2008 and from 188.0 to 8.08 ms for EOS-CG-2021. The pressure
derivative of volume took 30.7 and 43.8 ms, respectively, down from
281.7 and 387.0 ms. These ratios compare versions of torch-flash.

The full tangent-plane search for the same stable feed took 0.408 s
with GERG and 0.540 s with EOS-CG, down from 60.6 and 103.2 s. The
previous search took 31 iterations on the winning start. The new one
recovered the feed on its first iteration and still checked the other
starts. For a separate unstable feed (94 mol% carbon dioxide in hydrogen
at 260 K and 4 MPa), the default flash including the stability decision
took 353 and 528 ms. The earlier medians were 1,165 and 1,399 ms.

Study 36 used a logarithmic density scan for scalar states and shared
restart seeds for batches. Its scalar Gibbs comparison could select an
interior crossing. For the current branch policy and a reproducible
comparison, see [Competing density roots at low temperature](#competing-density-roots-at-low-temperature).

Study 38 in `38_gerg_eoscg_verification.ipynb` revisits the two
negative heat capacities in study 36. At 250 K with 98 mol% CO₂ in
water, the original selector minimized Gibbs energy over the pressure
crossings. Both implementations of the residual energy reproduce the
anomaly at those densities. Selection of a `stable` root now requires
positive isothermal pressure slope at fixed mole fractions and, when
the ideal term is available, positive total isochoric heat capacity.
The study compared Gibbs energies among locally admissible candidates.
At 4 and 15 MPa the selected heat capacities were 41.67 and
42.15 J/(mol K). In study 38, adding the local response checks alone
left the other 158 volumes unchanged.
These are local checks. They do not establish phase stability against
composition changes or rule out solids.

Study 38 measured the cost of these checks. At 320 K and 4 MPa for methane
and CO₂ the median stable volume call went from 4.15 to 13.43 ms
for GERG and from 6.18 to 17.86 ms for EOS-CG in a separate run.
For the CO₂ and hydrogen flash the same runs gave 279 and 284 ms
for GERG and 398 and 398 ms for EOS-CG, respectively. The previous
study 36 timings describe the earlier root policy.

The study 38 GERG-2008 comparison used teqp 0.23.2 and the same
temperature, density and composition in 50 homogeneous states with
2 to 21 components. The median per-state ratio of torch-flash time to
teqp time was 166 for pressure, 142 for pressure with both derivatives
and 96 for log fugacity coefficients. The maximum
absolute pressure difference was 2.99 × 10⁻⁸ Pa and the maximum
log fugacity coefficient difference was below 10⁻¹⁴.

With identical SciPy drivers and seeds, the local VLE problems took
136 and 116 times as long with torch-flash as with teqp for CO₂ + H₂
and N₂ + CO₂. The local TPD ratios were 99 and 78. At 260 K and 4 MPa
the CO₂ + H₂ public search and the seeded calculation selected different
feed densities. At the liquid composition of the VLE solution, a competing
intermediate root had lower Gibbs energy and positive local responses.
The outer-branch criterion excludes intermediate crossings separated
from both density limits by spinodals. Neither local calculation
certifies global equilibrium.

For equimolar pressure at 1,024 states, one GPU reduced the time for
the full GERG inventory from 15.7 to 2.79 ms and for the full EOS-CG
inventory from 10.1 to 4.16 ms relative to the prior implementation on
the same GPU. The binary GPU pressure call took longer. Preparing
temperature-dependent tensors and grouping slope evaluations also
increased peak live storage for some binary calls. The notebook shows
these costs alongside the gains. The two-GPU measurements cover
independent states with inputs already on each device.

### Scalar stability and TP flash for multicomponent Helmholtz models

For a single CPU float64 state with at least two components, GERG-2008
and EOS-CG-2021 can use the same C++ search as the cubic models. This
requires fixed coefficients, ideal terms and positive feed fractions
above \(10^{-12}\). Both the portable and LibTorch builds provide it.
Use `is_stable_tp`, `tangent_plane_stability` or `two_phase_flash` with the
default initialization. A flash reports `"binary-multifluid"` for two
components and `"multicomponent-multifluid"` for larger mixtures in
`result.diagnostics["solver"]`. The binary label also covers the
secant solver used when the Eigen search is unavailable.

The homogeneous API and both equilibrium solvers apply the density
criteria of
[Gernert, Jäger and Span (2014), Sec. 5, Eqs. (46)–(52)](https://doi.org/10.1016/j.fluid.2014.05.012)
to the feed, the stability trials and the two phases. A flash using this
policy reports `result.diagnostics["density_root_policy"] == "outer-branches"`.
On an isotherm at fixed composition the vapor branch extends from the
dilute limit toward the first pressure maximum. The liquid branch
extends from high density toward the last pressure minimum. Along
each sampled interval, the pressure slope must be positive. The second
density derivative must be negative for vapor and positive for liquid.
A candidate must also have positive total isochoric heat capacity
when the model includes the ideal terms.
If both candidates pass, the lower molar Gibbs energy determines the
reference for stability analysis.

The implementation reuses powers of reduced inverse temperature across
a density search at fixed temperature and composition. For the regular
Helmholtz terms it computes the energy, the first three density derivatives
and the temperature curvature needed for the heat capacity. It evaluates
composition derivatives at the selected root.

The native solver samples reduced density \(\rho/\rho_r\) in steps of
\(1/12\). The upper bound is 3. The solver extends it to 4 when the pressure
at three times the reducing density is below the specified pressure,
as can occur in water-rich mixtures. The search uses analytical
pressure derivatives and bracketed Newton steps with
bisection. A change in curvature can reveal a minimum of the pressure
slope between samples, even when the two spinodals are too close to
resolve by pressure sign changes. The solver refines such minima with
bracketed secant steps. If the search finds no admissible branch,
the solver can accept a single root on an isotherm with positive slope over the
sampled range, including the refined slope minima. A single pressure
crossing alone does not establish monotonicity. Finite sampling can
miss closely spaced extrema.

For the stability test the solver eliminates volume from the Helmholtz
Hessian at constant temperature and pressure and projects the result
onto the composition simplex. Eigen solves the Newton equations and
computes the lowest eigenvalue of this projected Hessian. The flash
checks phase separation, component balances, equality of log fugacities
and agreement of the phase roots with the admissible Gibbs choices.
A positive minimum eigenvalue establishes local stability only. Unresolved
searches return to the general solver.

For a reproducible two-phase check, use carbon dioxide, nitrogen and
methane in that order, with mole fractions (0.95, 0.01, 0.04) at 295 K
and 7 MPa. With the packaged parameters, the vapor mole fraction is
approximately 0.31625 for GERG-2008 and 0.31736 for EOS-CG-2021.
The regression in `tests/test_flash_multifluid.py` checks both phases
against a tensor solve initialized with explicit Wilson ratios. It also
checks pressure, fugacity equality and component balances. These are
numerical verification cases. When timing them, measure the full TPD
minimum separately from the flash. A flash can start the phase split
as soon as a negative trial establishes instability.

#### Differentiating the selected roots

On a smooth branch, the C++ kernel evaluates the gradient and Hessian of
the extensive residual Helmholtz energy divided by \(RT\) at each saved root.
It uses those derivatives to assemble the Jacobian of pressure, fugacity,
enthalpy and either phase balance or tangent-plane equations. For
equations \(F(q,s)=0\) with solution \(q\) and inputs \(s=(T,P,z)\), the
reverse pass solves \(F_q^T u=-\partial L/\partial q\) and returns
\(F_s^T u\). The forward tangent uses the same matrix. Both calculations
require a nonsingular Jacobian.

When differentiating the Jacobian itself, PyTorch evaluates the smooth
equations at the saved solution, including the motion of both roots.
Nested forward differentiation uses centered residual corrections to
recover mixed derivatives without changing the converged state.
Neither derivative follows the discrete search. A change of phase count,
root or local minimum can make these derivatives discontinuous.
Trainable coefficients, custom initial estimates and unsupported states
retain the tensor solver.

The `adjoints` section in `scripts/benchmark_multifluid.py` measures
gradients of the vapor fraction and minimum TPD with respect to
temperature (K), pressure (Pa) and feed amounts before normalization.
The three-, four- and five-component mixtures use 295 K and 7 MPa.
A backward measurement reuses the forward graph. A combined measurement
constructs a new state, solves the equilibrium problem and differentiates
its output. The first call of each operation is recorded separately
from the warmed samples. Model construction is outside both timings.

```bash
pixi run -e default python scripts/benchmark_multifluid.py \
  --section adjoints --model GERG --repeats 15 --save-values gerg.npz
```

Use `--model EOSCG` for EOS-CG-2021. To compare builds, run the same
script against the second build with `--check-values` and the file saved
for that model. The comparison checks the scalar and every derivative.
The report also records the stationarity residual for the minimum TPD
or the material and fugacity residuals for the split.

On an Intel Xeon Silver 4216 with one pinned CPU thread, Python 3.13.14,
PyTorch 2.12.1 and float64, the median speedup over the tensor Jacobian
in revision `061bcaa` was 46.1× for the backward pass alone and 2.31×
including the equilibrium calculation. These are medians of 12 paired
ratios across the two models, two operations and three mixture sizes.
Each ratio compares medians of 15 calls after two warmups. The table
shows the ternary results in milliseconds. The first backward call in
each process also includes initialization and is excluded from the
warmed medians.

| Model | Output | First backward, tensor / analytic | Warm backward, tensor / analytic | Warm solve and backward, tensor / analytic |
| --- | --- | ---: | ---: | ---: |
| GERG-2008 | Vapor fraction | 843.89 / 1.070 | 17.32 / 0.357 | 25.09 / 5.60 |
| GERG-2008 | Minimum TPD | 19.88 / 0.548 | 17.23 / 0.332 | 34.37 / 16.00 |
| EOS-CG-2021 | Vapor fraction | 818.91 / 1.154 | 19.09 / 0.360 | 26.88 / 6.48 |
| EOS-CG-2021 | Minimum TPD | 19.62 / 1.649 | 18.71 / 0.437 | 44.65 / 23.71 |

The scalar outputs agreed exactly. All gradient entries agreed
within an absolute difference of 1.17 × 10⁻¹². All splits closed
the component balances within 1.12 × 10⁻¹⁶ and the log fugacities within
8.84 × 10⁻¹³. The largest deviation from stationarity for the minimum
TPD was below 8.90 × 10⁻¹⁰. Timings cover first derivatives on smooth
branches. They do not measure Hessians or density-root conflicts.

#### Competing density roots at low temperature

For the feed CO₂/H₂/N₂ with mole fractions (0.94, 0.05, 0.01) at 260 K
and 4 MPa, the native solver selects a dense feed root and finds a
negative minimum of the dimensionless tangent-plane distance (TPD).
Both models predict two phases with positive local curvature.

| Model | Feed density (mol/m³) | Minimum TPD | Vapor mole fraction |
| --- | ---: | ---: | ---: |
| GERG-2008 | 21,165.46 | −0.708501132 | 0.157500137 |
| EOS-CG-2021 | 21,676.72 | −0.805857983 | 0.174147368 |

The homogeneous API and both equilibrium solvers use the same outer
branches by default. Explicit trial compositions or initial K values
change the starting point of the search. They retain the density policy.
Different starts can still converge to different local minima.

For a homogeneous state, `"vapor"` and `"liquid"` indicate a preference.
When only one admissible branch exists, both requests return its volume.
A homogeneous state can also have just one crossing outside all detected
loops on a nonmonotone isotherm. The homogeneous solver accepts that
crossing if its local responses are positive. This extension of the
monotone case in Section 5, step 3(b), does not assign a phase label.
A crossing separated from **both** density limits by spinodals cannot
serve as the sole outer root.

The tensor implementation refines intervals around the outer pressure
extrema in up to five rounds of 16 subdivisions. It checks the pressure
slope and curvature using the regular Helmholtz terms and, for CO₂
and water in EOS-CG, the nonanalytic form in
[Span and Wagner (1996), Eq. (6.5), Table 32](https://doi.org/10.1063/1.555991).
The CPU float64 extension processes each row independently. Only rows
with unresolved roots require a tensor retry. If no admissible root
remains, `molar_volume` raises `ConvergenceError`.

To reproduce the interior Gibbs comparison in the table below, set
`model.density_root_policy = "homogeneous-gibbs"` before evaluating
the state. This option retains the scalar Gibbs scan and batched
restarts used in the earlier studies. Its explicit phase requests can
return a root with negative heat capacity. Restore `"outer-branches"`
to apply the physical screening again. The selection leaves calculations
at a prescribed density unchanged.

The following command compares the two policies in 160 prescribed
states of GERG-2008, its 2021 hydrogen extension and EOS-CG-2021.

```bash
pixi run -e default python scripts/verify_multifluid.py --compare-policies
```

The two policies agreed within a relative volume difference of
3 × 10⁻¹³ in 105 states. For the remaining 55 states, the script
sampled the pressure slope at 2,049 equally spaced densities along
each isotherm. All 55 previous roots had a negative slope interval
on each side. The outer policy selected the dense branch in 43 cases
and the dilute branch in 12. All 160 selected roots had positive
pressure slope and heat capacity. The largest relative pressure
residual was below 1.08 × 10⁻¹². This comparison verifies the root
selection on the sampled isotherms. It does not test the models
against measurements.

For a split with positive feed fractions and ideal terms, the general
solver compares each phase root with the preferred homogeneous root
under the selected policy. A discrepancy sets `diagnostics["density_root_conflict"]`. If the comparison
fails, the diagnostics include `density_root_check_failed`. Either condition
sets `stable=False` while preserving the phase compositions, volumes and
numerical convergence flag. Inspect both `converged` and `stable`.

The densities in the next table refer to the **liquid composition
returned by the flash**, which differs from the feed. The last two columns give the lowest eigenvalue of the
Hessian of molar Gibbs energy divided by \(RT\) at fixed temperature and
pressure, in the simplex basis \(e_i-e_n\).

| Model | Liquid (mol/m³) | Gibbs choice (mol/m³) | Liquid curvature | Gibbs choice curvature |
| --- | ---: | ---: | ---: | ---: |
| GERG-2008 | 22,564.88 | 10,682.33 | 46.22 | −150.15 |
| EOS-CG-2021 | 22,734.12 | 11,084.69 | 58.45 | −162,501.38 |

Both candidates have positive isothermal pressure slope and total
isochoric heat capacity. The interior root has lower homogeneous Gibbs
energy but negative curvature along a composition direction. The
diagnostics report its density (`liquid_gibbs_root_density`), the liquid
minus interior Gibbs energy divided by \(RT\) (`liquid_reduced_gibbs_gap`)
and both curvatures (`liquid_branch_curvature`,
`liquid_gibbs_root_curvature`). The same fields use the `vapor_` prefix
when the vapor root differs.

As a separate check, the regression samples 60 densities along each
branch following
[Gernert, Jäger and Span (2014), Section 5, Eqs. (51)–(52)](https://doi.org/10.1016/j.fluid.2014.05.012).
It checks positive pressure slope and positive second density derivative
from the liquid root to three times the reducing density. For vapor it
checks positive slope and negative second derivative from 0.001 mol/m³
to the vapor root. The two outer branches pass these checks. The interior
root fails along the path toward higher density. This finite sample
does not establish global stability or validate the model against
experimental data.

To measure the stability decision, the full TPD minimization and the flash
separately, run the following command for `GERG` and `EOSCG`. The
four feeds have two to five components at 260 K and 4 MPa.
The JSON output includes each composition, the first call, warmed
samples and residuals. Repeat with `--check-values` in place of
`--save-values` to compare calculations using the same root policy.

```bash
pixi run -e default python scripts/benchmark_multifluid.py \
  --section outer --model GERG --repeats 11 --save-values gerg-outer.npz
```

Each pair below gives the first call and the median of 11 calls after
two warmups, in milliseconds. The measurements used the LibTorch build
on one pinned Intel Xeon Silver 4216 CPU thread with Python 3.13.14,
PyTorch 2.12.1 and float64. Each call used one state. The first call
of each operation excludes model construction and can reuse tables
from the preceding operation.

| Model | Components | Stability decision | Minimum TPD | TP flash |
| --- | ---: | ---: | ---: | ---: |
| GERG-2008 | 2 | 1.09 / 0.32 | 1.80 / 1.68 | 1.92 / 1.51 |
| GERG-2008 | 3 | 0.66 / 0.39 | 4.47 / 3.44 | 3.35 / 2.38 |
| GERG-2008 | 4 | 0.92 / 0.52 | 6.75 / 7.52 | 3.96 / 3.63 |
| GERG-2008 | 5 | 0.75 / 0.51 | 9.29 / 9.25 | 5.31 / 3.87 |
| EOS-CG-2021 | 2 | 1.17 / 0.41 | 4.27 / 3.69 | 2.79 / 2.34 |
| EOS-CG-2021 | 3 | 0.81 / 0.55 | 6.38 / 6.41 | 3.39 / 3.43 |
| EOS-CG-2021 | 4 | 0.92 / 0.74 | 11.41 / 11.91 | 4.95 / 5.10 |
| EOS-CG-2021 | 5 | 1.03 / 0.80 | 15.78 / 15.55 | 6.62 / 5.37 |

Across these eight splits, the largest absolute log fugacity mismatch
was below 7.43 × 10⁻¹³, the largest absolute mole-fraction balance
error was below 1.12 × 10⁻¹⁶ and the largest relative pressure error
was below 3.18 × 10⁻¹⁴. Recomputing the TPD with separate liquid and
vapor density solves gave a maximum stationarity residual below
1.40 × 10⁻¹³. These comparisons verify the equations on the selected
branches. They do not test the predicted phases against experimental
observations.

### Scalar stability and TP flash across cubic models

The scalar CPU solver supports PR76, PR78 and SRK in float64 with
quadratic mixing. It accepts fixed or fitted pair coefficients, quadratic
covolume, temperature-dependent interactions, PPR78, E-PPR78 and
additive volume translation. It uses the general solver for activity-based
mixing rules, nondefault initialization and unresolved roots.
Study 37 in `37_equilibrium_adjoints.ipynb` repeats the 96 cubic
cases from study 35 with a C++17 search and no Numba. The median and
maximum ratios to the ThermoPack 2.2.3 source build were 3.18 and
6.03 for the stability decision and 4.35 and 7.53 for the TP flash.
All decisions and phase counts agreed. These measurements apply to
value-only calls. A Boolean decision can stop on the first negative
trial. It is a different task from finding the minimum TPD.

For development, build once for the active Python ABI before starting
a new session. The checkout build writes the module to `src/`.

```bash
pixi run --locked -e benchmarks build-native
```

For a regular installation, use the main platform wheel.
With `TORCH_FLASH_NUMBA` unset,
the CPU solver selects the extension when available, then falls back to
NumPy if the extension cannot be imported. An explicit `0` selects NumPy
and `1` requests the older Numba path with SciPy. Make the choice before
the first multicomponent solve.

Study 39 measures three alternatives to calling NumPy from the C++
cubic search. The comparison covers the full tangent-plane search
and TP flash in 12 PR78 tasks with three, five or eight normal alkanes.
Relative to the previous native search, median paired speedups were
2.30× for Eigen 3.4.1, 2.10× for xtensor 0.25.0 with xtensor-blas
0.21.0 and 2.29× for its direct LAPACK interface. The direct LAPACK
variant was faster than Eigen in four of the 12 tasks. All used the
same Python interface, one CPU thread and 16 blocks of 40 calls.

The extension uses Eigen for pair matrices, the projected Hessian,
the Newton correction and the symmetric eigenvalue calculation. It
requires no additional BLAS or LAPACK link. Trace components can make
the smallest curvature sensitive to roundoff. When the spectral range
or proximity to the stability threshold warrants a second calculation,
the solver refines the Rayleigh quotient in the minimum eigendirection
using `long double`. Extra precision depends on the platform. The 24
cold stress calls at 200 K and 0.3 MPa agreed with a 50-decimal
eigensolve of the original matrices to within 6.1 × 10⁻¹⁴ relative
error on the measured Linux system.

Mapping the Helmholtz arrays through Eigen or xtensor changed median
time by less than 1% over 20 tasks. The residual sums retain explicit
loops over the existing buffers. The `arrays_*.json` files in the
study 39 results record the prototype measurements separately from
the public teqp comparison.

Study 37 also compares the cost of derivatives on freshly created
graphs with the implementation used in study 36. The reverse pass
for PR78 scalar flashes and TPD minima sped up by 2.76–4.49×.
At 128 states, batched PR78 flash and TPD sped up by 10.7–15.8×
in the reverse pass on CPU and 8.15–15.74× on GPU. Including forward
evaluation, the batched gains were 1.95–2.13×. The batched flash
comparison uses substitution because the old Newton path detached the
equilibrium ratios. Tests check the new Newton sensitivities independently
against finite differences in temperature, pressure and composition.

In study 34, the first Numba flash with an empty compilation cache took 15.09 s. The first
flash in a fresh process with a populated cache took 0.40 s. For a short
run, the default can be faster overall. The optional compiler applies to
the numerical search. Both modes differentiate the same converged
equations with PyTorch.

Choose the operation that returns the required information.

- `is_stable_tp(model, state)` returns a Boolean. A trial with sufficiently
  negative tangent-plane distance (TPD) allows early exit.
- `tangent_plane_stability(model, state)` returns the lowest local TPD and
  its trial composition after the full multistart search. These quantities
  are differentiable on a smooth branch.
- `two_phase_flash(model, state)` includes the stability decision by
  default. A separate preliminary call repeats work.

Study 35 in `35_cubic_families.ipynb` compares binary, ternary,
five-component and eight-component mixtures on the same CPU.
The 96 cases cover eight states per mixture and cubic family. Both
packages used each model's ThermoPack 2.2.3 parameters. PR76 and PR78
use the same low-acentric-factor correlation on this grid. The
comparison excludes translation and uses a linear covolume.

| Operation | Median time (µs) | Median ratio | 95th percentile | Maximum ratio | Below 10 |
|---|---:|---:|---:|---:|---:|
| Stability decision | 118 | 3.22 | 5.30 | 6.65 | 96/96 |
| TP flash | 337 | 4.09 | 7.75 | 8.23 | 96/96 |
| TP flash recording gradients | 627 | 7.52 | 13.48 | 16.81 | 71/96 |

These are medians across per-state medians with the optional numerical
compiler active for three or more components. Ratios divide each time by
the corresponding value-only call in the ThermoPack source build. Using the original NumPy path,
median flash ratios to the packaged wheel were 36.9, 27.2 and
29.9 for three, five and eight components. The full TPD search took
245 µs with compilation enabled. ThermoPack's Boolean test does not
return a minimum.

All 96 phase counts and stability decisions agreed. For 53 splits, the
largest absolute log-fugacity mismatch was \(8.64\times10^{-13}\). The median
additional reverse pass took 4.38 ms. All 347 vapor fraction derivatives
passed centered-difference checks. Five reference splits exceeded \(10^{-8}\)
in the log-fugacity mismatch. Study 35 reports the results of an independent
70-digit calculation on those branches.

Compared with the previous solver on the 32 PR78 cases, the median
ratio of current to earlier times was 0.74 for the decision, 1.08 for
the flash, 1.12 for a gradient-recording flash and 0.93 for the reverse
pass on the split cases. The new solver also checks the curvature of
the multicomponent split. Six PR76 and SRK stability searches in the
previous version reached the iteration limit. Study 35 reports those
cases separately.

For ternary PPR78 at 4,096 states, the median batch stability time
decreased from 964 ms on one CPU thread to 537 ms on eight. The known
two-phase split took 237 and 264 ms, respectively. For 16,384 states
one RTX A5000 was faster than two for both operations. See the notebook
for weak scaling and the measured peak storage of live tensors.

### Earlier multicomponent PR78 measurements

`34_multicomponent_flash.ipynb` compares mixtures of three, five and eight
straight-chain alkanes. ThermoPack 2.2.3 supplied the parameters. Across
180 states at 235–370 K and 0.5–14 MPa, all phase counts and stability
decisions agreed. Each row below summarizes the per-state ratios of
warmed median times on one CPU core with compilation enabled.

| Operation | Median ratio | 95th percentile | Maximum | States above 10 |
|---|---:|---:|---:|---:|
| Boolean stability decision | 3.14 | 7.12 | 9.29 | 0 |
| TP flash | 3.40 | 6.14 | 7.11 | 0 |
| TP flash recording the gradient graph | 6.00 | 11.14 | 13.47 | 27 |

The denominator is the corresponding ThermoPack call without a derivative
graph. A separate build exposes its native `checkVLEstability` routine.
This routine reports a decision using up to two Wilson starts. The
[full PR78 search](theory/two-phase-flash.md#scalar-multicomponent-cubics)
in `torch-flash` also tests component-rich trials. Its median time was
202 µs. The reference interface has no equivalent minimum output.

In the nine equimolar controls, default flash medians ranged from 1.20
to 4.91 ms. With compilation they ranged from 0.29 to 0.44 ms. The
general tensor solver took 47.15 ms to 5.69 s. One standalone tensor
minimization reached the iteration limit. The notebook reports it
separately.

For the 84 two-phase states, the median reverse pass for vapor fraction
took an additional 5.50 ms. All 688 derivatives with respect to temperature,
pressure and feed amounts passed centered-difference checks. The maximum
absolute log-fugacity mismatch was \(9.61\times10^{-13}\). Six reference
splits exceeded \(10^{-8}\) in this residual. A 70-digit calculation on
those branches gave maximum absolute errors in composition or vapor
fraction of \(3.28\times10^{-13}\) for `torch-flash` and
\(3.27\times10^{-8}\) for the reference build. The packaged ThermoPack
wheel gave the same phase counts and a maximum absolute fraction
difference of \(7.07\times10^{-9}\) relative to `torch-flash`.
These tests do not establish global stability.

### Scalar binary stability and TP flash

`33_binary_flash.ipynb` measures the public
[stability and flash functions](theory/two-phase-flash.md#scalar-binary-cubics)
on one CPU core. Both packages use the ThermoPack 2.2.3 methane and
n-butane parameters, untranslated PR78, quadratic mixing and
\(k_{12}=0.0133\). For an equimolar feed at 270 K, the flash includes
the stability decision. The separate tangent-plane distance (TPD)
calculation minimizes the distance from all five starting compositions.

| Pressure | TPD | TP flash | TP flash with gradient tracking | ThermoPack TP flash | General tensor TP flash |
|---:|---:|---:|---:|---:|---:|
| 3 MPa | 367.86 µs | 481.47 µs | 550.38 µs | 61.74 µs | 41.39 ms |
| 8.4 MPa | 353.19 µs | 484.83 µs | 565.48 µs | 62.26 µs | 56.19 ms |
| 8.47 MPa | 355.54 µs | 598.55 µs | 677.49 µs | 108.17 µs | 1,546.01 ms |
| 14 MPa | 370.38 µs | 563.49 µs | 612.54 µs | 77.31 µs | 1,707.35 ms |

The first three states split. At 8.47 MPa the vapor fraction is about
0.000254. The state at 14 MPa is homogeneous. With binary dispatch
disabled on the same revision, the standalone TPD search took 1.45–1.68 s.
The largest absolute difference between the two solvers' minimum TPD
values was \(1.02\times10^{-15}\).

The specialized run used 21 samples of 100 serial calls for flash and
TPD. The general solver used seven single calls. Gradient timings used
one call per sample and a fresh graph. For the three splits, the reverse
pass for the vapor fraction took another 4.02–4.21 ms after warmup.
The first reverse pass took 406 ms. The maximum relative difference from
centered differences was \(8.19\times10^{-10}\) over 15 derivatives with
respect to temperature, pressure, both feed amounts and \(k_{12}\).

A separate grid covered 750 states at 215–450 K and 0.2–25 MPa with five
methane mole fractions from 0.05 to 0.95. With gradients disabled, each
state had seven paired single calls. The ratio of median flash times
(`torch-flash` divided by ThermoPack) had a median of 5.32, a 95th
percentile of 7.74 and a maximum of 9.96. Of 5,250 individual pairs,
202 exceeded a ratio of ten. These measurements characterize one grid
and machine configuration.

The flash phase counts and standalone TPD decisions agreed with the
ThermoPack phase counts for all 750 states. In 16 of 208 splits,
the volume-to-covolume diagnostic gave both phases the same label.
Check `nphases`, compositions and volumes when interpreting such states.
Eight splits differed by more than \(10^{-8}\) in a methane mole fraction
or the vapor fraction. For the three largest differences, a separate
70-digit solve of pressure and chemical-potential equality on the same
branches gave maximum absolute deviations of \(1.37\times10^{-15}\)
for `torch-flash` and \(1.13\times10^{-7}\) for ThermoPack.

### Earlier scalar measurements

The archived timings below predate the binary solver. Rerunning the
scalar benchmark on the current revision uses the new solver for
eligible flashes.

`31_scalar_latency.ipynb` compares Python calls for an equimolar methane
and n-butane feed at 270 K. It uses the ThermoPack 2.2.3 pure-component
parameters, untranslated PR78 and quadratic mixing with \(k_{12}=0.0133\).
Pressure and its derivatives use \(v=0.001\ \mathrm{m^3/mol}\). Liquid
volume and the first flash use 3 MPa.

| Operation | Eager | Compiled, warm | ThermoPack |
|---|---:|---:|---:|
| Pressure | 318.09 µs | 76.04 µs | 12.60 µs |
| Pressure with \((\partial P/\partial T)_v\) and \((\partial P/\partial v)_T\) | 842.76 µs | 108.95 µs | 14.71 µs |
| Liquid molar volume | 755.42 µs | 114.78 µs | 11.52 µs |
| TP flash with stability at 3 MPa | 38.42 ms | — | 62.19 µs |
| TP flash with stability at 8.4 MPa | 50.99 ms | — | 63.07 µs |
| TP flash with stability at 8.47 MPa | 1,424.28 ms | — | 110.33 µs |

The three compiled medians fall within a factor of ten of ThermoPack.
The liquid-volume ratio of 9.96 is sensitive to timing variation.
The first compiled calls took 2.6–13.6 s. The scalar flash was measured
in eager mode only. At 8.47 MPa, the vapor fraction was about 0.00025.
The [stability trials](theory/two-phase-flash.md#when-a-trial-composition-proves-instability)
were inconclusive, so the solver ran a full multistart search. The largest absolute difference in
vapor fraction across the three pressures was \(7.34\times10^{-10}\).
At fixed equilibrium ratios, Rachford–Rice alone took 200.03 µs in
`torch-flash` and 1.51 µs in `chemicals` 1.5.2.

For a prescribed liquid root at 3 MPa, `phase_properties` without caloric
terms took 1.38 ms. The full `state_derivatives` call took 6.13 ms.
It differentiates one set of properties and transforms the mole-number
Jacobian to the [other composition coordinates](theory/phase-properties-derivatives.md#derivative-coordinates).
Neither of these two calls has an external timing comparator in this study.

### Batches and parallelism

`32_batch_scaling.ipynb` uses the bundled component data and one
CUDA-enabled PyTorch build on both devices. It measures independent
states with inputs already on the device. For 262,144 binary states,
32 CPU threads gave 8.17× strong speedup for pressure. With 16,384 states
per thread, weak efficiency was 40%. For the known two-phase branch, the
best measured CPU speedup was 1.29× at eight threads. This workload
assumes phase coexistence and omits the stability search.

For 1,048,576 liquid volumes the second GPU gave 1.70× speedup. For 65,536
known splits the median rose from 108.63 ms to 215.71 ms. Measure these
operations separately before dividing a batch between devices. The
experiment excludes process startup, host-to-device transfers and output
gathering. It cannot isolate the source of the two-GPU slowdown.

For \(N\) states and \(C\) components, factoring the constant-interaction
quadratic mixing rule keeps the dense \(O(NC^2)\) arithmetic and uses
\(O(NC+C^2)\) storage. At \(N=4096\) and \(C=32\), the extra live tensor
storage peaked at 5.07 MiB on one CPU thread. The peak excludes resident
inputs, allocator reserves and non-tensor process memory.

### Reproducing the studies

The notebooks read the individual samples in their `results` directory
and repeat numerical checks. The commands below execute studies 31 to 36 against the
saved measurements from the repository root.

```bash
pixi install --locked -e benchmarks
pixi run --locked -e benchmarks jupyter nbconvert --to notebook --execute \
    --output-dir outputs notebooks/performance/3[123456]*.ipynb
```

#### Study 36

Use the study 35 source directory as `PRIOR_SRC`. Its Python files
have SHA-256 `06bf15ab9c355560e31b9d7f24ff2f74eb5dd759086d023b765c8683b90bc0be`
under the path convention below. Choose a CUDA-enabled Python
environment for both CPU and GPU timings. The measurements use
PyTorch 2.9.1 with CUDA 12.8, Python 3.12.13 and the safe libyaml loader
for packaged tables. Use an otherwise idle CPU core for each single-thread
process. Adapt the affinity masks to the local CPU topology.

The property benchmark compares outputs against the earlier version.
For equilibrium, save both sets of values. The notebook checks each
default result against residual criteria and compares the vapor fractions
with a separate, tighter tensor solve. The two algorithms can stop at
different residuals within the public tolerance.

```bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run=$(mktemp -d)
out="$run/results/multifluid"
mkdir -p "$out"
for period in before after; do
    export PYTHONPATH="$PWD/src"
    flag=--check-values
    if test "$period" = before; then
        export PYTHONPATH="$PRIOR_SRC"
        flag=--save-values
    fi
    taskset -c 6 python scripts/verify_multifluid.py > "$out/${period}_roots.json"
    for model in GERG EOSCG; do
        for device in cpu cuda; do
            case_id="properties_${device}_$model"
            taskset -c 6 python scripts/benchmark_multifluid.py --model "$model" \
                --device "$device" "$flag" "$run/$case_id.npz" \
                > "$out/${period}_$case_id.json"
        done
        case_id="${period}_equilibrium_cpu_$model"
        taskset -c 6 python scripts/benchmark_multifluid.py --model "$model" \
            --section equilibrium --repeats 5 --save-values "$run/$case_id.npz" \
            > "$out/$case_id.json"
    done
done
for p in 1 2 4 8; do
    taskset -c "0-$((p-1))" python scripts/benchmark_scaling.py --multifluid \
        --full --threads "$p" > "$out/cpu$p.json"
done
for p in 1 2; do
    taskset -c 10,11 python scripts/benchmark_scaling.py --multifluid \
        --full --gpus "$p" > "$out/gpu$p.json"
done
```

To analyze new measurements, point the notebook's `data` variable at
`$out`. The bundled tables correspond to the original runs.

#### Study 35

Prepare the scratch build described in `scripts/thermopack_stability.py`
through the copy of the shared library. The following commands create
new reports in a temporary directory. Adapt the CPU affinity masks to
the machine. For a short check use `--states 1 --sizes 2 3 --repeats 1`
and omit `--full` on the scaling runs.

```bash
set -eu
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python=.pixi/envs/benchmarks/bin/python
study=scripts/benchmark_cubic_families.py
run=$(mktemp -d)
out="$run/results/cubic_families"
mkdir -p "$out/parallel"
export PYTHONPATH="$PWD/src"
PYTHONPATH="$work:$PYTHONPATH" TORCH_FLASH_NUMBA=1 taskset -c 12 "$python" "$study" \
    --external-stability --gradients --repeats 9 --calls 5 > "$out/compiled.json"
TORCH_FLASH_NUMBA=0 taskset -c 12 "$python" "$study" \
    --repeats 7 --calls 2 > "$out/plain.json"
"$python" scripts/verify_multicomponent.py "$out/compiled.json" > "$out/oracle.json"
"$python" scripts/verify_multicomponent.py "$out/plain.json" > "$out/oracle_wheel.json"
```

The previous-source comparisons need `PRIOR_SRC` pointing to the
earlier `src` directory. Its SHA-256 is
`61b49344c36bcd54deb66f87746d79cc1c0979f0d379c353e7c52c0760e7d69f`
over sorted Python files, concatenating each relative POSIX path, a NUL
byte and its contents. The PR76 and SRK controls can run serially as
below. To partition them among independent cores, use `--families`,
`--sizes`, `--offset` and `--states`, then concatenate the disjoint
timings and checks. Each individual measurement uses one core.

```bash
PYTHONPATH="$PRIOR_SRC" TORCH_FLASH_NUMBA=0 taskset -c 6 "$python" "$study" \
    --families PR76 SRK --repeats 3 > "$out/baseline.json"
PYTHONPATH="$PRIOR_SRC" TORCH_FLASH_NUMBA=1 taskset -c 12 "$python" "$study" \
    --families PR78 --gradients --repeats 9 --calls 5 > "$out/pr78_before.json"
```

Choose a Python environment with CUDA-enabled PyTorch and `chemicals`
for the remaining commands. The CPU and GPU batch measurements used
the same PyTorch build. The saved first-call times include initialization
when it occurred in the timed function. Scaling excludes device transfers.

```bash
for series in reuse pair; do
  for dev in cpu cuda; do
    section=all
    if [ "$dev" = cuda ]; then section=batch; fi
    prefix="$out/${series}_$dev"
    PYTHONPATH="$PRIOR_SRC" "$GPU_PYTHON" scripts/benchmark_reuse.py \
        --device "$dev" --section "$section" --save-values "$run/$dev.npz" > "${prefix}_before.json"
    "$GPU_PYTHON" scripts/benchmark_reuse.py \
        --device "$dev" --section "$section" --check-values "$run/$dev.npz" > "${prefix}_after.json"
  done
done
for t in 1 2 4 8; do
    "$GPU_PYTHON" scripts/benchmark_scaling.py --predictive --threads "$t" \
        --full --repeats 7 > "$out/parallel/cpu$t.json"
done
for g in 1 2; do
    "$GPU_PYTHON" scripts/benchmark_scaling.py --predictive --gpus "$g" \
        --full --repeats 7 > "$out/parallel/gpu$g.json"
done
```

The performance notebook in the repository uses the archived data.
To review new timings, copy the paired notebook to `$run` and execute
it there. Its numerical checks target this full grid and include specific
reference discrepancies. Recheck those cases if the reference build changes.

#### Study 34

To regenerate study 34, follow the Linux build instructions in
`scripts/thermopack_stability.py` through the copy of the shared library
into `$work/thermopack`. The scratch build changes the visibility of one
symbol and leaves the installed package untouched. We used GNU Fortran
9.4.0, CPython 3.13.14, PyTorch 2.12.1, NumPy 2.4.6, SciPy 1.18.0 and
Numba 0.66.0. Adapt the affinity mask to an available physical core.
The wheel cross-check ran on core 10. All primary measurements used
core 6. The code below assumes the same shell and `work` variable as
the build instructions.

```bash
set -eu
run=$(mktemp -d)
out="$run/results/multicomponent_pr78"
mkdir -p "$out"
python=.pixi/envs/benchmarks/bin/python
study=scripts/benchmark_multicomponent.py
export PYTHONPATH="$work:$PWD/src"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset TORCH_FLASH_NUMBA
taskset -c 6 "$python" "$study" --external-stability --tensor --repeats 5 > "$out/general.json"
export TORCH_FLASH_NUMBA=1 NUMBA_CACHE_DIR="$run/cache"
taskset -c 6 "$python" "$study" --external-stability --calls 50 --repeats 21 > "$out/compiled.json"
taskset -c 6 "$python" "$study" --external-stability --grid --calls 12 --repeats 9 > "$out/grid.json"
PYTHONPATH="$PWD/src" NUMBA_CACHE_DIR="$run/wheel-cache" taskset -c 10 "$python" "$study" \
    --grid --no-grad --repeats 3 --calls 2 > "$out/wheel_grid.json"
unset TORCH_FLASH_NUMBA
taskset -c 6 "$python" "$study" --external-stability --calls 10 --repeats 11 > "$out/plain.json"
"$python" scripts/verify_multicomponent.py "$out/grid.json" > "$out/oracle.json"
cp notebooks/performance/34_multicomponent_flash.ipynb "$run/"
echo "$run"
```

Run the notebook copy in the printed directory. Its discussion and the
checks of the archived discrepancies describe the recorded configuration.
The general solver may converge from different starts on another system.

To repeat study 33 on Linux, select an available physical core and
write to a fresh directory. The `--tensor` control disables both binary
dispatch decisions. The grid script repeats the high-precision checks
before writing the report. Run the notebook copy in that directory to
analyze the new samples. Its prose describes the archived run.

```bash
set -eu
run=$(mktemp -d)
out="$run/results/binary_pr78"
mkdir -p "$out"
export PYTHONPATH="$PWD/src"
cpu_python=.pixi/envs/benchmarks/bin/python
scalar=scripts/benchmark_scalar_flash.py
taskset -c 6 "$cpu_python" "$scalar" --calls 100 --repeats 21 > "$out/scalar.json"
taskset -c 6 "$cpu_python" "$scalar" --tensor --repeats 7 > "$out/tensor.json"
taskset -c 6 "$cpu_python" scripts/verify_binary_pr_flash.py --timings > "$out/verification.json"
cp notebooks/performance/33_binary_flash.ipynb "$run/"
echo "$run"
```

For studies 31 and 32 on Linux, use a checkout containing Git revision
`a65b099` and adapt the CPU affinity masks to the physical cores available.
The scalar measurements used CPython 3.13.14, PyTorch 2.12.1 and GCC 10.5.
The batch runs used CPython 3.12.13, PyTorch 2.9.1+cu128, chemicals 1.5.2
and NVIDIA driver 535.261.03. Set `SCALING_PYTHON` to the Python executable
for that combination or use the repository GPU environment for a new
hardware and software configuration. Use the same interpreter for the
CPU and GPU batch runs.

```bash
set -eu
cpu_python=.pixi/envs/benchmarks/bin/python
scale_python=${SCALING_PYTHON:-.pixi/envs/gpu/bin/python}
run=$(mktemp -d)
mkdir "$run/results"
git archive a65b099 src | tar -x -C "$run"
export CXX=${CXX:-g++} TORCHINDUCTOR_COMPILE_THREADS=1
export TORCHINDUCTOR_CACHE_DIR="$run/cache"
scalar=scripts/benchmark_thermopack.py
batch=scripts/benchmark_scaling.py
export PYTHONPATH="$run/src"
taskset -c 6 "$cpu_python" "$scalar" > "$run/results/base_scalar.json"
taskset -c 6 "$scale_python" "$batch" --full --threads 1 > "$run/results/base_threads1.json"
taskset -c 6 "$scale_python" "$batch" --full --gpus 1 > "$run/results/base_gpus1.json"
export PYTHONPATH="$PWD/src"
taskset -c 6 "$cpu_python" "$scalar" --compile > "$run/results/new_scalar.json"
for devices in 1 2; do
    mask=6
    if [ "$devices" = 2 ]; then mask=6,22; fi
    taskset -c "$mask" "$scale_python" "$batch" --full --gpus "$devices" \
        > "$run/results/new_gpus$devices.json"
done
for threads in 1 2 4 8 16 32; do
    mask=0-$((threads-1))
    if [ "$threads" = 1 ]; then mask=6; fi
    taskset -c "$mask" "$scale_python" "$batch" --full --threads "$threads" \
        > "$run/results/new_threads$threads.json"
done
cp notebooks/performance/3[12]*.ipynb "$run/"
echo "$run"
```

Execute the notebook copies in the printed directory to analyze the new
samples. The narrative and hardware descriptions refer to the archived
run. For a CPU smoke test use
`pixi run -e benchmarks python scripts/benchmark_scaling.py --threads 1`.
Omitting `--full` selects small batches unsuitable for scaling estimates.

## Setup workflow

Native `torch-flash` models use PyTorch tensors and therefore inherit the
execution device, batching, automatic differentiation, and compilation
capabilities of the installed PyTorch build. Acceleration is not enabled by a
separate `torch-flash` backend switch.

### Select the environment

For CPU execution, the default installation is sufficient:

```bash
conda install -c conda-forge torch-flash
```

The PyPI alternative is:

```bash
python -m pip install torch-flash
```

For a repository-managed NVIDIA GPU environment:

```bash
pixi install -e gpu
pixi run -e gpu python your_calculation.py
```

For pip installations, first select a PyTorch build compatible with the
machine and accelerator using the
[official PyTorch installation selector](https://pytorch.org/get-started/locally/),
then install the optional supporting packages if they are required by the
application:

```bash
python -m pip install "torch-flash[gpu]"
```

The `gpu` extra adds `nvmath-python` and `torch-sla`; it does not replace
PyTorch, install a GPU driver, move existing tensors, or automatically route a
calculation through those packages. Native CUDA execution only requires a
working accelerator-enabled PyTorch installation. Confirm the actual runtime
before benchmarking:

```python
import torch

print(torch.__version__)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU")
```

### Configure once, then construct

Call `configure()` before creating components, models, state tensors, or
worker-process workloads. Float64 is the reference precision for equilibrium,
derivative, and near-critical calculations:

```python
import torch

from torch_flash import configure
from torch_flash.eos import gerg2008

runtime = configure(
    device="cpu",        # use "gpu" to require a compatible accelerator
    dtype=torch.float64,
    num_threads=8,
    deterministic=False,
)
model = gerg2008(("hydrogen", "methane"))
```

On CPU, benchmark `num_threads` with the deployed batch shape; the physical
core count is not automatically the fastest setting. Configure each spawned
worker separately and avoid oversubscribing cores by combining many worker
processes with many PyTorch threads. On an accelerator, construct model and
input tensors on the final device and keep subsequent calculations there.
Repeated host/device transfers, `.cpu()`, `.numpy()`, and `.item()` calls
synchronize execution and can dominate small thermodynamic kernels.

### Batch independent states

Leading tensor dimensions represent independent states for the kernels that
document batching support. Prefer one tensor call over a Python loop:

```python
temperature = torch.linspace(300.0, 400.0, 1010, **runtime.tensor_options)
pressure = torch.linspace(1.0e4, 100.0e6, 1010, **runtime.tensor_options)
hydrogen = torch.linspace(0.1, 0.9, 1010, **runtime.tensor_options)
composition = torch.stack((hydrogen, 1.0 - hydrogen), dim=-1)

volume = model.molar_volume(temperature, pressure, composition, "vapor")
```

Use `batched_two_phase_flash` only for independent states already known to be
two-phase and satisfying its documented initialization contract. Full
stability analysis, phase-envelope continuation, and branch-following remain
scientifically different workloads and may require sequential decisions.

### Compile a stable repeated kernel

Compile tensor kernels that are called repeatedly with stable shapes. Keep an
eager result as the correctness reference, and measure compilation separately
from warmed execution:

```python
def pressure_kernel(current_temperature, current_volume, current_composition):
    return model.pressure(
        current_temperature,
        current_volume,
        current_composition,
    )


eager_pressure = pressure_kernel(temperature, volume, composition)
compiled_pressure = torch.compile(pressure_kernel, fullgraph=True)

# First call includes tracing and compilation.
compiled_result = compiled_pressure(temperature, volume, composition)
torch.testing.assert_close(compiled_result, eager_pressure)

# Time repeated calls only after this warm-up.
compiled_pressure(temperature, volume, composition)
```

[`torch.compile`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)
uses TorchInductor by default. Graph breaks, changing shapes, and one-off calls
can erase its benefit. Validate untrusted inputs eagerly before sending them to
a compiled hot loop because compiled thermodynamic kernels assume the
documented input contract.

Use the default `fullgraph=False` when first compiling an application-level
workflow. Use `fullgraph=True` as an audit when a selected tensor kernel is
expected to form one graph. PyTorch's
[compile programming model](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/compile/programming_model.html)
documents guards, graph breaks, and recompilation.

For forward-only property evaluation where no derivatives or parameter
gradients will be requested, benchmark `torch.inference_mode()`. Do not use it
around fitting, sensitivity, or differentiable flash calculations.

### Measure the real workload

Record cold construction/compilation separately from warmed latency. Use
representative batch shapes, dtype, device, thread count, derivative order,
and phase region. PyTorch's
[`torch.utils.benchmark`](https://docs.pytorch.org/docs/stable/benchmark_utils.html)
performs warm-up and accelerator synchronization; manual CUDA timings must
synchronize before reading the clock. Always report pressure, fugacity,
material-balance, and convergence residuals with timing.

CUDA execution is asynchronous, so an unsynchronized wall clock can stop
before the kernel has completed. Use CUDA events or synchronize around the
measured region, following PyTorch's
[CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html#asynchronous-execution):

```python
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)

start.record()
compiled_pressure(temperature, volume, composition)
end.record()
torch.cuda.synchronize(runtime.device)
print(f"{start.elapsed_time(end):.3f} ms")
```

The practical order of optimization is:

1. verify the model, phase branch, dtype, and residuals;
2. remove scalar Python loops by batching independent states;
3. reuse model and tensor allocations;
4. tune CPU threads or keep a sufficiently large workload device-resident;
5. compile the repeated tensor kernel; and
6. profile again before considering a more complex backend.

## Execution paths

- CPA site fractions broadcast over leading state dimensions. Ten damped
  fixed-point updates are followed by eight Newton updates using the analytic
  mass-action Jacobian and a positivity-limited step.
- CPA's conservative volume grid is evaluated as one tensor workload.
  Explicit liquid/vapor roots first use a phase-specific Newton solve; the
  complete scan remains the fallback and stable-root path.
- GERG-2008 and EOS-CG-2021 reducing functions, pure/departure Helmholtz terms,
  ideal terms, pressure, and caloric derivatives broadcast over state axes.
- Multiparameter density searches run outside the differentiation graph.
  When a state or fitted parameter carries a gradient or a forward tangent,
  two Newton corrections recover the local first and second derivatives at
  a converged simple root.
- Composition validation remains strict in eager calls. Compiled graphs assume
  that documented input contract so the numerical normalization can be fused.

Set CPU intra-operation threads with `configure(num_threads=...)` before
thermodynamic work. More threads help sufficiently large batches, but small
kernels plateau quickly. Do not change the process-wide thread count inside a
library call. The [runtime guide](runtime.md) also covers the stricter
one-time inter-operation thread setting.

### Dense trust-region scope

The Nichita-style stability and flash path uses exact dense PyTorch Hessians
and `torch.linalg.eigh`. This matches the small compositional systems for which
the method was proposed. `torch-sla` is not selected automatically: its sparse
adjoint solve is better aligned with large sparse implicit systems than with
independent two-to-four-variable flash systems. A future coupled sparse
transport/flash problem may justify that backend, but using it for the current
dense subproblems would add conversion and dependency overhead without
removing the thermodynamic Hessian evaluations.

An Apple M4 Pro, float64 CPU, four-thread benchmark with PyTorch 2.12.1
separated ordinary and higher-iteration methane/n-butane PR78 states. Each
reported state timing is a warmed median of three repetitions. The complete
matched runner is
[`scripts/benchmark_trust_region_flash.py`](https://github.com/ThermoPhase-FCSRG/torch-flash/blob/main/scripts/benchmark_trust_region_flash.py).

| Two-phase group | States | \(\ln K\) iterations | Trust-region iterations | \(\ln K\) median / ms | Trust-region median / ms |
|---|---:|---:|---:|---:|---:|
| Ordinary | 12 | 14.0 | 8.5 | 12.57 | 230.35 |
| Higher-iteration | 12 | 15.0 | 7.0 | 16.40 | 191.32 |

Both methods converged on all 24 states. The largest phase-fraction difference
was \(6.5\times10^{-9}\), and the largest trust-region fugacity residual was
\(8.5\times10^{-9}\). Fewer nonlinear iterations therefore do not imply lower
latency when every iteration assembles an exact Hessian.

The complementary three-phase test is where the method helps. At the
methane/CO2 SRK three-phase invariant at 180 K and 2.737 MPa, from a deliberately
offset but physical three-phase initialization, the generalized-substitution
path did not converge in 100 iterations (3.95 s, residual 0.18). The
direct-mole trust-region path recovered all three invariant compositions in 32
iterations (1.20 s), with a \(5.1\times10^{-9}\) chemical-potential residual,
a maximum phase-composition difference of \(2.2\times10^{-10}\) from the
invariant solution, and exact component material balance. This supports an opt-in difficult
multiphase path, not replacing the default ordinary two-phase flash.

## Executed benchmark scope

[`16_performance_backends.ipynb`](https://github.com/ThermoPhase-FCSRG/torch-flash/blob/main/notebooks/performance/16_performance_backends.ipynb)
records hardware, package versions, cold compilation, warmed medians,
pressure/root residuals, and plots. Its Apple arm64 results are approximately:

| Workload | torch-flash eager | torch-flash compiled | ThermoPack | teqp | NeqSim |
|---|---:|---:|---:|---:|---:|
| GERG pressure, same coefficients | 1.0 ms | 38–40 µs | 6 µs | 1.1 µs | n/a |
| CPA pressure workload | 1.0 ms | 105–120 µs | 21–22 µs | n/a | n/a |
| GERG scalar TP root | 12 ms | n/a | 11–12 µs | 10–11 µs | 0.3–0.45 ms* |

\* The NeqSim call includes setting the state and running `TPflash`, so it is
broader than a single homogeneous density-root call.

The 1,010-state native GERG density solve reaches about 4,200 states/s with
maximum normalized pressure residual below `3e-15`. A 4,096-state pressure
kernel gains about 2× from 4–8 CPU intra-operation threads relative to one
thread on that host.

The executed CO2-H2O fitting notebook measures its exact 52-state
autodifferentiable GERG residual graph separately. Batched eager evaluation
takes `0.299 s`, versus `5.437 s` for an explicit scalar loop (`18.17×`);
objective plus backward takes `0.322 s`. The maximum batched/scalar residual
difference is `1.94e-10`. This is the workload used by the regression rather
than a synthetic pressure-only kernel.

The complete CO2/N2 PR78 envelope in
[`23_synthetic_co2_pr78_derivatives.ipynb`](https://github.com/ThermoPhase-FCSRG/torch-flash/blob/main/notebooks/verification/23_synthetic_co2_pr78_derivatives.ipynb)
is a different workload: 469 ordered bubble, dew, and fixed-log-K
continuation solves, each only three or four variables wide. The continuation
path uses a secant predictor, two successive-substitution corrections, and an
autodiff Newton solve. A failed prediction is retried with the conservative
full initializer. The recorded Apple arm64 run takes `4.713 s`.
`accelerated=False` selects full initialization at every continuation point
for numerical audits.

This envelope is intrinsically sequential: each physical solution selects the
branch for the next state. Moving the individual tiny Newton systems to a GPU
would add kernel-launch and host-synchronization overhead, while independently
batching all temperatures can converge to the algebraic \(K_i=1\) solution
instead of the physical branch. GPU execution remains appropriate for the
large homogeneous state grids evaluated after the envelope is known.

These figures are measurements, not CI thresholds. Exact latency depends on
hardware, PyTorch version, compiler cache, batch shape, composition, phase
region, and requested derivative order.

## GPU precision

The Pixi `gpu` environment targets CUDA and retains float64. GPU launch and
transfer overhead mean that batching and device-resident downstream work are
necessary to amortize costs. The benchmark checks CUDA float64 when available.

The Apple MPS runtime on the executed host rejects float64 tensors. A float32
MPS result is not an equal-accuracy thermodynamic comparison and is therefore
not included in the primary timing ratios. Near critical loci, spinodals, and
coalescing phase roots, float32 can be inadequate.

## Reproducing studies 37 and 38

The reference for the before runs is the source tree used in study 36.
Set `PRIOR_SRC` to its `src` directory. Run the ThermoPack build instructions
in `scripts/thermopack_stability.py` to prepare the temporary `work` directory.
Use a physical CPU core and one BLAS thread per run. In the commands below
`GPU_PYTHON` is a CUDA-enabled Python interpreter with the project dependencies.
The output directory is independent of the archived notebook files.

```bash
pixi run --locked -e benchmarks build-native
python=.pixi/envs/benchmarks/bin/python
out=$(mktemp -d)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset TORCH_FLASH_NUMBA
for tag in before after; do
  src="$PWD/src"
  calls=4
  mode=native
  option=--check-values
  if [ "$tag" = before ]; then
    src="$PRIOR_SRC"
    calls=2
    mode=numpy
    option=--save-values
  fi
  export PYTHONPATH="$src"
  PYTHONPATH="$work:$src" "$python" scripts/benchmark_cubic_families.py \
    --external-stability --gradients --calls "$calls" --repeats 7 > "$out/$mode.json"
  "$python" scripts/benchmark_adjoints.py --device cpu > "$out/${tag}_cpu.json"
  "$GPU_PYTHON" scripts/benchmark_adjoints.py --device cuda > "$out/${tag}_cuda.json"
  "$GPU_PYTHON" scripts/verify_multifluid.py > "$out/${tag}_roots.json"
  for model in GERG EOSCG; do
    for section in properties equilibrium; do
      key="${model}_$section"
      "$python" scripts/benchmark_multifluid.py --model "$model" --section "$section" \
        "$option" "$out/$key.npz" > "$out/${tag}_$key.json"
    done
  done
done
"$python" scripts/verify_multicomponent.py "$out/native.json" > "$out/oracle.json"
"$python" scripts/benchmark_gerg_teqp.py > "$out/gerg.json"
"$python" scripts/benchmark_gerg_equilibrium.py > "$out/local.json"
"$python" scripts/verify_eoscg_roots.py > "$out/eoscg.json"
```

The archived JSON documents are under
`notebooks/performance/results/adjoints/`. The notebook cells check the
archived data and run live examples. Full timing runs use the commands
above and keep model initialization outside the paired measurements.

## Reproducing study 39

Use the benchmark environment with teqp 0.23.2. On Linux, select an
available physical core for the timing runs. The archived measurements
used one core per process. Set `PRIOR_SRC` to a source directory with
the study 38 implementation. From a repository containing the study 38
commit, the following commands extract it into a temporary directory.
The scripts come from the current checkout for both source trees.

```bash
set -eu
work=$(mktemp -d)
git archive 990e47df05d0639c7cc53a12508204682ee41c93 src | tar -x -C "$work"
PRIOR_SRC="$work/src"
pixi run --locked -e benchmarks build-native
python="$PWD/.pixi/envs/benchmarks/bin/python"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for tag in before after; do
  src="$PWD/src"
  option=--check-values
  if [ "$tag" = before ]; then
    src="$PRIOR_SRC"
    option=--save-values
  fi
  export PYTHONPATH="$src"
  taskset -c 8 "$python" scripts/benchmark_helmholtz_kernels.py > "$work/$tag.json"
  taskset -c 6 "$python" scripts/verify_multifluid.py > "$work/${tag}_roots.json"
  for model in GERG EOSCG; do
    core=5
    if [ "$model" = EOSCG ]; then core=9; fi
    for section in properties equilibrium; do
      key="${model}_$section"
      taskset -c "$core" "$python" scripts/benchmark_multifluid.py --model "$model" \
        --section "$section" "$option" "$work/$key.npz" > "$work/${tag}_$key.json"
    done
  done
done
taskset -c 8 "$python" scripts/benchmark_helmholtz_kernels.py --paired-calls 100 > "$work/paired.json"
taskset -c 6 "$python" scripts/verify_eoscg_roots.py > "$work/eoscg.json"
```

The notebook reads the corresponding JSON files in
`notebooks/performance/results/helmholtz/`. The short blocks in
`before.json` and `after.json` retain the study 38 protocol for
comparisons across revisions. The equal-length blocks in `paired.json`
measure the two libraries on the same states. First calls exclude
model construction. Each reported time includes the Python call and
conversion of outputs by the public API.

## Reproducing study 40

Use a copy of the study 39 checkout for the baseline. Set `PRIOR_SRC`
to its absolute `src` directory with the study 39 native extensions
built for the same interpreter. That build uses pybind11 alone for the
Helmholtz extension. The current checkout task adds `--with-torch`.
Keep the two source directories separate and run both revisions with
the current driver. Choose a logical CPU available to your process.

```bash
set -eu
: "${PRIOR_SRC:?Set PRIOR_SRC to the study 39 src directory}"
pixi run --locked -e benchmarks build-native
python="$PWD/.pixi/envs/benchmarks/bin/python"
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for tag in before after; do
  export PYTHONPATH="$PWD/src"
  if [ "$tag" = before ]; then export PYTHONPATH="$PRIOR_SRC"; fi
  "$python" -c 'import sys, torch, torch_flash as tf, _torch_flash_helmholtz_v1 as h
print(tf.__file__, h.__file__)
assert hasattr(h.Kernel, "tracked") == (sys.argv[1] == "after")' "$tag"
  taskset -c 4 "$python" scripts/benchmark_helmholtz_autograd.py > "$work/$tag.json"
done
echo "$work"
```

The notebook reads `before.json` and `after.json` from
`notebooks/performance/results/helmholtz_autograd/`. Each file contains
the states, response vectors, reference values, derivative checks and
individual block times. The first call for each task shares the process
with earlier tasks. Timings exclude model construction and input preparation.

## Reproducing study 41

Use a separate copy of the study 40 checkout as the baseline. Build its
native modules with the same Python, PyTorch and compiler as the new
checkout. Set `PRIOR_SRC` to that copy's absolute `src` directory. The
commands below run the current driver on both implementations. Choose
an available logical CPU for `taskset`.

```bash
set -eu
: "${PRIOR_SRC:?Set PRIOR_SRC to the study 40 src directory}"
pixi run --locked -e benchmarks build-native
python="$PWD/.pixi/envs/benchmarks/bin/python"
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for tag in before after paired; do
  export PYTHONPATH="$PWD/src"
  set -- --repeats 7 --paired-calls 1
  if [ "$tag" = before ]; then export PYTHONPATH="$PRIOR_SRC"; fi
  if [ "$tag" = paired ]; then set -- --repeats 7 --paired-calls 20 --direct; fi
  "$python" -c 'import sys, torch, torch_flash as tf, _torch_flash_helmholtz_v1 as h
print(tf.__file__, h.__file__)
assert hasattr(h.Kernel, "tracked")
assert hasattr(h.Kernel, "hessian") == (sys.argv[1] != "before")' "$tag"
  taskset -c 4 "$python" scripts/benchmark_helmholtz_hessians.py "$@" \
    --report-failures > "$work/$tag.json"
done
for tag in before after paired; do
  set --
  if [ "$tag" = before ]; then set -- --baseline; fi
  taskset -c 4 "$python" scripts/verify_helmholtz_curvature.py "$work/$tag.json" \
    "$@" > "$work/${tag}_curvature.json"
done
taskset -c 4 "$python" scripts/benchmark_helmholtz_autograd.py --skip-higher-order \
  > "$work/first_order.json"
echo "$work"
```

The timing driver fails by default on any discrepancy with teqp.
`--report-failures` preserves those entries in `strict_failures` for
the independent precision check. That check requires both current
torch-flash routes to meet the original tolerance against the high-precision
values. It rejects mismatches outside the verified pressure entries.
Only the baseline audit records the earlier error without failing on it.
The notebook reads the seven JSON files in
`notebooks/performance/results/helmholtz_hessians/` and uses the
matching pressures and first-order timings from study 40 for context.

## Reproducing study 42

Build the study 41 and current checkouts in the same environment.
Set `PRIOR_SRC` to the absolute path of the earlier `src` directory,
including its compiled module. Run these commands from the current
checkout. Choose a free logical CPU for `taskset`.

```bash
set -eu
: "${PRIOR_SRC:?Set PRIOR_SRC to the study 41 src directory}"
pixi run --locked -e benchmarks build-native
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
run_study() {
  taskset -c 4 "$PWD/.pixi/envs/benchmarks/bin/python" "$@"
}
for tag in before after after_repeat before_repeat; do
  case "$tag" in
    before*) export PYTHONPATH="$PRIOR_SRC"; set -- ;;
    after*) export PYTHONPATH="$PWD/src"; set -- --direct ;;
  esac
  run_study -c 'import sys, torch, torch_flash as tf, _torch_flash_helmholtz_v1 as h
print(tf.__file__, h.__file__)
assert hasattr(h.Kernel, "hessian") and hasattr(h.Kernel, "tracked")
assert hasattr(h.Kernel, "density_hvp") == sys.argv[1].startswith("after")' "$tag"
  run_study scripts/benchmark_helmholtz_hvp.py "$@" > "$work/$tag.json"
  case "$tag" in *_repeat) continue ;; esac
  run_study scripts/benchmark_helmholtz_hessians.py --repeats 7 --paired-calls 20 \
    --report-failures > "$work/${tag}_hessians.json"
  run_study scripts/verify_helmholtz_curvature.py "$work/${tag}_hessians.json" \
    > "$work/${tag}_curvature.json"
  run_study scripts/benchmark_helmholtz_autograd.py --repeats 7 --paired-calls 40 \
    --skip-higher-order > "$work/${tag}_first.json"
  run_study scripts/benchmark_helmholtz_graph_memory.py --psir > "$work/${tag}_memory.json"
done
echo "$work"
```

The HVP driver enforces the same tolerances as study 41. The full
Hessian control retains the independent pressure check described above.
The memory driver needs CPU profiler events and a supported allocator
counter on Linux or macOS. The notebook reads the archived JSON files
in `notebooks/performance/results/helmholtz_hvp/`. To repeat just the
two-state device check, use a CUDA-enabled PyTorch environment with
`PYTHONPATH="$PWD/src" python scripts/verify_helmholtz_hvp_devices.py`.
It reads the archived states from `after.json` and prints the
corresponding `devices.json` data. This check does not require teqp.

Run `PYTHONPATH="$PWD/src" python scripts/verify_helmholtz_workspace.py`
with a C++17 compiler to reproduce `workspace.csv`. This separate probe
disables compiler optimization to count requested C++ allocations and
checks the resulting products against the archived teqp values. It
excludes the pre-existing inputs, stack and allocator overhead.

## Reproducing study 43

Build both revisions with the same compiler and PyTorch. Set `PRIOR_SRC`
to the absolute path to the study 42 source directory containing its
compiled modules. The current drivers run with either revision.
Use an available logical CPU in place of 4 if necessary.

```bash
set -eu
: "${PRIOR_SRC:?Set PRIOR_SRC to the study 42 src directory}"
pixi run --locked -e benchmarks build-native
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
run_study() {
  taskset -c 4 "$PWD/.pixi/envs/benchmarks/bin/python" "$@"
}
for tag in before after after_repeat before_repeat; do
  case "$tag" in
    before*) export PYTHONPATH="$PRIOR_SRC"; set -- --direct ;;
    after*) export PYTHONPATH="$PWD/src"; set -- --direct --density ;;
  esac
  run_study -c 'import sys, torch, torch_flash as tf
from torch_flash.eos import _helmholtz_cpu as h
print(tf.__file__, h.Kernel)
assert hasattr(h.Kernel, "tracked") and hasattr(h.Kernel, "density_hvp")
assert hasattr(h.Kernel, "supports_density_energy") == sys.argv[1].startswith("after")' "$tag"
  run_study scripts/benchmark_helmholtz_hvp.py "$@" > "$work/$tag.json"
  case "$tag" in *_repeat) continue ;; esac
  set --
  if [ "$tag" = after ]; then set -- --check "$work/before_fitting.json"; fi
  run_study scripts/benchmark_fitting_defaults.py "$@" > "$work/${tag}_fitting.json"
  run_study scripts/benchmark_property_defaults.py > "$work/${tag}_property.json"
  run_study scripts/benchmark_flash_defaults.py > "$work/${tag}_flash.json"
done
echo "$work"
```

For the two GPU files, use the same output directory and a CUDA-enabled
PyTorch environment. The GPU driver uses tensor operations.

```bash
PYTHONPATH="$PRIOR_SRC" python scripts/benchmark_flash_defaults.py \
  --device cuda --batch-only --batch 1024 > "$work/before_gpu.json"
PYTHONPATH="$PWD/src" python scripts/benchmark_flash_defaults.py \
  --device cuda --batch-only --batch 1024 > "$work/after_gpu.json"
```

The notebook reads the twelve files in
`notebooks/performance/results/automatic_defaults/`. To compare a new
run without overwriting those files, set `data` in the first code cell
to the output directory. Each saved CPU product is checked with the
study 42 tolerances of `rtol=2e-12` and `atol=5e-14`.

## Reproducing study 44

The two revisions use the same compiler, PyTorch version and processor.
Build the previous checkout from study 43 with
`pixi run --locked -e benchmarks build-native`. Set `PRIOR_SRC` to its absolute
`src` path. In the current checkout, run the following on Linux.
Substitute a free logical CPU for 4 when necessary. The affinity and
thread limits keep the comparison on one CPU. The library chooses its
derivative path automatically.

```bash
set -eu
: "${PRIOR_SRC:?Set PRIOR_SRC to the study 43 src directory}"
pixi run --locked -e benchmarks build-native
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
run_composition_study() {
  taskset -c 4 "$PWD/.pixi/envs/benchmarks/bin/python" "$@"
}
for tag in before after after_repeat before_repeat \
           before_focus after_focus after_focus2 before_focus2; do
  case "$tag" in
    before*) export PYTHONPATH="$PRIOR_SRC" ;;
    after*) export PYTHONPATH="$PWD/src" ;;
  esac
  run_composition_study -c 'import sys, torch, torch_flash as tf
from torch_flash.eos import _helmholtz_cpu as h
print(tf.__file__, h.Kernel)
assert hasattr(h.Kernel, "tracked") and h.Kernel.supports_density_energy
assert hasattr(h.Kernel, "cached_scalar") == sys.argv[1].startswith("after")' "$tag"
  set -- --direct --density
  case "$tag" in
    *_focus*) set -- "$@" --binary-gerg --repeats 15 --paired-calls 60 ;;
  esac
  run_composition_study scripts/benchmark_helmholtz_hvp.py "$@" > "$work/$tag.json"
done
export PYTHONPATH="$PWD/src"
run_composition_study scripts/verify_helmholtz_workspace.py > "$work/workspace.csv"
echo "$work"
```

Study 44 reads the eight JSON files and one CSV file in
`notebooks/performance/results/binary_autograd/`. To recompute the tables
and figures for a new run, set `data` in the first code cell to the new
output directory. The notebook rechecks saved products against teqp and
mixed pressure derivatives against tensor differentiation with
`rtol=2e-12` and `atol=5e-14`. The allocation check uses the study 42
reference vectors. It compiles a separate, unoptimized C++17 executable
to avoid compiler elimination of allocations.

## Reproducing study 45

The two revisions use the same compiler, PyTorch version and processor.
Build the previous checkout from study 44 with
`pixi run --locked -e benchmarks build-native`. Set `PRIOR_SRC` to its absolute
`src` path. In the current checkout, run the following on Linux.
Substitute a free logical CPU for 4 when necessary. The affinity and
thread limits keep the comparison on one CPU. The library chooses its
derivative path automatically.

```bash
set -eu
: "${PRIOR_SRC:?Set PRIOR_SRC to the study 44 src directory}"
pixi run --locked -e benchmarks build-native
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
run_external_rt_study() {
  taskset -c 4 "$PWD/.pixi/envs/benchmarks/bin/python" "$@"
}
for tag in before after after_repeat before_repeat \
           before_focus after_focus after_focus2 before_focus2; do
  case "$tag" in
    before*) export PYTHONPATH="$PRIOR_SRC" ;;
    after*) export PYTHONPATH="$PWD/src" ;;
  esac
  run_external_rt_study -c 'import os, torch, torch_flash as tf
from pathlib import Path
from torch_flash.eos import _helmholtz_cpu as h
print(tf.__file__, h.Kernel)
assert Path(tf.__file__).resolve().is_relative_to(Path(os.environ["PYTHONPATH"]).resolve())
assert hasattr(h.Kernel, "tracked") and h.Kernel.supports_density_energy
assert hasattr(h.Kernel, "cached_scalar")'
  set -- --direct --density --external-rt
  case "$tag" in
    *_focus*) set -- "$@" --binary-gerg --repeats 15 --paired-calls 60 ;;
  esac
  run_external_rt_study scripts/benchmark_helmholtz_hvp.py "$@" > "$work/$tag.json"
done
echo "$work"
```

Study 45 reads eight JSON files from
`notebooks/performance/results/external_rt/`. To analyze a fresh run,
set `data` in the first code cell to the output directory. The notebook
checks the saved vectors and mixed pressure products, verifies the
state coordinates and recomputes the medians from the timing samples.

## Reproducing study 46

Use the same compiler and PyTorch environment for both checkouts.
Build the study 45 checkout with
`pixi run --locked -e benchmarks build-native` and set `PRIOR_SRC` to
its absolute `src` path. In the current checkout, choose an available
logical CPU in place of 4 if needed. The following commands use Linux
CPU affinity and run the same driver for both builds.

```bash
set -eu
: "${PRIOR_SRC:?Set PRIOR_SRC to the study 45 src directory}"
pixi run --locked -e benchmarks build-native
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
run_operator_study() {
  taskset -c 4 "$PWD/.pixi/envs/benchmarks/bin/python" "$@"
}
for tag in before after after_repeat before_repeat; do
  case "$tag" in
    before*) export PYTHONPATH="$PRIOR_SRC" ;;
    after*) export PYTHONPATH="$PWD/src" ;;
  esac
  run_operator_study -c 'import os, sys, torch, torch_flash as tf
from pathlib import Path
from torch_flash.eos import _helmholtz_cpu as h
assert Path(tf.__file__).resolve().is_relative_to(Path(os.environ["PYTHONPATH"]).resolve())
assert hasattr(h.Kernel, "cached_scalar")
assert hasattr(h.Kernel, "operators") == sys.argv[1].startswith("after")' "$tag"
  run_operator_study scripts/benchmark_helmholtz_operators.py \
    --repeats 5 --paired-calls 5 > "$work/$tag.json"
done
echo "$work"
```

The notebook reads the four JSON files in
`notebooks/performance/results/helmholtz_operators/`. Set `data` to
the output directory to analyze a fresh campaign. Each process records
the first call per stage, warms up once and times five paired blocks
of five calls per library in alternating order. For a short driver
check, use `--binary-gerg --repeats 1 --paired-calls 1`. The notebook
requires the full grid.

## Reproducing study 47

Use two source trees with the same compiler, PyTorch build and
benchmark environment. Build each with
`pixi run --locked -e benchmarks build-native`. Set `PRIOR_SRC` to
the absolute path of the study 46 `src` directory. From the current
checkout, run the following on Linux, choosing a logical CPU available
on your machine.

```bash
set -eu
: "${PRIOR_SRC:?Set PRIOR_SRC to the study 46 src directory}"
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
run_gradient_study() {
  taskset -c 4 "$PWD/.pixi/envs/benchmarks/bin/python" "$@"
}
for tag in before after seed seed_repeat after_repeat before_repeat; do
  set --
  case "$tag" in
    before*) export PYTHONPATH="$PRIOR_SRC" ;;
    after*) export PYTHONPATH="$PWD/src" ;;
    seed*) export PYTHONPATH="$PWD/src"; set -- --unit-seed ;;
  esac
  run_gradient_study -c 'import os, sys, torch, torch_flash as tf
from pathlib import Path
from torch_flash.eos import _helmholtz_cpu as h
assert Path(tf.__file__).resolve().is_relative_to(Path(os.environ["PYTHONPATH"]).resolve())
assert hasattr(h.Kernel, "operators")
assert hasattr(h.Kernel, "batch_energy") != sys.argv[1].startswith("before")' "$tag"
  run_gradient_study scripts/benchmark_helmholtz_generic.py "$@" > "$work/$tag.json"
done
echo "$work"
```

Set `data` in the notebook to the output directory to analyze the six
files. The distributed results are under
`notebooks/performance/results/helmholtz_generic/`. Each process times
the first call at each state, runs one warmup and alternates the library
order across paired blocks. The driver uses seven blocks of 25 scalar
calls and five blocks of three batches. A short check uses
`--binary-gerg --repeats 1 --paired-calls 1 --batch-repeats 1 --batch-calls 1`.
The notebook checks the full protocol before computing the summaries.

To check all 80 states through fourth order, run
`pixi run --locked -e benchmarks python scripts/verify_helmholtz_generic_reference.py --check-grid`.
This compares repeated reverse passes for both energy objectives with
forward derivatives of the gradient from the tensor equations. It uses
the recorded states and directions, without timing the checks.

To regenerate the independent high-precision derivative reference, run
`pixi run --locked -e default python scripts/verify_helmholtz_generic_reference.py`.
In a CUDA environment run `python scripts/verify_helmholtz_hvp_devices.py`
in a fresh process. The verifier checks a GERG-2008 state and an
EOS-CG-2021 state through fourth order. It runs the CUDA reverse passes
on the calling thread so that Python-owned tensors are released before
interpreter shutdown. Kernels still execute on the GPU. The context
restores the previous autograd setting on exit.

## Reproducing study 48

Study 48 compares the cost of requesting eleven fields together and
separately at the 80 states of study 47. To reproduce the timings, build
the linked CPU kernels in both source trees against the same PyTorch
installation as in [study 47](#reproducing-study-47). Use the same
Table A1 constants in both builds, including when regenerating the
CUDA results. On Linux, select
an available logical CPU and run the driver from the current checkout.

```bash
set -eu
: "${PRIOR_SRC:?Set PRIOR_SRC to the study 47 src directory}"
work=$(mktemp -d)
cp -R "$PRIOR_SRC" "$work/previous"
PRIOR_SRC="$work/previous"
parameters=torch_flash/data/models/multiparameter
cp "src/$parameters/gerg-2008.yaml" "$PRIOR_SRC/$parameters/"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
run_property_study() {
  taskset -c 12 "$PWD/.pixi/envs/benchmarks/bin/python" "$@"
}
for tag in before after after_repeat before_repeat; do
  case "$tag" in
    before*) export PYTHONPATH="$PRIOR_SRC" ;;
    after*) export PYTHONPATH="$PWD/src" ;;
  esac
  run_property_study -c 'import os, sys, torch, torch_flash as tf
from pathlib import Path
from torch_flash.eos import _helmholtz_cpu as h
assert Path(tf.__file__).resolve().is_relative_to(Path(os.environ["PYTHONPATH"]).resolve())
assert hasattr(h.Kernel, "operators")
assert getattr(h.Kernel, "supports_molar", False) == sys.argv[1].startswith("after")' "$tag"
  run_property_study scripts/benchmark_molar_helmholtz.py > "$work/$tag.json"
done
export PYTHONPATH="$PWD/src"
cp notebooks/performance/results/molar_helmholtz/{enthalpy_reference,cuda}.json "$work/"
echo "$work"
```

Set `data` in `48_molar_helmholtz.py` to the directory printed above
to analyze the four CPU runs, the GPU run and the enthalpy reference.
The driver also accepts `--smoke` for a quick check of one mixture.
The notebook requires the full grid. To regenerate the enthalpy
reference from the bundled coefficients, run
`pixi run --locked -e default python scripts/verify_molar_enthalpy.py`.
The generator evaluates the scalar equations independently of PyTorch
autograd at 70 and 100 decimal digits. Both calculations use the same
binary64 coefficients, so they check the derivatives and property
identities without testing the transcription of those coefficients.

To repeat the GPU measurements in a CUDA-enabled environment, use the
current checkout and run
`python scripts/benchmark_molar_helmholtz.py --cuda > "$work/cuda.json"`.
One batch contains 128 copies of each of ten distinct states, with
independent tensor entries for each copy. The reverse pass runs on
the calling thread. CUDA synchronization brackets the timed work.
The driver checks all copies, then stores one set of results for each
distinct state. The notebook compares the eleven fields with the CPU
reference for all 80 states and checks a weighted gradient for each
mixture against the corresponding CPU gradient.

Run `pixi run --locked -e default python -m pytest tests/test_molar_helmholtz_properties.py`
to check the derivatives and execution paths. For all 80 states,
the tests differentiate a weighted sum of the fields twice. The
result includes directional fourth derivatives of the Helmholtz
energy. The independent calculation uses temperature and molar volume
as coordinates and holds the component amounts fixed when evaluating
each property. The final derivative checks include the amounts.

## Reproducing study 49

The paired notebook `49_molar_helmholtz_teqp.ipynb` reads four CPU
runs against teqp, one reference check and two paired runs of the GERG
databases. Use the locked benchmarks environment
with teqp 0.23.2, ThermoPack 2.2.3, NeqSim 3.16.0 and a JDK. The
verification script compiles a temporary Java caller against the JAR
in the NeqSim wheel. The ideal density is in mol/m³ in the study and
mol/L in NeqSim. The script compares scaled ideal derivatives for
pure gases to avoid near cancellation in enthalpy and entropy.

To repeat the current measurements, build the linked CPU kernels as
in [study 47](#reproducing-study-47). For the comparison with study 48,
set `PRIOR_SRC` to that build's source directory. Both builds must
use the Table A1 parameter document. Make a temporary copy of the
earlier build, including its compiled extensions, to isolate the
effect of scalar conversion. On Linux replace 12 with an available
logical CPU. Run this block inside `pixi shell --locked -e benchmarks`.

```bash
set -eu
: "${PRIOR_SRC:?Set PRIOR_SRC to the study 48 src directory}"
work=$(mktemp -d)
cp -R "$PRIOR_SRC" "$work/previous"
parameters=torch_flash/data/models/multiparameter
cp "src/$parameters/gerg-2008.yaml" "$work/previous/$parameters/"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for tag in before after repeat before_repeat; do
  case "$tag" in
    before*) export PYTHONPATH="$work/previous" ;;
    *) export PYTHONPATH="$PWD/src" ;;
  esac
  taskset -c 12 python scripts/benchmark_molar_teqp.py > "$work/$tag.json"
done
export PYTHONPATH="$PWD/src"
python scripts/verify_gerg_ideal_reference.py > "$work/ideal_reference.json"
for tag in reference_timings reference_repeat; do
  taskset -c 12 python scripts/benchmark_gerg_reference.py > "$work/$tag.json"
done
echo "$work"
```

Set `data` in the notebook to the printed directory to analyze the new
runs. For the current build alone use
`pixi run --locked -e benchmarks python scripts/benchmark_molar_teqp.py`.
Add `--smoke` for a numerical check of one binary per family. The full
study checks all inputs and enthalpies against study 48. It times one
initial call, one warmup and seven blocks of 25 calls, alternating
library order. Only the last result of each timed block is checked.

The separate database comparison uses the recorded teqp targets from
`notebooks/performance/results/molar_teqp/after.json`. It alternates the
two torch-flash models and checks each against its own reference.

For the frozen comparisons and higher derivatives, run
`pixi run --locked -e default python -m pytest tests/test_gerg_reference.py tests/test_molar_teqp.py tests/test_molar_helmholtz_properties.py`.
The tests use recorded inputs and outputs without loading the three
external libraries.
