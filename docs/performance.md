# High-performance setup

For a single homogeneous state, request only the properties you need.
For repeated fixed-shape calls, measure the first compilation separately.
For independent states, measure throughput at the batch sizes your
application actually uses.

## Scalar latency and batch scaling

The studies in `notebooks/performance` use float64. The measurements
used two Xeon Silver 4216 processors and up to two RTX A5000 GPUs with
24 GiB each. All reported times below are warmed medians. The notebooks
also report first calls and quartiles.

### GERG and EOS-CG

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

The density solver reuses reduced temperature, powers of temperature
and composition weights within a call. The scalar solver brackets
roots on 96 log-spaced points. If the first scan yields no accepted
root, a second scan uses 191 points. The batch solver shares ten
restart seeds across the liquid and vapor branches. It compares the
outer roots it finds and retries failed states with the scalar solver.
The scalar Gibbs comparison can select an interior root in regions
where a Helmholtz model produces additional crossings.

For binary CPU float64 states, the default stationary-point and phase
split searches use the same safeguarded secant methods as the cubic
solvers. The callbacks still evaluate the multiparameter equation of
state. The general solver handles unresolved searches and explicit
initialization. The current solver reuses the local slope for density
derivatives and the endpoint Jacobian for the binary equilibrium.
These derivatives assume an isolated solution on the selected branch.

Study 38 in `38_gerg_eoscg_verification.ipynb` revisits the two
negative heat capacities in study 36. At 250 K with 98 mol% CO₂ in
water, the original selector minimized Gibbs energy over the pressure
crossings. Both implementations of the residual energy reproduce the
anomaly at those densities. Selection of a `stable` root now requires
positive isothermal pressure slope at fixed mole fractions and, when
the ideal term is available, positive total isochoric heat capacity.
The solver compares Gibbs energies among admissible candidates.
Explicit `liquid` and `vapor` requests retain their branch semantics.
At 4 and 15 MPa the selected heat capacities are now 41.67 and
42.15 J/(mol K). The other 158 stress cases retained their volumes.
These are local checks. They do not establish phase stability against
composition changes or rule out solids.

The checks have a measurable cost. At 320 K and 4 MPa for methane
and CO₂ the median stable volume call went from 4.15 to 13.43 ms
for GERG and from 6.18 to 17.86 ms for EOS-CG in a separate run.
For the CO₂ and hydrogen flash the same runs gave 279 and 284 ms
for GERG and 398 and 398 ms for EOS-CG, respectively. The previous
study 36 timings describe the earlier root policy.

The paired GERG-2008 comparison uses teqp 0.23.2 and the same
temperature, density and composition in 50 homogeneous states with
2 to 21 components. The median per-state ratio of torch-flash time to
teqp time was 166 for pressure, 142 for pressure with both derivatives
and 96 for log fugacity coefficients. These CPU calls remain much
slower than the corresponding compiled teqp routines. The maximum
absolute pressure difference was 2.99 × 10⁻⁸ Pa and the maximum
log fugacity coefficient difference was below 10⁻¹⁴.

With identical SciPy drivers and seeds, the local VLE problems took
136 and 116 times as long with torch-flash as with teqp for CO₂ + H₂
and N₂ + CO₂. The local TPD ratios were 99 and 78. At 260 K and 4 MPa
the CO₂ + H₂ public search and the seeded calculation selected different
feed densities. At the liquid composition of the VLE solution, a competing
intermediate root had lower Gibbs energy and positive local responses.
The physical status of this intermediate root is unresolved. The two
local solutions cannot certify global equilibrium.

For equimolar pressure at 1,024 states, one GPU reduced the time for
the full GERG inventory from 15.7 to 2.79 ms and for the full EOS-CG
inventory from 10.1 to 4.16 ms relative to the prior implementation on
the same GPU. The binary GPU pressure call took longer. Preparing
temperature-dependent tensors and grouping slope evaluations also
increased peak live storage for some binary calls. The notebook shows
these costs alongside the gains. The two-GPU measurements cover
independent states with inputs already on each device.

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

Build once for the active Python ABI before starting a new session.
The source build in the checkout writes the module to `src/`.

```bash
pixi run --locked -e benchmarks build-native
```

Alternatively, use `python -m pip install ./native` from the repository
root. The main wheel remains portable. With `TORCH_FLASH_NUMBA` unset,
the CPU solver selects the extension when available, then falls back to
NumPy if the extension cannot be imported. An explicit `0` selects NumPy
and `1` requests the older Numba path with SciPy. Make the choice before
the first multicomponent solve.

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
