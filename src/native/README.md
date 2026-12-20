# CPU kernels in torch-flash

The Python implementation in [torch_flash](../torch_flash) and the C++
implementation here are part of one distribution under LGPL-2.1-only.
The source archive includes the compiler driver, wheel hook and kernel
sources. Platform wheels carry the compiled modules. Both formats carry
the [Eigen](EIGEN-LICENSE) and [pybind11](PYBIND11-LICENSE) notices.
The shared equilibrium solver uses unmodified Eigen 3.4.1 headers from cmeel-eigen.

## Runtime selection

- The TP flash and both Rachford–Rice interfaces share a safeguarded
  Newton search in [rachford_rice.hpp](rachford_rice.hpp). For contiguous
  float64 CPU tensors, the binary kernel combines normalization, the
  explicit vapor fraction, any necessary corrections and both phase
  compositions. PyTorch handles differentiable binary calls. For three or
  more components, PyTorch checks the final residual, repeats the search
  only for rejected rows and computes the derivatives. The NumPy interface uses
  a compensated correction for both fractions and compositions. It falls
  back to double-double arithmetic when the correction is unreliable or
  the compiled module is unavailable.
- The [saturation corrector](cubic_saturation.hpp) and the
  [three-phase grid corrector](cubic_grid.hpp) share derivatives of
  log fugacity in [cubic.cpp](cubic.cpp). Fixed quadratic interactions
  support a full CPU float64 continuation in one call. The Python layer
  retries unresolved traces point by point. Tracked inputs and customized
  models retain the PyTorch equations.
- Cubic mixtures with at least three components and multiparameter mixtures
  with at least two components share the [stability and TP flash search](equilibrium.hpp). Eigen solves the
  constrained Newton equations and checks the lowest curvature. The
  [Helmholtz phase evaluator](helmholtz_phase.hpp) screens the outer
  density branches before comparing Gibbs energies, following
  [Gernert, Jäger and Span (2014), Sec. 5](https://doi.org/10.1016/j.fluid.2014.05.012).
  The homogeneous volume kernel applies the same branch checks to each
  state in a batch. It retries unresolved rows in PyTorch. At equilibrium
  the solver eliminates volume from the free-energy Hessian at fixed pressure.
  The [equilibrium adapter](helmholtz_equilibrium.cpp) keeps Eigen and
  LibTorch in separate translation units. PyTorch differentiates the
  converged equations on the selected branch.
- For GERG-2008 and EOS-CG-2021, the Helmholtz kernel reads the live
  coefficient tables. Supported scalar CPU states use double precision.
  The portable module supplies first partials and Hessian actions to
  PyTorch. When a wheel also contains the LibTorch bridge, the loader
  checks the installed PyTorch version and C++ ABI before using it.
- The bridge attaches one PyTorch node to the results of a scalar
  property call. [helmholtz.cpp](helmholtz.cpp) selects the fields and
  [helmholtz_autograd.hpp](helmholtz_autograd.hpp) manages saved inputs.
  [helmholtz_response.hpp](helmholtz_response.hpp) contracts the incoming
  weights with derivatives of the same residual equation. A Hessian-vector
  product and its terminal reverse pass use linear workspace in the number
  of components. Requesting the full matrix requires quadratic storage.
- Total molar properties at fixed temperature, density and composition
  share one residual evaluation. The ideal terms in
  [helmholtz.hpp](helmholtz.hpp) supply the value, slope and curvature
  required by the requested property. At fixed temperature and composition
  the ideal contribution to the isochoric heat capacity is independent of
  density, so the root screen evaluates it once for all candidates.
  The joint backward differentiates the tensor equations with the
  requested output weights. It does not cache graphs across calls.
- For batches of residual energy densities or reduced extensive energies
  with fixed temperatures, volumes and tables, one node handles all
  independent composition rows. A second node applies the Hessian to
  each row direction. Both nodes share the slopes and saved inputs.
  The product needs storage proportional to the number of input amounts.
- The tensor equations handle differentiable model parameters, CUDA,
  other batches, transforms and higher derivatives. The library also
  uses these equations when a compatible binary is unavailable.

## Installing a release

Both `pixi run --locked -e default build` and the release workflow require
wheels with both portable CPU modules.
The cubic module also contains the Rachford–Rice solvers. Installing a
matching wheel requires no compiler or extra package.

| CPython | Platform | CPU modules | Version-matched LibTorch bridge |
| --- | --- | --- | --- |
| 3.11–3.15 | Linux x86-64 (manylinux 2.28) | Cubic and Helmholtz | Yes |
| 3.11–3.15 | macOS arm64 | Cubic and Helmholtz | Yes |
| 3.11–3.15 | Windows x64 | Cubic and Helmholtz | Yes |

Release wheels target standard CPython builds with the GIL. They include
the portable modules and a LibTorch bridge built against PyTorch 2.15.0
(`2.15.0+cpu` on Linux).
The loader selects the bridge automatically when the PyTorch version
(including its build suffix) and C++ ABI match. With a different build,
the portable Helmholtz kernel supplies the derivatives to Python autograd.
The wheel relies on the shared libraries in the user's PyTorch installation.

## Building from source

From the repository root, `python -m pip install .` builds the portable
modules in an isolated environment with a C++17 compiler. The same
build runs for editable installs. If you installed the former experimental
`torch-flash-cubic` package, remove it before installing this version.
Its old modules use the import names reserved for checkout builds.
Wheels install their portable modules in a private namespace, so an
editable install can pick up a newly compiled checkout kernel.

An editable install reads Python edits immediately but can retain the
previous binary after a C++ source or header change. In a clean checkout,
rebuild the portable modules and check the installed kernels with

```bash
pixi reinstall --locked -e test torch-flash
pixi run --locked -e test python -I scripts/check_installed_wheel.py
```

The Helmholtz bridge links against LibTorch and requires a C++20
compiler. The cubic module uses C++17 even when the bridge is enabled.

If you build directly into `src`, those extensions take precedence. Rebuild
them against the active PyTorch installation after changing the native
sources, PyTorch or its ABI.

```bash
pixi run --locked -e benchmarks build-native
```

The [wheel hook](hatch_build.py) uses the [compiler driver](build.py).
When PyTorch is available at build time it also tries to build the
version-matched bridge. This requires no runtime compilation. The
following environment variables affect packaging only.

| Variable | Behavior |
| --- | --- |
| `TORCH_FLASH_BUILD_NATIVE=auto` | Default. A failed compilation allows a tensor-only build. |
| `TORCH_FLASH_BUILD_NATIVE=1` | Fail the build if either portable module cannot compile. |
| `TORCH_FLASH_BUILD_NATIVE=0` | Build a tensor-only wheel. |
| `TORCH_FLASH_REQUIRE_BRIDGE=1` | Require the portable modules and the LibTorch bridge. |

See the [performance guide](../../docs/performance.md) for the benchmark
protocols, storage costs and limits of the comparisons.
