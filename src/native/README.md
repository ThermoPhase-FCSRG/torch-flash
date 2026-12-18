# CPU kernels in torch-flash

The Python implementation in [torch_flash](../torch_flash) and the C++17
implementation here are part of one distribution under LGPL-2.1-only.
The source archive includes the compiler driver, wheel hook and kernel
sources. Platform wheels carry the compiled modules. Both formats carry
the [Eigen](EIGEN-LICENSE) and [pybind11](PYBIND11-LICENSE) notices.
The cubic solver uses unmodified Eigen 3.4.1 headers from cmeel-eigen.

## Runtime selection

- For eligible multicomponent cubic models, Eigen handles the reduced
  Hessian, Newton correction and lowest eigenvalue. Python handles model
  selection, diagnostics and implicit derivatives.
- For GERG-2008 and EOS-CG-2021, the Helmholtz kernel reads the live
  coefficient tables. Supported scalar CPU states use double precision.
  The portable module supplies first partials and Hessian actions to
  PyTorch. When a wheel also contains the LibTorch bridge, the loader
  checks the installed PyTorch version and C++ ABI before using it.
- The tensor equations handle differentiable model parameters, CUDA,
  batches, transforms and higher derivatives. The library also uses
  these equations when a compatible binary is unavailable.

## Building from source

From the repository root, `python -m pip install .` builds the portable
modules in an isolated environment with a C++17 compiler. The same
build runs for editable installs. If you installed the former experimental
`torch-flash-cubic` package, remove it before installing this version.
Its old modules use the import names reserved for checkout builds.
Wheels install their portable modules in a private namespace, so an
editable install can pick up a newly compiled checkout kernel.

For development, build both kernels against the PyTorch installation in
the active project environment. Repeat after changing PyTorch or the ABI.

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
