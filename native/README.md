# Optional CPU search for cubic mixtures

This extension supplies the float64 numerical search for eligible mixtures
of at least three components. The torch-flash Python package handles model
selection, diagnostics and implicit derivatives. The binary solver uses
the same Python implementation with or without the extension.

From the repository root, with a C++17 compiler and the project environment
available, build into the checkout.

```bash
pixi run --locked -e benchmarks build-native
pixi run --locked -e default python -c "import _torch_flash_cubic_v1 as m; print(m.__file__)"
```

For an existing installation, build the extension for the same Python
interpreter as torch-flash. This route only requires the build dependencies
listed in `native/pyproject.toml` and a C++17 compiler. The installed
kernel uses NumPy for dense solves and symmetric eigenvalues.

```bash
python -m pip install ./native
python -c "import _torch_flash_cubic_v1 as m; print(m.__file__)"
```

Restart Python after building. The selector caches the choice on the first
eligible call. With `TORCH_FLASH_NUMBA` unset, it loads the extension if
available and otherwise uses NumPy. Set the variable to `0` for the NumPy
implementation or `1` for the legacy Numba implementation with SciPy.
Rebuild after changing the C++ source or switching Python ABIs. The main
torch-flash distribution contains no platform-specific binary.

The native and portable searches enforce the same residual, curvature
and branch checks. Unresolved cases return to the general tensor solver.
See [study 37](../notebooks/performance/37_equilibrium_adjoints.ipynb)
and the [theory guide](../docs/theory/two-phase-flash.md).
