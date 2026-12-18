r"""Call the standalone VLE stability test in a source build of ThermoPack 2.2.3.

The distributed wheels hide the native checkVLEstability symbol. The Linux
commands below change only its export visibility in a scratch checkout of
the upstream commit containing the 2.2.3 manylinux wheel. They require
gfortran, Make, BLAS and LAPACK. Run from the torch-flash repository root.

    set -eu
    python=.pixi/envs/benchmarks/bin/python
    work=$(mktemp -d)
    repo="$work/upstream"
    git clone --filter=blob:none --no-checkout https://github.com/thermotools/thermopack "$repo"
    git -C "$repo" sparse-checkout init --cone
    git -C "$repo" sparse-checkout set src addon/trend_interface
    git -C "$repo" checkout --detach c8f9c11db1986538f395b9925f6f390227022ccb
    sed -i '/^  global:/a\    *checkvlestability*;' "$repo/libthermopack_export.version"
    make -C "$repo" -j1 optim SILENT_RUN=on
    package=$("$python" -c 'import thermopack as t; print(t.__path__[0])')
    cp -R "$package" "$work/thermopack"
    cp "$repo/bin/dynamic/libthermopack_optim_gfortran_Linux.so" "$work/thermopack/libthermopack.so"
    study=scripts/benchmark_multicomponent.py
    PYTHONPATH="$work:$PWD/src" "$python" "$study" --external-stability --grid

Prefix each benchmark command with the same PYTHONPATH to use the scratch
library for both TP flash and stability. Omit the prefix to resume using
the original wheels. The installed Python package and libraries are unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from ctypes import POINTER, c_double, c_int
from importlib.metadata import version
from math import fsum, isfinite

from thermopack.cubic import cubic


class ThermoPackStability:
    """Wrap the native Boolean stability test for one initialized cubic model.

    ThermoPack src/stability.f90, checkVLEstability, stabcalc and stabcalcW
    at revision c8f9c11db1986538f395b9925f6f390227022ccb use up to two Wilson
    starts. The search can stop below a modified tangent-plane distance of
    -0.001. The stability decision uses a separate threshold of -1000 times
    machine epsilon. The routine returns no convergence status or minimum.
    Compare the phase decision only. Use the same model instance to preserve
    component order, interaction parameters and native model selection.

    The gfortran build uses 8-byte reals and default 4-byte integers and
    logicals. ThermoPack's active model is process-wide. Call serially.
    """

    def __init__(self, model: cubic) -> None:
        if version("thermopack") != "2.2.3":
            raise RuntimeError("This benchmark requires the ThermoPack 2.2.3 Python interface")
        self.model = model
        symbol = model.get_export_name("stability", "checkvlestability")
        try:
            self._check = getattr(model.tp, symbol)
        except AttributeError as exc:
            raise RuntimeError("Use the source build described in thermopack_stability.py") from exc
        real, integer = POINTER(c_double), POINTER(c_int)
        self._check.argtypes = [real, real, real, integer, real, integer]
        self._check.restype = None

    def __call__(self, temperature: float, pressure: float, feed: Sequence[float]) -> bool:
        """Test a normalized feed at T in K and P in Pa for stability against VLE."""
        if not (0 < temperature and isfinite(temperature) and 0 < pressure and isfinite(pressure)):
            raise ValueError("Expected positive finite temperature and pressure")
        if len(feed) != self.model.nc or not all(isfinite(x) and x >= 0 for x in feed):
            raise ValueError("Expected one finite, nonnegative mole fraction per component")
        if abs(fsum(feed) - 1.0) > 1e-12:
            raise ValueError("Mole fractions must sum to one")
        vector = c_double * self.model.nc
        stable, phase = c_int(-1), c_int()
        self.model.activate()
        self._check(
            c_double(temperature), c_double(pressure), vector(*feed), stable, vector(), phase
        )
        if stable.value not in (0, 1):
            raise ArithmeticError("Unexpected native stability flag")
        return bool(stable.value)
