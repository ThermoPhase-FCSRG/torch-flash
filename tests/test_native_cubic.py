"""Exercise the portable search and compare installed scalar CPU kernels."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import torch_flash as tf
from torch_flash.flash import _multicomponent_cubic as solver
from torch_flash.flash._binary_cubic import coefficients

NAMES = (
    "methane",
    "ethane",
    "propane",
    "n_butane",
    "n_pentane",
    "n_hexane",
    "n_heptane",
    "n_octane",
)


@pytest.fixture
def selected(monkeypatch):
    monkeypatch.delenv("TORCH_FLASH_NUMBA", raising=False)
    solver.numerical_solver.cache_clear()
    yield solver.numerical_solver
    solver.numerical_solver.cache_clear()


def test_optional_extension_and_explicit_numpy(selected, monkeypatch):
    native = SimpleNamespace(solve=object())
    monkeypatch.setitem(sys.modules, "_torch_flash_cubic_v1", native)
    assert selected() is native.solve
    selected.cache_clear()
    monkeypatch.setenv("TORCH_FLASH_NUMBA", "0")
    assert selected() is solver._solve
    selected.cache_clear()
    monkeypatch.delenv("TORCH_FLASH_NUMBA")
    monkeypatch.setitem(sys.modules, "_torch_flash_cubic_v1", None)
    packaged = "_torch_flash_portable_v1._torch_flash_cubic_v1"
    monkeypatch.setitem(sys.modules, packaged, native)
    assert selected() is native.solve
    selected.cache_clear()
    monkeypatch.setitem(sys.modules, packaged, None)
    assert selected() is solver._solve


@pytest.mark.parametrize(
    "factory", [tf.peng_robinson_1976, tf.peng_robinson_1978, tf.soave_redlich_kwong]
)
@pytest.mark.parametrize("n", [3, 5, 8])
def test_search_consistency(selected, factory, n):
    components = tf.component_set(NAMES[:n], dtype=torch.float64, device="cpu")
    model = factory(components)
    constants = coefficients(model.constants)
    feed = np.full(n, 1.0 / n)
    inputs = tuple(
        x.numpy()
        for x in (model.critical_temperature, model.critical_pressure, model.acentric_factor)
    )
    pairs = np.eye(n, k=1)
    for temperature, pressure, mode in (
        (235.0, 1e6, "flash"),
        (235.0, 1e6, "stability"),
        (235.0, 1e6, "decision"),
        (300.0, 8e6, "flash"),
        (300.0, 8e6, "decision"),
        (235.0, 1e6, "split"),
    ):
        lij = 0.015 * pairs if mode == "split" else np.empty((0, 0))
        args = (
            temperature,
            pressure,
            feed,
            *inputs,
            0.01 * pairs,
            lij,
            mode,
            1e-10,
            100,
            constants,
        )
        expected = solver._solve(*args)
        result = selected()(*args)
        rows, split, iteration, _, curvature = result
        assert 1 <= iteration <= 100 and split == expected[1]
        if mode == "decision":
            assert bool(rows[0, 0] < -1e-8) == bool(expected[0][0, 0] < -1e-8) == (pressure == 1e6)
            continue
        np.testing.assert_allclose(rows, expected[0], atol=2e-11, rtol=2e-10)
        if split:
            assert curvature > 0
            np.testing.assert_allclose(curvature, expected[4], rtol=1e-9, atol=1e-11)
            np.testing.assert_allclose(rows[:, -1] @ rows[:, :n], feed, rtol=0, atol=2e-14)
            potentials = np.log(rows[:, :n]) + rows[:, n : 2 * n]
            np.testing.assert_allclose(potentials[0], potentials[1], rtol=0, atol=1.1e-12)
        else:
            np.testing.assert_allclose(rows[:, :n].sum(axis=1), 1.0, rtol=0, atol=2e-14)


def test_explicit_numba_requires_dependencies(selected, monkeypatch):
    monkeypatch.setenv("TORCH_FLASH_NUMBA", "1")
    monkeypatch.setitem(sys.modules, "numba", None)
    with pytest.raises(ImportError, match="Numba and SciPy"):
        selected()


@pytest.mark.parametrize(
    "mode,limit,p",
    [("split", 1, 1e6), ("stability", 1, 1e6), ("split", 100, 35e6), ("flash", 0, 1e6)],
)
def test_unresolved_search_rejects_incomplete_results(selected, mode, limit, p):
    components = tf.component_set(NAMES[:3], dtype=torch.float64, device="cpu")
    model = tf.peng_robinson_1978(components)
    pure = tuple(
        x.numpy()
        for x in (model.critical_temperature, model.critical_pressure, model.acentric_factor)
    )
    for search in {selected(), solver._solve}:
        with pytest.raises((ValueError, ArithmeticError)):
            search(
                235.0,
                p,
                np.full(3, 1 / 3),
                *pure,
                np.zeros((3, 3)),
                np.empty((0, 0)),
                mode,
                1e-10,
                limit,
                coefficients(model.constants),
            )


def test_trace_species_curvature(selected, monkeypatch, num_regression):
    """Retain the reference curvature when trace species spread the spectrum."""
    model = tf.soave_redlich_kwong(tf.component_set(NAMES, dtype=torch.float64, device="cpu"))
    n = len(NAMES)
    inputs = tuple(
        value.numpy()
        for value in (model.critical_temperature, model.critical_pressure, model.acentric_factor)
    )
    feed = np.full(n, 1 / n)
    args = (
        200.0,
        3e5,
        feed,
        *inputs,
        0.01 * np.eye(n, k=1),
        np.empty((0, 0)),
        "flash",
        1e-10,
        100,
        coefficients(model.constants),
    )
    reference = np.linalg.eigvalsh
    spectra = []

    def record_spectrum(hessian):
        values = reference(hessian)
        spectra.append(values)
        return values

    monkeypatch.setattr(np.linalg, "eigvalsh", record_spectrum)
    expected = solver._solve(*args)
    rows, split, steps, phases, curvature = selected()(*args)
    assert split and (steps, phases) == expected[2:4]
    assert any(values[-1] > 1e6 * values[0] > 0 for values in spectra)
    np.testing.assert_allclose(rows, expected[0], atol=2e-11, rtol=2e-10)
    np.testing.assert_allclose(curvature, expected[4], rtol=1e-9, atol=1e-11)
    # Independent 50-decimal eigensolve on the vapor Hessian at this feed.
    np.testing.assert_allclose(curvature, 5.69396732501, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(rows[:, -1] @ rows[:, :n], feed, rtol=0, atol=2e-14)
    potentials = np.log(rows[:, :n]) + rows[:, n : 2 * n]
    np.testing.assert_allclose(potentials[0], potentials[1], rtol=0, atol=1.1e-12)
    num_regression.check(
        dict(
            liquid=expected[0][0, :n], vapor=expected[0][1, :n], curvature=np.full(n, expected[4])
        ),
        default_tolerance={"rtol": 1e-9, "atol": 1e-13},
    )
