"""Numerical and physical checks of multicomponent scalar PR78 decisions and splits."""

from dataclasses import replace

import numpy as np
import pytest
import torch

import torch_flash as tf
from torch_flash.flash import _multicomponent_cubic as solver
from torch_flash.flash import stability
from torch_flash.flash._scalar_cubic import scalar_equilibrium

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


def _model(names):
    return tf.peng_robinson_1978(tf.component_set(names, device="cpu", dtype=torch.float64))


def _state(temperature, pressure, feed):
    return tf.ChemicalState(
        *(torch.tensor(a, dtype=torch.float64, device="cpu") for a in (temperature, pressure, feed))
    )


def _potentials(model, state, x):
    return x.log() + model.log_fugacity_coefficients(state.temperature, state.pressure, x, "stable")


def test_multicomponent_equilibrium_bank(num_regression):
    rows = []
    for size in (3, 5, 8):
        model = _model(NAMES[:size])
        for temperature, pressure in ((235.0, 1e6), (300.0, 2.8e6), (300.0, 3e6), (300.0, 8e6)):
            state = _state(temperature, pressure, [1.0] * size)
            result = tf.two_phase_flash(model, state, raise_on_failure=True)
            minimum = tf.tangent_plane_stability(model, state)
            assert minimum.converged and result.converged
            assert result.diagnostics["solver"] == "multicomponent-pr78"
            assert tf.is_stable_tp(model, state) == minimum.stable == (result.nphases == 1)
            # The bundled constants and zero interactions put the octane
            # mixture's bubble pressure between 2.8 and 3 MPa at 300 K.
            # For the ternary mixture the same interval brackets the dew pressure.
            expected = {2.8e6: (1, 2, 2), 3e6: (2, 2, 1), 8e6: (1, 1, 1), 1e6: (2, 2, 2)}
            assert result.nphases == expected[pressure][(3, 5, 8).index(size)]
            fractions = result.phase_fractions
            compositions = torch.stack([p.composition for p in result.phases])
            assert bool((fractions > 0).all() and (compositions > 0).all())
            torch.testing.assert_close(
                fractions @ compositions, state.composition, atol=2e-14, rtol=0
            )
            torch.testing.assert_close(
                compositions.sum(1), torch.ones_like(fractions), atol=3e-14, rtol=0
            )
            if result.nphases == 2:
                liquid, vapor = result.phases
                assert 0 < liquid.molar_volume < vapor.molar_volume
                assert vapor.composition[0] - liquid.composition[0] > 0.1
                torch.testing.assert_close(
                    liquid.log_fugacities, vapor.log_fugacities, atol=1e-12, rtol=0
                )
            distance = minimum.minimum_tpd
            trial = minimum.trial_composition

            torch.testing.assert_close(
                _potentials(model, state, trial) - _potentials(model, state, state.composition),
                distance.expand(size),
                atol=1.1e-9,
                rtol=0,
            )
            rows.append(
                [
                    size,
                    temperature,
                    pressure,
                    float(distance),
                    float(trial[0]),
                    float(fractions[0]),
                    float(compositions[0, 0]),
                    float(compositions[-1, -1]),
                ]
            )
    columns = (
        "count",
        "T_K",
        "P_Pa",
        "minimum_tpd",
        "trial_first",
        "fraction_0",
        "liquid_first",
        "last_phase_last",
    )
    num_regression.check(
        dict(zip(columns, np.array(rows).T, strict=True)),
        default_tolerance={"rtol": 1e-10, "atol": 1e-13},
    )


def test_five_component_permutation_and_fixed_split():
    names = NAMES[:5]
    feed = [0.4, 0.2, 0.05, 0.15, 0.2]
    state = _state(270.0, 2e6, feed)
    reverse = _state(270.0, 2e6, feed[::-1])
    with torch.no_grad():
        first = tf.two_phase_flash(_model(names), state)
        other = tf.two_phase_flash(_model(names[::-1]), reverse, check_stability=False)
        first_tpd = tf.tangent_plane_stability(_model(names), state)
        other_tpd = tf.tangent_plane_stability(_model(names[::-1]), reverse)
    assert first.nphases == other.nphases == 2 and first.converged and other.converged
    assert first_tpd.converged and other_tpd.converged
    torch.testing.assert_close(first_tpd.minimum_tpd, other_tpd.minimum_tpd, rtol=0, atol=2e-13)
    torch.testing.assert_close(
        first_tpd.trial_composition, other_tpd.trial_composition.flip(0), rtol=0, atol=2e-10
    )
    torch.testing.assert_close(first.phase_fractions, other.phase_fractions, rtol=0, atol=1e-12)
    for phase, permuted in zip(first.phases, other.phases, strict=True):
        torch.testing.assert_close(
            phase.composition, permuted.composition.flip(0), rtol=0, atol=1e-12
        )


def test_stability_decision_handles_general_solver_and_nonconvergence(
    binary_model, two_phase_state, monkeypatch
):
    result = tf.tangent_plane_stability(binary_model, two_phase_state)
    assert not tf.is_stable_tp(binary_model, two_phase_state)
    # Force the general minimization even when an earlier trial can
    # already establish instability. The result must then be converged.
    monkeypatch.setattr(stability, "scalar_equilibrium", lambda *args: None)
    assert not tf.is_stable_tp(binary_model, two_phase_state)
    monkeypatch.setattr(stability, "_trial_proves_instability", lambda *args: False)
    assert not tf.is_stable_tp(binary_model, two_phase_state)
    monkeypatch.setattr(
        stability, "tangent_plane_stability", lambda *args: replace(result, converged=False)
    )
    with pytest.raises(RuntimeError, match="did not converge"):
        tf.is_stable_tp(binary_model, two_phase_state)


def test_ineligible_and_unresolved_multicomponent_states():
    model = _model(NAMES[:3])
    for feed in ([1.0, 0.0, 1.0], [1.0, 1.0, 1e-16]):
        state = _state(235.0, 1e6, feed)
        assert scalar_equilibrium(model, state, "flash", 1e-8, 100) is None
    state = _state(235.0, 1e6, [1.0, 1.0, 1.0])
    for mode in ("stability", "split"):
        assert scalar_equilibrium(model, state, mode, 1e-10, 1) is None
    dense = _state(235.0, 35e6, [1.0, 1.0, 1.0])
    assert scalar_equilibrium(model, dense, "split", 1e-10, 100) is None


def test_rachford_rice_initialization_and_poles():
    feed = np.array([0.1, 0.3, 0.6])
    k = np.array([2.0, 0.5, 0.25])
    beta, x, y, count = solver._balance(feed, k, 0.999)
    assert beta < 0 and count > 1 and min(x) > 0 and min(y) > 0
    np.testing.assert_allclose((1 - beta) * x + beta * y, feed, rtol=0, atol=1e-15)
    np.testing.assert_allclose([x.sum(), y.sum()], 1.0, rtol=0, atol=2e-14)
    with pytest.raises(ArithmeticError):
        solver._balance(feed, np.ones_like(k), 0.5)


def test_boolean_decision_inside_forward_mode():
    model = _model(NAMES[:3])
    state = _state(235.0, 1e6, [0.3, 0.4, 0.3])

    def vapor_fraction(temperature):
        current = tf.ChemicalState(temperature, state.pressure, state.composition)
        if tf.is_stable_tp(model, current):
            raise AssertionError("Expected a split")
        return tf.two_phase_flash(model, current).phase_fractions[1]

    forward = torch.func.jacfwd(vapor_fraction)(state.temperature)
    reverse = torch.func.jacrev(vapor_fraction)(state.temperature)
    assert forward > 0
    torch.testing.assert_close(forward, reverse, rtol=1e-10, atol=1e-12)


def test_stability_rejects_flat_minimum_and_failed_descent(monkeypatch):
    feed = np.full(3, 1 / 3)
    wilson = np.array([5.0, 1.0, 0.3])
    matrix = np.eye(3)
    pure_b = np.full(3, 0.01)
    mixture = solver._Mixture(matrix, pure_b, np.empty((0, 0)), 1.0, 0.0)
    args = (feed, wilson, mixture, 1e-9, 40, False)

    # Constant chemical potentials give zero TPD everywhere and a singular Hessian.
    monkeypatch.setattr(solver, "_phase", lambda x, *_: (1.0, -np.log(x)))
    monkeypatch.setattr(solver, "_curvature", lambda *_: np.zeros((2, 2)))
    with pytest.raises(ArithmeticError):
        solver._minimum(*args)

    # A discontinuous objective cannot support any step away from a trial.
    initial = feed * wilson
    initial /= initial.sum()

    rejected = []

    def discontinuous(x, *_):
        if np.array_equal(x, feed):
            return 1.0, np.zeros(3)
        if np.array_equal(x, initial):
            return 1.0, np.array([-0.2, 0.0, 0.0])
        rejected.append(x)
        return 1.0, np.full(3, 10.0)

    monkeypatch.setattr(solver, "_phase", discontinuous)
    with pytest.raises(ArithmeticError):
        solver._minimum(*args)
    assert len(rejected) == 20
    assert np.linalg.norm(rejected[-1] - initial) < np.linalg.norm(rejected[0] - initial)


def test_split_rejects_metastable_liquid(monkeypatch):
    k = np.array([2.0, 1.0, 0.5])
    feed = np.full(3, 1 / 3)

    def prescribed(x, mixture, root):
        if root == "liquid":
            return 0.1, np.log(k)
        return 0.9, np.zeros_like(k)

    monkeypatch.setattr(solver, "_phase", prescribed)
    with pytest.raises(ArithmeticError):
        solver._split(
            feed,
            k,
            solver._Mixture(np.eye(3), np.full(3, 0.01), np.empty((0, 0)), 1.0, 0.0),
            1e-9,
            100,
        )
