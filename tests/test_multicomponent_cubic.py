"""Multicomponent cubic stability and flash, implicit derivatives and CPU solver parity."""

from __future__ import annotations

import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import torch_flash as tf
from torch_flash import (
    ChemicalState,
    component_set,
    peng_robinson_1978,
    phase_properties,
    soave_redlich_kwong,
    tangent_plane_stability,
    two_phase_flash,
)
from torch_flash.constants import R
from torch_flash.flash import _multicomponent_cubic as solver
from torch_flash.flash import stability
from torch_flash.flash._binary_cubic import coefficients
from torch_flash.flash._multicomponent_cubic import _curvature, _Mixture
from torch_flash.flash._scalar_cubic import scalar_equilibrium
from torch_flash.initialization import wilson_k_values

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


@pytest.fixture
def ternary():
    components = component_set(("methane", "ethane", "n_butane"), dtype=torch.float64, device="cpu")
    # T / (300 K), P / MPa, feed in mol, then three synthetic interactions.
    point = torch.tensor([0.8, 2.0, 1.0, 0.6, 0.4, 0.005, 0.0133, -0.002], dtype=torch.float64)
    return components, point


def _interactions(pairs):
    k12, k13, k23 = pairs.unbind()
    zero = pairs.new_zeros(())
    return torch.stack((zero, k12, k13, k12, zero, k23, k13, k23, zero)).reshape(3, 3)


def _ternary_state(point):
    return ChemicalState(300 * point[0], 1e6 * point[1], point[2:5])


def test_ternary_split_matches_tensor_solve_and_stationary_tpd(ternary):
    components, point = ternary
    model = peng_robinson_1978(components, kij=_interactions(point[5:]))
    state = _ternary_state(point)
    result = two_phase_flash(model, state, check_stability=True)
    assert result.diagnostics["solver"] == "multicomponent-pr78"
    assert result.converged and result.nphases == 2
    assert 0 < result.phase_fractions[1] < 1
    liquid, vapor = result.phases
    assert liquid.molar_volume < vapor.molar_volume
    compositions = torch.stack((liquid.composition, vapor.composition))
    assert bool((compositions > 0).all())
    torch.testing.assert_close(compositions.sum(-1), point.new_ones(2), rtol=0, atol=2e-13)
    torch.testing.assert_close(
        result.phase_fractions @ compositions, state.composition, rtol=0, atol=2e-13
    )
    torch.testing.assert_close(liquid.log_fugacities, vapor.log_fugacities, rtol=0, atol=2e-12)

    # An explicit Wilson initialization requests the general tensor solver.
    reference = two_phase_flash(
        model,
        state,
        check_stability=False,
        tolerance=1e-12,
        initial_k_values=wilson_k_values(components, state.temperature, state.pressure),
    )
    assert reference.converged and reference.nphases == 2
    assert reference.diagnostics.get("solver") != "multicomponent-pr78"
    torch.testing.assert_close(
        result.phase_fractions, reference.phase_fractions, rtol=0, atol=2e-12
    )
    for phase, expected in zip(result.phases, reference.phases, strict=True):
        torch.testing.assert_close(phase.composition, expected.composition, rtol=0, atol=2e-12)

    minimum = tangent_plane_stability(model, state)
    assert minimum.converged and not minimum.stable and minimum.minimum_tpd < -0.5
    reference_tpd = tangent_plane_stability(
        model, state, initial_compositions=(point.new_tensor([0.9, 0.09, 0.01]),), tolerance=1e-12
    )
    assert reference_tpd.converged and not reference_tpd.stable
    torch.testing.assert_close(minimum.minimum_tpd, reference_tpd.minimum_tpd, rtol=0, atol=2e-12)
    torch.testing.assert_close(
        minimum.trial_composition, reference_tpd.trial_composition, rtol=0, atol=2e-11
    )

    def potentials(fractions):
        return fractions.log() + model.log_fugacity_coefficients(
            state.temperature, state.pressure, fractions, "stable"
        )

    # At an interior minimum all reduced chemical-potential differences
    # equal the normalized tangent-plane distance.
    trial = minimum.trial_composition
    assert bool((trial > 0).all())
    torch.testing.assert_close(trial.sum(), point.new_ones(()), rtol=0, atol=2e-13)
    torch.testing.assert_close(
        potentials(trial) - potentials(state.composition),
        minimum.minimum_tpd.expand_as(trial),
        rtol=0,
        atol=2e-9,
    )


def _observables(model, point, calculation, *, tight=False):
    state = _ternary_state(point)
    options = {"tolerance": 1e-12} if tight else {}
    if calculation == "tpd":
        result = tangent_plane_stability(model, state, **options)
        assert result.converged and not result.stable and result.trial_composition[0] > 0.8
        return torch.cat((result.minimum_tpd[None], result.trial_composition))
    split = two_phase_flash(model, state, check_stability=True, **options)
    if not tight:
        assert split.diagnostics["solver"] == "multicomponent-pr78"
    assert split.converged and split.nphases == 2 and 0 < split.phase_fractions[1] < 1
    liquid, vapor = split.phases
    assert liquid.composition[0] < vapor.composition[0]
    return torch.cat(
        (
            split.phase_fractions[1:],
            liquid.composition,
            vapor.composition,
            1e3 * vapor.molar_volume[None],
            liquid.log_fugacity_coefficients,
        )
    )


@pytest.mark.parametrize("calculation", ["flash", "tpd"])
def test_ternary_state_and_interaction_derivatives(ternary, calculation):
    components, point = ternary

    def values(current, *, tight=False):
        model = peng_robinson_1978(components, kij=_interactions(current[5:]))
        return _observables(model, current, calculation, tight=tight)

    jacobian = torch.func.jacrev(values)(point)
    torch.testing.assert_close(jacobian, torch.func.jacfwd(values)(point), rtol=1e-10, atol=1e-11)
    # Scaling the entire feed leaves intensive observables and beta unchanged.
    radial = jacobian[:, 2:5] @ point[2:5]
    torch.testing.assert_close(radial, torch.zeros_like(radial), rtol=0, atol=1e-11)
    step = 1e-5
    centered = torch.stack(
        [
            (values(point + delta, tight=True) - values(point - delta, tight=True)) / (2 * step)
            for delta in step * torch.eye(point.numel(), dtype=point.dtype)
        ],
        dim=1,
    )
    torch.testing.assert_close(jacobian, centered, rtol=2e-6, atol=1e-8)

    def objective(current):
        # Vapor fraction for the split, minimum distance for the stability test.
        return values(current)[0]

    hessian = torch.func.hessian(objective)(point)
    torch.testing.assert_close(hessian, hessian.T, rtol=1e-9, atol=1e-10)
    direction = point.new_tensor([0.2, -0.4, 0.1, -0.3, 0.5, 0.1, -0.2, 0.3])
    gradient = torch.func.grad(objective)
    product = (gradient(point + step * direction) - gradient(point - step * direction)) / (2 * step)
    torch.testing.assert_close(hessian @ direction, product, rtol=2e-6, atol=1e-8)

    # Each trainable raw entry contributes half of the symmetric pair.
    model = peng_robinson_1978(components, kij=_interactions(point[5:]), trainable=True)
    loss = _observables(model, point, calculation)[0]
    parameter = model.mixing.raw_kij
    derivative = torch.autograd.grad(loss, parameter, create_graph=True)[0]
    torch.testing.assert_close(
        derivative, _interactions(jacobian[0, 5:]) / 2, rtol=1e-10, atol=1e-11
    )
    curvature = torch.autograd.grad((derivative * _interactions(direction[5:])).sum(), parameter)[0]
    expected = _interactions(hessian[5:, 5:] @ direction[5:]) / 2
    torch.testing.assert_close(curvature, expected, rtol=1e-9, atol=1e-10)


def test_stable_ternary_feed_and_gibbs_derivatives(ternary):
    components, point = ternary
    model = peng_robinson_1978(components, kij=_interactions(point[5:]))
    temperature = point.new_tensor(240.0, requires_grad=True)
    pressure = point.new_tensor(14e6, requires_grad=True)
    state = ChemicalState(temperature, pressure, point[2:5])
    result = two_phase_flash(model, state, check_stability=True)
    assert result.diagnostics["solver"] == "multicomponent-pr78"
    assert result.converged and result.nphases == 1
    phase = result.phases[0]
    torch.testing.assert_close(phase.composition, state.composition, rtol=0, atol=2e-13)
    minimum = tangent_plane_stability(model, state)
    assert minimum.converged and minimum.stable
    torch.testing.assert_close(minimum.minimum_tpd, point.new_zeros(()), rtol=0, atol=1e-12)
    torch.testing.assert_close(minimum.trial_composition, state.composition, rtol=0, atol=1e-10)
    gibbs = phase.molar_gibbs_energy
    dg_dt, dg_dp = torch.autograd.grad(gibbs, (temperature, pressure))
    torch.testing.assert_close(dg_dp, phase.molar_volume, rtol=1e-12, atol=0)
    torch.testing.assert_close(
        gibbs - temperature * dg_dt, phase.residual_enthalpy, rtol=1e-12, atol=0
    )


@pytest.mark.parametrize(
    ("names", "fractions"),
    [
        (("methane", "ethane", "n_butane"), (0.75, 0.18, 0.07)),
        (("methane", "ethane", "n_butane", "propane"), (0.08, 0.32, 0.46, 0.14)),
    ],
)
def test_tpd_curvature_away_from_stationarity(names, fractions, subtests):
    x = torch.tensor(fractions, dtype=torch.float64)
    temperature, pressure = x.new_tensor(240.0), x.new_tensor(2e6)
    components = component_set(names, dtype=x.dtype, device="cpu")
    index = torch.arange(x.numel(), dtype=x.dtype)
    pairs = (index[:, None] - index).abs()
    kij = 0.005 * pairs
    for factory, interaction in (
        (peng_robinson_1978, 0.0),
        (peng_robinson_1978, 0.012),
        (soave_redlich_kwong, 0.012),
    ):
        with subtests.test(model=factory.__name__, lij=interaction):
            lij = interaction * pairs if interaction else None
            model = factory(components, kij=kij, lij=lij)
            _check_tpd_curvature(model, temperature, pressure, x, has_interaction=lij is not None)


def _check_tpd_curvature(model, temperature, pressure, x, *, has_interaction):
    attraction, covolume = model.pure_parameters(temperature)
    matrix = model.mixing.cross_a(attraction) * pressure / (R * temperature) ** 2
    pure_b = covolume * pressure / (R * temperature)
    z = model.select_z(temperature, pressure, x, "stable")
    excess = (
        -0.5 * (pure_b[:, None] + pure_b[None, :]) * model.mixing.lij
        if has_interaction
        else matrix.new_empty(0, 0)
    )
    actual = torch.from_numpy(
        _curvature(
            x.numpy(),
            float(z),
            _Mixture(
                matrix.numpy(),
                pure_b.numpy(),
                excess.numpy(),
                model.constants.delta1,
                model.constants.delta2,
            ),
        )
    )

    def potentials(composition):
        return composition.log() + model.log_fugacity_coefficients(
            temperature, pressure, composition, "stable"
        )

    reference = potentials(torch.full_like(x, 1 / x.numel()))

    def tpd(independent):
        trial = torch.cat((independent, (1 - independent.sum()).view(1)))
        return trial @ (potentials(trial) - reference)

    assert torch.func.grad(tpd)(x[:-1]).abs().max() > 0.1
    torch.testing.assert_close(actual, actual.T, rtol=0, atol=1e-13)
    torch.testing.assert_close(actual, torch.func.hessian(tpd)(x[:-1]), rtol=1e-13, atol=1e-13)


def test_stable_ternary_property_hessians_match_direct_eos(ternary):
    components, point = ternary
    point[1] = 14.0

    def properties(current, *, direct=False):
        state = _ternary_state(current)
        model = peng_robinson_1978(components, kij=_interactions(current[5:]))
        if direct:
            phase = phase_properties(model, state, "stable")
        else:
            result = two_phase_flash(model, state, check_stability=True)
            assert result.diagnostics["solver"] == "multicomponent-pr78"
            assert result.converged and result.nphases == 1
            phase = result.phases[0]
        return torch.cat(
            (
                phase.composition,
                phase.log_fugacity_coefficients,
                phase.log_fugacities,
                1e-6 * phase.fugacities,
                1e-3 * phase.chemical_potentials,
                1e3 * phase.molar_volume[None],
                1e-3 * phase.residual_enthalpy[None],
                phase.residual_entropy[None],
            )
        )

    actual = torch.func.hessian(properties)(point)
    expected = torch.func.hessian(lambda current: properties(current, direct=True))(point)
    torch.testing.assert_close(actual, actual.mT, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)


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


@pytest.mark.parametrize("n", [3, 5, 8])
def test_search_consistency(selected, n, subtests):
    components = tf.component_set(NAMES[:n], dtype=torch.float64, device="cpu")
    search = selected()
    feed = np.full(n, 1.0 / n)
    pairs = np.eye(n, k=1)
    kij = 0.01 * pairs
    lij = 0.015 * pairs
    for factory in (tf.peng_robinson_1976, tf.peng_robinson_1978, tf.soave_redlich_kwong):
        with subtests.test(model=factory.__name__):
            model = factory(components)
            _check_search(search, model, feed, kij, lij)


def _check_search(search, model, feed, kij, lij):
    n = feed.size
    constants = coefficients(model.constants)
    inputs = tuple(
        x.numpy()
        for x in (model.critical_temperature, model.critical_pressure, model.acentric_factor)
    )
    for temperature, pressure, mode in (
        (235.0, 1e6, "flash"),
        (235.0, 1e6, "stability"),
        (235.0, 1e6, "decision"),
        (300.0, 8e6, "flash"),
        (300.0, 8e6, "decision"),
        (235.0, 1e6, "split"),
    ):
        args = (
            temperature,
            pressure,
            feed,
            *inputs,
            kij,
            lij if mode == "split" else np.empty((0, 0)),
            mode,
            1e-10,
            100,
            constants,
        )
        expected = solver._solve(*args)
        # Without a native kernel this checks reproducibility of the portable solver.
        result = search(*args)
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


def test_unresolved_search_rejects_incomplete_results(selected, subtests):
    components = tf.component_set(NAMES[:3], dtype=torch.float64, device="cpu")
    model = tf.peng_robinson_1978(components)
    pure = tuple(
        x.numpy()
        for x in (model.critical_temperature, model.critical_pressure, model.acentric_factor)
    )
    feed = np.full(3, 1 / 3)
    kij, lij = np.zeros((3, 3)), np.empty((0, 0))
    constants = coefficients(model.constants)
    for search in {selected(), solver._solve}:
        for mode, limit, pressure in (
            ("split", 1, 1e6),
            ("stability", 1, 1e6),
            ("split", 100, 35e6),
            ("flash", 0, 1e6),
        ):
            with (
                subtests.test(
                    solver=search.__module__, mode=mode, iterations=limit, pressure=pressure
                ),
                pytest.raises((ValueError, ArithmeticError)),
            ):
                search(235.0, pressure, feed, *pure, kij, lij, mode, 1e-10, limit, constants)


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
    search = selected()
    rows, split, steps, phases, curvature = search(*args)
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
