"""Scalar cubic families, nonconstant interactions and translation sensitivities."""

from dataclasses import fields, replace

import pytest
import torch

import torch_flash as tf
from torch_flash.eos.cubic import PR78
from torch_flash.flash._scalar_cubic import scalar_equilibrium
from torch_flash.initialization import wilson_k_values


def _system(n):
    names = ("methane", "n_butane", "ethane")[:n]
    components = tf.component_set(names, dtype=torch.float64, device="cpu")
    feed = torch.ones(n, dtype=torch.float64)
    state = tf.ChemicalState(feed.new_tensor(270.0), feed.new_tensor(3e6), feed)
    return components, state, 1 - torch.eye(n, dtype=feed.dtype)


@pytest.fixture(scope="module")
def cubic_systems():
    """Share read-only inputs while each test builds its own models and derivative graphs."""
    return {n: _system(n) for n in (2, 3)}


def _check_equilibrium(model, components, state):
    """Compare the scalar split with a Wilson-seeded solve and check TPD stationarity."""
    result = tf.two_phase_flash(model, state, tolerance=1e-12)
    assert result.converged and result.nphases == 2
    assert result.diagnostics["solver"].endswith(model.constants.name.lower())
    reference = tf.two_phase_flash(
        model,
        state,
        check_stability=False,
        tolerance=1e-12,
        initial_k_values=wilson_k_values(components, state.temperature, state.pressure),
    )
    assert reference.converged and reference.nphases == 2
    torch.testing.assert_close(
        result.phase_fractions, reference.phase_fractions, atol=2e-12, rtol=0
    )
    for phase, expected in zip(result.phases, reference.phases, strict=True):
        torch.testing.assert_close(phase.composition, expected.composition, atol=2e-12, rtol=0)
        torch.testing.assert_close(
            phase.log_fugacities, expected.log_fugacities, atol=5e-12, rtol=0
        )
    minimum = tf.tangent_plane_stability(model, state, tolerance=1e-11)
    assert minimum.converged and not minimum.stable and not tf.is_stable_tp(model, state)

    def potentials(x):
        return x.log() + model.log_fugacity_coefficients(
            state.temperature, state.pressure, x, "stable"
        )

    trial = minimum.trial_composition
    difference = potentials(trial) - potentials(state.composition)
    torch.testing.assert_close(difference, minimum.minimum_tpd.expand_as(trial), rtol=0, atol=2e-11)
    torch.testing.assert_close(trial @ difference, minimum.minimum_tpd, rtol=0, atol=2e-13)

    dense = tf.ChemicalState(state.temperature, state.pressure.new_tensor(14e6), state.composition)
    single = tf.two_phase_flash(model, dense)
    assert single.converged and single.nphases == 1
    assert single.diagnostics["solver"] == result.diagnostics["solver"]
    phase, expected = single.phases[0], tf.phase_properties(model, dense)
    for field in fields(phase):
        actual = getattr(phase, field.name)
        if isinstance(actual, torch.Tensor):
            torch.testing.assert_close(
                actual, getattr(expected, field.name), rtol=1e-12, atol=2e-13
            )
    return result, minimum


@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("factory", [tf.peng_robinson_1976, tf.soave_redlich_kwong])
def test_zero_and_nonzero_covolume_jacobians_and_hessians(n, factory, subtests, cubic_systems):
    components, state, pairs = cubic_systems[n]

    def values(parameters):
        t, p, a, b, cross = parameters.unbind()
        model = factory(components, kij_a=a * pairs, kij_b=300 * b * pairs, lij=cross * pairs)
        current = tf.ChemicalState(t * 300, p * 1e6, state.composition)
        result = tf.two_phase_flash(model, current, tolerance=1e-12)
        assert result.nphases == 2 and result.converged and "solver" in result.diagnostics
        minimum = tf.tangent_plane_stability(model, current, tolerance=1e-12)
        assert minimum.converged and not minimum.stable
        return torch.stack(
            (
                result.phase_fractions[1],
                result.phases[0].composition[0],
                minimum.minimum_tpd,
                minimum.trial_composition[0],
            )
        )

    # Exercise both paths of the covolume mixing rule with the same
    # perturbation. The zero-interaction limit must remain differentiable.
    gradient = torch.func.jacrev(values)
    forward = torch.func.jacfwd(values)
    hessian = torch.func.hessian(values)
    direction = pairs.new_tensor([0.17, -0.18, 0.21, 0.05, 0.14])
    h = 1e-5
    for lij in (0.0, 0.012):
        with subtests.test(lij=lij):
            point = pairs.new_tensor([0.9, 3.0, 0.01, 0.004, lij])
            plus, minus = point + h * direction, point - h * direction
            jacobian = gradient(point)
            assert bool((jacobian[:, -1].abs() > 1e-4).all())
            torch.testing.assert_close(jacobian, forward(point), rtol=1e-10, atol=1e-11)
            centered = (values(plus) - values(minus)) / (2 * h)
            torch.testing.assert_close(jacobian @ direction, centered, rtol=1e-7, atol=1e-9)
            hessians = hessian(point)
            torch.testing.assert_close(hessians, hessians.mT, rtol=1e-9, atol=1e-10)
            curvature = (gradient(plus) - gradient(minus)) / (2 * h)
            torch.testing.assert_close(hessians @ direction, curvature, rtol=2e-6, atol=1e-8)


@pytest.mark.parametrize("n", [2, 3])
def test_translation_cancels_in_split_and_tpd_but_changes_properties(n, cubic_systems):
    components, state, pairs = cubic_systems[n]

    def solve(shift):
        model = tf.soave_redlich_kwong(components, volume_translation=shift)
        flash = tf.two_phase_flash(model, state, tolerance=1e-12)
        assert flash.converged and flash.nphases == 2 and "solver" in flash.diagnostics
        return flash, tf.tangent_plane_stability(model, state)

    def volume(shift):
        return solve(shift)[0].phases[0].molar_volume

    zero = pairs.new_zeros(n)
    base, minimum = solve(zero)
    shift = pairs.new_tensor([2e-6, -1e-6, 3e-6][:n])
    moved, other = solve(shift)
    torch.testing.assert_close(minimum.minimum_tpd, other.minimum_tpd, rtol=0, atol=0)
    torch.testing.assert_close(base.phase_fractions, moved.phase_fractions, rtol=0, atol=0)
    x = base.phases[0].composition
    torch.testing.assert_close(
        moved.phases[0].molar_volume, base.phases[0].molar_volume + shift @ x, rtol=1e-12, atol=0
    )
    for transform in (torch.func.jacrev, torch.func.jacfwd):
        torch.testing.assert_close(transform(volume)(zero), x, rtol=1e-12, atol=0)


def test_invalid_alpha_and_mixed_precision_keep_tensor_dispatch(cubic_systems):
    components, state, pairs = cubic_systems[3]
    invalid = tf.cubic_eos(components, replace(PR78, alpha_high=None))
    mixed = tf.peng_robinson_1976(components, kij=pairs.float())
    for model in (invalid, mixed):
        assert scalar_equilibrium(model, state, "flash", 1e-9, 100) is None


def test_implicit_zero_shift_adjoint_and_constant_flash_under_transform(cubic_systems):
    components, state, pairs = cubic_systems[3]
    shift = pairs.new_zeros(3, requires_grad=True)
    translated = tf.peng_robinson_1978(components, volume_translation=shift)
    split = tf.two_phase_flash(translated, state)
    minimum = tf.tangent_plane_stability(translated, state)
    for value in (split.phase_fractions[1], minimum.minimum_tpd):
        (derivative,) = torch.autograd.grad(value, shift)
        torch.testing.assert_close(derivative, torch.zeros_like(shift), rtol=0, atol=0)
    fixed = tf.peng_robinson_1978(components)

    def scaled_beta(weight):
        return weight * tf.two_phase_flash(fixed, state).phase_fractions[1]

    torch.testing.assert_close(
        torch.func.grad(scaled_beta)(pairs.new_tensor(1.0)),
        split.phase_fractions[1],
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("factory", [tf.peng_robinson_1976, tf.soave_redlich_kwong])
def test_trainable_pair_symmetry_and_homogeneous_calorics(factory, cubic_systems):
    components, state, pairs = cubic_systems[3]
    model = factory(components, lij=0.012 * pairs, trainable_lij=True)
    result = tf.two_phase_flash(model, state)
    assert result.nphases == 2 and "solver" in result.diagnostics
    (derivative,) = torch.autograd.grad(result.phase_fractions[1], model.mixing.raw_lij)
    torch.testing.assert_close(derivative, derivative.T, atol=0, rtol=0)
    assert torch.count_nonzero(derivative) == 6
    step = 1e-5

    def fraction(lij):
        return tf.two_phase_flash(
            factory(components, lij=lij), state, tolerance=1e-12
        ).phase_fractions[1]

    centered = (fraction((0.012 + step) * pairs) - fraction((0.012 - step) * pairs)) / (2 * step)
    torch.testing.assert_close(derivative.sum(), centered, rtol=1e-7, atol=1e-9)
    dense = tf.ChemicalState(state.temperature, state.pressure.new_tensor(14e6), state.composition)
    single = tf.two_phase_flash(model, dense)
    assert single.nphases == 1 and "solver" in single.diagnostics
    direct = tf.phase_properties(model, dense)
    for field in ("residual_enthalpy", "residual_entropy", "molar_gibbs_energy", "log_fugacities"):
        torch.testing.assert_close(
            getattr(single.phases[0], field), getattr(direct, field), rtol=1e-12, atol=1e-13
        )


@pytest.mark.parametrize("varying", [False, True])
def test_loaded_covolume_changes_flash_and_its_gradients(varying, cubic_systems):
    components, state, pairs = cubic_systems[3]
    kwargs = dict(kij_a=0.01 * pairs, kij_b=pairs.clone()) if varying else {}
    fitted = tf.peng_robinson_1978(components, lij=0.03 * pairs, **kwargs)
    restored = tf.peng_robinson_1978(components, **kwargs)
    before = tf.two_phase_flash(restored, state)
    restored.load_state_dict(fitted.state_dict())
    expected = tf.two_phase_flash(fitted, state)
    actual = tf.two_phase_flash(restored, state)
    assert not torch.equal(actual.phase_fractions, before.phase_fractions)
    torch.testing.assert_close(actual.phase_fractions, expected.phase_fractions, rtol=0, atol=0)
    for model in (restored, fitted):
        model.mixing.raw_lij.requires_grad_()

    def grad(model):
        beta = tf.two_phase_flash(model, state).phase_fractions[1]
        return torch.autograd.grad(beta, model.mixing.raw_lij)[0]

    torch.testing.assert_close(grad(restored), grad(fitted), atol=0, rtol=0)


def test_cubic_family_regression(num_regression, subtests, cubic_systems):
    rows = []
    for n in (2, 3):
        components, state, pairs = cubic_systems[n]
        for factory in (tf.peng_robinson_1976, tf.soave_redlich_kwong, tf.peng_robinson_1978):
            with subtests.test(components=n, model=factory.__name__):
                model = factory(components, kij_a=0.01 * pairs, kij_b=pairs, lij=0.012 * pairs)
                split, minimum = _check_equilibrium(model, components, state)
                rows.append(
                    torch.stack(
                        (
                            split.phase_fractions[1],
                            split.phases[0].composition[0],
                            split.phases[-1].composition[0],
                            minimum.minimum_tpd,
                            minimum.trial_composition[0],
                        )
                    )
                )
    # A failed row already has its own diagnostic. An incomplete bank
    # cannot be compared with the six-row snapshot.
    assert len(rows) == 6
    names = ("vapor_fraction", "liquid_x1", "vapor_y1", "tpd", "trial_x1")
    num_regression.check(
        dict(zip(names, torch.stack(rows).T.numpy(), strict=True)),
        default_tolerance={"rtol": 1e-10, "atol": 1e-12},
    )


def test_converged_split_can_have_unstable_liquid():
    # This synthetic example uses zero interactions. It tests the mathematical
    # distinction between a stationary split and local stability, not a water fit.
    model = tf.peng_robinson_1978(
        tf.component_set(("methane", "n_butane", "water"), dtype=torch.float64, device="cpu")
    )
    feed = torch.tensor([0.2, 0.4, 0.4], dtype=torch.float64)
    state = tf.ChemicalState(feed.new_tensor(300.0), feed.new_tensor(1.2e6), feed)
    result = tf.two_phase_flash(model, state)
    assert result.converged and result.residual_norm < 1e-12 and result.nphases == 2
    assert not result.stable
    x = result.phases[0].composition

    def potentials(y):
        return y.log() + model.log_fugacity_coefficients(
            state.temperature, state.pressure, y, "stable"
        )

    def distance(w):
        trial = torch.cat((w, (1 - w.sum()).view(1)))
        return trial @ (potentials(trial) - potentials(x))

    assert distance(feed.new_tensor([0.01, 0.01])) < -1.75
    eigenvalue = torch.linalg.eigvalsh(torch.func.hessian(distance)(x[:-1]))[0]
    assert eigenvalue < -6.4
    assert result.diagnostics["minimum_phase_curvature"] == pytest.approx(
        float(eigenvalue), rel=1e-12
    )


def test_custom_fugacity_and_trainable_decision(monkeypatch, cubic_systems):
    components, state, pairs = cubic_systems[3]
    model = tf.peng_robinson_1976(components, kij=0.01 * pairs, trainable=True)
    assert not tf.is_stable_tp(model, state)
    original = model.log_fugacity_coefficients
    calls = []

    def custom(t, p, x, phase):
        calls.append(phase)
        return original(t, p, x, phase)

    monkeypatch.setattr(model, "log_fugacity_coefficients", custom)
    assert scalar_equilibrium(model, state, "flash", 1e-8, 100) is None
    assert not tf.is_stable_tp(model, state) and calls
    before = len(calls)
    tf.phase_properties(model, state, caloric=False)
    assert len(calls) == before + 1


@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize(
    "factory", [tf.predictive_peng_robinson_1978, tf.enhanced_predictive_peng_robinson_1978]
)
def test_predictive_split_and_temperature_sensitivities(n, factory, subtests, cubic_systems):
    components, state, _ = cubic_systems[n]
    with subtests.test(parameters="fixed"):
        _check_equilibrium(factory(components), components, state)
    model = factory(components, trainable=True)

    def observables(t):
        current = tf.ChemicalState(t, state.pressure, state.composition)
        flash = tf.two_phase_flash(model, current, tolerance=1e-12)
        minimum = tf.tangent_plane_stability(model, current, tolerance=1e-12)
        assert minimum.converged and flash.converged and flash.nphases == 2
        return torch.stack((minimum.minimum_tpd, flash.phase_fractions[1]))

    t = state.temperature
    h = 1e-3
    centered = (observables(t + h) - observables(t - h)) / (2 * h)
    torch.testing.assert_close(torch.func.jacrev(observables)(t), centered, rtol=2e-7, atol=1e-10)
    torch.testing.assert_close(torch.func.jacfwd(observables)(t), centered, rtol=2e-7, atol=1e-10)
    values = observables(t)
    for field in values:
        (gradient,) = torch.autograd.grad(field, model.mixing.raw_group_a, retain_graph=True)
        assert bool(torch.isfinite(gradient).all() and gradient.abs().max() > 0)


def test_high_acentric_branch_distinguishes_the_two_peng_robinson_models():
    components = tf.component_set(
        ("methane", "n_butane", "1_octanol"), dtype=torch.float64, device="cpu"
    )
    assert components.acentric_factor[-1] > PR78.alpha_switch
    z = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
    state = tf.ChemicalState(z.new_tensor(320.0), z.new_tensor(2e6), z)
    betas = []
    for factory in (tf.peng_robinson_1976, tf.peng_robinson_1978):
        model = factory(components)
        flash = tf.two_phase_flash(model, state, tolerance=1e-12)
        assert (
            flash.nphases == 2
            and flash.converged
            and flash.stable
            and "solver" in flash.diagnostics
        )
        betas.append(flash.phase_fractions[1])
        for phase in flash.phases:
            direct = model.log_fugacity_coefficients(
                state.temperature, state.pressure, phase.composition, phase.kind
            )
            torch.testing.assert_close(
                phase.log_fugacity_coefficients, direct, rtol=1e-12, atol=1e-12
            )
    assert abs(betas[0] - betas[1]) > 1e-8
