"""Verify scalar stability and TP flash for the multifluid solver and its derivatives."""

import pytest
import torch

import torch_flash.flash.two_phase as two_phase
from torch_flash import (
    ChemicalState,
    is_stable_tp,
    phase_properties,
    tangent_plane_stability,
    two_phase_flash,
)
from torch_flash.eos import _helmholtz_cpu, eoscg2021, gerg2008, gerg2008_hydrogen_2021
from torch_flash.exceptions import ConvergenceError
from torch_flash.flash import _multifluid
from torch_flash.initialization import wilson_k_values

DTYPE = torch.float64

_CASES = (
    (("carbon_dioxide", "hydrogen"), [260.0 / 300, 4.0, 0.94, 0.06]),
    (("nitrogen", "carbon_dioxide"), [285.0 / 300, 6.0, 0.07, 0.93]),
)


def _state(point):
    return ChemicalState(300 * point[0], 1e6 * point[1], point[2:])


def test_binary_minimum_and_nontrivial_stationarity_derivatives():
    model = gerg2008(("nitrogen", "carbon_dioxide"))
    # Keep the original pressure scan and its stationary-point regression.
    model.density_root_policy = "homogeneous-gibbs"
    q = torch.tensor([285.0, 6.0, 0.07, 0.93], dtype=DTYPE)

    def solve(point):
        state = ChemicalState(point[0], 1.0e6 * point[1], point[2:])
        result = tangent_plane_stability(model, state)
        assert result.converged and not result.stable
        return torch.stack((result.minimum_tpd, result.trial_composition[0]))

    expected = q.new_tensor([-0.035583085711532646, 0.015554029583364262])
    torch.testing.assert_close(solve(q), expected, rtol=2e-10, atol=1e-13)
    reverse = torch.func.jacrev(solve)(q)
    torch.testing.assert_close(torch.func.jacfwd(solve)(q), reverse, rtol=1e-10, atol=1e-12)
    shift = q.new_tensor([1.0, 0.2, 0.01, -0.01])
    step = 2e-4
    fd = (solve(q + step * shift) - solve(q - step * shift)) / (2 * step)
    torch.testing.assert_close(reverse @ shift, fd, rtol=3e-7, atol=2e-10)


def test_binary_minimum_safeguards(monkeypatch):
    model = eoscg2021(("methane", "carbon_dioxide"))
    q = torch.tensor([320.0, 4.0e6, 0.3, 0.7], dtype=DTYPE)

    def state(x):
        return ChemicalState(q[0], q[1], x)

    assert _multifluid.binary_model(model, state(q[2:].float())) is None
    assert _multifluid.binary_model(model, state(q.new_tensor([1.0, 0.0]))) is None
    result = tangent_plane_stability(model, state(q[2:]))
    assert result.converged and result.stable
    torch.testing.assert_close(result.trial_composition, q[2:], rtol=1e-13, atol=0)
    assert abs(result.minimum_tpd) < 1e-13

    feed = q[2:].clone().requires_grad_()

    def minimize():
        return _multifluid.binary_stability(model, state(feed), (feed,), 1e-9, 40)

    def failed(*args):
        raise ConvergenceError("no homogeneous root")

    monkeypatch.setattr(_multifluid, "minimize_tpd", failed)
    assert minimize() is None
    monkeypatch.setattr(_multifluid, "minimize_tpd", lambda *a: None)
    assert minimize() is None
    monkeypatch.setattr(_multifluid, "minimize_tpd", lambda *a: (0.0, 0.95, 1))
    monkeypatch.setattr(
        model, "log_fugacity_coefficients", lambda t, p, x, phase: torch.zeros_like(x)
    )
    for curvature, gradient in ((-1.0, 0.0), (1.0, 2.0), (0.1, 0.0)):
        monkeypatch.setattr(
            torch.func,
            "grad_and_value",
            lambda f, c=curvature, g=gradient: lambda x: (x.new_tensor(c), x.new_tensor(g)),
        )
        assert minimize() is None


def _values(result):
    liquid, vapor = result.phases
    return torch.stack(
        (
            result.phase_fractions[1],
            liquid.composition[0],
            vapor.composition[0],
            liquid.compressibility_factor,
            vapor.compressibility_factor,
        )
    )


def _check_binary_split(model, state):
    result = two_phase_flash(model, state, tolerance=1e-12)
    assert result.diagnostics["solver"] == "binary-multifluid"
    assert result.converged and result.nphases == 2
    liquid, vapor = result.phases
    assert 0 < result.phase_fractions[1] < 1 and liquid.molar_volume < vapor.molar_volume
    torch.testing.assert_close(liquid.log_fugacities, vapor.log_fugacities, atol=1e-12, rtol=0)
    phases = torch.stack((liquid.composition, vapor.composition))
    torch.testing.assert_close(
        result.phase_fractions @ phases, state.composition, rtol=0, atol=3e-15
    )

    wilson = wilson_k_values(model, state.temperature, state.pressure)
    reference = two_phase_flash(
        model, state, initial_k_values=wilson, check_stability=False, tolerance=1e-12
    )
    assert reference.converged and "solver" not in reference.diagnostics
    torch.testing.assert_close(_values(result), _values(reference), rtol=0, atol=2e-12)
    return result, reference


def test_binary_helmholtz_splits_match_tensor_bank(num_regression):
    # Keep all six reference splits under the original homogeneous policy.
    bank = []
    for factory in (gerg2008, gerg2008_hydrogen_2021, eoscg2021):
        for names, coordinates in _CASES:
            model = factory(names)
            model.density_root_policy = "homogeneous-gibbs"
            state = _state(torch.tensor(coordinates, dtype=DTYPE))
            _, reference = _check_binary_split(model, state)
            bank.append(_values(reference))
    fields = ("beta", "x1", "y1", "liquid_z", "vapor_z")
    num_regression.check(
        dict(zip(fields, torch.stack(bank).mT.numpy(), strict=True)),
        default_tolerance={"rtol": 1e-10, "atol": 0},
    )


@pytest.mark.parametrize(("factory", "case"), [(gerg2008, 0), (eoscg2021, 1)])
def test_binary_helmholtz_implicit_derivatives(factory, case):
    names, coordinates = _CASES[case]
    model = factory(names)
    point = torch.tensor(coordinates, dtype=DTYPE)

    def split(current):
        result = two_phase_flash(model, _state(current), check_stability=False, tolerance=1e-12)
        assert result.diagnostics["solver"] == "binary-multifluid"
        return _values(result)

    jacobian = torch.func.jacrev(split)(point)
    torch.testing.assert_close(jacobian, torch.func.jacfwd(split)(point), rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(jacobian[1:, 2:], point.new_zeros((4, 2)), rtol=0, atol=1e-13)
    direction = point.new_tensor([0.03, 0.15, 0.1, -0.02])
    step = 1e-5
    plus, minus = point + step * direction, point - step * direction
    centered = (split(plus) - split(minus)) / (2 * step)
    torch.testing.assert_close(jacobian @ direction, centered, rtol=2e-6, atol=2e-9)

    def beta(current):
        return split(current)[0]

    hessian = torch.func.hessian(beta)(point)
    torch.testing.assert_close(hessian, hessian.T, rtol=1e-10, atol=1e-11)
    gradient = torch.func.grad(beta)
    numerical = (gradient(plus) - gradient(minus)) / (2 * step)
    torch.testing.assert_close(hessian @ direction, numerical, rtol=2e-6, atol=1e-8)


def test_binary_helmholtz_rejects_nonphysical_and_unresolved_splits(monkeypatch):
    names, coordinates = _CASES[0]
    state = _state(torch.tensor(coordinates, dtype=DTYPE))
    model = gerg2008(names)
    k = wilson_k_values(model, state.temperature, state.pressure)
    assert two_phase._multifluid_split(model, state, torch.ones_like(k), 1e-8) is None
    for ends in ((0.5, 0.5, 1), (0.1, 0.2, 1), (0.99, 0.70, 1)):
        monkeypatch.setattr(two_phase, "binary_split", lambda *args, result=ends: result)
        assert two_phase._multifluid_split(model, state, k, 1e-8) is None
    # Exercise the Python binary search even with the native kernel installed.
    monkeypatch.setattr(two_phase, "multicomponent_equilibrium", lambda *args: None)
    fallback = two_phase_flash(model, state, check_stability=False)
    assert fallback.converged and fallback.nphases == 2 and "solver" not in fallback.diagnostics


def test_binary_helmholtz_trainable_departure_sensitivity():
    names, coordinates = _CASES[1]
    model = gerg2008(names, trainable=True)
    state = _state(torch.tensor(coordinates, dtype=DTYPE))

    def fraction():
        result = two_phase_flash(model, state, check_stability=False, tolerance=1e-12)
        assert result.converged and result.diagnostics["solver"] == "binary-multifluid"
        return result.phase_fractions[1]

    scale = model.departure_scale
    (gradient,) = torch.autograd.grad(fraction(), scale)
    assert gradient[0, 1].abs() > 1e-2
    step = 1e-5
    with torch.no_grad():
        scale[0, 1] += step
        plus = fraction()
        scale[0, 1] -= 2 * step
        minus = fraction()
    torch.testing.assert_close(gradient[0, 1], (plus - minus) / (2 * step), rtol=2e-6, atol=1e-8)


_NATIVE_MULTIFLUID = pytest.mark.skipif(
    not hasattr(_helmholtz_cpu.Kernel, "equilibrium"),
    reason="Requires the native multicomponent Helmholtz solver",
)


@pytest.fixture(params=(gerg2008, eoscg2021), ids=("gerg", "eoscg"))
def multifluid_factory(request):
    return request.param


@pytest.fixture
def ternary(multifluid_factory):
    model = multifluid_factory(("carbon_dioxide", "nitrogen", "methane"))
    point = torch.tensor([295.0, 7.0, 0.95, 0.01, 0.04], dtype=DTYPE)
    return model, point


def _tp(point):
    return ChemicalState(point[0], point[1] * 1e6, point[2:])


def _verify_minimum(model, state, minimum, feed_root="stable", trial_root="stable"):
    def potential(x, root):
        return x.log() + model.log_fugacity_coefficients(state.temperature, state.pressure, x, root)

    trial = minimum.trial_composition
    assert minimum.converged and (trial > 0).all()
    torch.testing.assert_close(trial.sum(), trial.new_tensor(1.0), rtol=0, atol=3e-16)
    # Michelsen (1982), Part I, Eqs. (11)-(12). Stationarity in composition
    # space is stronger than a small gradient in nearly saturated logits.
    difference = potential(trial, trial_root) - potential(state.composition, feed_root)
    torch.testing.assert_close(difference, minimum.minimum_tpd.expand_as(trial), rtol=0, atol=1e-9)


def _check_general_minimum(model, state, minimum, start):
    # The explicit start bypasses the native TPD iteration. Both searches
    # must use the same feed and trial roots for the chemical potentials.
    reference = tangent_plane_stability(
        model, state, initial_compositions=(state.composition.new_tensor(start),), tolerance=1e-12
    )
    assert not reference.stable
    _verify_minimum(model, state, reference)
    torch.testing.assert_close(reference.minimum_tpd, minimum.minimum_tpd, rtol=0, atol=2e-12)
    torch.testing.assert_close(
        reference.trial_composition, minimum.trial_composition, rtol=0, atol=2e-12
    )


@_NATIVE_MULTIFLUID
def test_binary_multifluid_outer_branches(num_regression, subtests):
    bank = []
    for factory in (gerg2008, gerg2008_hydrogen_2021, eoscg2021):
        for names, coordinates in _CASES:
            with subtests.test(model=factory.__name__, components=names):
                model = factory(names)
                state = _state(torch.tensor(coordinates, dtype=DTYPE))
                split, reference = _check_binary_split(model, state)
                assert reference.stable and reference.residual_norm <= 1e-12
                assert reference.diagnostics["density_root_policy"] == "outer-branches"
                assert split.stable and split.diagnostics["density_root_policy"] == "outer-branches"
                assert split.diagnostics["minimum_phase_curvature"] > 1e-10
                t, p = state.temperature, state.pressure
                for phase in split.phases:
                    x = phase.composition
                    volume = model.molar_volume(t, p, x, "stable")
                    torch.testing.assert_close(volume, phase.molar_volume, rtol=2e-12, atol=0)
                    torch.testing.assert_close(model.pressure(t, volume, x), p, rtol=2e-12, atol=0)

                # StabilityResult has no solver identifier. Call the native
                # search directly so a fallback is visible as a missing result.
                minimum = _multifluid.multicomponent_equilibrium(
                    model, state, "stability", 1e-9, 40
                )
                assert minimum is not None and not minimum.stable and not is_stable_tp(model, state)
                _verify_minimum(model, state, minimum)
                # CO2/H2 has a dense feed and dilute trial. N2/CO2 reverses them.
                dense = names[0] == "carbon_dioxide"
                start = [0.25, 0.75] if dense else [0.016, 0.984]
                _check_general_minimum(model, state, minimum, start)
                feed = model.molar_volume(t, p, state.composition)
                expected = model.molar_volume(
                    t, p, state.composition, "liquid" if dense else "vapor"
                )
                torch.testing.assert_close(feed, expected, rtol=2e-12, atol=0)
                stability = torch.stack(
                    (feed.reciprocal(), minimum.minimum_tpd, minimum.trial_composition[0])
                )
                bank.append(torch.cat((_values(split), stability)))
    keys = ("beta", "x1", "y1", "liquid_z", "vapor_z", "feed_density", "tpd", "trial1")
    num_regression.check(
        dict(zip(keys, torch.stack(bank).mT.numpy(), strict=True)),
        default_tolerance={"rtol": 1e-10, "atol": 0},
    )


@_NATIVE_MULTIFLUID
@pytest.mark.parametrize("operation", ("flash", "stability"))
def test_binary_multifluid_third_derivatives(multifluid_factory, operation, monkeypatch):
    model = multifluid_factory(("carbon_dioxide", "hydrogen"))
    point = torch.tensor([260.0, 4.0, 0.94, 0.06], dtype=DTYPE)
    direction = point.new_tensor([1.0, 0.2, 0.01, -0.01])

    def derivative(offset, order, *, general=False):
        u = point.new_tensor(offset, requires_grad=True)
        state = _tp(point + u * direction)
        if operation == "flash":
            start = wilson_k_values(model, point[0], point[1] * 1e6) if general else None
            split = two_phase_flash(
                model, state, initial_k_values=start, check_stability=False, tolerance=1e-12
            )
            assert split.converged and split.stable and split.nphases == 2
            assert ("solver" not in split.diagnostics) == general
            value = split.phase_fractions[1]
        else:
            starts = (point.new_tensor([0.25, 0.75]),) if general else None
            minimum = tangent_plane_stability(
                model, state, initial_compositions=starts, tolerance=1e-11
            )
            assert minimum.converged and not minimum.stable
            # Stationarity can mask incorrect trial derivatives in the TPD itself.
            value = minimum.trial_composition[0]
        for level in range(order):
            (value,) = torch.autograd.grad(value, u, create_graph=level + 1 < order)
        return value

    # The perturbation preserves normalization and both physical branches.
    step = 1e-4
    numerical = (derivative(step, 2) - derivative(-step, 2)) / (2 * step)
    for general in (False, True):
        actual = derivative(0.0, 3, general=general)
        torch.testing.assert_close(actual, numerical, rtol=1e-6, atol=2e-10)

    # Without the Eigen search, the binary solver differentiates its own
    # fixed-Jacobian iterations, separately from the general solver.
    monkeypatch.delattr(_helmholtz_cpu.Kernel, "equilibrium")
    torch.testing.assert_close(derivative(0.0, 3), numerical, rtol=1e-6, atol=2e-10)


@_NATIVE_MULTIFLUID
def test_multicomponent_helmholtz_equilibrium(ternary, num_regression):
    model, point = ternary
    state = _tp(point)
    result = two_phase_flash(model, state, tolerance=1e-12)
    assert result.diagnostics["solver"] == "multicomponent-multifluid"
    assert result.converged and result.nphases == 2 and result.stable
    assert result.diagnostics["minimum_phase_curvature"] > 1e-10
    assert result.diagnostics["rachford_rice_iterations"] > 0
    minimum = tangent_plane_stability(model, state)
    assert not is_stable_tp(model, state) and not minimum.stable
    _verify_minimum(model, state, minimum)
    # An explicit start selects the independent tensor iteration.
    initial = wilson_k_values(model, state.temperature, state.pressure)
    reference = two_phase_flash(
        model, state, initial_k_values=initial, check_stability=False, tolerance=1e-12
    )
    assert reference.converged and "solver" not in reference.diagnostics
    liquid, vapor = result.phases
    assert 0 < liquid.molar_volume < vapor.molar_volume
    assert 0 < result.phase_fractions[1] < 1
    torch.testing.assert_close(liquid.log_fugacities, vapor.log_fugacities, rtol=0, atol=1e-12)
    fractions = torch.stack((liquid.composition, vapor.composition))
    torch.testing.assert_close(
        result.phase_fractions @ fractions, state.composition, rtol=0, atol=3e-15
    )
    torch.testing.assert_close(
        result.phase_fractions, reference.phase_fractions, rtol=0, atol=2e-11
    )
    for phase, expected in zip(result.phases, reference.phases, strict=True):
        torch.testing.assert_close(phase.composition, expected.composition, rtol=0, atol=2e-12)
        torch.testing.assert_close(phase.molar_volume, expected.molar_volume, rtol=2e-11, atol=0)
        actual = model.pressure(state.temperature, phase.molar_volume, phase.composition)
        torch.testing.assert_close(actual, state.pressure, rtol=2e-12, atol=0)
    num_regression.check(
        {
            "liquid": liquid.composition.numpy(),
            "vapor": vapor.composition.numpy(),
            "trial": minimum.trial_composition.numpy(),
            "split_and_minimum": torch.cat(
                (result.phase_fractions, minimum.minimum_tpd[None])
            ).numpy(),
        },
        default_tolerance={"rtol": 1e-10, "atol": 1e-13},
    )


@_NATIVE_MULTIFLUID
def test_multicomponent_helmholtz_stable_phase(ternary):
    model, point = ternary
    warm = point.clone()
    warm[0] = 340.0
    state = _tp(warm)
    result = two_phase_flash(model, state)
    assert result.diagnostics["solver"] == "multicomponent-multifluid"
    assert result.diagnostics["density_root_policy"] == "outer-branches"
    assert result.nphases == 1 and result.converged and is_stable_tp(model, state)
    reference = phase_properties(model, state)
    phase = result.phases[0]
    for field in ("molar_volume", "log_fugacities", "residual_enthalpy", "residual_entropy"):
        torch.testing.assert_close(
            getattr(phase, field), getattr(reference, field), rtol=1e-11, atol=1e-12
        )
    minimum = tangent_plane_stability(model, state)
    assert minimum.stable and minimum.minimum_tpd.abs() < 1e-13
    _verify_minimum(model, state, minimum)


@_NATIVE_MULTIFLUID
@pytest.mark.parametrize("operation", ("flash", "stability"))
def test_multicomponent_implicit_derivatives_through_third_order(
    ternary, multifluid_factory, operation
):
    model, point = ternary
    _verify_equilibrium_derivatives(model, point, operation)
    cold = multifluid_factory(("carbon_dioxide", "hydrogen", "nitrogen"))
    _verify_equilibrium_derivatives(
        cold, point.new_tensor([260.0, 4.0, 0.94, 0.05, 0.01]), operation
    )


def _verify_equilibrium_derivatives(model, point, operation):
    def values(q):
        state = _tp(q)
        if operation == "flash":
            result = two_phase_flash(model, state)
            assert result.diagnostics["solver"] == "multicomponent-multifluid"
            liquid, vapor = result.phases
            return torch.stack(
                (
                    result.phase_fractions[1],
                    liquid.composition[1],
                    vapor.compressibility_factor,
                    liquid.log_fugacity_coefficients[0],
                )
            )
        minimum = tangent_plane_stability(model, state, tolerance=1e-11)
        assert minimum.converged and not minimum.stable
        return torch.cat((minimum.minimum_tpd[None], minimum.trial_composition))

    jacobian = torch.func.jacrev(values)(point)
    torch.testing.assert_close(torch.func.jacfwd(values)(point), jacobian, rtol=1e-10, atol=1e-12)
    direction = point.new_tensor([1.0, 0.01, -0.001, 0.0001, 0.0009])
    step = 1e-4
    plus, minus = point + step * direction, point - step * direction
    fd = (values(plus) - values(minus)) / (2 * step)
    torch.testing.assert_close(jacobian @ direction, fd, rtol=2e-6, atol=2e-9)

    def scalar(q):
        return values(q)[0]

    hessian = torch.func.hessian(scalar)(point)
    torch.testing.assert_close(hessian, hessian.T, rtol=1e-10, atol=1e-11)
    # Nested forward AD previously returned a zero pressure curvature.
    forward = torch.func.jacfwd(torch.func.jacfwd(scalar))(point)
    torch.testing.assert_close(forward, hessian, rtol=1e-10, atol=1e-11)
    grad = torch.func.grad(scalar)
    numerical = (grad(plus) - grad(minus)) / (2 * step)
    torch.testing.assert_close(hessian @ direction, numerical, rtol=2e-6, atol=2e-8)
    # Differentiate the implicit solve again. The selected branch is
    # unchanged over this symmetric perturbation in T, P and composition.
    u = point.new_zeros((), requires_grad=True)
    value = scalar(point + u * direction)
    for order in range(3):
        (value,) = torch.autograd.grad(value, u, create_graph=order < 2)
    numerical = (
        direction
        @ (torch.func.hessian(scalar)(plus) - torch.func.hessian(scalar)(minus))
        @ direction
        / (2 * step)
    )
    torch.testing.assert_close(value, numerical, rtol=2e-6, atol=2e-9)


@_NATIVE_MULTIFLUID
def test_multifluid_equilibrium_jacobian(ternary, subtests):
    model, point = ternary
    # Inspect every column, including the enthalpy fields and derivatives
    # normal to the simplex that a normalized feed alone would not probe.
    for mode, temperature in (("flash", 295.0), ("stability", 295.0), ("flash", 340.0)):
        with subtests.test(mode=mode, temperature=temperature):
            inputs = point.clone()
            inputs[0] = temperature
            inputs[1] *= 1e6
            rows, split, _, _, _, kernel = _multifluid._Equilibrium.apply(
                inputs, model, mode, 1e-9, 100
            )
            assert split == (mode == "flash" and temperature == 295.0)
            actual = torch.from_numpy(
                kernel.equilibrium_jacobian(rows.numpy(), inputs.numpy(), split)
            )
            expected = _multifluid._tensor_jacobian(model, split, rows, inputs)
            torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-13)
            with pytest.raises(ValueError, match="dimensions"):
                kernel.equilibrium_jacobian(rows[:, :-1].numpy(), inputs.numpy(), split)


@_NATIVE_MULTIFLUID
def test_native_search_limits_and_coefficient_versions(ternary, monkeypatch):
    model, point = ternary
    state = _tp(point)
    search = _multifluid.multicomponent_equilibrium
    assert search(model, state, "stability", 1e-9, 1) is None
    assert search(model, _tp(point.float()), "flash", 1e-8, 100) is None
    zero = point.clone()
    zero[-1] = 0
    assert search(model, _tp(zero), "split", 1e-8, 100) is None
    with monkeypatch.context() as patch:
        patch.setitem(vars(model), "_reduced_energy_from_amounts", lambda *args: None)
        assert search(model, state, "split", 1e-8, 100) is None
    point.requires_grad_()
    split = two_phase_flash(model, _tp(point), check_stability=False)
    assert split.diagnostics["solver"] == "multicomponent-multifluid"
    fraction = split.phase_fractions[1]
    native = torch.autograd.grad(fraction, point, retain_graph=True)[0]
    with monkeypatch.context() as patch:
        # An older editable extension only has the equilibrium search.
        patch.delattr(_helmholtz_cpu.Kernel, "equilibrium_jacobian")
        reference = torch.autograd.grad(fraction, point, retain_graph=True)[0]
        torch.testing.assert_close(native, reference, rtol=2e-12, atol=2e-13)
    model.departure_scale.add_(0.1)
    with pytest.raises(RuntimeError, match="coefficients changed"):
        torch.autograd.grad(fraction, point)
    model.departure_scale.requires_grad_()
    assert search(model, state, "split", 1e-8, 100) is None


@_NATIVE_MULTIFLUID
def test_five_component_multifluid_permutation_and_closure():
    names = ("carbon_dioxide", "nitrogen", "methane", "oxygen", "hydrogen")
    z = torch.tensor([0.95, 0.01, 0.025, 0.01, 0.005], dtype=DTYPE)
    order = [3, 4, 2, 1, 0]

    def solve(components, feed):
        model = eoscg2021(components)
        state = ChemicalState(feed.new_tensor(295.0), feed.new_tensor(7e6), feed)
        result = two_phase_flash(model, state)
        assert result.diagnostics["solver"] == "multicomponent-multifluid"
        assert result.nphases == 2 and result.converged and result.stable
        assert result.residual_norm <= 1e-12
        phases = torch.stack([phase.composition for phase in result.phases])
        torch.testing.assert_close(result.phase_fractions @ phases, feed, rtol=0, atol=3e-15)
        return result.phase_fractions, phases

    weights, phases = solve(names, z)
    other_weights, other_phases = solve(tuple(names[i] for i in order), z[order])
    torch.testing.assert_close(weights, other_weights, rtol=0, atol=2e-11)
    torch.testing.assert_close(phases[:, order], other_phases, rtol=0, atol=2e-12)


@_NATIVE_MULTIFLUID
def test_cold_multifluid_outer_branches(num_regression, subtests):
    names = ("carbon_dioxide", "hydrogen", "nitrogen", "methane", "oxygen")
    feeds = (
        [0.94, 0.05, 0.01],
        [0.94, 0.03, 0.01, 0.02],
        [0.94, 0.02, 0.01, 0.02, 0.01],
    )
    bank = []
    for feed in feeds:
        for factory in (gerg2008, eoscg2021):
            with subtests.test(model=factory.__name__, components=len(feed)):
                model = factory(names[: len(feed)])
                state = _tp(torch.tensor([260.0, 4.0, *feed], dtype=DTYPE))
                result = two_phase_flash(model, state, tolerance=1e-12)
                assert result.diagnostics["solver"] == "multicomponent-multifluid"
                assert result.diagnostics["density_root_policy"] == "outer-branches"
                assert result.converged and result.stable and result.nphases == 2
                assert result.diagnostics["minimum_phase_curvature"] > 1e-10
                assert 0 < result.phase_fractions[1] < 1
                liquid, vapor = result.phases
                assert 0 < liquid.molar_volume < vapor.molar_volume
                torch.testing.assert_close(
                    liquid.log_fugacities, vapor.log_fugacities, rtol=0, atol=1e-12
                )
                phases = torch.stack([phase.composition for phase in result.phases])
                torch.testing.assert_close(
                    result.phase_fractions @ phases, state.composition, rtol=0, atol=3e-15
                )
                for phase in result.phases:
                    t, x = state.temperature, phase.composition
                    rho = phase.molar_volume.reciprocal()
                    p, _, slope = model.pressure_and_derivatives(t, rho, x)
                    torch.testing.assert_close(p, state.pressure, rtol=2e-12, atol=0)
                    assert slope > 0 and model.molar_heat_capacity_cv(t, rho, x) > 0
                minimum = tangent_plane_stability(model, state)
                assert not is_stable_tp(model, state) and not minimum.stable
                # Independently solve for a dense feed and a dilute trial.
                # The homogeneous Gibbs minimum is on an interior loop.
                _verify_minimum(model, state, minimum, "liquid", "vapor")
                if len(feed) == 3:
                    _check_general_minimum(model, state, minimum, [0.25, 0.70, 0.05])
                    wilson = wilson_k_values(model, state.temperature, state.pressure)
                    reference = two_phase_flash(
                        model, state, initial_k_values=wilson, tolerance=1e-12
                    )
                    assert reference.converged and reference.stable and reference.nphases == 2
                    assert "solver" not in reference.diagnostics
                    assert reference.residual_norm <= 1e-12
                    torch.testing.assert_close(
                        _values(reference), _values(result), rtol=0, atol=2e-12
                    )
                    for actual, expected in zip(reference.phases, result.phases, strict=True):
                        torch.testing.assert_close(
                            actual.composition, expected.composition, rtol=0, atol=2e-12
                        )
                bank.append(
                    torch.stack(
                        (
                            result.phase_fractions[1],
                            1 / liquid.molar_volume,
                            1 / vapor.molar_volume,
                            liquid.composition[0],
                            vapor.composition[0],
                            minimum.minimum_tpd,
                            minimum.trial_composition[0],
                        )
                    )
                )
    keys = ("beta", "rho_l", "rho_v", "x_co2", "y_co2", "tpd", "trial_co2")
    num_regression.check(
        dict(zip(keys, torch.stack(bank).T.numpy(), strict=True)),
        default_tolerance={"rtol": 1e-10, "atol": 1e-13},
    )


@_NATIVE_MULTIFLUID
def test_multifluid_density_search_limits():
    def reference_density(model, point):
        # Read the actual density selected by the native TPD search. A
        # silent return to the tensor solver would invalidate this check.
        t, p = point[:2]
        x = point[2:]
        rows, *_ = _multifluid._Equilibrium.apply(point, model, "stability", 1e-9, 40)
        rho = p / (model.gas_constant * t * rows[0, -3])
        actual, _, slope = model.pressure_and_derivatives(t, rho, x)
        torch.testing.assert_close(actual, p, rtol=2e-12, atol=0)
        assert slope > 0 and model.molar_heat_capacity_cv(t, rho, x) > 0
        return rho

    # Adjacent extrema differ by only 59 Pa. A coarse scan for pressure
    # sign changes alone can miss the two lower-density crossings.
    model = gerg2008(("carbon_dioxide", "nitrogen", "methane", "oxygen"))
    point = torch.tensor([295.0, 6963514.085410291, 0.95, 0.01, 0.03, 0.01], dtype=DTYPE)
    grid = torch.linspace(8900.0, 9700.0, 81, dtype=DTYPE)
    roots = model._bracketed_log_densities(
        grid.log(), model._density_residual(*point[:2], point[2:])
    ).exp()
    assert len(roots) == 3
    assert model.pressure_and_derivatives(point[0], roots[1], point[2:])[2] < 0
    torch.testing.assert_close(reference_density(model, point), roots[0], rtol=1e-9, atol=0)

    # At the same state EOS-CG has a single crossing beyond both
    # spinodals. Its negative curvature rules out the liquid branch.
    # A single crossing does not imply a monotone isotherm.
    model = eoscg2021(model.names)
    t, p, x = point[0], point[1], point[2:]
    assert model.pressure_and_derivatives(t, t.new_tensor(9000.0), x)[2] < 0
    rho = model.molar_volume(t, p, x, "liquid").reciprocal()
    assert rho > 11000 and model.pressure_hessian(t, rho, x)[1, 1] < 0
    for mode in ("decision", "stability", "flash"):
        with pytest.raises(ValueError, match="Unresolved scalar equilibrium"):
            _multifluid._Equilibrium.apply(point, model, mode, 1e-9, 40)

    for factory in (gerg2008, eoscg2021):
        model = factory(("water", "carbon_dioxide", "nitrogen"))
        point = torch.tensor([295.0, 4e6, 0.98, 0.01, 0.01], dtype=DTYPE)
        rho = reference_density(model, point)
        assert 3 < rho / model.reducing_functions(point[2:])[1] < 4
        # A monotone hydrogen-rich isotherm can have positive curvature
        # even at its sole low-density root (section 5, step 3b).
        model = factory(("carbon_dioxide", "hydrogen", "nitrogen"))
        point = torch.tensor([260.0, 4e6, 0.047, 0.9525, 0.0005], dtype=DTYPE)
        rho = reference_density(model, point)
        assert rho < model.reducing_functions(point[2:])[1]
        assert model.pressure_hessian(point[0], rho, point[2:])[1, 1] > 0


@_NATIVE_MULTIFLUID
@pytest.mark.parametrize("factory", (gerg2008, eoscg2021), ids=("gerg", "eoscg"))
def test_cold_multifluid_minimum_and_conflicting_density_roots(
    factory, num_regression, monkeypatch
):
    model = factory(("carbon_dioxide", "hydrogen", "nitrogen"))
    state = _tp(torch.tensor([260.0, 4.0, 0.94, 0.05, 0.01], dtype=DTYPE))
    # Reproduce the previous Gibbs convention explicitly, including its
    # conflicting interior minimum and phase-specific flash diagnostics.
    model.density_root_policy = "homogeneous-gibbs"
    if factory is gerg2008:
        trial = torch.full_like(state.composition, 1 / 3)
        minimum = tangent_plane_stability(model, state, initial_compositions=(trial,))
        assert not minimum.stable and minimum.minimum_tpd < -2.58
        _verify_minimum(model, state, minimum)
    # The explicit liquid branch differs from the Gibbs-selected homogeneous
    # root here. The general flash retains its phase-specific initialization.
    wilson = wilson_k_values(model, state.temperature, state.pressure)
    result = two_phase_flash(model, state, initial_k_values=wilson)
    assert result.converged and result.nphases == 2 and "solver" not in result.diagnostics
    liquid = result.phases[0]
    stable = model.molar_volume(state.temperature, state.pressure, liquid.composition, "stable")
    assert stable > 2 * liquid.molar_volume
    assert not result.stable and result.diagnostics["density_root_conflict"]
    assert result.diagnostics["liquid_reduced_gibbs_gap"] > 0
    assert result.diagnostics["liquid_branch_curvature"] > 0
    assert result.diagnostics["liquid_gibbs_root_curvature"] < 0
    assert result.residual_norm < 1e-8
    vapor = result.phases[1]
    compositions = torch.stack((liquid.composition, vapor.composition))
    torch.testing.assert_close(
        result.phase_fractions @ compositions, state.composition, rtol=0, atol=5e-15
    )
    torch.testing.assert_close(liquid.log_fugacities, vapor.log_fugacities, rtol=0, atol=1e-8)
    t, p = state.temperature, state.pressure
    densities = torch.stack((liquid.molar_volume.reciprocal(), stable.reciprocal()))
    assert result.diagnostics["liquid_gibbs_root_density"] == float(densities[1])
    # Both liquid candidates pass the homogeneous tests. The large pressure
    # slope at the EOS-CG interior crossing amplifies density rounding.
    pressures, _, slopes = model.pressure_and_derivatives(t, densities, liquid.composition)
    torch.testing.assert_close(pressures, p.expand_as(pressures), rtol=1e-9, atol=0)
    assert (slopes > 0).all()
    assert (model.molar_heat_capacity_cv(t, densities, liquid.composition) > 0).all()

    # Gernert, Jäger & Span (2014), Eqs. (51)-(52). Follow the isotherm
    # beyond each root. A single positive slope misses the interior loop.
    def outer_branch(x, start, stop, sign):
        grid = torch.linspace(start, stop, 60, dtype=t.dtype)
        slope = model.pressure_and_derivatives(t, grid, x)[2]
        curvature = model.pressure_hessian(t, grid, x)[:, 1, 1]
        return bool((slope > 0).all() & (sign * curvature > 0).all())

    upper = 3 * model.reducing_functions(liquid.composition)[1]
    assert outer_branch(liquid.composition, densities[0], upper, 1)
    assert not outer_branch(liquid.composition, densities[1], upper, 1)
    assert outer_branch(vapor.composition, 1e-3, vapor.molar_volume.reciprocal(), -1)
    num_regression.check(
        {
            "density": densities.numpy(),
            "min_curvature": [
                result.diagnostics["liquid_branch_curvature"],
                result.diagnostics["liquid_gibbs_root_curvature"],
            ],
            "phase_fractions": result.phase_fractions.numpy(),
        },
        default_tolerance={"rtol": 1e-8, "atol": 1e-12},
    )

    # The interior and outer liquid roots enclose a mechanically unstable
    # crossing. A negative slope cannot define an isobaric minimum.
    grid = torch.linspace(0.99 * densities[1], 1.01 * densities[0], 191, dtype=t.dtype)
    roots = model._bracketed_log_densities(
        grid.log(), model._density_residual(t, p, liquid.composition)
    ).exp()
    assert len(roots) == 3
    assert model.pressure_and_derivatives(t, roots[1], liquid.composition)[2] < 0
    with pytest.raises(ConvergenceError, match="unstable root"):
        _multifluid._minimum_isobaric_curvature(model, t, roots[1], liquid.composition)

    def absent_root(*args):
        raise ConvergenceError("no locally admissible density root")

    monkeypatch.setattr(model, "molar_volume", absent_root)
    assert _multifluid.density_root_conflicts(model, state, result.phases) == {
        "density_root_check_failed": True
    }


def test_trace_fraction_cannot_hide_failed_tpd_stationarity():
    model = eoscg2021(("carbon_dioxide", "hydrogen", "nitrogen"))
    state = _tp(torch.tensor([260.0, 4.0, 0.94, 0.05, 0.01], dtype=DTYPE))
    # The gradient in log ratios is tiny at a nearly pure hydrogen trial.
    # The negative distance proves instability, not a converged minimum.
    trial = state.composition.new_tensor([5e-14, 1.0, 1e-14])
    for policy in ("outer-branches", "homogeneous-gibbs"):
        model.density_root_policy = policy
        result = tangent_plane_stability(model, state, initial_compositions=(trial,))
        assert result.minimum_tpd < 0 and not result.stable and not result.converged
        assert result.iterations == 1


@_NATIVE_MULTIFLUID
def test_transformed_model_and_discrete_stability_decision():
    names = ("carbon_dioxide", "nitrogen", "methane")
    model = gerg2008(names)
    point = torch.tensor([295.0, 7.0, 0.95, 0.01, 0.04], dtype=DTYPE)

    def fraction(q):
        state = _tp(q)
        # Only the state is transformed here. A freshly constructed model
        # inside the same transform also wraps its tables and must fall back.
        wrapped = gerg2008(names)
        assert _multifluid.multicomponent_equilibrium(wrapped, state, "split", 1e-8, 100) is None
        if is_stable_tp(model, state):
            return q.new_zeros(())
        return two_phase_flash(model, state, check_stability=False).phase_fractions[1]

    value, slope = torch.func.jvp(
        fraction, (point,), (point.new_tensor([1.0, 0.0, 0.0, 0.0, 0.0]),)
    )
    assert 0.31 < value < 0.32 and 0.16 < slope < 0.18


@_NATIVE_MULTIFLUID
def test_invalid_native_phase_amounts_force_a_new_solve(monkeypatch):
    model = eoscg2021(("carbon_dioxide", "nitrogen", "methane"))
    state = _tp(torch.tensor([295.0, 7.0, 0.95, 0.01, 0.04], dtype=DTYPE))
    solve = _multifluid._Equilibrium.apply

    def invalid_amounts(*args):
        rows, *diagnostics = solve(*args)
        rows[:, -1] = 0.5
        return rows, *diagnostics

    monkeypatch.setattr(_multifluid._Equilibrium, "apply", invalid_amounts)
    result = two_phase_flash(model, state)
    assert "solver" not in result.diagnostics and result.converged and result.nphases == 2
    phases = torch.stack([phase.composition for phase in result.phases])
    torch.testing.assert_close(
        result.phase_fractions @ phases, state.composition, rtol=0, atol=3e-15
    )


def test_outer_roots_in_trust_region_flash():
    model = gerg2008(("nitrogen", "carbon_dioxide"))
    state = _tp(torch.tensor([285.0, 6.0, 0.07, 0.93], dtype=DTYPE))
    reference = two_phase_flash(model, state, tolerance=1e-12)
    result = two_phase.two_phase_trust_region_flash(
        model, state, check_stability=False, tolerance=1e-10
    )
    assert result.converged and result.stable and result.nphases == 2
    assert result.diagnostics["density_root_policy"] == "outer-branches"
    torch.testing.assert_close(_values(result), _values(reference), rtol=0, atol=2e-11)
