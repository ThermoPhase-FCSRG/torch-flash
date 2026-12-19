"""Ternary PR78 split, stability and sensitivities on fixed equilibrium branches."""

from __future__ import annotations

import pytest
import torch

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
from torch_flash.flash._multicomponent_cubic import _curvature, _Mixture
from torch_flash.initialization import wilson_k_values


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


def _state(point):
    return ChemicalState(300 * point[0], 1e6 * point[1], point[2:5])


def test_ternary_split_matches_tensor_solve_and_stationary_tpd(ternary):
    components, point = ternary
    model = peng_robinson_1978(components, kij=_interactions(point[5:]))
    state = _state(point)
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
    state = _state(point)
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
@pytest.mark.parametrize(
    "factory, interaction",
    [(peng_robinson_1978, 0.0), (peng_robinson_1978, 0.012), (soave_redlich_kwong, 0.012)],
)
def test_tpd_curvature_away_from_stationarity(names, fractions, factory, interaction):
    x = torch.tensor(fractions, dtype=torch.float64)
    temperature, pressure = x.new_tensor(240.0), x.new_tensor(2e6)
    components = component_set(names, dtype=x.dtype, device="cpu")
    index = torch.arange(x.numel(), dtype=x.dtype)
    pairs = (index[:, None] - index).abs()
    model = factory(components, kij=0.005 * pairs, lij=interaction * pairs if interaction else None)
    attraction, covolume = model.pure_parameters(temperature)
    matrix = model.mixing.cross_a(attraction) * pressure / (R * temperature) ** 2
    pure_b = covolume * pressure / (R * temperature)
    z = model.select_z(temperature, pressure, x, "stable")
    excess = (
        -0.5 * (pure_b[:, None] + pure_b[None, :]) * model.mixing.lij
        if interaction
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
        state = _state(current)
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
