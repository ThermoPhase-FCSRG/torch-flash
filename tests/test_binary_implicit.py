"""Fixed-branch sensitivities of a binary PR78 split and a nontrivial TPD minimum."""

from __future__ import annotations

import pytest
import torch

from torch_flash import (
    ChemicalState,
    peng_robinson_1978,
    tangent_plane_stability,
    two_phase_flash,
)


def _observables(model, coordinates, calculation, *, tight=False):
    # Scale T and P to make each perturbation meaningful in float64. Both
    # amounts vary independently before ChemicalState normalizes the feed.
    state = ChemicalState(300 * coordinates[0], 1e6 * coordinates[1], coordinates[2:4])
    options = {"tolerance": 1e-12} if tight else {}
    if calculation == "tpd":
        minimum = tangent_plane_stability(model, state, **options)
        assert minimum.converged and not minimum.stable
        assert minimum.minimum_tpd < 0 and 0 < minimum.trial_composition[0] < 1
        return torch.stack((minimum.minimum_tpd, minimum.trial_composition[0]))

    split = two_phase_flash(model, state, check_stability=True, **options)
    assert split.converged and split.nphases == 2
    liquid, vapor = split.phases
    assert 0 < split.phase_fractions[1] < 1 and liquid.composition[0] < vapor.composition[0]
    return torch.stack(
        (
            split.phase_fractions[1],
            liquid.composition[0],
            vapor.composition[0],
            liquid.compressibility_factor,
            1e3 * vapor.molar_volume,
            liquid.log_fugacity_coefficients[0],
            vapor.reduced_gibbs_energy,
        )
    )


@pytest.mark.parametrize("calculation", ["flash", "tpd"])
def test_binary_state_and_interaction_derivatives(binary_components, calculation):
    point = torch.tensor([0.9, 3.0, 1.0, 1.0, 0.0133], dtype=torch.float64)
    off_diagonal = point.new_tensor([[0.0, 1.0], [1.0, 0.0]])

    def values(coordinates, *, tight=False):
        model = peng_robinson_1978(binary_components, kij=coordinates[4] * off_diagonal)
        return _observables(model, coordinates, calculation, tight=tight)

    def objective(coordinates):
        return values(coordinates).sum()

    jacobian = torch.func.jacrev(values)(point)
    torch.testing.assert_close(jacobian, torch.func.jacfwd(values)(point), rtol=1e-10, atol=1e-11)
    # The phase compositions of a binary split at fixed T and P cannot
    # depend on the feed. All outputs are invariant to rescaling both amounts.
    if calculation == "flash":
        torch.testing.assert_close(
            jacobian[1:, 2:4], torch.zeros_like(jacobian[1:, 2:4]), rtol=0, atol=1e-11
        )
    torch.testing.assert_close(jacobian[:, 2], -jacobian[:, 3], rtol=1e-10, atol=1e-11)
    step = 1e-5
    changes = step * torch.eye(point.numel(), dtype=point.dtype)
    centered = torch.stack(
        [
            (values(point + delta, tight=True) - values(point - delta, tight=True)) / (2 * step)
            for delta in changes
        ],
        dim=1,
    )
    torch.testing.assert_close(jacobian, centered, rtol=2e-6, atol=1e-8)

    hessian = torch.func.hessian(objective)(point)
    torch.testing.assert_close(hessian, hessian.T, rtol=1e-9, atol=1e-10)
    direction = point.new_tensor([0.2, -0.4, 0.1, -0.3, 0.5])
    gradient = torch.func.grad(objective)
    product = (gradient(point + step * direction) - gradient(point - step * direction)) / (2 * step)
    torch.testing.assert_close(hessian @ direction, product, rtol=2e-6, atol=1e-8)

    # A shared scalar k12 perturbs both raw entries. Each raw off-diagonal
    # should receive half the scalar gradient, and both diagonal entries zero.
    model = peng_robinson_1978(binary_components, kij=point[4] * off_diagonal, trainable=True)
    loss = _observables(model, point, calculation).sum()
    parameter = model.mixing.raw_kij
    derivative = torch.autograd.grad(loss, parameter, create_graph=True)[0]
    curvature = torch.autograd.grad((derivative * off_diagonal).sum(), parameter)[0]
    torch.testing.assert_close(
        derivative, off_diagonal * jacobian[:, 4].sum() / 2, rtol=1e-10, atol=1e-11
    )
    torch.testing.assert_close(curvature, off_diagonal * hessian[4, 4] / 2, rtol=1e-9, atol=1e-10)


def test_stable_binary_gibbs_derivatives(binary_model):
    temperature = torch.tensor(270.0, dtype=torch.float64, requires_grad=True)
    pressure = torch.tensor(14e6, dtype=torch.float64, requires_grad=True)
    state = ChemicalState(temperature, pressure, temperature.new_tensor([0.5, 0.5]))
    minimum = tangent_plane_stability(binary_model, state)
    assert minimum.converged and minimum.stable
    torch.testing.assert_close(minimum.trial_composition, state.composition, rtol=0, atol=1e-13)
    torch.testing.assert_close(minimum.minimum_tpd, temperature.new_zeros(()), rtol=0, atol=1e-13)
    result = two_phase_flash(binary_model, state, check_stability=True)
    assert result.converged and result.nphases == 1
    phase = result.phases[0]
    gibbs = phase.molar_gibbs_energy
    dg_dt, dg_dp = torch.autograd.grad(gibbs, (temperature, pressure))
    torch.testing.assert_close(dg_dp, phase.molar_volume, rtol=1e-12, atol=0)
    # With the default zero ideal-gas reference enthalpy, h = h^R.
    torch.testing.assert_close(
        gibbs - temperature * dg_dt, phase.residual_enthalpy, rtol=1e-12, atol=0
    )


def test_zero_volume_translation_preserves_forward_tangent(binary_components, two_phase_state):
    def liquid_volume(shift):
        model = peng_robinson_1978(binary_components, volume_translation=shift)
        split = two_phase_flash(model, two_phase_state, check_stability=True, tolerance=1e-12)
        assert split.converged and split.nphases == 2
        return split.phases[0].molar_volume

    # The same P*c_i/(RT) shift cancels from both fugacity equations.
    # Thus the split stays fixed and the liquid volume gains x·c.
    zero = torch.zeros_like(two_phase_state.composition)
    model = peng_robinson_1978(binary_components)
    liquid = two_phase_flash(model, two_phase_state, tolerance=1e-12).phases[0]
    torch.testing.assert_close(
        torch.func.jacfwd(liquid_volume)(zero), liquid.composition, rtol=1e-12, atol=0
    )
