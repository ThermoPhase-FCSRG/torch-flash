"""Caloric properties and derivatives on one fixed density branch."""

from __future__ import annotations

from unittest.mock import Mock

import torch

from torch_flash import (
    ChemicalState,
    component_set,
    molar_enthalpy_of_mixing,
    peng_robinson_1978,
    phase_properties,
    poling_ideal_gas,
    soave_redlich_kwong,
    thermal_properties,
)
from torch_flash.constants import R
from torch_flash.eos import cpa_folas_2005, gerg2008
from torch_flash.properties.state import StateModel
from torch_flash.standard_state import IdealGasPolynomial


def test_shared_caloric_root_and_response_bank(monkeypatch, num_regression):
    # A constant ideal-gas heat capacity isolates the EOS contribution to Cp.
    x = torch.tensor([0.4, 0.6], dtype=torch.float64)
    standard = IdealGasPolynomial(x.new_tensor([[35.0], [45.0]]), x.new_zeros(2), x.new_zeros(2))
    cubic = soave_redlich_kwong(component_set(("methane", "n_butane")))
    bank = []
    for model, t, p, phase in (
        (cubic, 270.0, 1.5e6, "liquid"),
        (gerg2008(("hydrogen", "methane")), 310.0, 4e6, "vapor"),
        (cpa_folas_2005(("water", "methanol")), 330.0, 2e6, "liquid"),
    ):
        state = ChemicalState(x.new_tensor(t), x.new_tensor(p), x)
        method = "_root_and_log_phi" if model is cubic else "molar_volume"
        solve = Mock(wraps=getattr(model, method))
        monkeypatch.setattr(model, method, solve)
        properties = phase_properties(model, state, phase)
        solve.assert_called_once()
        solve.reset_mock()
        thermal = thermal_properties(model, state, standard, phase)
        solve.assert_called_once()
        for name in ("residual_enthalpy", "residual_entropy", "reduced_residual_gibbs_energy"):
            torch.testing.assert_close(
                getattr(thermal, name), getattr(properties, name), rtol=1e-12, atol=1e-12
            )
        assert thermal.isobaric_heat_capacity > thermal.isochoric_heat_capacity > 0
        bank.append(thermal)

    num_regression.check(
        {
            name: torch.stack([getattr(row, name) for row in bank]).numpy()
            for name in (
                "residual_enthalpy",
                "residual_entropy",
                "isobaric_heat_capacity",
                "isochoric_heat_capacity",
                "joule_thomson_coefficient",
            )
        },
        default_tolerance={"rtol": 1e-8, "atol": 0.0},
    )


def test_thermal_response_derivatives_with_fitted_interactions():
    names = ("methane", "n_butane")
    standard = poling_ideal_gas(names)
    components = component_set(names)
    point = torch.tensor([1.1, 2.0, 0.7, 0.0133], dtype=torch.float64)
    pair = point.new_tensor([[0.0, 1.0], [1.0, 0.0]])

    def responses(current, *, fitted=None):
        temperature, pressure, fraction, kij = current.unbind()
        model = peng_robinson_1978(components, kij=kij * pair) if fitted is None else fitted
        state = ChemicalState(
            300 * temperature, 1e6 * pressure, torch.stack((fraction, 1 - fraction))
        )
        result = thermal_properties(model, state, standard, "vapor")
        return torch.stack(
            (
                result.isobaric_heat_capacity,
                result.isochoric_heat_capacity,
                1e6 * result.joule_thomson_coefficient,
                result.speed_of_sound,
            )
        )

    jacobian = torch.func.jacrev(responses)(point)
    torch.testing.assert_close(
        torch.func.jacfwd(responses)(point), jacobian, rtol=1e-10, atol=1e-10
    )
    step = 1e-5
    centered = torch.stack(
        [
            (responses(point + delta) - responses(point - delta)) / (2 * step)
            for delta in step * torch.eye(4, dtype=point.dtype)
        ],
        dim=1,
    )
    torch.testing.assert_close(jacobian, centered, rtol=1e-7, atol=1e-8)
    fitted = peng_robinson_1978(components, kij=point[3] * pair, trainable=True)
    gradient = torch.autograd.grad(responses(point, fitted=fitted).sum(), fitted.mixing.raw_kij)[0]
    torch.testing.assert_close(gradient, pair * jacobian[:, 3].sum() / 2, rtol=1e-11, atol=1e-11)


def test_mixing_enthalpy_batches_pure_and_mixed_compositions(monkeypatch):
    model = peng_robinson_1978(component_set(("methane", "n_butane")), trainable=True)
    fractions = torch.tensor([[1.0, 0.5, 0.0], [0.1, 0.4, 0.7]], dtype=torch.float64)
    x = torch.stack((fractions, 1 - fractions), dim=-1).transpose(0, 1)
    t, p = x.new_tensor(360.0, requires_grad=True), x.new_tensor(1.5e6)
    solve = Mock(wraps=model.log_fugacity_coefficients)
    monkeypatch.setattr(model, "log_fugacity_coefficients", solve)
    actual = molar_enthalpy_of_mixing(model, t, p, x, "vapor")
    solve.assert_called_once()

    def departure(composition):
        return phase_properties(model, ChemicalState(t, p, composition), "vapor").residual_enthalpy

    pure = torch.stack([departure(row) for row in torch.eye(2, dtype=x.dtype)])
    mixed = torch.stack([departure(row) for row in x.flatten(0, 1)]).reshape(x.shape[:-1])
    expected = mixed - x @ pure
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-10)
    inputs = t, model.mixing.raw_kij
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), inputs),
        torch.autograd.grad(expected.sum(), inputs),
        rtol=1e-11,
        atol=1e-10,
    )


def test_mixed_precision_preserves_temperature_tangent_dtype():
    names = ("methane", "n_butane")
    model = peng_robinson_1978(component_set(names))
    x = torch.tensor([0.4, 0.6], dtype=torch.float64)
    t, p = torch.tensor(270.0, dtype=torch.float32), torch.tensor(1.5e6, dtype=torch.float32)
    thermal = thermal_properties(model, ChemicalState(t, p, x), poling_ideal_gas(names), "liquid")

    def reduced_gibbs(current):
        return (x * model.log_fugacity_coefficients(current, p, x, "liquid")).sum()

    _, tangent = torch.func.jvp(reduced_gibbs, (t,), (torch.ones_like(t),))
    torch.testing.assert_close(thermal.residual_enthalpy, -R * t.square() * tangent, rtol=0, atol=0)


def test_external_model_keeps_public_methods_and_one_fugacity_evaluation():
    native = peng_robinson_1978(component_set(("methane", "n_butane")))
    external = Mock(spec_set=StateModel, wraps=native)
    amounts = torch.tensor([0.4, 0.6], dtype=torch.float64, requires_grad=True)
    state = ChemicalState(amounts.new_tensor(270.0), amounts.new_tensor(1.5e6), amounts)
    actual = phase_properties(external, state, "liquid")
    external.select_z.assert_called_once()
    external.molar_volume.assert_called_once()
    external.log_fugacity_coefficients.assert_called_once()
    expected = phase_properties(native, state, "liquid")
    torch.testing.assert_close(actual.log_fugacities, expected.log_fugacities)
    torch.testing.assert_close(
        torch.autograd.grad(actual.residual_enthalpy, amounts, retain_graph=True),
        torch.autograd.grad(expected.residual_enthalpy, amounts),
        rtol=1e-12,
        atol=1e-12,
    )


def test_cpa_mixing_enthalpy_shares_pure_references(monkeypatch, num_regression):
    model = cpa_folas_2005(("water", "methanol"))
    t = torch.tensor(350.0, dtype=torch.float64)
    p = t.new_tensor(1e5)
    amounts = t.new_tensor([[[1, 0], [1, 1]], [[1, 3], [0, 1]]]).transpose(0, 1)
    solve = Mock(wraps=model.molar_volume)
    monkeypatch.setattr(model, "molar_volume", solve)
    result = molar_enthalpy_of_mixing(model, t, p, amounts, "vapor")
    assert solve.call_count == result.numel() + model.ncomponents
    assert result.shape == amounts.shape[:-1]
    torch.testing.assert_close(result.diagonal(), t.new_zeros(2), rtol=0, atol=1e-10)
    scalar = molar_enthalpy_of_mixing(model, t, p, amounts[0, 1], "vapor")
    torch.testing.assert_close(result[0, 1], scalar, rtol=0, atol=0)

    def departure(x):
        return phase_properties(model, ChemicalState(t, p, x), "vapor").residual_enthalpy

    # Independent evaluation on a unit-mole basis at x_water = 1/4.
    pure = torch.stack([departure(row) for row in torch.eye(2, dtype=t.dtype)])
    fractions = amounts / amounts.sum(-1, keepdim=True)
    x = fractions[0, 1]
    torch.testing.assert_close(scalar, departure(x) - x @ pure, rtol=1e-12, atol=1e-10)
    num_regression.check(
        {
            "water_fraction": fractions[..., 0].flatten().numpy(),
            "mixing_enthalpy_J_mol": result.flatten().numpy(),
        },
        default_tolerance={"rtol": 1e-10, "atol": 1e-10},
    )


def test_cpa_mixing_enthalpy_matches_temperature_tangent_and_fitted_derivatives(monkeypatch):
    model = cpa_folas_2005(("water", "methanol"), trainable=True)
    t = torch.tensor(350.0, dtype=torch.float64, requires_grad=True)
    p = t.new_tensor(1e5, requires_grad=True)
    amounts = t.new_tensor([1.0, 1.0], requires_grad=True)
    actual = molar_enthalpy_of_mixing(model, t, p, amounts, "vapor")

    # An instance override must use the public fugacity method and its
    # forward-mode temperature tangent for each of the three states.
    coefficients = Mock(wraps=model.log_fugacity_coefficients)
    monkeypatch.setattr(model, "log_fugacity_coefficients", coefficients)
    expected = molar_enthalpy_of_mixing(model, t, p, amounts, "vapor")
    assert coefficients.call_count == 3
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-10)
    inputs = t, p, amounts, model.mixing.raw_kij
    gradients = torch.autograd.grad(actual, inputs, create_graph=True)
    reference = torch.autograd.grad(expected, inputs, create_graph=True)
    torch.testing.assert_close(gradients, reference, rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(
        torch.autograd.grad(gradients[0], inputs),
        torch.autograd.grad(reference[0], inputs),
        rtol=1e-11,
        atol=1e-12,
    )


def test_multiparameter_mixing_enthalpy_preserves_state_and_fit_derivatives(monkeypatch):
    model = gerg2008(("methane", "nitrogen"), trainable=True)
    t = torch.tensor(320.0, dtype=torch.float64, requires_grad=True)
    p = t.new_tensor(2e6, requires_grad=True)
    amounts = t.new_tensor([[[8, 2], [1, 3]], [[1, 1], [1, 9]]], requires_grad=True)
    solve = Mock(wraps=model.molar_volume)
    monkeypatch.setattr(model, "molar_volume", solve)
    result = molar_enthalpy_of_mixing(model, t, p, amounts, "vapor")
    solve.assert_called_once()
    assert solve.call_args.args[2].shape == (6, 2)
    expected = torch.stack(
        [molar_enthalpy_of_mixing(model, t, p, row, "vapor") for row in amounts.flatten(0, 1)]
    ).reshape(2, 2)
    torch.testing.assert_close(result, expected, rtol=1e-11, atol=1e-10)
    inputs = t, p, amounts, model.pure_n
    torch.testing.assert_close(
        torch.autograd.grad(result.sum(), inputs),
        torch.autograd.grad(expected.sum(), inputs),
        rtol=1e-11,
        atol=1e-10,
    )
