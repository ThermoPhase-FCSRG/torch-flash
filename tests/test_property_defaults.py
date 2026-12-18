"""Check reuse within single-state and batched phase diagnostics."""

from __future__ import annotations

from unittest.mock import Mock

import torch

import torch_flash as tf
from torch_flash.eos import cpa_folas_2005


def test_response_uses_one_pressure_evaluation_per_batch(monkeypatch, num_regression):
    model = tf.peng_robinson_1978(tf.component_set(("methane", "n_butane")))
    t = torch.tensor([[340.0, 370.0], [320.0, 355.0]], dtype=torch.float64)
    p = t.new_tensor([[1.4e6, 1.8e6], [1.2e6, 2e6]])
    x = t.new_tensor([[[0.6, 0.4], [0.5, 0.5]], [[0.8, 0.2], [0.7, 0.3]]])
    state = tf.ChemicalState(t, p, x)
    pressure = Mock(wraps=model.pressure)
    monkeypatch.setattr(model, "pressure", pressure)
    parameter = tf.phase_identification_parameter(model, state, "vapor")
    pressure.assert_called_once()
    pressure.reset_mock()
    response = tf.phase_response_derivatives(model, state, "vapor")
    pressure.assert_called_once()

    # Differentiate the selected volume V(T,P) directly. Its log derivatives
    # give alpha and -kappa, independently of explicit pressure derivatives.
    def log_volume(temperature, pressure):
        return model.molar_volume(temperature, pressure, x, "vapor").log()

    def slopes(temperature, pressure):
        inputs = temperature, pressure
        ones, zeros = torch.ones_like(t), torch.zeros_like(t)
        alpha = torch.func.jvp(log_volume, inputs, (ones, zeros))[1]
        kappa = -torch.func.jvp(log_volume, inputs, (zeros, ones))[1]
        return alpha, kappa

    (alpha, kappa), (alpha_t, kappa_t) = torch.func.jvp(
        slopes, (t, p), (torch.ones_like(t), torch.zeros_like(p))
    )
    for expected, result in (
        (alpha, response.thermal_expansion_coefficient),
        (kappa, response.isothermal_compressibility),
        (alpha_t, response.thermal_expansion_temperature_derivative),
        (kappa_t, response.isothermal_compressibility_temperature_derivative),
    ):
        torch.testing.assert_close(result, expected, rtol=2e-12, atol=1e-22)
    num_regression.check(
        {
            "parameter": parameter.flatten().numpy(),
            "alpha_T": response.thermal_expansion_temperature_derivative.flatten().numpy(),
            "kappa_T": response.isothermal_compressibility_temperature_derivative.flatten().numpy(),
        },
        default_tolerance={"rtol": 2e-12, "atol": 1e-22},
    )


def test_cpa_batched_root_polishing_preserves_implicit_gradients():
    model = cpa_folas_2005(("water", "methanol"), trainable=True)
    t = torch.tensor(350.0, dtype=torch.float64, requires_grad=True)
    p = t.new_tensor(1e5, requires_grad=True)
    x = t.new_tensor([0.5, 0.5], requires_grad=True)
    roots = model._volume_roots(t, p, x)
    assert len(roots) == 3
    volumes = torch.stack(roots)
    assert bool(torch.all(volumes[1:] > volumes[:-1]))
    recovered = model.pressure(t, volumes, x)
    torch.testing.assert_close(recovered, p.expand_as(volumes), rtol=1e-10, atol=0.0)

    # Each branch must satisfy dP(T, V(T,P,x), x) = dP for all active inputs.
    inputs = t, p, x, model.mixing.raw_kij
    for value in recovered.unbind():
        dt, dp, dx, dk = torch.autograd.grad(value, inputs, retain_graph=True)
        torch.testing.assert_close(dp, torch.ones_like(p), rtol=1e-11, atol=0)
        for derivative in (t * dt, dx, dk):
            torch.testing.assert_close(
                derivative / p, torch.zeros_like(derivative), rtol=0, atol=1e-11
            )
