"""Check fit trajectories, closure evaluations and interaction derivatives."""

import pytest
import torch

from torch_flash import (
    CubicInteractionFitSystem,
    build_cubic_interaction_models,
    component_set,
    peng_robinson_1978,
    predictive_peng_robinson_1978,
)
from torch_flash.fitting import fit_parameters, phase_equilibrium_residual


@pytest.mark.parametrize("optimizer", ["sgd", "adam", "adamw", "lbfgs"])
def test_reuse_preserves_differentiated_loss_and_best_iterate(optimizer):
    def fit(**options):
        parameter = torch.nn.Parameter(torch.tensor(0.6, dtype=torch.float64))
        coordinate = parameter.new_tensor(1.5, requires_grad=True)
        calls = 0

        def objective():
            nonlocal calls
            calls += 1
            # Fitting a derivative requires a fresh differentiable graph at
            # each new parameter value, including after a rejected minimum.
            energy = parameter.sin() * coordinate.square()
            (slope,) = torch.autograd.grad(energy, coordinate, create_graph=True)
            return (slope - 1.0).square()

        result = fit_parameters(
            [parameter],
            objective,
            optimizer=optimizer,
            max_iterations=10,
            learning_rate=0.12,
            tolerance=0,
            **options,
        )
        assert result.final_loss == min(result.losses) == float(objective().detach())
        return result, parameter.detach(), calls - 1

    fitted, value, calls = fit()
    baseline, original, previous_calls = fit(reuse_loss=False)
    assert fitted == baseline
    torch.testing.assert_close(value, original, atol=0, rtol=0)
    if optimizer == "lbfgs":
        assert calls == previous_calls
    else:
        assert previous_calls == 1 + 2 * fitted.iterations
        assert calls == 2 + fitted.iterations


def test_stateful_opt_out_restores_initial_point_without_final_backward():
    parameter = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
    evaluations, backward_calls = [], []

    def objective():
        # Varying observations make a second evaluation at the same point
        # distinguishable from differentiation of the accepted graph.
        index = len(evaluations)
        evaluations.append(float(parameter.detach()))
        loss = parameter.square() + index
        loss.register_hook(lambda _: backward_calls.append(index))
        return loss

    result = fit_parameters(
        [parameter],
        objective,
        optimizer="sgd",
        learning_rate=0.25,
        no_improvement_patience=2,
        reuse_loss=False,
    )
    assert result.stopping_reason == "patience"
    assert evaluations == [1.0, 1.0, 0.5, 0.5, 0.25]
    assert backward_calls == [1, 3]
    assert result.losses == (1.0, 2.25, 4.0625)
    assert float(parameter.detach()) == result.final_loss == 1.0


def test_shared_interactions_preserve_higher_derivatives():
    components = component_set(("methane", "ethane", "n_butane"), dtype=torch.float64)
    system = CubicInteractionFitSystem(components, (2, 0, 1), ())
    parameters = torch.tensor([0.03, -0.01, 0.04, 0.02], dtype=torch.float64)

    def matrices(values):
        (model,) = build_cubic_interaction_models(
            peng_robinson_1978,
            (system,),
            values,
            kij_pairs=((0, 2), (2, 0), (1, 0)),
            lij_pairs=((1, 2),),
        )
        return torch.stack((model.mixing.kij, model.mixing.lij))

    def expected(values):
        a, b, c, d = values.unbind()
        z = a.new_zeros(())
        kij = torch.stack((z, a + b, z, a + b, z, c, z, c, z))
        lij = torch.stack((z, z, d, z, z, z, d, z, z))
        return torch.stack((kij, lij)).reshape(2, 3, 3)

    def loss(mapping):
        return lambda values: mapping(values).sin().square().sum()

    torch.testing.assert_close(matrices(parameters), expected(parameters), rtol=0, atol=0)
    for derivative in (torch.func.grad, torch.func.hessian):
        actual = derivative(loss(matrices))(parameters)
        target = derivative(loss(expected))(parameters)
        torch.testing.assert_close(actual, target, rtol=1e-14, atol=1e-16)


def test_chunked_sensitivity_keeps_order_and_last_partial_block():
    from torch_flash.fitting import _sensitivity_matrix

    components = component_set(("methane", "n_butane"), dtype=torch.float64)
    system = CubicInteractionFitSystem(components, (0, 1), ())
    parameters = torch.tensor([0.03, 0.01], dtype=torch.float64, requires_grad=True)
    temperatures = torch.linspace(300.0, 415.0, 259, dtype=torch.float64)
    volumes = torch.linspace(0.001, 0.0004, 259, dtype=torch.float64)

    def pressures(values):
        (model,) = build_cubic_interaction_models(
            peng_robinson_1978, (system,), values, kij_pairs=((0, 1),), lij_pairs=((0, 1),)
        )
        return model.pressure(temperatures, volumes, values.new_tensor([0.65, 0.35]))

    full = _sensitivity_matrix(pressures(parameters), parameters, None)
    blocks = _sensitivity_matrix(pressures(parameters), parameters, 128)
    torch.testing.assert_close(blocks, full, rtol=0, atol=0)
    torch.testing.assert_close(blocks, torch.func.jacfwd(pressures)(parameters), rtol=2e-12, atol=0)


def test_fugacity_fit_shares_predictive_terms_per_phase_pair(
    binary_components, monkeypatch, num_regression
):
    model = predictive_peng_robinson_1978(binary_components, trainable=True)
    temperature = torch.tensor([260.0, 270.0, 280.0], dtype=torch.float64, requires_grad=True)
    pressure = temperature.new_tensor([1.0e6, 1.7e6, 2.4e6], requires_grad=True)
    liquid = temperature.new_tensor([[0.46, 0.54], [0.48, 0.52], [0.51, 0.49]], requires_grad=True)
    vapor = temperature.new_tensor([[0.91, 0.09], [0.93, 0.07], [0.96, 0.04]], requires_grad=True)
    state = (temperature, pressure, liquid, vapor)
    group_a, group_b = model.mixing.raw_group_a, model.mixing.raw_group_b
    inputs = (*state, group_a, group_b)
    original = model.mixing.cross_a
    calls = 0

    def counted(*args):
        nonlocal calls
        calls += 1
        return original(*args)

    def derivatives(values):
        objective = values.square().mean()
        results = []
        for order in range(1, 5):
            gradient = torch.autograd.grad(objective, inputs, create_graph=order < 4)
            results.append(gradient)
            # Differentiate each state and parameter response in the temperature direction.
            objective = gradient[0].sum()
        return results

    monkeypatch.setattr(model.mixing, "cross_a", counted)
    actual = phase_equilibrium_residual(model, *state)
    assert calls == 1
    # Evaluate the two phases independently as an oracle for the shared graph.
    liquid_x = liquid / liquid.sum(-1, keepdim=True)
    vapor_x = vapor / vapor.sum(-1, keepdim=True)
    expected = (
        liquid_x.log()
        + model.log_fugacity_coefficients(temperature, pressure, liquid_x, "liquid")
        - vapor_x.log()
        - model.log_fugacity_coefficients(temperature, pressure, vapor_x, "vapor")
    )
    assert calls == 3
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    observed = derivatives(actual)
    torch.testing.assert_close(observed, derivatives(expected), rtol=2e-12, atol=5e-14)
    assert all(g.abs().sum() > 0 for g in observed[0][-2:])

    # Scale all group A pressures by a dimensionless factor. At step 1e-4
    # the central difference balances truncation and cancellation in the loss.
    step = 1e-4
    with torch.no_grad():
        initial = group_a.clone()
        group_a.copy_(initial * (1.0 + step))
        plus = phase_equilibrium_residual(model, *state).square().mean()
        group_a.copy_(initial * (1.0 - step))
        minus = phase_equilibrium_residual(model, *state).square().mean()
    assert calls == 5  # Recompute once for each new set of interactions.
    torch.testing.assert_close(
        observed[0][-2] @ initial, (plus - minus) / (2.0 * step), rtol=5e-8, atol=0.0
    )
    num_regression.check(
        {
            "temperature_K": temperature.detach().numpy(),
            "pressure_Pa": pressure.detach().numpy(),
            "methane": actual[:, 0].detach().numpy(),
            "n_butane": actual[:, 1].detach().numpy(),
            "loss_gradient_per_K": observed[0][0].detach().numpy(),
        },
        default_tolerance={"rtol": 2e-12, "atol": 5e-14},
    )


def test_pr78_parameter_trajectory(num_regression):
    components = component_set(("methane", "n_butane"), dtype=torch.float64)
    system = CubicInteractionFitSystem(components, (0, 1), ())
    values = torch.nn.Parameter(torch.tensor([0.04, -0.02], dtype=torch.float64))
    temperature = values.new_tensor([305.0, 330.0, 350.0, 375.0])
    volume = values.new_tensor([0.001, 0.0006, 0.0005, 0.0004])
    x = values.new_tensor([[0.6, 0.4], [0.5, 0.5], [0.7, 0.3], [0.4, 0.6]])
    target = peng_robinson_1978(components).pressure(temperature, volume, x)

    def objective():
        (model,) = build_cubic_interaction_models(
            peng_robinson_1978, (system,), values, kij_pairs=((0, 1),), lij_pairs=((0, 1),)
        )
        return (model.pressure(temperature, volume, x) / target - 1).square().mean()

    result = fit_parameters(
        [values], objective, max_iterations=12, learning_rate=0.005, tolerance=0
    )
    assert result.final_loss == min(result.losses) == float(objective().detach())
    assert result.final_loss < result.losses[0]
    num_regression.check(
        {"loss": result.losses, "selected_parameter": values.detach().numpy()},
        default_tolerance={"rtol": 2e-12, "atol": 1e-16},
    )
