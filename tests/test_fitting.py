"""Parameter fitting, optimization trajectories and equilibrium sensitivities."""

from __future__ import annotations

import pytest
import torch
from torch import nn

import torch_flash.envelope as envelope
import torch_flash.fitting as fitting_module
from torch_flash import (
    BinaryThreePhaseInvariantBatch,
    CubicInteractionFitSystem,
    build_cubic_interaction_models,
    component_set,
    fit_cubic_phase_transition_interactions,
    peng_robinson_1978,
    predictive_peng_robinson_1978,
)
from torch_flash.fitting import fit_parameters, least_squares_loss, phase_equilibrium_residual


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


@pytest.fixture
def binary_fit_system(binary_components, binary_bubble_270_k):
    point = binary_bubble_270_k
    state = envelope.PhaseTransitionState(
        point.temperature,
        point.pressure,
        point.liquid_composition,
        "liquid-vapor",
    )
    return CubicInteractionFitSystem(binary_components, (0, 1), (state,))


def test_cubic_phase_transition_fit_uses_public_high_level_api(binary_fit_system):
    result = fit_cubic_phase_transition_interactions(
        peng_robinson_1978,
        (binary_fit_system,),
        torch.tensor([0.01], dtype=torch.float64),
        torch.tensor([-0.2], dtype=torch.float64),
        torch.tensor([0.2], dtype=torch.float64),
        kij_pairs=((0, 1),),
        learning_rate=1.0e-3,
        max_iterations=2,
    )

    assert result.parameters.shape == (1,)
    assert len(result.parameter_history) == 3
    assert result.selected_iteration in (0, 1, 2)
    assert result.optimizer_stopping_reason == "iteration-limit"
    assert result.sensitivity_matrix.shape == (1, 1)
    assert result.sensitivity_rank == 1
    assert torch.isfinite(result.parameters).all()


def test_cubic_phase_transition_fit_can_optimize_observed_states_simultaneously(
    binary_fit_system, binary_bubble_270_k
):
    system = binary_fit_system
    reference = binary_bubble_270_k
    temperature = reference.temperature
    composition = reference.liquid_composition
    result = fit_cubic_phase_transition_interactions(
        peng_robinson_1978,
        (system,),
        torch.tensor([0.01], dtype=torch.float64),
        torch.tensor([-0.2], dtype=torch.float64),
        torch.tensor([0.2], dtype=torch.float64),
        kij_pairs=((0, 1),),
        objective="observed-state-fugacity",
        learning_rate=1.0e-2,
        max_iterations=4,
        no_improvement_patience=None,
        parameter_prior_weight=1.0,
    )

    fitted_state = result.fitted_states[0][0]
    fitted_composition = fitted_state.initial_incipient_compositions[0]
    assert result.calibration_objective == "observed-state-fugacity"
    assert result.optimizer == "adam"
    assert result.sensitivity_kind == "observed-state-fugacity"
    assert result.selected_loss <= result.parameter_history[0]
    assert torch.max(torch.abs(fitted_composition - composition)) > 2.0e-3
    assert result.sensitivity_matrix.shape == (2, 1)
    assert torch.isfinite(result.sensitivity_matrix).all()

    def residual(parameter):
        fitted_model = build_cubic_interaction_models(
            peng_robinson_1978,
            (system,),
            parameter,
            kij_pairs=((0, 1),),
        )[0]
        return (
            torch.log(composition)
            + fitted_model.log_fugacity_coefficients(
                temperature,
                reference.pressure,
                composition,
                "liquid",
            )
            - torch.log(fitted_composition)
            - fitted_model.log_fugacity_coefficients(
                temperature,
                reference.pressure,
                fitted_composition,
                "vapor",
            )
        ) / 2.0**0.5

    step = torch.tensor([1.0e-5], dtype=torch.float64)
    finite_difference = (
        residual(result.parameters + step) - residual(result.parameters - step)
    ) / (2.0 * step)
    torch.testing.assert_close(
        result.sensitivity_matrix[:, 0],
        finite_difference,
        rtol=2.0e-5,
        atol=2.0e-7,
    )


def test_cubic_observed_state_seed_and_residual_helpers_cover_fallbacks(
    binary_components,
):
    state = envelope.PhaseTransitionState(
        torch.tensor(270.0, dtype=torch.float64),
        torch.tensor(2.0e6, dtype=torch.float64),
        torch.tensor([0.8, 0.2], dtype=torch.float64),
        "liquid-vapor",
        initial_incipient_compositions=(torch.tensor([0.8, 0.2], dtype=torch.float64),),
    )
    failed_evaluation = envelope.PhaseTransitionEvaluation(
        state,
        state.reference_pressure,
        state.parent_composition[None],
        state.reference_pressure.new_tensor(torch.inf),
        state.reference_pressure.new_tensor(0.0),
        1,
        False,
        False,
    )
    seed = fitting_module._separated_two_phase_seed(
        state,
        failed_evaluation,
        minimum_phase_separation=2.0e-3,
    )
    assert torch.max(torch.abs(seed - state.parent_composition)) > 2.0e-3
    torch.testing.assert_close(seed.sum(), seed.new_tensor(1.0))

    ternary_components = component_set(
        ("methane", "carbon_dioxide", "n_butane"),
        dtype=torch.float64,
    )
    ternary_state = envelope.PhaseTransitionState(
        state.temperature,
        state.reference_pressure,
        torch.tensor([0.4, 0.3, 0.3], dtype=torch.float64),
        "liquid-vapor",
        initial_incipient_compositions=(torch.tensor([0.1, 0.6, 0.3], dtype=torch.float64),),
    )
    ternary_system = CubicInteractionFitSystem(
        ternary_components,
        (0, 1, 2),
        (ternary_state,),
    )
    batch = fitting_module._build_cubic_observed_state_batches(
        (ternary_system,),
        minimum_phase_separation=2.0e-3,
    )[0]
    encoded = fitting_module._encode_separated_composition(
        batch,
        minimum_phase_separation=2.0e-3,
    )
    decoded = fitting_module._decode_separated_composition(
        batch,
        encoded,
        minimum_phase_separation=2.0e-3,
    )
    torch.testing.assert_close(decoded, batch.initial_incipient_composition)

    with pytest.raises(ValueError, match="at least one two-phase"):
        fitting_module._cubic_observed_state_fugacity_loss(
            peng_robinson_1978,
            (CubicInteractionFitSystem(binary_components, (0, 1), ()),),
            (),
            torch.zeros(1, dtype=torch.float64),
            (),
            kij_pairs=((0, 1),),
            lij_pairs=(),
            minimum_phase_separation=2.0e-3,
        )


def test_cubic_fit_batches_three_phase_invariants_and_reports_solver_failure(
    binary_components,
    monkeypatch,
):
    temperature = torch.tensor(270.0, dtype=torch.float64)
    pressure = torch.tensor(2.0e6, dtype=torch.float64)
    phase_compositions = torch.tensor(
        [[0.1, 0.9], [0.5, 0.5], [0.9, 0.1]],
        dtype=torch.float64,
    )
    state = envelope.PhaseTransitionState(
        temperature,
        pressure,
        torch.tensor([0.5, 0.5], dtype=torch.float64),
        "liquid-liquid-vapor",
        initial_three_phase_compositions=(phase_compositions,),
    )
    system = CubicInteractionFitSystem(binary_components, (0, 1), (state,))
    batches = fitting_module._build_cubic_transition_batches((system,))
    model = peng_robinson_1978(binary_components)

    def solved_invariants(
        model,
        temperatures,
        initial_pressures,
        initial_compositions,
        **kwargs,
    ):
        count = temperatures.shape[0]
        return BinaryThreePhaseInvariantBatch(
            temperatures,
            initial_pressures,
            initial_compositions,
            temperatures.new_full((count,), 1.0e-10),
            torch.ones(count, dtype=torch.int64),
            torch.ones(count, dtype=torch.bool),
        )

    monkeypatch.setattr(
        fitting_module,
        "solve_batched_binary_three_phase_invariants",
        solved_invariants,
    )
    evaluation = fitting_module._evaluate_cubic_transition_batches(
        (model,),
        batches,
        tolerance=1.0e-8,
        max_iterations=20,
        minimum_phase_separation=2.0e-3,
    )[0]
    assert evaluation.converged.tolist() == [True]
    torch.testing.assert_close(
        evaluation.phase_separation,
        torch.tensor([0.4], dtype=torch.float64),
    )

    monkeypatch.setattr(
        fitting_module,
        "solve_batched_binary_three_phase_invariants",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("trial state failed")),
    )
    failed = fitting_module._evaluate_cubic_transition_batches(
        (model,),
        batches,
        tolerance=1.0e-8,
        max_iterations=20,
        minimum_phase_separation=2.0e-3,
    )[0]
    assert failed.converged.tolist() == [False]
    assert torch.isnan(failed.pressure).all()
    assert torch.isinf(failed.residual_norm).all()


def test_cubic_interaction_model_and_fit_validate_inputs(binary_components):
    state = envelope.PhaseTransitionState(
        torch.tensor(270.0, dtype=torch.float64),
        torch.tensor(2.0e6, dtype=torch.float64),
        torch.tensor([0.5, 0.5], dtype=torch.float64),
        "liquid-vapor",
    )
    system = CubicInteractionFitSystem(binary_components, (0, 1), (state,))
    parameters = torch.tensor([0.01], dtype=torch.float64)

    invalid_builds = (
        ((system,), torch.tensor([0.01, 0.02]), ((0, 1),), (), "vector"),
        ((), parameters, ((0, 1),), (), "at least one"),
        ((system,), parameters, ((0, 2),), (), "indices"),
        (
            (system,),
            torch.tensor([0.01, 0.02]),
            ((0, 1), (0, 1)),
            (),
            "unique",
        ),
        (
            (CubicInteractionFitSystem(binary_components, (0, 0), (state,)),),
            torch.empty(0, dtype=torch.float64),
            (),
            (),
            "uniquely match",
        ),
    )
    for systems, values, kij_pairs, lij_pairs, match in invalid_builds:
        with pytest.raises(ValueError, match=match):
            build_cubic_interaction_models(
                peng_robinson_1978,
                systems,
                values,
                kij_pairs=kij_pairs,
                lij_pairs=lij_pairs,
            )

    simultaneous = build_cubic_interaction_models(
        peng_robinson_1978,
        (system,),
        torch.tensor([0.01, 0.02], dtype=torch.float64),
        kij_pairs=((0, 1),),
        lij_pairs=((0, 1),),
    )
    assert len(simultaneous) == 1

    common = {
        "constructor": peng_robinson_1978,
        "systems": (system,),
        "initial_parameters": parameters,
        "lower_bounds": torch.tensor([-0.2], dtype=torch.float64),
        "upper_bounds": torch.tensor([0.2], dtype=torch.float64),
        "kij_pairs": ((0, 1),),
        "max_iterations": 1,
    }
    invalid_fits = (
        ({"upper_bounds": torch.tensor([0.2, 0.3], dtype=torch.float64)}, "equally shaped"),
        ({"initial_parameters": torch.tensor([0.3], dtype=torch.float64)}, "strictly inside"),
        (
            {
                "systems": (
                    CubicInteractionFitSystem(
                        binary_components,
                        (0, 1),
                        (
                            envelope.PhaseTransitionState(
                                state.temperature,
                                state.reference_pressure,
                                state.parent_composition,
                                "liquid-liquid-vapor",
                            ),
                        ),
                    ),
                )
            },
            "three-phase fit states require",
        ),
        ({"learning_rate": 0.0}, "controls"),
        ({"no_improvement_patience": 0}, "controls"),
        ({"parameter_prior_weight": -1.0}, "controls"),
        ({"objective": "unknown"}, "objective"),
        ({"optimizer": "unknown"}, "optimizer"),
    )
    for updates, match in invalid_fits:
        arguments = {**common, **updates}
        with pytest.raises(ValueError, match=match):
            fit_cubic_phase_transition_interactions(**arguments)

    empty_system = CubicInteractionFitSystem(binary_components, (0, 1), ())
    with pytest.raises(ValueError, match="at least one phase-transition"):
        fit_cubic_phase_transition_interactions(
            peng_robinson_1978,
            (empty_system,),
            parameters,
            common["lower_bounds"],
            common["upper_bounds"],
            kij_pairs=((0, 1),),
            max_iterations=1,
        )

    three_phase_with_start = envelope.PhaseTransitionState(
        state.temperature,
        state.reference_pressure,
        state.parent_composition,
        "liquid-liquid-vapor",
        initial_three_phase_compositions=(
            torch.tensor(
                [[0.1, 0.9], [0.5, 0.5], [0.9, 0.1]],
                dtype=torch.float64,
            ),
        ),
    )
    with pytest.raises(ValueError, match="only two-phase"):
        fit_cubic_phase_transition_interactions(
            peng_robinson_1978,
            (
                CubicInteractionFitSystem(
                    binary_components,
                    (0, 1),
                    (three_phase_with_start,),
                ),
            ),
            parameters,
            common["lower_bounds"],
            common["upper_bounds"],
            kij_pairs=((0, 1),),
            objective="observed-state-fugacity",
            max_iterations=1,
        )


def test_phase_equilibrium_residual_batches_and_validates_compositions(pedersen_propane_water_hv):
    model = pedersen_propane_water_hv
    temperatures = torch.tensor([369.6, 394.3], dtype=torch.float64)
    pressures = torch.tensor([6.9e5, 20.7e5], dtype=torch.float64)
    liquid = torch.tensor(
        [[1.0 - 5.8e-5, 5.8e-5], [1.0 - 4.4e-4, 4.4e-4]],
        dtype=torch.float64,
    )
    vapor = torch.tensor(
        [[0.133, 0.867], [0.0841, 0.9159]],
        dtype=torch.float64,
    )
    residual = phase_equilibrium_residual(
        model,
        temperatures,
        pressures,
        liquid,
        vapor,
    )

    assert residual.shape == liquid.shape
    assert torch.isfinite(residual).all()
    with pytest.raises(ValueError, match="equal shapes"):
        phase_equilibrium_residual(
            model,
            temperatures[0],
            pressures[0],
            liquid[0],
            torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64),
        )
    with pytest.raises(ValueError, match="positive"):
        phase_equilibrium_residual(
            model,
            temperatures[0],
            pressures[0],
            torch.tensor([0.0, 1.0], dtype=torch.float64),
            vapor[0],
        )


def test_least_squares_and_parameter_fitting():
    prediction = torch.tensor([1.0, 3.0])
    observation = torch.tensor([0.0, 1.0])
    weights = torch.tensor([1.0, 4.0])
    assert least_squares_loss(prediction, observation, scale=2.0).item() == pytest.approx(0.625)
    assert least_squares_loss(
        prediction,
        observation,
        scale=2.0,
        weights=weights,
    ).item() == pytest.approx(2.125)

    parameter = nn.Parameter(torch.tensor(0.0))
    result = fit_parameters(
        [parameter],
        lambda: (parameter - 2.0).square(),
        learning_rate=0.2,
        max_iterations=300,
        tolerance=1.0e-8,
    )
    assert result.losses
    assert result.final_loss < 1.0e-5
    assert result.iterations <= 300
    assert result.stopping_reason == "tolerance"
    unfinished_parameter = nn.Parameter(torch.tensor(0.0))
    unfinished = fit_parameters(
        [unfinished_parameter],
        lambda: (unfinished_parameter - 2.0).square(),
        max_iterations=1,
        tolerance=0.0,
    )
    assert not unfinished.converged
    assert unfinished.stopping_reason == "iteration-limit"
    stalled_parameter = nn.Parameter(torch.tensor(0.0))
    stalled_calls = 0

    def worsening_loss():
        nonlocal stalled_calls
        stalled_calls += 1
        return (stalled_parameter - 2.0).square() + 100.0 * stalled_calls

    stalled = fit_parameters(
        [stalled_parameter],
        worsening_loss,
        learning_rate=0.2,
        max_iterations=20,
        tolerance=0.0,
        no_improvement_patience=1,
    )
    assert stalled.stopping_reason == "patience"
    with pytest.raises(ValueError, match="at least one"):
        fit_parameters([], lambda: torch.tensor(0.0))
    bad = nn.Parameter(torch.tensor(1.0))
    with pytest.raises(ValueError, match="finite scalar"):
        fit_parameters([bad], lambda: torch.tensor([1.0]))
    with pytest.raises(ValueError, match="patience"):
        fit_parameters([bad], lambda: bad.square(), no_improvement_patience=0)
    with pytest.raises(ValueError, match="fitting controls"):
        fit_parameters([bad], lambda: bad.square(), learning_rate=0.0)
    for optimizer, options in (
        ("adamw", {"weight_decay": 0.0}),
        ("sgd", {"momentum": 0.8}),
        ("lbfgs", {}),
    ):
        alternative = nn.Parameter(torch.tensor(0.0))
        alternative_result = fit_parameters(
            [alternative],
            lambda parameter=alternative: (parameter - 2.0).square(),
            optimizer=optimizer,
            learning_rate=0.1,
            max_iterations=10,
            tolerance=0.0,
            **options,
        )
        assert alternative_result.losses[-1] < alternative_result.losses[0]
        assert alternative_result.final_loss == min(alternative_result.losses)
    with pytest.raises(ValueError, match="does not accept"):
        fit_parameters(
            [bad],
            lambda: bad.square(),
            optimizer="lbfgs",
            weight_decay=0.1,
        )
    with pytest.raises(ValueError, match="fitting controls"):
        fit_parameters([bad], lambda: bad.square(), optimizer="unknown")

    adam_calls = 0
    adam_parameter = nn.Parameter(torch.tensor(1.0))

    def nonfinite_adam_loss():
        nonlocal adam_calls
        adam_calls += 1
        return (
            adam_parameter.square()
            if adam_calls == 1
            else adam_parameter * adam_parameter.new_tensor(torch.nan)
        )

    with pytest.raises(ValueError, match="finite scalar"):
        fit_parameters(
            [adam_parameter],
            nonfinite_adam_loss,
            max_iterations=1,
        )

    post_step_calls = 0
    post_step_parameter = nn.Parameter(torch.tensor(1.0))

    def nonfinite_post_step_loss():
        nonlocal post_step_calls
        post_step_calls += 1
        return (
            post_step_parameter.square()
            if post_step_calls <= 2
            else post_step_parameter * post_step_parameter.new_tensor(torch.nan)
        )

    with pytest.raises(ValueError, match="finite scalar"):
        fit_parameters(
            [post_step_parameter],
            nonfinite_post_step_loss,
            max_iterations=1,
        )

    lbfgs_calls = 0
    lbfgs_parameter = nn.Parameter(torch.tensor(1.0))

    def nonfinite_lbfgs_loss():
        nonlocal lbfgs_calls
        lbfgs_calls += 1
        return (
            lbfgs_parameter.square()
            if lbfgs_calls == 1
            else lbfgs_parameter * lbfgs_parameter.new_tensor(torch.nan)
        )

    with pytest.raises(ValueError, match="finite scalar"):
        fit_parameters(
            [lbfgs_parameter],
            nonfinite_lbfgs_loss,
            optimizer="lbfgs",
            max_iterations=1,
        )
