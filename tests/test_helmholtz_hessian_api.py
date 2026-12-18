"""Hessians in physical T, density and partial-density coordinates."""

from copy import deepcopy

import pytest
import torch

from torch_flash.eos import eoscg2021, gerg2008
from torch_flash.eos.multiparameter import MultiparameterEOS

_CASES = (
    (gerg2008, ("nitrogen", "carbon_dioxide", "methane"), 325.0, 5300.0),
    (eoscg2021, ("ammonia", "water", "carbon_dioxide"), 480.0, 3200.0),
)


class _TensorEOS(MultiparameterEOS):
    """Use the underlying tensor equations for an independent differentiation."""


def _models(case, trainable=False):
    factory, names, temperature, density = case
    model = factory(names, dtype=torch.float64, device="cpu", trainable=trainable)
    reference = deepcopy(model)
    reference.__class__ = _TensorEOS
    amounts = torch.tensor([0.3, 0.5, 1.2], dtype=torch.float64)
    return model, reference, amounts.new_tensor(temperature), amounts.new_tensor(density), amounts


def _fields(model, t, rho, n):
    partials = rho[..., None] * n / n.sum(-1, keepdim=True)
    return (
        model.alpha_residual_hessian(t, rho, n),
        model.pressure_hessian(t, rho, n),
        model.residual_helmholtz_density_hessian(t, partials),
    )


def _reference(model, t, rho, n):
    # Differentiate scalar tensor equations directly. Use the molar expression
    # rho RT alpha^r for energy per volume, with rho = sum_i rho_i.
    def energy_density(partials):
        density = partials.sum()
        return density * model.gas_constant * t * model.alpha_residual(t, density, partials)

    point = torch.stack((t, rho))
    return (
        torch.func.hessian(lambda q: model.alpha_residual(q[0], q[1], n))(point),
        torch.func.hessian(lambda q: model.pressure(q[0], q[1].reciprocal(), n))(point),
        torch.func.hessian(energy_density)(rho * n / n.sum()),
    )


@pytest.mark.parametrize("case", _CASES)
def test_hessian_broadcast_matches_independent_states(case):
    model, reference, t, rho, n = _models(case)
    t = torch.stack((t, t + 20))[:, None]
    rho = torch.stack((rho, 0.75 * rho, 0.5 * rho))
    # Both axes vary independently. Every row shares one partial-density
    # vector across temperatures, including a state with an absent species.
    n = torch.stack((n, n.flip(0), n.new_tensor([0.2, 0.0, 1.1])))
    actual = _fields(model, t, rho, n)
    rows = [
        _reference(reference, ti, ri, ni) for ti in t[:, 0] for ri, ni in zip(rho, n, strict=True)
    ]
    for field, values in zip(actual, zip(*rows, strict=True), strict=True):
        expected = torch.stack(values).reshape(2, 3, *values[0].shape)
        torch.testing.assert_close(field, expected, rtol=5e-12, atol=1e-18)
        torch.testing.assert_close(field, field.mT, rtol=5e-12, atol=1e-18)


@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("trainable", [False, True])
def test_hessians_preserve_third_derivatives_and_parameter_gradients(case, trainable):
    model, reference, t, rho, n = _models(case, trainable)
    inputs = tuple(q.requires_grad_() for q in (t, rho, n))

    def gradients(eos, evaluate):
        alpha, p, energy = evaluate(eos, *inputs)
        # Rescale both state axes, then express pressure in units of 10 MPa.
        scale = t.new_tensor([300.0, 1e4])
        loss = scale @ (alpha + p / 1e7) @ scale + energy.square().sum()
        variables = inputs
        if trainable:
            variables += (eos.pure_n, eos.departure_n, eos.beta_temperature, eos.gamma_volume)
        return torch.autograd.grad(loss, variables)

    torch.testing.assert_close(
        gradients(model, _fields), gradients(reference, _reference), rtol=5e-12, atol=2e-12
    )


def test_density_hessian_rejects_invalid_component_vectors():
    model, _, t, _, n = _models(_CASES[0])
    for invalid in (n[:2], -n, torch.zeros_like(n)):
        with pytest.raises(ValueError):
            model.residual_helmholtz_density_hessian(t, invalid)


def test_helmholtz_hessian_api_regression(num_regression):
    rows = []
    for case in _CASES:
        model, reference, t, rho, n = _models(case)
        for amounts in (n, n.new_tensor([0.2, 0.0, 1.1])):
            fields = _fields(model, t, rho, amounts)
            expected = _reference(reference, t, rho, amounts)
            torch.testing.assert_close(fields, expected, rtol=5e-12, atol=1e-18)
            # Differentiating P = sum_i rho_i mu_i - A/V at fixed T gives
            # grad(P) = H^r rho + RT, including the ideal-gas contribution.
            partials = (rho * amounts / amounts.sum()).requires_grad_()
            p = reference.pressure(t, partials.sum().reciprocal(), partials)
            (dp,) = torch.autograd.grad(p, partials)
            torch.testing.assert_close(
                fields[2] @ partials + model.gas_constant * t, dp, rtol=5e-12, atol=1e-12
            )
            rows.append(torch.cat([h[[0, 0, 1], [0, 1, 1]] for h in fields]))
    columns = (
        "a_TT",
        "a_Trho",
        "a_rhorho",
        "p_TT",
        "p_Trho",
        "p_rhorho",
        "psi11",
        "psi12",
        "psi22",
    )
    num_regression.check(
        dict(zip(columns, torch.stack(rows).T.numpy(), strict=True)),
        default_tolerance={"rtol": 1e-10, "atol": 1e-18},
    )


def test_compiled_density_hessian_keeps_independent_state_blocks():
    model, reference, t, rho, amounts = _models(_CASES[0])
    densities = rho * amounts / amounts.sum()
    points = torch.stack((densities, 0.8 * densities))
    evaluate = torch.compile(
        model.residual_helmholtz_density_hessian, backend="eager", fullgraph=True
    )
    actual = evaluate(t, points)
    target = torch.stack([_reference(reference, t, point.sum(), point)[2] for point in points])
    torch.testing.assert_close(actual, target, rtol=5e-12, atol=1e-18)
