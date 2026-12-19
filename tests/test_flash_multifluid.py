"""Verify binary stability and TP flash for the multifluid solver and its derivatives."""

import pytest
import torch

import torch_flash.flash.two_phase as two_phase
from torch_flash import ChemicalState, tangent_plane_stability, two_phase_flash
from torch_flash.eos import eoscg2021, gerg2008, gerg2008_hydrogen_2021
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
    for curvature, gradient in ((-1.0, 0.0), (1.0, 2.0)):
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


def test_binary_helmholtz_splits_match_tensor_bank(num_regression):
    bank = []
    for factory in (gerg2008, gerg2008_hydrogen_2021, eoscg2021):
        for names, coordinates in _CASES:
            model = factory(names)
            state = _state(torch.tensor(coordinates, dtype=DTYPE))
            result = two_phase_flash(model, state, tolerance=1e-12)
            assert result.diagnostics["solver"] == "binary-multifluid"
            assert result.converged and result.nphases == 2
            liquid, vapor = result.phases
            assert 0 < result.phase_fractions[1] < 1 and liquid.molar_volume < vapor.molar_volume
            torch.testing.assert_close(
                liquid.log_fugacities, vapor.log_fugacities, atol=1e-12, rtol=0
            )
            phases = torch.stack((liquid.composition, vapor.composition))
            torch.testing.assert_close(
                result.phase_fractions @ phases, state.composition, rtol=0, atol=3e-15
            )

            wilson = wilson_k_values(model, state.temperature, state.pressure)
            reference = two_phase_flash(
                model, state, initial_k_values=wilson, check_stability=False, tolerance=1e-12
            )
            assert reference.converged and "solver" not in reference.diagnostics
            reference_values = _values(reference)
            torch.testing.assert_close(_values(result), reference_values, rtol=0, atol=2e-12)
            bank.append(reference_values)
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
