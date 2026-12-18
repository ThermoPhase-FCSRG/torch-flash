"""Regression and implicit sensitivities of batched Helmholtz density solves."""

import pytest
import torch

from torch_flash.eos import eoscg2021, gerg2008


def _cases():
    # T in K, P in MPa, mole fraction of component 1.
    return (
        (
            gerg2008,
            ("nitrogen", "carbon_dioxide"),
            [[230.0, 2.1, 0.1775], [240.0, 6.0, 0.1775], [255.0, 10.728, 0.1775]],
        ),
        (
            eoscg2021,
            ("carbon_dioxide", "water"),
            [[320.0, 5.0, 0.99], [340.0, 8.5, 0.99], [365.0, 12.0, 0.99]],
        ),
    )


def _state(point):
    t, p, x = point.unbind(1)
    return t, 1e6 * p, torch.stack((x, 1 - x), dim=-1)


def test_density_branches_before_shared_search(num_regression):
    # Snapshot from the original, independent vapor and liquid searches.
    bank = {}
    for factory, names, conditions in _cases():
        model = factory(names)
        t, p, x = _state(torch.tensor(conditions, dtype=torch.float64))
        volumes = {}
        for phase in ("liquid", "vapor", "stable"):
            volume = model.molar_volume(t, p, x, phase)
            torch.testing.assert_close(model.pressure(t, volume, x), p, rtol=2e-12, atol=0)
            bank[f"{factory.__name__}_{phase}_mol_per_m3"] = volume.reciprocal().numpy()
            volumes[phase] = volume
        assert torch.all(volumes["liquid"] <= volumes["vapor"] * (1 + 1e-13))
        assert torch.all(
            (volumes["stable"] == volumes["liquid"]) | (volumes["stable"] == volumes["vapor"])
        )
    num_regression.check(bank, default_tolerance={"rtol": 1e-11, "atol": 0})


@pytest.mark.parametrize(("factory", "names", "conditions"), _cases())
def test_stable_density_gradients_and_curvature(factory, names, conditions):
    model = factory(names)
    point = torch.tensor(conditions, dtype=torch.float64)

    def volumes(current):
        return 1e3 * model.molar_volume(*_state(current), "stable")

    jacobian = torch.func.jacrev(volumes)(point)
    torch.testing.assert_close(jacobian, torch.func.jacfwd(volumes)(point), rtol=1e-10, atol=2e-13)
    hessian = torch.func.hessian(lambda x: volumes(x).sum())(point).reshape(9, 9)
    torch.testing.assert_close(hessian, hessian.T, atol=1e-12, rtol=1e-10)
    direction = point.new_tensor([0.8, 0.03, -0.02]).expand_as(point)
    step = 1e-5
    plus = point + step * direction
    minus = point - step * direction
    centered = (volumes(plus) - volumes(minus)) / (2 * step)
    torch.testing.assert_close(
        jacobian.flatten(1) @ direction.flatten(), centered, atol=1e-10, rtol=1e-7
    )
    gradient = torch.func.grad(lambda x: volumes(x).sum())
    curvature = (gradient(plus) - gradient(minus)) / (2 * step)
    torch.testing.assert_close(
        hessian @ direction.flatten(), curvature.flatten(), atol=1e-9, rtol=1e-7
    )


def test_shared_cold_seeds_have_bounded_detached_workspaces(monkeypatch):
    model = gerg2008(("nitrogen", "carbon_dioxide"), trainable=True)
    t = torch.full((3, 40), 230.0, dtype=torch.float64)
    p = t.new_tensor([2.1e6, 3e6, 4e6])[:, None]
    x = t.new_tensor([0.1775, 0.8225])
    prepare = model._density_residual
    work = []

    def counted(*args):
        evaluate = prepare(*args)

        def residual(log_density):
            if log_density.shape[-1] > 2:
                assert not torch.is_grad_enabled()
                work.append(log_density.numel())
            return evaluate(log_density)

        return residual

    monkeypatch.setattr(model, "_density_residual", counted)
    v = model.molar_volume(t, p, x, "stable")
    assert v.shape == t.shape and v.requires_grad
    # Ten common seeds plus two restarts. Ten centered Newton steps and
    # one residual check per seed are sufficient across the entire batch.
    assert 0 < sum(work) <= 12 * 31 * t.numel()
    assert max(work) < 12 * t.numel()
    torch.testing.assert_close(model.pressure(t, v, x), p.expand_as(t), rtol=2e-12, atol=0)


@pytest.mark.parametrize("temperatures", [[300.0, 320.0], [315.0, 320.0]])
def test_scalar_fallback_preserves_the_density_adjoint(monkeypatch, temperatures):
    model = gerg2008(("methane", "hydrogen"))
    t = torch.tensor(temperatures, dtype=torch.float64)
    p = t.new_tensor([1e5, 2e5])
    x = t.new_tensor([0.5, 0.5])

    def pressure(temperature, volume, composition):
        # The scalar ideal-gas solve is always well defined. Force an
        # undefined adjoint in just the warmer states of the batched search.
        ideal = model.gas_constant * temperature / volume
        if not volume.ndim:
            return ideal
        return ideal / torch.where(temperature > 310.0, 0.0, 1.0)

    monkeypatch.setattr(model, "pressure", pressure)

    def volumes(current):
        return model.molar_volume(current, p, x, "stable")

    expected = torch.diag(model.gas_constant / p)
    for transform in (torch.func.jacrev, torch.func.jacfwd):
        torch.testing.assert_close(transform(volumes)(t), expected, rtol=1e-13, atol=0)
