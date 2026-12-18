"""Implicit derivatives of the multicomponent Rachford-Rice equation."""

import pytest
import torch

from torch_flash.material_balance import rachford_rice

DTYPE = torch.float64


def _split(point, budget=100):
    feed, ratios = point.chunk(2, dim=-1)
    return rachford_rice(feed, ratios, max_iterations=budget)


def _fields(point):
    split = _split(point)
    return torch.cat(
        (
            split.vapor_fraction[..., None],
            split.liquid_fraction[..., None],
            split.liquid_composition,
            split.vapor_composition,
            split.residual[..., None],
        ),
        dim=-1,
    )


@pytest.mark.parametrize(
    "coordinates",
    (
        [2.0, 2.0, 1.0, 2.0, 0.5, 1.0],  # Exact root at the initial midpoint.
        [0.2, 0.6, 0.2, 2.0, 0.5, 1.0],  # Negative vapor fraction.
        [0.3, 0.5, 0.2, 3.0, 0.1, 0.8],
        [0.15, 0.2, 0.32, 0.1, 0.23, 3.2, 2.1, 1.3, 0.27, 0.1],
    ),
)
def test_phase_jacobians_and_second_derivatives(coordinates):
    point = torch.tensor(coordinates, dtype=DTYPE, requires_grad=True)
    assert _split(point).converged
    jacobian = torch.func.jacrev(_fields)(point)
    torch.testing.assert_close(torch.func.jacfwd(_fields)(point), jacobian, rtol=2e-13, atol=2e-14)
    direction = torch.linspace(-0.3, 0.2, point.numel(), dtype=DTYPE)
    _, tangent = torch.func.jvp(_fields, (point,), (direction,))
    torch.testing.assert_close(tangent, jacobian @ direction, rtol=2e-13, atol=2e-14)
    # The residual is at roundoff. A centered perturbation of 1e-6 amplifies
    # that noise by about six orders of magnitude in the numerical Jacobian.
    assert torch.autograd.gradcheck(_fields, point, check_forward_ad=True, atol=3e-9, rtol=1e-7)
    seed = torch.linspace(-1, 1, _fields(point).numel(), dtype=DTYPE, requires_grad=True)
    assert torch.autograd.gradgradcheck(
        _fields, point, grad_outputs=seed, check_fwd_over_rev=True, atol=5e-9, rtol=2e-7
    )


def test_exact_midpoint_has_nonzero_feed_and_unit_k_sensitivities():
    feed = torch.tensor([2.0, 2.0, 1.0], dtype=DTYPE)
    ratios = feed.new_tensor([2.0, 0.5, 1.0])
    result = rachford_rice(feed, ratios)
    assert result.iterations == 1 and result.vapor_fraction == 0.5
    # For K3 = 1, Eq. (6) of Rachford and Rice (1952) gives
    # V = (2 z1 - z2)/(z1+z2). Perturbing K3 also changes V at K3 = 1.
    expected = feed.new_tensor([3 / 8, -3 / 8, 0.0, 0.5, 2.0, 9 / 16])
    point = torch.cat((feed, ratios))
    actual = torch.func.grad(lambda p: _split(p).vapor_fraction)(point)
    torch.testing.assert_close(actual, expected, rtol=0, atol=5e-16)
    with torch.no_grad():
        tangent = torch.func.jacfwd(lambda k: rachford_rice(feed, k).vapor_fraction)(ratios)
    torch.testing.assert_close(tangent, expected[3:], rtol=0, atol=5e-16)


def test_mixed_batch_unresolved_and_singular_rows_keep_update_derivatives():
    data = torch.tensor(
        [
            [2.0, 2.0, 1.0, 2.0, 0.5, 1.0],
            [0.3, 0.5, 0.2, 3.0, 0.1, 0.8],
            [0.0, 0.0, 1.0, 2.0, 0.5, 1.0],
            [0.4, 0.6, 0.0, 2.0, 0.5, 1.0],
        ],
        dtype=DTYPE,
    ).reshape(2, 2, 6)
    expected = _split(data, 1)
    result = _split(data.requires_grad_(), 1)
    assert result.converged.tolist() == [[True, False], [True, True]]
    assert result.iterations == expected.iterations == 1
    for field in vars(expected):
        torch.testing.assert_close(getattr(result, field), getattr(expected, field), rtol=0, atol=0)

    def total(values):
        return _split(values, 1).vapor_fraction.sum()

    def one_update(point):
        feed, k = point.chunk(2)
        # The unconverged row accepts exactly one unbounded Newton update.
        v = 0.5 * ((1 - k.min()).reciprocal() + (1 - k.max()).reciprocal())
        terms = (k - 1) / (1 + v * (k - 1))
        return v + (terms @ feed) / (terms.square() @ feed)

    gradient = torch.func.grad(total)(data)
    torch.testing.assert_close(
        gradient[0, 1], torch.func.grad(one_update)(data[0, 1]), rtol=1e-14, atol=1e-15
    )
    # Only the unit K species is present. F is identically zero at this
    # point, so the solver returns the midpoint determined by the extremes.
    torch.testing.assert_close(
        gradient[1, 0], data.new_tensor([0, 0, 0, 0.5, 2.0, 0]), rtol=0, atol=0
    )
    for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
        torch.testing.assert_close(
            gradient[i, j], torch.func.grad(total)(data[i, j]), rtol=1e-14, atol=1e-15
        )
    hessian = torch.func.hessian(total)(data)
    torch.testing.assert_close(
        hessian, torch.func.jacrev(torch.func.grad(total))(data), rtol=2e-13, atol=1e-14
    )
    assert torch.isfinite(hessian).all()


def test_saved_graph_size_is_independent_of_iterations():
    def storage(z, k):
        sizes = []

        def pack(tensor):
            sizes.append(tensor.numel())
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            result = rachford_rice(z, k)
        assert result.converged
        return result.iterations, sum(sizes)

    k = torch.tensor([2.0, 0.5, 1.0], dtype=DTYPE, requires_grad=True)
    first, small = storage(k.new_tensor([0.4, 0.4, 0.2], requires_grad=True), k)
    last, large = storage(k.new_tensor([0.15, 0.7, 0.15], requires_grad=True), k)
    assert first == 1 and last > first
    assert small == large


def test_ternary_fraction_and_sensitivity_bank(num_regression):
    point = torch.tensor(
        [
            [0.2, 0.6, 0.2, 2.0, 0.5, 1.0],
            [0.3, 0.5, 0.2, 3.0, 0.1, 0.8],
            [2.0, 2.0, 1.0, 2.0, 0.5, 1.0],
            [0.6, 0.2, 0.2, 2.0, 0.5, 1.0],
        ],
        dtype=DTYPE,
        requires_grad=True,
    )
    result = _split(point)
    assert result.converged.all() and result.vapor_fraction[0] < 0 and result.vapor_fraction[-1] > 1
    (gradient,) = torch.autograd.grad(result.vapor_fraction.sum(), point)
    fields = ("dV_dz1", "dV_dz2", "dV_dz3", "dV_dK1", "dV_dK2", "dV_dK3")
    num_regression.check(
        dict(
            vapor_fraction=result.vapor_fraction.detach().numpy(),
            **dict(zip(fields, gradient.T.numpy(), strict=True)),
        ),
        default_tolerance={"rtol": 1e-12, "atol": 1e-14},
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_strided_partial_convergence_preserves_every_reported_value(dtype):
    rng = torch.Generator(device="cpu").manual_seed(3245678)
    z = torch.rand((3, 128), generator=rng, dtype=dtype).T
    k = torch.exp(torch.randn((3, 128), generator=rng, dtype=dtype).T)
    k[:, 0], k[:, -1] = 0.2, 5.0
    assert not z.is_contiguous()
    expected = rachford_rice(z, k, max_iterations=3)
    assert expected.converged.any() and not expected.converged.all()
    result = rachford_rice(z.requires_grad_(), k.requires_grad_(), max_iterations=3)
    for field in vars(expected):
        torch.testing.assert_close(getattr(result, field), getattr(expected, field), rtol=0, atol=0)
    dz, dk = torch.autograd.grad(result.vapor_fraction.sum(), (z, k))
    assert torch.isfinite(dz).all() and torch.isfinite(dk).all()
