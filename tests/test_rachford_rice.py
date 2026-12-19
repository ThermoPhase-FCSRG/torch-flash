"""Rachford-Rice balances, implicit derivatives and NumPy compatibility."""

from __future__ import annotations

import sys
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from torch_flash import rachford_rice
from torch_flash.material_balance.rachford_rice import rachford_rice_numpy

DTYPE = torch.float64


def test_rachford_rice_known_solution_and_gradient():
    composition = torch.tensor([0.4, 0.6], dtype=torch.float64)
    k_values = torch.tensor([2.0, 0.5], dtype=torch.float64, requires_grad=True)
    result = rachford_rice(composition, k_values)
    torch.testing.assert_close(result.vapor_fraction, torch.tensor(0.2, dtype=torch.float64))
    torch.testing.assert_close(result.liquid_fraction, torch.tensor(0.8, dtype=torch.float64))
    torch.testing.assert_close(
        result.liquid_composition.sum(),
        composition.new_tensor(1.0),
    )
    torch.testing.assert_close(
        result.vapor_composition.sum(),
        composition.new_tensor(1.0),
    )
    result.vapor_fraction.backward()
    assert k_values.grad is not None
    assert torch.isfinite(k_values.grad).all()
    assert bool(result.converged)


def test_rachford_rice_batch_and_bisection_path():
    composition = torch.tensor([[0.4, 0.6], [0.6, 0.4]], dtype=torch.float64)
    k_values = torch.tensor([[2.0, 0.5], [4.0, 0.25]], dtype=torch.float64)
    result = rachford_rice(composition, k_values, max_iterations=100)
    assert result.vapor_fraction.shape == (2,)
    assert bool(result.converged.all())
    assert result.iterations > 0
    with pytest.raises(ValueError, match="strictly positive"):
        rachford_rice(
            torch.tensor([0.4, 0.6]),
            torch.tensor([2, 0]),
        )


def test_rachford_rice_validation(subtests):
    feed = torch.tensor([0.5, 0.5])
    invalid_ratios = (
        ([2.0], "same shape"),
        ([2.0, 0.0], "strictly positive"),
        ([2.0, float("nan")], "finite"),
        ([2.0, 3.0], "Kmin"),
        ([0.2, 0.3], "Kmin"),
    )
    for ratios, message in invalid_ratios:
        with subtests.test(k=ratios), pytest.raises(ValueError, match=message):
            rachford_rice(feed, torch.tensor(ratios))


def test_numpy_contest_wrapper_signature_and_errors():
    iterations, vapor, liquid, beta_v, beta_l = rachford_rice_numpy(
        np.array([0.4, 0.6]),
        np.array([2.0, 0.5]),
    )
    assert iterations == 1
    np.testing.assert_allclose(vapor.sum(), 1.0, rtol=0.0, atol=1.0e-15)
    np.testing.assert_allclose(liquid.sum(), 1.0, rtol=0.0, atol=1.0e-15)
    np.testing.assert_allclose(beta_v + beta_l, 1.0)
    with pytest.raises(ValueError, match="one-dimensional"):
        rachford_rice_numpy(np.ones((1, 2)), np.ones(2))
    with pytest.raises(ValueError, match="finite root"):
        rachford_rice_numpy(np.array([0.5, 0.5]), np.array([2.0, 3.0]))


def test_numpy_compensated_split_and_extended_precision_fallback(monkeypatch):
    solver = import_module("torch_flash.material_balance.rachford_rice")
    native = solver._native
    # Unnormalized feeds, negative flashes on either side, a neutral component
    # and a trace component whose phase fraction cannot be found by subtraction.
    feeds = np.array([[1.0, 2.0, 7.0], [8.0, 1.0, 1.0], [1.0, 4.0, 5.0]])
    ratios = np.array([2.0, 1.0, 0.5])
    monkeypatch.setattr(solver, "_native", None)
    references = [rachford_rice_numpy(z, ratios) for z in feeds]
    assert references[0][3] < 0 and references[1][3] > 1

    calls = []

    def solve(z, k):
        calls.append(z)
        if native is None:
            return references[len(calls) - 1]
        split = native.rachford_rice_numpy(z, k)
        assert split is not None
        return split

    kernel = SimpleNamespace(rachford_rice_numpy=solve)
    monkeypatch.setattr(solver, "_native", kernel)
    for z, expected in zip(feeds, references, strict=True):
        actual = rachford_rice_numpy(z, ratios)
        for value, reference in zip(actual, expected, strict=True):
            np.testing.assert_allclose(value, reference, rtol=3e-16, atol=0)
    np.testing.assert_array_equal(calls, feeds / feeds.sum(axis=1, keepdims=True))
    # A portable checkout must also exercise a declined native correction.
    if native is None:
        kernel.rachford_rice_numpy = lambda *_: None
    else:
        monkeypatch.setattr(solver, "_native", native)

    # At V = 0 the two contributions to Eq. (6) cancel exactly in binary64.
    # A small absolute residual alone could put this state on the wrong side.
    weight = 2**27 - 1
    ratios = np.array([1.0 - 2.0**-50, 1.0 + weight * 2.0**-50])
    split = rachford_rice_numpy(np.array([weight, 1.0]), ratios)
    assert split[3:] == (0.0, 1.0)

    # Retain the K relation even when a vapor mole fraction is subnormal.
    ratios = np.array([0.5, 2.0e-298, 5.0])
    _, y, x, _, _ = rachford_rice_numpy(np.array([0.5, 1.0e-12, 0.5]), ratios)
    assert 0 < y[1] < np.finfo(float).tiny and y[1] == ratios[1] * x[1]

    trace = np.array([1.0 - 1e-13, 1e-13])
    split = rachford_rice_numpy(trace, np.array([2.0, 1e-13]))
    assert split[4] > 0 and split[4] != 1.0 - split[3]
    np.testing.assert_allclose(split[3] * split[1] + split[4] * split[2], trace, rtol=1e-15, atol=0)


def test_native_balance_rejects_incompatible_buffers_and_unsafe_roots():
    native = import_module("torch_flash.material_balance.rachford_rice")._native
    if native is None:
        pytest.skip("requires the native CPU material balance")

    # The bindings borrow raw contiguous arrays. Check their independent bounds
    # even though the public API already validates the component dimension.
    z = np.array([0.25, 0.25, 0.5])
    k = np.array([0.5, 1.0, 2.0])
    for feed, ratios in ((z[0], k), (z, k[None]), (z[:1], k[:1]), (z, k[:2])):
        assert native.rachford_rice_numpy(feed, ratios) is None
        assert native.rachford_rice(feed, ratios, 1e-13, 100) is None
        assert native.rachford_rice_binary(feed, ratios, 1e-13, 100) is None
    assert native.rachford_rice(z, k, 1e-13, 0) is None
    # With no volatile component, bisection approaches a singular 0/0 term.
    # Keep the regular row and mark only the missing root for a tensor retry.
    values, _ = native.rachford_rice([z, [0, 0.5, 0.5]], [k, k], 1e-13, 100)
    assert np.isfinite(values[0]) and np.isnan(values[1])
    assert native.rachford_rice_binary(z, k, 1e-13, 100) is None
    assert native.rachford_rice_binary(z[:2], k[::2], 1e-13, 0) is None

    # Binary inputs reach the fused kernel before public validation. A bad
    # row after a valid one must decline the entire buffer for a tensor check.
    for invalid in (
        [-1.0, 2.0],
        [2.0, -1.0],
        [0.0, 0.0],
        [np.nan, 1.0],
        [1.0, np.inf],
        [1e308, 1e308],
    ):
        assert native.rachford_rice_binary([[1, 1], invalid], [[2, 0.5]] * 2, 1e-13, 3) is None
    for invalid in ([0, 2], [2, 0], [np.inf, 0.5], [0.5, np.inf], [0.5, np.nan], [1, 2], [0.5, 1]):
        assert native.rachford_rice_binary([[1, 1]] * 2, [[2, 0.5], invalid], 1e-13, 3) is None

    # Unbracketed splits, missing components, a root indistinguishable from
    # either pole, an overflowing slope, and subnormal phase compositions.
    for feed, ratios in (
        (z, k + 1.0),
        (z, k / 3.0),
        ([0.5, 0.0, 0.5], k),
        ([1.0, 1e-17], [0.5, 2.0]),
        # At the rounded lower pole V = -1/7, the exact 1 + 7V is 2**-54.
        ([1.0, 2.0**-54 / 15.0], [0.5, 8.0]),
        ([1e-20, 1.0], [1e-20, 1e15]),
        ([1.0, 1e-30], [1e-30, 1e200]),
        ([0.5, 1e-12, 0.5], [0.5, 2e298, 5.0]),
        ([0.5, 1e-30, 0.5], [0.5, 2e298, 5.0]),
        ([0.5, 1e-30, 0.5], [0.5, 2e-298, 5.0]),
    ):
        assert native.rachford_rice_numpy(feed, ratios) is None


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
    values, tangent = torch.func.jvp(_fields, (point,), (direction,))
    torch.testing.assert_close(tangent, jacobian @ direction, rtol=2e-13, atol=2e-14)
    # The residual is at roundoff. A centered perturbation of 1e-6 amplifies
    # that noise by about six orders of magnitude in the numerical Jacobian.
    assert torch.autograd.gradcheck(_fields, point, check_forward_ad=True, atol=3e-9, rtol=1e-7)
    seed = torch.linspace(-1, 1, values.numel(), dtype=DTYPE, requires_grad=True)
    assert torch.autograd.gradgradcheck(
        _fields, point, grad_outputs=seed, check_fwd_over_rev=True, atol=5e-9, rtol=2e-7
    )


@pytest.fixture
def ternary_bank():
    """Independent rows covering negative flashes and an exact initial root."""
    return torch.tensor(
        [
            [0.2, 0.6, 0.2, 2.0, 0.5, 1.0],
            [0.3, 0.5, 0.2, 3.0, 0.1, 0.8],
            [2.0, 2.0, 1.0, 2.0, 0.5, 1.0],
            [0.6, 0.2, 0.2, 2.0, 0.5, 1.0],
        ],
        dtype=DTYPE,
        requires_grad=True,
    )


def test_native_search_preserves_implicit_derivatives_and_rechecks_residuals(
    monkeypatch, ternary_bank
):
    solver = import_module("torch_flash.material_balance.rachford_rice")
    native = solver._native
    feed, k = (part.contiguous() for part in ternary_bank.reshape(2, 2, 6).chunk(2, dim=-1))

    def evaluated():
        split = rachford_rice(feed, k)
        assert split.converged.all() and split.residual.abs().max() <= 8 * torch.finfo(DTYPE).eps
        assert split.vapor_fraction[0, 0] < 0 and split.vapor_fraction[1, 1] > 1
        value = split.vapor_fraction.sum()
        derivatives = []
        for _ in range(3):
            dz, dk = torch.autograd.grad(value, (feed, k), create_graph=True)
            derivatives.extend((dz, dk))
            value = dz.sum() + dk.sum()
        return vars(split), derivatives

    monkeypatch.setattr(solver, "_native", None)
    expected = evaluated()
    fractions = expected[0]["vapor_fraction"].detach().numpy()
    iterations = expected[0]["iterations"]
    calls = []

    def search(z, ratios, tolerance, limit):
        calls.append(limit)
        np.testing.assert_array_equal(z, (feed / feed.sum(dim=-1, keepdim=True)).detach().numpy())
        np.testing.assert_array_equal(ratios, k.detach().numpy())
        if native is None:
            return fractions, iterations
        result = native.rachford_rice(z, ratios, tolerance, limit)
        assert result is not None
        return result

    kernel = SimpleNamespace(rachford_rice=search)
    monkeypatch.setattr(solver, "_native", kernel)
    torch.testing.assert_close(evaluated(), expected, rtol=2e-13, atol=2e-14)
    # A function transform must stay on the tensor path, even for contiguous data.
    _, tangent = torch.func.jvp(
        lambda q: rachford_rice(feed, q).vapor_fraction, (k,), (torch.ones_like(k),)
    )
    torch.testing.assert_close(tangent, expected[1][1].sum(-1), rtol=2e-13, atol=2e-14)
    assert calls == [100]

    # A stale binary, an unresolved search, or a different summation order
    # cannot prevent an independent PyTorch solve on the original data.
    kernel.rachford_rice = lambda *_: None
    torch.testing.assert_close(evaluated(), expected, rtol=0, atol=0)
    # Every native row can exhaust its budget. Restart the whole tensor
    # search when there are no accepted proposals to retain.
    kernel.rachford_rice = lambda *_: (np.full_like(fractions, np.nan), 1)
    torch.testing.assert_close(evaluated(), expected, rtol=0, atol=0)
    kernel.rachford_rice = lambda *_: (np.full_like(fractions, 0.5), iterations)
    torch.testing.assert_close(evaluated(), expected, rtol=0, atol=0)
    packaged = "_torch_flash_portable_v1._torch_flash_cubic_v1"
    monkeypatch.setitem(sys.modules, "_torch_flash_cubic_v1", SimpleNamespace())
    monkeypatch.setitem(sys.modules, packaged, kernel)
    assert solver._load_native() is kernel
    monkeypatch.setitem(sys.modules, packaged, None)
    assert solver._load_native() is None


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


def test_ternary_fraction_and_sensitivity_bank(num_regression, ternary_bank):
    point = ternary_bank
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


def test_rachford_rice_reports_the_last_evaluated_fraction():
    composition = torch.tensor([[0.4, 0.6, 0.0], [0.3, 0.5, 0.2]], dtype=torch.float64)
    ratios = composition.new_tensor([[2.0, 0.5, 1.0], [3.0, 0.1, 0.8]])
    with pytest.raises(ValueError, match="max_iterations"):
        rachford_rice(composition, ratios, max_iterations=0)
    result = rachford_rice(composition, ratios, max_iterations=1)
    assert result.iterations == 1
    assert result.converged.tolist() == [True, False]
    residual = (result.vapor_composition - result.liquid_composition).sum(dim=-1)
    torch.testing.assert_close(result.residual, residual, atol=2e-16, rtol=0.0)


def test_binary_rachford_rice_fractions_and_permutation():
    # Two equilibrium compositions are x = (1/3, 2/3), y = (2/3, 1/3).
    # The outer feeds require mathematically valid negative flashes.
    composition = torch.tensor([[0.2, 0.8], [0.4, 0.6], [0.8, 0.2]], dtype=torch.float64)
    ratios = composition.new_tensor([2.0, 0.5]).expand_as(composition)
    for feed, k_values in ((composition, ratios), (composition.flip(-1), ratios.flip(-1))):
        result = rachford_rice(feed, k_values)
        assert result.iterations == 1
        assert bool(result.converged.all())
        expected = feed.new_tensor([-0.4, 0.2, 1.4])
        torch.testing.assert_close(result.vapor_fraction, expected, atol=5e-16, rtol=0.0)
        balance = (
            result.liquid_fraction[:, None] * result.liquid_composition
            + result.vapor_fraction[:, None] * result.vapor_composition
        )
        torch.testing.assert_close(balance, feed, atol=3e-16, rtol=0.0)


def test_binary_native_dispatch_preserves_every_reported_value(monkeypatch):
    solver = import_module("torch_flash.material_balance.rachford_rice")
    native = solver._native
    # Negative flashes on either side, one Newton correction after the
    # explicit estimate, and trace feeds at both ends of the bracket.
    feed = torch.tensor(
        [[[1, 4], [4, 1]], [[987, 13], [2, 3]], [[1e-25, 1], [1, 1e-25]]], dtype=DTYPE
    )
    ratios = feed.new_tensor([2.0, 0.5]).expand_as(feed).contiguous()
    ratios[1, 0, 1] = 0.25
    monkeypatch.setattr(solver, "_native", None)
    expected = rachford_rice(feed, ratios, max_iterations=3)
    assert expected.converged.tolist() == [[True, True], [True, True], [False, False]]
    assert expected.vapor_fraction[0, 0] < 0 and expected.vapor_fraction[0, 1] > 1
    assert expected.vapor_fraction[2].tolist() == [-0.8125, 1.8125]
    calls = []

    def binary(z, k, tolerance, limit):
        calls.append(limit)
        np.testing.assert_array_equal(z, feed.numpy())
        np.testing.assert_array_equal(k, ratios.numpy())
        if native is not None:
            result = native.rachford_rice_binary(z, k, tolerance, limit)
            assert result is not None
            return result
        return (
            expected.vapor_fraction.numpy(),
            expected.liquid_fraction.numpy(),
            expected.liquid_composition.numpy(),
            expected.vapor_composition.numpy(),
            expected.converged.numpy(),
            expected.residual.numpy(),
            expected.iterations,
        )

    kernel = SimpleNamespace(rachford_rice_binary=binary)
    monkeypatch.setattr(solver, "_native", kernel)
    actual = rachford_rice(feed, ratios, max_iterations=3)
    torch.testing.assert_close(vars(actual), vars(expected), rtol=0, atol=0)
    # A dual tensor need not require gradients or run under a torch.func transform.
    # At fixed total moles, this transfer has dV = 3 / (1 + 4).
    direction = feed.new_tensor([1.0, -1.0])
    with torch.no_grad(), torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(feed[0, 0], direction)
        split = rachford_rice(dual, ratios[0, 0])
        tangent = torch.autograd.forward_ad.unpack_dual(split.vapor_fraction).tangent
        torch.testing.assert_close(tangent, feed.new_tensor(3.0 / 5.0), atol=1e-15, rtol=0)
    assert calls == [3]

    kernel.rachford_rice_binary = lambda *_: None
    clipped = rachford_rice(feed.new_tensor([-1e-15, 1]), ratios[0, 0], max_iterations=1)
    assert clipped.liquid_composition[0] == 0 and not clipped.converged
    with pytest.raises(ValueError, match="negative mole fractions"):
        rachford_rice(feed.new_tensor([-1e-12, 1]), ratios[0, 0])
    # Older cubic extensions still need the same public validation.
    del kernel.rachford_rice_binary
    with pytest.raises(ValueError, match="finite"):
        rachford_rice(feed[0, 0], ratios.new_tensor([np.inf, 0.5]))


def test_binary_rachford_rice_midpoint_preserves_feed_sensitivity():
    # The midpoint is the exact root at an equimolar feed. Its composition
    # derivative still follows the lever rule, dV/dz1 = 1 / (y1 - x1).
    composition = torch.tensor([0.5, 0.5], dtype=torch.float64, requires_grad=True)
    ratios = torch.tensor([2.0, 0.5], dtype=torch.float64, requires_grad=True)

    def vapor_fraction(feed, k_values):
        return rachford_rice(feed, k_values).vapor_fraction

    gradient = torch.autograd.grad(vapor_fraction(composition, ratios), composition)[0]
    torch.testing.assert_close(gradient[0] - gradient[1], composition.new_tensor(3.0))
    assert torch.autograd.gradcheck(vapor_fraction, (composition, ratios))
    assert torch.autograd.gradgradcheck(vapor_fraction, (composition, ratios))


def test_binary_rachford_rice_trace_feed_starts_away_from_pole(monkeypatch):
    # The closed-form estimate rounds to the lower denominator pole.
    composition = torch.tensor([1e-25, 1.0], dtype=torch.float64)
    ratios = composition.new_tensor([2.0, 0.5])
    result = rachford_rice(composition, ratios, max_iterations=1)
    assert not bool(result.converged)
    assert -1.0 < result.vapor_fraction < 2.0
    assert torch.isfinite(result.residual)

    # Even the last representable interior point misses the residual tolerance.
    # Rounding a bisection onto either pole would divide by zero for a trace
    # component and produce 0/0 if that component is entirely absent.
    feed = composition.new_tensor([[1e-25, 1], [1, 1e-25], [0, 1], [1, 0]])
    k = ratios.expand_as(feed).contiguous()
    actual = rachford_rice(feed, k, max_iterations=100)
    solver = import_module("torch_flash.material_balance.rachford_rice")
    monkeypatch.setattr(solver, "_native", None)
    expected = rachford_rice(feed, k, max_iterations=100)
    assert not expected.converged.any()
    assert ((-1.0 < expected.vapor_fraction) & (expected.vapor_fraction < 2.0)).all()
    assert torch.isfinite(expected.residual).all()
    assert torch.isfinite(expected.liquid_composition).all()
    assert torch.isfinite(expected.vapor_composition).all()
    torch.testing.assert_close(vars(actual), vars(expected), rtol=0, atol=0)


def test_whitson_appendix_b_problem_15_rachford_rice():
    result = rachford_rice(
        torch.tensor([0.20, 0.32, 0.48], dtype=torch.float64),
        torch.tensor([9.208, 1.439, 0.358], dtype=torch.float64),
    )
    # Table B-20 gives 0.48242, while its three-decimal K values solve to
    # 0.48291; the difference is the expected loss from the printed rounding.
    assert float(result.vapor_fraction) == pytest.approx(0.4829102182, abs=2.0e-10)
    assert abs(float(result.vapor_fraction) - 0.48242) < 5.0e-4
    torch.testing.assert_close(
        result.liquid_composition,
        torch.tensor([0.0403, 0.2641, 0.6956], dtype=torch.float64),
        atol=1.3e-4,
        rtol=0.0,
    )
    torch.testing.assert_close(
        result.vapor_composition,
        torch.tensor([0.3713, 0.3800, 0.2487], dtype=torch.float64),
        atol=4.5e-4,
        rtol=0.0,
    )


def test_mixed_batch_retries_only_rejected_rows_and_preserves_derivatives(monkeypatch):
    solver = import_module("torch_flash.material_balance.rachford_rice")
    native = solver._native
    # Exact initial root, regular root, singular root and a trace at the pole.
    feed = torch.tensor(
        [[2, 2, 1], [0.3, 0.5, 0.2], [0, 0, 1], [1e-25, 1, 0]],
        dtype=DTYPE,
        requires_grad=True,
    )
    k = feed.new_tensor([[2, 0.5, 1], [3, 0.1, 0.8], [2, 0.5, 1], [2, 0.5, 1]], requires_grad=True)

    def evaluate():
        split = rachford_rice(feed, k, max_iterations=8)
        assert split.iterations == 8 and split.converged.tolist() == [True, True, True, False]
        value = split.vapor_fraction.sum()
        derivatives = []
        for _ in range(3):
            dz, dk = torch.autograd.grad(value, (feed, k), create_graph=True)
            derivatives.extend((dz, dk))
            value = dz.sum() + dk.sum()
        return vars(split), derivatives

    monkeypatch.setattr(solver, "_native", None)
    expected = evaluate()

    # The fourth row cannot be resolved in the native iteration budget.
    def search(z, ratios, tol, limit):
        if native is not None:
            result = native.rachford_rice(z, ratios, tol, limit)
            assert result is not None and np.isnan(result[0][-1])
            return result
        proposal = expected[0]["vapor_fraction"].detach().numpy().copy()
        proposal[-1] = np.nan
        return proposal, 8

    kernel = SimpleNamespace(rachford_rice=search)
    monkeypatch.setattr(solver, "_native", kernel)
    torch.testing.assert_close(evaluate(), expected, atol=2e-14, rtol=2e-13)
    # A zero residual tolerance and a collapsed bracket still require an
    # explicit failure. No AD graph is requested for this search.
    result = rachford_rice(feed.detach(), k.detach(), tolerance=0, max_iterations=100)
    assert result.iterations == 100 and not result.converged[-1]
    assert torch.isfinite(result.residual).all()
