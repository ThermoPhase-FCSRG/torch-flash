"""Joint Helmholtz properties and direct composition derivatives at one state."""

import pytest
import torch

from torch_flash import log_fugacities_tv
from torch_flash.constants import STANDARD_PRESSURE
from torch_flash.eos import _helmholtz_cpu, eoscg2021, gerg2008

_GERG = (gerg2008, ("methane", "nitrogen", "ethane"), 325.0, [780, 130, 90])
_EOSCG = (eoscg2021, ("water", "carbon_dioxide", "ammonia"), 475.0, [180, 1300, 50])
_CASES = (_GERG, _EOSCG)
_LIMITS = {"rtol": 2e-12, "atol": 5e-14}


def _state(case=_GERG, *, trainable=False):
    factory, names, temperature, concentrations = case
    model = factory(names, device="cpu", dtype=torch.float64, trainable=trainable)
    t = model.gas_constant.new_tensor(temperature)
    return model, t, t.new_tensor(concentrations)


def _energy(model, t, volume, n):
    # Differentiate the molar equation on tensor inputs with torch.func.
    total = n.sum()
    return model.gas_constant * t * total * model.alpha_residual(t, total / volume, n)


def _energy_gradient_and_hessian(energy, amounts):
    """Return the reference potentials and their Jacobian in one tensor evaluation."""

    def gradient(q):
        mu = torch.func.grad(energy)(q)
        return mu, mu

    matrix, mu = torch.func.jacfwd(gradient, has_aux=True)(amounts)
    return mu, matrix


def _properties(model, t, c):
    # Differentiate alpha at independent density and mole amounts. At fixed
    # volume, changing any n_i also changes rho by 1/V. This adds rho*alpha_rho
    # to every component of the reduced residual potential (Kunz and Wagner,
    # 2012, Eq. (18) and Table B3). Choose V = 1 m³ so n_i = c_i numerically.
    def pressure(temperature, rho):
        def alpha(density, amounts):
            return model.alpha_residual(temperature, density, amounts)

        (drho, dn), a = torch.func.grad_and_value(alpha, argnums=(0, 1))(rho, c)
        rt = model.gas_constant * temperature
        mu = rt * (a + rho * drho + c.sum() * dn)
        return rt * rho * (1 + rho * drho), (rt * rho * a, mu)

    (dt, drho), (p, (value, mu)) = torch.func.grad_and_value(
        pressure, argnums=(0, 1), has_aux=True
    )(t, c.sum())
    return value, p, mu, dt, drho


def _row(values):
    energy, pressure, mu, dt, drho = values
    return torch.stack((energy, pressure, *mu, dt, drho))


def test_helmholtz_properties_regression(num_regression):
    rows = []
    for case in _CASES:
        model, t, c = _state(case)
        factory, names, *_ = case
        reverse = factory(names[::-1], dtype=t.dtype, device=t.device)
        for concentrations in (c, c * c.new_tensor([1, 0, 1])):
            result = model.residual_helmholtz_properties(t, concentrations)
            torch.testing.assert_close(
                tuple(result), _properties(model, t, concentrations), **_LIMITS
            )
            mirrored = reverse.residual_helmholtz_properties(t, concentrations.flip(0))
            reordered = mirrored._replace(chemical_potentials=mirrored.chemical_potentials.flip(0))
            torch.testing.assert_close(result, reordered, **_LIMITS)
            # The pressure includes the ideal gas contribution even though
            # both the energy density and chemical potentials are residual.
            p = model.gas_constant * t * concentrations.sum()
            p = p + concentrations @ result.chemical_potentials - result.energy_density
            torch.testing.assert_close(result.pressure, p, **_LIMITS)
            rows.append(_row(result))
    fields = ("energy_J_m3", "pressure_Pa", "mu_1", "mu_2", "mu_3", "dp_dT", "dp_drho")
    num_regression.check(
        dict(zip(fields, torch.stack(rows).T.numpy(), strict=True)), default_tolerance=_LIMITS
    )


@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("trainable", [False, True])
def test_joint_property_gradients(case, trainable):
    model, t, c = _state(case, trainable=trainable)
    variables = (t.requires_grad_(), c.requires_grad_())
    if trainable:
        variables += (model.pure_n, model.departure_n, model.gamma_temperature)

    # Scale SI quantities before contraction so that each observable
    # contributes to the objective, including both pressure slopes.
    weights = c.new_tensor([1e-6, -3e-7, 1e-3, 2e-3, -1e-3, -1e-4, 2e-4])

    def derivatives(values):
        objective = _row(values) @ weights
        gradient = torch.autograd.grad(objective, variables, create_graph=True)
        mixed = torch.autograd.grad(gradient[1], variables, c.flip(0))
        return gradient, mixed

    properties = model.residual_helmholtz_properties(t, c)
    expected = _properties(model, t, c)
    torch.testing.assert_close(tuple(properties), expected, **_LIMITS)
    # Reuse the fixed-coefficient graph for the terminal backward. Check each
    # pressure slope separately as their errors could cancel in the weighted sum.
    if not trainable:
        computed, target = _row(properties), _row(expected)
        basis = torch.eye(len(weights), dtype=t.dtype, device=t.device)
        seeds = torch.cat((weights[None, :], basis))
        # Vectorize only the reference. Each actual call must still exercise
        # the scalar terminal backward with the retained graph.
        reference = torch.autograd.grad(
            target, variables, seeds, is_grads_batched=True, retain_graph=True
        )
        for row, weight in enumerate(seeds):
            actual = torch.autograd.grad(computed, variables, weight, retain_graph=True)
            torch.testing.assert_close(actual, tuple(r[row] for r in reference), **_LIMITS)
    torch.testing.assert_close(derivatives(properties), derivatives(expected), **_LIMITS)


@pytest.mark.parametrize("case", _CASES)
def test_composition_operators_through_fourth_order(case):
    model, t, c = _state(case)
    # Independent T, V, n and direction. H_n(A^r) d = H_c(A^r/V) (d/V).
    volume = t.new_tensor(0.0025)
    n = c * volume
    direction = c.new_tensor([-0.12, 0.55, -0.21])
    variables = tuple(v.requires_grad_() for v in (t, volume, n, direction))

    def energy(amounts):
        return _energy(model, t, volume, amounts)

    potentials, hessian = _energy_gradient_and_hessian(energy, n)
    expected = hessian @ direction
    mu = model.residual_chemical_potentials(t, volume, n)
    torch.testing.assert_close(mu, potentials, **_LIMITS)

    def derivatives(product):
        # The first reverse pass covers every product component separately.
        # Check each mixed fourth derivative with one temperature index.
        third, fourth = [], []
        for entry in product.unbind():
            slope = torch.autograd.grad(entry, variables, create_graph=True, retain_graph=True)
            third.append(slope)
            fourth.append(torch.autograd.grad(slope[0], variables, retain_graph=True))
        return third, fourth

    reference = derivatives(expected)
    products = (
        model.residual_helmholtz_hvp(t, volume, n, direction),
        model.residual_helmholtz_density_hvp(t, n / volume, direction / volume),
        model.residual_helmholtz_density_hessian(t, n / volume) @ (direction / volume),
        torch.autograd.grad(mu, n, direction, create_graph=True)[0],
    )
    for product in products:
        torch.testing.assert_close(product, expected, **_LIMITS)
        torch.testing.assert_close(derivatives(product), reference, **_LIMITS)


@pytest.mark.parametrize("family", ["gerg21", "eoscg"])
def test_density_product_pullback_in_all_coordinates(family):
    if family == "gerg21":
        model = gerg2008(device="cpu", dtype=torch.float64)
        t = model.gas_constant.new_tensor(410.0)
        c = torch.linspace(80.0, 340.0, len(model.names), dtype=t.dtype, device=t.device)
        assert c.numel() == 21
    else:
        model, t, c = _state(_EOSCG)
        assert model._has_gaob_terms and model._has_nonanalytic_terms

    # A dense, nonzero direction excites every departure pair. Different
    # weights on the product and the final gradient test mixed contractions.
    direction = torch.linspace(-0.41, 0.18, c.numel(), dtype=t.dtype, device=t.device)
    inputs = tuple(v.requires_grad_() for v in (t, c, direction))
    seed = torch.linspace(0.35, -0.28, 2 * c.numel(), dtype=t.dtype, device=t.device)[::2]
    product = model.residual_helmholtz_density_hvp(*inputs)
    matrix = torch.func.hessian(lambda x: _energy(model, t, t.new_ones(()), x))(c)
    expected = matrix @ direction
    torch.testing.assert_close(product, expected, **_LIMITS)
    # Both memory layouts must yield the same adjoint.
    target = torch.autograd.grad(expected, inputs, seed)
    transpose_product = matrix.T @ seed
    for weight in (seed.contiguous(), seed):
        actual = torch.autograd.grad(product, inputs, weight, retain_graph=True)
        torch.testing.assert_close(actual, target, **_LIMITS)
        torch.testing.assert_close(actual[2], transpose_product, **_LIMITS)

    # With just the direction active the gradient is still H.T @ seed.
    lazy = (-direction.detach())._neg_view().requires_grad_()
    product = model.residual_helmholtz_density_hvp(t.detach(), c.detach(), lazy)
    torch.testing.assert_close(product, expected, **_LIMITS)
    (adjoint,) = torch.autograd.grad(product, lazy, (-seed)._neg_view())
    torch.testing.assert_close(adjoint, transpose_product, **_LIMITS)


@pytest.fixture
def gerg_state():
    return _state()


def test_fused_properties_broadcast_vmap_and_forward_ad(gerg_state):
    model, t, c = gerg_state
    temperatures = torch.stack((t, t + 30))
    states = torch.stack((c, 1.5 * c, c.flip(0)))
    evaluate = model.residual_helmholtz_properties
    batched = evaluate(temperatures[:, None], states)
    compiled = torch.compile(evaluate, fullgraph=True, backend="eager")
    mapped = torch.vmap(torch.vmap(evaluate, in_dims=(None, 0)), in_dims=(0, None))
    expected = [_properties(model, ti, ci) for ti in temperatures for ci in states]
    for outputs in (batched, mapped(temperatures, states), compiled(temperatures[:, None], states)):
        for field, values in zip(outputs, zip(*expected, strict=True), strict=True):
            torch.testing.assert_close(
                field.reshape(-1, *values[0].shape), torch.stack(values), **_LIMITS
            )
    point, step = (t, c), (0.03 * t, 0.2 * c.flip(0))
    actual = torch.func.jvp(lambda *args: tuple(evaluate(*args)), point, step)
    target = torch.func.jvp(lambda *args: _properties(model, *args), point, step)
    torch.testing.assert_close(actual, target, **_LIMITS)


def test_amount_operators_broadcast_and_shared_inputs(gerg_state):
    model, t, c = gerg_state
    volumes = c.new_tensor([[0.002], [0.005]])
    amounts = 0.002 * torch.stack((c, c.flip(0), 2 * c))
    directions = torch.stack((amounts[1], -amounts[0]))[:, None]
    mu = model.residual_chemical_potentials(t, volumes, amounts)
    product = model.residual_helmholtz_hvp(t, volumes, amounts, directions)
    assert mu.shape == product.shape == (2, 3, 3)
    # Map only the amount axis. Each row still broadcasts over both volumes.
    mapped = torch.vmap(model.residual_chemical_potentials, in_dims=(None, None, 0), out_dims=1)
    torch.testing.assert_close(mapped(t, volumes[:, 0], amounts), mu, **_LIMITS)
    mapped = torch.vmap(model.residual_helmholtz_hvp, in_dims=(None, None, 0, None), out_dims=1)
    response = mapped(t, volumes[:, 0], amounts, directions[:, 0])
    torch.testing.assert_close(response, product, **_LIMITS)
    for i, volume in enumerate(volumes[:, 0]):
        for j, n in enumerate(amounts):

            def energy(x, v=volume):
                return _energy(model, t, v, x)

            potentials, hessian = _energy_gradient_and_hessian(energy, n)
            torch.testing.assert_close(mu[i, j], potentials, **_LIMITS)
            expected = hessian @ directions[i, 0]
            torch.testing.assert_close(product[i, j], expected, **_LIMITS)

    # One tensor feeds both the concentrations and direction slots.
    c.requires_grad_()
    actual = model.residual_helmholtz_density_hvp(t, c, c)
    expected = torch.func.hessian(lambda x: _energy(model, t, t.new_ones(()), x))(c) @ c
    torch.testing.assert_close(actual, expected, **_LIMITS)
    torch.testing.assert_close(
        torch.autograd.grad(actual, c, c.flip(0)),
        torch.autograd.grad(expected, c, c.flip(0)),
        **_LIMITS,
    )


def test_trainable_chemical_potential_and_response():
    model, t, c = _state(_EOSCG, trainable=True)
    volume = t.new_tensor(0.003)
    n = c * volume
    direction = n.new_tensor([0.15, -0.2, 0.08])
    parameters = (model.pure_n, model.departure_n, model.beta_temperature, model.gamma_volume)

    def energy(amounts):
        return _energy(model, t, volume, amounts)

    def gradients(mu, product):
        # Compare parameter sensitivities per RT for both terms.
        objective = (mu @ direction + product @ direction.flip(0)) / (model.gas_constant * t)
        return torch.autograd.grad(objective, parameters)

    mu = model.residual_chemical_potentials(t, volume, n)
    product = model.residual_helmholtz_hvp(t, volume, n, direction)
    potentials, matrix = _energy_gradient_and_hessian(energy, n)
    target = potentials, matrix @ direction
    torch.testing.assert_close((mu, product), target, **_LIMITS)
    torch.testing.assert_close(gradients(mu, product), gradients(*target), **_LIMITS)


def test_helmholtz_operator_domains(gerg_state):
    model, t, c = gerg_state
    volume = t.new_tensor(0.001)
    n = c * volume
    for bad in (t * 0, -t, t * torch.nan, t * torch.inf):
        with pytest.raises(ValueError):
            model.residual_helmholtz_properties(bad, c)
        with pytest.raises(ValueError):
            model.residual_chemical_potentials(t, bad, n)
        with pytest.raises(ValueError):
            model.residual_helmholtz_hvp(bad, volume, n, n)
    for bad in (n[0], n[:2], -n, n * 0, n * torch.nan):
        with pytest.raises(ValueError):
            model.residual_helmholtz_properties(t, bad)
        with pytest.raises(ValueError):
            model.residual_chemical_potentials(t, volume, bad)
        with pytest.raises(ValueError):
            model.residual_helmholtz_hvp(t, volume, bad, n)
    for bad in (None, n[0], n[:2], n * torch.nan, n * torch.inf):
        with pytest.raises(ValueError):
            model.residual_helmholtz_hvp(t, volume, n, bad)


@pytest.mark.skipif(
    not hasattr(_helmholtz_cpu.Kernel, "operators"), reason="Requires native operator nodes"
)
def test_native_operator_hooks_reuse_and_version_checks(gerg_state):
    model, t, c = gerg_state
    c.requires_grad_()
    result = model.residual_helmholtz_properties(t, c)
    mu = result.chemical_potentials
    matrix = torch.func.hessian(lambda x: _energy(model, t, t.new_ones(()), x))(c)
    seeds = c.new_tensor([[0.45, 0.0, 0.1], [0.0, -2.0, 0.1]])
    handle = mu.register_hook(lambda incoming: -0.5 * incoming)
    (grad,) = torch.autograd.grad(mu, c, seeds, is_grads_batched=True, retain_graph=True)
    torch.testing.assert_close(grad, -0.5 * seeds @ matrix, **_LIMITS)
    handle.remove()
    (grad,) = torch.autograd.grad(mu, c, seeds[0].to_sparse(), retain_graph=True)
    torch.testing.assert_close(grad, seeds[0] @ matrix, **_LIMITS)
    model.gamma_temperature.add_(0.01)
    with pytest.raises(RuntimeError, match="coefficients changed"):
        torch.autograd.grad(result.pressure, c)

    direction = seeds[0].clone()
    product = model.residual_helmholtz_density_hvp(t, c, direction)
    direction.add_(1.0)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(product, c, seeds[1])


def test_portable_operators_and_legacy_dispatch(gerg_state, monkeypatch):
    """Exercise the portable ABI even when CI runs without native wheels."""
    model, t, c = gerg_state
    v = t.new_ones(())
    direction = c.new_tensor([-0.4, 0.1, 0.2])
    expected = _properties(model, t, c)
    matrix = torch.func.hessian(lambda x: _energy(model, t, v, x))(c)
    table = model.pure_n
    version = table._version

    class Portable:
        supports_properties = True
        supports_hessians = True

        def current(self, buffers, ideal):
            return buffers["pure_n"] is table and table._version == version and not ideal

        def evaluate(self, task, temperature, coordinate, amounts, track):
            assert not track and temperature == t.item() and amounts == c.tolist()
            if task == "properties":
                return tuple(field.tolist() for field in expected)
            if task == "psir_hessian":
                return matrix.flatten().tolist()
            assert task in ("mu", "chemical_potentials") and coordinate == v.item()
            scale = model.gas_constant * t if task == "mu" else 1.0
            return (expected[2] / scale).tolist()

        def density_hvp(self, temperature, amounts, step):
            assert temperature == t.item() and amounts == c.tolist() and direction.tolist() == step
            return (matrix @ direction).tolist()

    monkeypatch.setattr(_helmholtz_cpu, "Kernel", Portable)
    monkeypatch.setitem(_helmholtz_cpu._kernels, model, Portable())
    c.requires_grad_()
    result = model.residual_helmholtz_properties(t, c)
    torch.testing.assert_close(tuple(result), expected, **_LIMITS)
    (response,) = torch.autograd.grad(result.chemical_potentials, c, direction, retain_graph=True)
    torch.testing.assert_close(response, matrix @ direction, **_LIMITS)
    product = model.residual_helmholtz_density_hvp(t, c, direction)
    dense = model.residual_helmholtz_density_hessian(t, c)
    torch.testing.assert_close(product, response, **_LIMITS)
    torch.testing.assert_close(dense, matrix, **_LIMITS)
    torch.testing.assert_close(
        torch.autograd.grad(product, c, direction.flip(0)),
        torch.autograd.grad(dense, c, torch.outer(direction.flip(0), direction)),
        **_LIMITS,
    )

    # A legacy module returns reduced potentials instead of physical ones.
    # Both paths must propagate gradients in J/mol.
    for supported in (True, False):
        Portable.supports_properties = supported
        mu = model.residual_chemical_potentials(t, v, c)
        torch.testing.assert_close(mu, expected[2], **_LIMITS)
        (adjoint,) = torch.autograd.grad(mu, c, direction)
        torch.testing.assert_close(adjoint, response, **_LIMITS)

    # A previous wheel can lack fused properties, or decline this state.
    current = model.residual_helmholtz_properties(t, c)
    torch.testing.assert_close(tuple(current), expected, **_LIMITS)
    Portable.supports_properties = True
    monkeypatch.setattr(Portable, "evaluate", lambda *args: None)
    current = model.residual_helmholtz_properties(t, c)
    torch.testing.assert_close(tuple(current), expected, **_LIMITS)
    table.mul_(1.1)
    with pytest.raises(RuntimeError, match="coefficients changed"):
        torch.autograd.grad(result.pressure, c)


def test_properties_preserve_overridden_residual_energy(gerg_state, monkeypatch):
    model, t, c = gerg_state
    volume = t.new_tensor(0.002)
    n = volume * c
    expected = _properties(model, t, c)
    original = model.residual_helmholtz_rt
    monkeypatch.setattr(model, "residual_helmholtz_rt", lambda *args: 2 * original(*args))
    rho, gas = c.sum(), model.gas_constant
    energy, pressure, mu, dt, drho = expected
    # Scaling the residual leaves the ideal pressure and its slopes unchanged.
    scaled = (
        2 * energy,
        2 * pressure - gas * t * rho,
        2 * mu,
        2 * dt - gas * rho,
        2 * drho - gas * t,
    )
    actual = model.residual_helmholtz_properties(t, c)
    torch.testing.assert_close(tuple(actual), scaled, **_LIMITS)
    torch.testing.assert_close(model.residual_chemical_potentials(t, volume, n), 2 * mu, **_LIMITS)


@pytest.mark.parametrize("case", _CASES)
def test_terminal_adjoints_in_independent_coordinates(case):
    """A concentration perturbation differs from changing the relative amounts."""
    model, t, c = _state(case)
    t.requires_grad_()
    density = c.sum().requires_grad_()
    amounts = (c / 500).requires_grad_()
    weights = amounts.new_tensor([0.25, -0.3, 0.41])
    volume = amounts.new_tensor(0.002, requires_grad=True)

    def compare(fn, coordinate, weight):
        inputs = (t, coordinate, amounts)
        # torch.func.vjp selects the tensor equations on exactly the same state.
        value, vjp = torch.func.vjp(fn, *inputs)
        actual = fn(*inputs)
        torch.testing.assert_close(actual, value, **_LIMITS)
        torch.testing.assert_close(
            torch.autograd.grad(actual, inputs, weight), vjp(weight), **_LIMITS
        )

    for fn in (model.alpha_residual_and_derivatives, model.pressure_and_derivatives):
        compare(fn, density, weights.unbind())
    compare(model.residual_chemical_potentials, volume, weights)
    compare(model._reduced_chemical_potentials, volume, weights)


def test_pressure_adjoint_in_carbon_dioxide_rich_mixture():
    """Verify the small derivative of the major species independently of amount scale."""
    minor = 50 * (1 - 0.98)
    case = (eoscg2021, ("carbon_dioxide", "hydrogen", "water"), 300.0, [98.0, minor, minor])
    model, t, c = _state(case)
    rho = c.sum().requires_grad_()
    t.requires_grad_()
    weights = t.new_tensor([0.31, 1.04, -0.36]).unbind()
    reference = None
    for volume in (0.0018, 1.0, 0.0000018):
        amounts = (c * volume).requires_grad_()
        args = (t, rho, amounts)
        fields = model.pressure_and_derivatives(*args)
        gradients = torch.autograd.grad(fields, args, weights)
        _, vjp = torch.func.vjp(model.pressure_and_derivatives, *args)
        torch.testing.assert_close(gradients, vjp(weights), **_LIMITS)
        # Pressure and its two slopes at fixed rho have degree zero in n.
        # Euler's identity determines the major component independently.
        g = gradients[-1]
        torch.testing.assert_close(g[0], -(g[1:] @ c[1:]) / c[0], **_LIMITS)
        if reference is None:
            reference = g * volume
        torch.testing.assert_close(g * volume, reference, **_LIMITS)


@pytest.mark.parametrize("emulate_bridge", [True, False])
def test_retained_graph_accepts_mapped_and_dual_seeds(gerg_state, monkeypatch, emulate_bridge):
    """A seed can become batched after the state graph has already been built."""
    model, t, c = gerg_state
    v = t.new_tensor(1.0)
    direction = c.new_tensor([0.4, -0.2, 0.7])
    props = _properties(model, t, c)
    matrix = torch.func.hessian(lambda a: _energy(model, t, v, a))(c)
    values = dict(
        properties=props,
        psir_hvp=matrix @ direction,
        chemical_potentials=props[2].clone(),
        psir_hessian=matrix,
    )

    if emulate_bridge:

        class Linked:
            def current(self, buffers, with_ideal):
                return buffers is model._buffers and not with_ideal

            def operators(self, task, t, y, x, graph, buffers):
                if x.ndim != 1:
                    return None
                return _helmholtz_cpu._Property.apply(graph, values[task], t, y, x)

        monkeypatch.setattr(_helmholtz_cpu, "Kernel", Linked)
        monkeypatch.setitem(_helmholtz_cpu._kernels, model, Linked())

    c.requires_grad_()
    batched = model.residual_helmholtz_properties(t, c[None, :])
    torch.testing.assert_close(batched.pressure, props[1][None], **_LIMITS)
    fields = (
        model.residual_helmholtz_properties(t, c).pressure,
        model.residual_chemical_potentials(t, v, c),
        model.residual_helmholtz_density_hvp(t, c, direction),
        model.residual_helmholtz_density_hessian(t, c),
    )
    for field in fields:

        def pullback(seed, output=field):
            return torch.autograd.grad(output, c, seed, retain_graph=True)[0]

        seed = torch.ones_like(field)
        tangent = -0.6 * seed
        expected = torch.stack([pullback(seed), pullback(tangent)])
        result = torch.func.jvp(pullback, (seed,), (tangent,))
        torch.testing.assert_close(torch.stack(result), expected, **_LIMITS)
        torch.testing.assert_close(
            torch.vmap(pullback)(torch.stack([seed, tangent])), expected, **_LIMITS
        )


@pytest.mark.skipif(_helmholtz_cpu.Kernel is None, reason="Requires a native forward call")
def test_nested_backward_with_saved_tensor_hooks(gerg_state):
    model, t, c = gerg_state
    v = t.new_tensor(1.0)
    c.requires_grad_()
    direction = c.new_tensor([0.4, -0.2, 0.7])

    def derivatives():
        props = model.residual_helmholtz_properties(t, c)
        mu = model.residual_chemical_potentials(t, v, c)
        dense = model.residual_helmholtz_density_hessian(t, c)
        partials = model.pressure_and_derivatives(t, c.sum(), c)
        loss = (
            props.pressure
            + props.pressure_density_derivative
            + partials[1]
            + mu @ direction
            + direction @ dense @ direction
        )
        (first,) = torch.autograd.grad(loss, c, create_graph=True)
        return first, torch.autograd.grad(first, c, direction)[0]

    reference = derivatives()
    with torch.autograd.graph.saved_tensors_hooks(lambda x: x.detach().clone(), lambda x: x):
        torch.testing.assert_close(derivatives(), reference, **_LIMITS)


@pytest.mark.skipif(
    not hasattr(_helmholtz_cpu.Kernel, "operators"), reason="Requires native contractions"
)
def test_trace_pair_radial_and_transverse_responses(gerg_state):
    """Two positive traces have a finite radial but singular transverse limit."""
    model, t, _ = gerg_state
    t = t.new_tensor(295.0)

    def contract(trace, step):
        c = t.new_tensor([1000.0, trace, trace], requires_grad=True)
        d = t.new_tensor(step)
        action = model.residual_helmholtz_density_hvp(t, c, d)
        return torch.autograd.grad(action, c, d)[0]

    # The pair reducing function is homogeneous of degree two. Its third
    # derivative vanishes along the radial direction. Transverse derivatives
    # scale with inverse concentration (Kunz and Wagner, Eqs. 16-17).
    radial, transverse = [1.0, 1.0, 1.0], [0.0, 1.0, -2.0]
    finite = contract(1.0e-20, radial)
    singular = 1.0e-20 * contract(1.0e-20, transverse)[1:]
    assert singular.abs().min() > 1.0e-4
    for trace in (1.0e-60, 1.0e-109, 1.0e-180):
        torch.testing.assert_close(contract(trace, radial), finite, **_LIMITS)
        torch.testing.assert_close(trace * contract(trace, transverse)[1:], singular, **_LIMITS)


def test_fugacity_uses_amount_gradient_at_total_volume():
    """Compare the property API and its gradients to the extensive energy route."""
    model, t, c = _state(_EOSCG)
    volume = t.new_tensor(0.002)
    n = c * volume
    inputs = tuple(v.requires_grad_() for v in (t, volume, n))
    actual = log_fugacities_tv(model, *inputs)
    rt = model.gas_constant * t
    mu = torch.func.grad(lambda a: _energy(model, t, volume, a))(n)
    expected = (n * rt / (volume * STANDARD_PRESSURE)).log() + mu / rt
    torch.testing.assert_close(actual, expected, **_LIMITS)
    step = n.new_tensor([1.0, -0.3, 0.4])
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, step),
        torch.autograd.grad(expected, inputs, step),
        **_LIMITS,
    )


def test_cached_property_respects_energy_override(gerg_state, monkeypatch):
    """An already cached bridge must honor a user-defined residual energy."""
    model, t, c = gerg_state
    expected = _properties(model, t, c)

    class Cached:
        def operators(self, *args):
            raise AssertionError("A custom residual must bypass the property kernel")

        def cached_scalar(self, *args):
            raise AssertionError("A custom residual must bypass the scalar kernel")

    monkeypatch.setattr(_helmholtz_cpu, "Kernel", Cached)
    monkeypatch.setitem(_helmholtz_cpu._kernels, model, Cached())
    original = model.alpha_residual
    monkeypatch.setattr(model, "alpha_residual", lambda *args: 2 * original(*args))
    c.requires_grad_()
    props = model.residual_helmholtz_properties(t, c)
    energy = model.residual_helmholtz_density(t, c)
    torch.testing.assert_close(energy, 2 * expected[0], **_LIMITS)
    torch.testing.assert_close(props.energy_density, energy, **_LIMITS)
    torch.testing.assert_close(
        props.chemical_potentials, torch.autograd.grad(energy, c)[0], **_LIMITS
    )
