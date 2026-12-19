"""Generate independent third and fourth derivatives for the batch regression.

Run python scripts/verify_helmholtz_generic_reference.py in the project environment.
Use --check-grid separately to compare AD modes across study 47 without writing files.
The model supplies only the binary64 tables. The scalar energy and central
differences use mpmath. No PyTorch derivative or native kernel supplies a value.
The last step rounds each converged contraction to the tested binary64 dtype.

See Kunz and Wagner (2012), doi:10.1021/je300655b, Eqs. (10)-(17), and
Neumann et al. (2023), doi:10.1007/s10765-023-03263-6, Eqs. (3)-(9).
"""

import argparse
import json
from itertools import combinations, groupby, product
from pathlib import Path

import mpmath as mp
import torch

import torch_flash as tf

_ROOT = Path(__file__).resolve().parents[1]
_OUTPUT = _ROOT / "tests/test_helmholtz_generic_batches/high_precision.json"
_REFINEMENTS = ((115, "1e-14"), (150, "1e-21"))


def _promote(values):
    if isinstance(values, list):
        return [_promote(value) for value in values]
    return mp.mpf(values)


def _regular(rows, delta, tau):
    # Kunz and Wagner, Eqs. (14)-(15). Neumann et al., Eq. (9).
    result = 0
    for n, d, t, decay, eta, epsilon, beta, gamma, linear, shift in rows:
        damping = delta**decay if decay else 0
        damping += eta * (delta - epsilon) ** 2 + beta * (tau - gamma) ** 2
        damping += linear * (delta - shift)
        result += n * delta**d * tau**t * mp.exp(-damping)
    return result


def _residual_energy(model):
    """Return the scalar extensive residual energy in joules for these coefficients."""
    tables = {k: _promote(v.tolist()) for k, v in model.named_buffers() if "ideal" not in k}
    components = range(len(model.names))
    pairs = list(combinations(components, 2))

    def terms(prefix, index, fields):
        columns = []
        for field in fields.split():
            values = tables[f"{prefix}_{field}"]
            for i in index:
                values = values[i]
            columns.append(values)
        return [row for row in zip(*columns, strict=True) if row[0]]

    regular = "n d t decay eta epsilon beta gamma linear_density linear_shift"
    critical = "n capital_a capital_b capital_c capital_d a b beta"
    gaob = "n d t eta epsilon beta gamma b"
    pure = [terms("pure", [i], regular) for i in components]
    water_co2 = [terms("pure_nonanalytic", [i], critical) for i in components]
    ammonia = [terms("pure_gaob", [i], gaob) for i in components]
    departure = {pair: terms("departure", pair, regular) for pair in pairs}

    def reducing(x, axis, constants, pair_values):
        # Kunz and Wagner, Eqs. (16)-(17). Neumann et al., Eqs. (5)-(6).
        result = sum(x[i] ** 2 * constants[i] for i in components)
        for i, j in pairs:
            beta = tables["beta_" + axis][i][j]
            gamma = tables["gamma_" + axis][i][j]
            ratio = (x[i] + x[j]) / (beta**2 * x[i] + x[j])
            result += 2 * x[i] * x[j] * beta * gamma * pair_values[i][j] * ratio
        return result

    def energy(t, volume, amounts):
        total = sum(amounts)
        x = [n / total for n in amounts]
        tr = reducing(
            x, "temperature", tables["critical_temperature"], tables["_critical_temperature_pair"]
        )
        vc = [1 / rho for rho in tables["critical_density"]]
        vr = reducing(x, "volume", vc, tables["_inverse_density_pair"])
        delta, tau = total * vr / volume, tr / t
        # Kunz and Wagner, Eq. (10). Neumann et al., Eqs. (3) and (8).
        alpha = 0
        for i in components:
            value = _regular(pure[i], delta, tau)
            for n, A, B, C, D, a, b, beta in water_co2[i]:
                z = (delta - 1) ** 2
                theta = 1 - tau + A * z ** (1 / (2 * beta))
                value += (
                    n * delta * (theta**2 + B * z**a) ** b * mp.exp(-C * z - D * (tau - 1) ** 2)
                )
            for n, d, s, eta, epsilon, beta, gamma, b in ammonia[i]:
                exponent = eta * (delta - epsilon) ** 2 + 1 / (beta * (tau - gamma) ** 2 + b)
                value += n * delta**d * tau**s * mp.exp(exponent)
            alpha += x[i] * value
        for i, j in pairs:
            weight = x[i] * x[j] * tables["departure_scale"][i][j]
            alpha += weight * _regular(departure[i, j], delta, tau)
        return tables["gas_constant"] * t * total * alpha

    return energy


def _contraction(energy, t, volume, point, u, v, k, order, h):
    """Compute D_k D_v D_u A or D_k D_v D_u^2 A by central differences."""
    # Use a relative step on component k to avoid mixing concentration and
    # amount units. The third derivative uses a first difference along u.
    # The fourth uses a second difference along this same direction.
    stencil = [(1, 1), (-1, -1)] if order == 3 else [(1, 1), (0, -2), (-1, 1)]
    terms = []
    for (i, weight), j, sign in product(stencil, (-1, 1), (-1, 1)):
        shifted = [q + h * (i * a + j * b) for q, a, b in zip(point, u, v, strict=True)]
        shifted[k] += sign * h * point[k]
        terms.append(weight * j * sign * energy(t, volume, shifted))
    return mp.fsum(terms) / ((8 if order == 3 else 4) * h**order * point[k])


def _case(model, temperatures, fractions, external):
    t = model.gas_constant.new_tensor(temperatures)
    volume = t.new_tensor([0.001, 0.0025, 0.0015]) if external else t.new_ones(3)
    rho = t.new_tensor([[130, 410, 1220], [350, 740, 1500]])
    x = t.new_tensor(fractions)
    point = (
        rho[..., None] * torch.stack((x, x.roll(1), 0.8 * x + 0.2 * x.roll(1))) * volume[:, None]
    )
    u, v = point.roll(1, -1) - 0.4 * point, point.flip(-1)
    weight = t.new_tensor([[1.0, 0.0, 0.5], [-0.3, 1.1, -0.7]])
    record = dict(
        model=model.metadata.model,
        version=model.metadata.version,
        components=model.names,
        gas_constant_J_mol_K=float(model.gas_constant),
        T_K=t.tolist(),
        volume_m3=volume.tolist(),
        weight=weight.tolist(),
        coordinates="n (mol)" if external else "c (mol/m3)",
        point=point.tolist(),
        u=u.tolist(),
        v=v.tolist(),
    )
    previous = {}
    worst = 0
    for digits, step in _REFINEMENTS:
        with mp.workdps(digits):
            energy = _residual_energy(model)
            for order, field in ((3, "third"), (4, "fourth")):
                result = torch.empty_like(point)
                for i, j, k in product(*(range(size) for size in point.shape)):
                    inputs = [_promote(q[i, j].tolist()) for q in (point, u, v)]
                    value = _contraction(
                        energy,
                        mp.mpf(t[i].item()),
                        mp.mpf(volume[j].item()),
                        *inputs,
                        k,
                        order,
                        mp.mpf(step),
                    )
                    value *= mp.mpf(weight[i, j].item())
                    key = (order, i, j, k)
                    if key in previous:
                        worst = max(worst, abs(previous[key] - value))
                        if float(previous[key]) != float(value):
                            raise ArithmeticError(f"Unresolved binary64 rounding for {key}")
                    previous[key] = value
                    result[i, j, k] = float(value)
                record[field] = result.tolist()
    record["max_absolute_refinement_change"] = float(worst)
    return record


def _directional(function, direction):
    def derivative(point):
        return torch.func.jvp(function, (point,), (direction,))[1]

    return derivative


def _check_batch(rows, cfg):
    """Compare successive reverse passes with forward derivatives of the gradient."""
    factories = {"GERG-2008": tf.gerg2008, "EOS-CG-2021": tf.eoscg2021}
    first = rows[0]
    model = factories[first["model"]](first["components"])
    t = cfg.tensor([r["T_K"] for r in rows])
    volume = t.new_tensor(1.0)
    rt = model.gas_constant * t
    point = cfg.tensor([r["rho_mol_m3"] for r in rows])[:, None] * cfg.tensor(
        [r["composition"] for r in rows]
    )
    step = cfg.tensor([r["direction"] for r in rows])
    directions = (step, step.flip(-1), step.roll(1, -1))

    def objective(c):
        rho = c.sum(-1)
        return (rt * rho * model.alpha_residual(t, rho, c)).sum()

    # Forward-over-reverse deliberately uses the ordinary tensor equations.
    derivative = torch.func.grad(objective)
    expected = [derivative(point)]
    for direction in directions:
        derivative = _directional(derivative, direction)
        expected.append(derivative(point))

    for external in (False, True):
        x = point.clone().requires_grad_()
        # At unit volume, amounts in mol and concentrations in mol/m³
        # have the same entries, as do their perturbations.
        if external:
            energy = rt * model.residual_helmholtz_rt(t, volume, x)
        else:
            energy = model.residual_helmholtz_density(t, x)
        (value,) = torch.autograd.grad(energy.sum(), x, create_graph=True)
        torch.testing.assert_close(value, expected[0], rtol=2e-12, atol=5e-14)
        for order, direction in enumerate(directions, start=2):
            (value,) = torch.autograd.grad(value, x, direction, create_graph=order < 4)
            torch.testing.assert_close(value, expected[order - 1], rtol=2e-12, atol=5e-14)
    return 2 * point.numel()


def _check_grid():
    """Reuse only the state coordinates and directions from the timing study."""
    cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1)
    data = _ROOT / "notebooks/performance/results/helmholtz_generic/after.json"
    rows = json.loads(data.read_text(encoding="utf-8"))["checks"]
    if [row["case"] for row in rows] != list(range(80)):
        raise ValueError("Expected all 80 ordered states of study 47")
    groups = groupby(rows, key=lambda row: (row["model"], row["components"]))
    count = sum(_check_batch(list(batch), cfg) for _, batch in groups)
    print(f"Checked orders 1 to 4 at {len(rows)} states with {count} entries per order.")


def main():
    """Check the timing grid or regenerate the independent reference arrays."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-grid", action="store_true")
    if parser.parse_args().check_grid:
        _check_grid()
        return
    cases = {}
    for factory, names, t, x in (
        (tf.gerg2008, ("methane", "nitrogen"), [300, 375], [0.9, 0.1]),
        (tf.eoscg2021, ("water", "carbon_dioxide", "ammonia"), [450, 485], [0.15, 0.80, 0.05]),
    ):
        model = factory(names, dtype=torch.float64, device="cpu")
        for external in (False, True):
            tag = names[0] + ("_external" if external else "_psir")
            cases[tag] = _case(model, t, x, external)
    bank = dict(
        generator=Path(__file__).name,
        mpmath=mp.__version__,
        torch=str(torch.__version__),
        torch_flash=tf.__version__,
        refinements=[dict(decimal_digits=d, step=h) for d, h in _REFINEMENTS],
        third="weight * grad(D_v D_u A), J/mol",
        fourth="weight * grad(D_v D_u^2 A), J/mol",
        cases=cases,
    )
    _OUTPUT.write_text(json.dumps(bank, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
