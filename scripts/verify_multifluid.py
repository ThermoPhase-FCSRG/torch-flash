"""Audit scalar pressure roots in GERG and EOS-CG over a fixed stress grid.

Emit every case, including failed solves and negative heat capacities. Use the
same script with the two source directories selected through PYTHONPATH.
"""

from __future__ import annotations

import argparse
import json

import torch

import torch_flash as tf
from torch_flash.exceptions import ConvergenceError

MIXTURES = (
    (("nitrogen", "carbon_dioxide"), (0.08, 0.92)),
    (("carbon_dioxide", "hydrogen"), (0.94, 0.06)),
    (("methane", "carbon_dioxide"), (0.3, 0.7)),
    (("nitrogen", "carbon_dioxide", "hydrogen"), (0.1, 0.8, 0.1)),
    (("carbon_dioxide", "water"), (0.98, 0.02)),
    (("carbon_dioxide", "water"), (0.5, 0.5)),
)
STATES = (
    (230.0, 1.0),
    (230.0, 10.0),
    (250.0, 4.0),
    (250.0, 15.0),
    (275.0, 1.0),
    (275.0, 7.5),
    (300.0, 4.0),
    (320.0, 12.0),
    (375.0, 1.0),
    (375.0, 15.0),
)


def _root(model, t, p, x):
    try:
        v = model.molar_volume(t, p, x, "stable")
    except ConvergenceError:
        return {"converged": False}
    density = v.reciprocal()
    error = model.pressure(t, v, x) / p - 1
    if not bool(error.abs() <= 1e-8):
        raise ArithmeticError("Invalid pressure root")
    slope = torch.func.grad(lambda rho: model.pressure(t, rho.reciprocal(), x))(density)
    return dict(
        converged=True,
        volume=float(v),
        relative_pressure_error=float(error),
        cv=float(model.molar_heat_capacity_cv(t, density, x)),
        dp_drho=float(slope),
    )


def _compare_policies(model, legacy, t, p, x, selected):
    """Locate the two crossings relative to independently sampled unstable intervals."""
    old = _root(legacy, t, p, x)
    comparison = {"homogeneous_gibbs": old}
    if not (old["converged"] and selected["converged"]):
        return comparison
    change = abs(old["volume"] / selected["volume"] - 1)
    comparison["relative_volume_change"] = change
    if change <= 1e-8:
        return comparison

    # Gernert, Jäger and Span (2014), Eqs. (46)-(52). Sample dP/drho
    # directly on a finer grid independent of the root-search iterations.
    scale = model.reducing_functions(x)[1]
    limit = 3 * scale
    if model.pressure(t, limit.reciprocal(), x) < p:
        limit = 4 * scale
    grid = torch.linspace(1e-3, limit, 2049, dtype=t.dtype, device=t.device)
    slope = model.pressure_and_derivatives(t, grid, x)[2]
    if not torch.isfinite(slope).all():
        raise ArithmeticError("Nonfinite isothermal pressure derivative")
    for name, result in (("previous", old), ("selected", selected)):
        rho = 1 / result["volume"]
        comparison[name + "_negative_slope_below"] = bool((slope[grid < rho] < 0).any())
        comparison[name + "_negative_slope_above"] = bool((slope[grid > rho] < 0).any())
    return comparison


def main():
    """Check closure and local response at each selected density."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare-policies",
        action="store_true",
        help="Compare outer and homogeneous Gibbs roots and sample intervening spinodals.",
    )
    args = parser.parse_args()
    cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1, num_interop_threads=1)
    rows = []
    for factory in (tf.gerg2008, tf.gerg2008_hydrogen_2021, tf.eoscg2021):
        for names, feed in MIXTURES:
            if "water" in names and factory is tf.gerg2008_hydrogen_2021:
                continue
            model = factory(names)
            if args.compare_policies:
                legacy = factory(names)
                legacy.density_root_policy = "homogeneous-gibbs"
            for t, p in STATES:
                state = cfg.tensor(t), cfg.tensor(p * 1e6), cfg.tensor(feed)
                result = _root(model, *state)
                if args.compare_policies:
                    result["comparison"] = _compare_policies(model, legacy, *state, result)
                rows.append(
                    dict(
                        family=factory.__name__,
                        components=names,
                        composition=feed,
                        T_K=t,
                        P_MPa=p,
                        **result,
                    )
                )
    print(
        json.dumps(dict(rows=rows, torch=str(torch.__version__), dtype="float64"), allow_nan=False)
    )


if __name__ == "__main__":
    main()
