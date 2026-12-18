"""Audit scalar pressure roots in GERG and EOS-CG over a fixed stress grid.

Emit every case, including failed solves and negative heat capacities. Use the
same script with the two source directories selected through PYTHONPATH.
"""

from __future__ import annotations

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


def main():
    """Check closure and local response at each selected density."""
    cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1, num_interop_threads=1)
    rows = []
    for factory in (tf.gerg2008, tf.gerg2008_hydrogen_2021, tf.eoscg2021):
        for names, feed in MIXTURES:
            if "water" in names and factory is tf.gerg2008_hydrogen_2021:
                continue
            model = factory(names)
            for t, p in STATES:
                result = _root(model, cfg.tensor(t), cfg.tensor(p * 1e6), cfg.tensor(feed))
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
