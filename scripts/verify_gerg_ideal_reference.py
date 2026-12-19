"""Verify GERG-2008 ideal-gas reference constants with ThermoPack and NeqSim.

Run in the benchmarks environment. The 21 pure ideal gases are evaluated
at 298.15 K and 101325 Pa. The 50 mixtures use the states from study 48.
Kunz and Wagner (2012), Eqs. (9), (12)-(13), (19)-(21), Tables A1 and B1,
doi:10.1021/je300655b. No reference offset is fitted or applied.
"""

import io
import json
import os
import subprocess
import tempfile
from importlib.metadata import distribution, version
from pathlib import Path

import numpy as np
import torch
from thermopack.multiparameter import multiparam

import torch_flash as tf

_CODES = "C1,N2,CO2,C2,C3,NC4,IC4,NC5,IC5,NC6,NC7,NC8,H2,O2,CO,H2O,HE,AR,H2S,NC9,NC10".split(",")
_GRID = Path(__file__).resolve().parents[1] / (
    "notebooks/performance/results/molar_helmholtz/enthalpy_reference.json"
)
_LIMITS = dict(rtol=2e-12, atol=5e-14, equal_nan=False)


# Slot order in NeqSim 3.16.0, GERG2008.SetupGERG (molar masses).
_NEQSIM_ORDER = (
    "methane nitrogen carbon_dioxide ethane propane isobutane n_butane "
    "isopentane n_pentane n_hexane n_heptane n_octane n_nonane n_decane "
    "hydrogen oxygen carbon_monoxide water hydrogen_sulfide helium argon"
).split()


def _neqsim(t0, rho0, grid):
    """Sample ideal terms and total properties in the unmodified Java kernel."""
    if version("neqsim") != "3.16.0":
        raise RuntimeError("This verification uses NeqSim 3.16.0")
    jar = distribution("neqsim").locate_file("neqsim/lib/neqsim-3.16.0.jar")
    source = Path(__file__).with_name("GergReferenceProbe.java")
    inputs = [[t0, rho0, *x] for x in np.eye(21)]
    for row in grid:
        x = dict(zip(row["components"], row["composition"], strict=True))
        inputs.append([row["T_K"], row["rho_mol_m3"], *(x.get(k, 0.0) for k in _NEQSIM_ORDER)])
    buffer = io.StringIO()
    np.savetxt(buffer, inputs, fmt="%.17g")
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run(
            ["javac", "-encoding", "UTF-8", "-cp", str(jar), "-d", folder, str(source)], check=True
        )
        probe = subprocess.run(
            [
                "java",
                "-cp",
                os.pathsep.join((folder, str(jar))),
                "neqsim.thermo.util.gerg.GergReferenceProbe",
            ],
            input=buffer.getvalue(),
            text=True,
            stdout=subprocess.PIPE,
            check=True,
        )
    values = np.loadtxt(io.StringIO(probe.stdout))
    if values.shape != (len(inputs), 5) or not np.isfinite(values).all():
        raise ValueError("Unexpected NeqSim output")
    return values[:21, :2], values[21:]


def _engines(labels):
    return {
        key: multiparam(",".join(labels), "GERG2008", reference_state=key)
        for key in ("DEFAULT", "IDGAS")
    }


def _compare(model, engines, t, rho, x):
    """Compare ideal energies and scaled derivatives before cancellation."""
    gas = model.gas_constant.item()
    tensor = model.gas_constant.new_tensor
    temperature = tensor(t, requires_grad=True)
    alpha = model.alpha_ideal(temperature, tensor(rho), tensor(x))
    (slope,) = torch.autograd.grad(alpha, temperature)
    # Kunz and Wagner (2012), Eqs. (19)-(21), with ideal Z = 1.
    a00, a10 = alpha.item(), -t * slope.item()
    values = {"torch_flash": [gas * t * (a10 + 1), gas * (a10 - a00)]}
    for key, eos in engines.items():
        np.testing.assert_equal(eos.Rgas, gas)
        point = t, 1.0 / rho, x
        p = eos.pressure_tv(*point, property_flag="I")[0]
        np.testing.assert_allclose(p, gas * t * rho, **_LIMITS)
        h = eos.enthalpy_tv(*point, property_flag="I")[0]
        s = eos.entropy_tv(*point, property_flag="I")[0]
        # h and s nearly vanish for several gases. Check alpha and
        # -T alpha_T directly instead of dividing by a near-zero value.
        b10 = h / (gas * t) - 1.0
        np.testing.assert_allclose([a00, a10], [b10 - s / gas, b10], **_LIMITS)
        values[key] = [h, s]
    np.testing.assert_array_equal(values["DEFAULT"], values["IDGAS"])
    return values


def main():
    """Emit matched ideal responses in SI for pure gases and mixtures."""
    if version("thermopack") != "2.2.3":
        raise RuntimeError("This verification uses ThermoPack 2.2.3")
    tf.configure(device="cpu", dtype=torch.float64, num_threads=1)
    full = tf.gerg2008()
    codes = dict(zip(full.names, _CODES, strict=True))
    gas = full.gas_constant.item()
    t, p = 298.15, 101325.0
    engines = _engines(_CODES)
    pure = {
        name: _compare(full, engines, t, p / (gas * t), x)
        for name, x in zip(full.names, np.eye(len(codes)), strict=True)
    }
    mixtures = []
    grid = json.loads(_GRID.read_text(encoding="utf-8"))["checks"]
    model = full
    grid = [row for row in grid if row["model"] == "GERG-2008"]
    assert set(_NEQSIM_ORDER) == set(full.names)
    ideal, total = _neqsim(t, p / (gas * t), grid)
    for name, pair in zip(_NEQSIM_ORDER, ideal, strict=True):
        pure[name]["neqsim"] = pair.tolist()
    for row, neqsim in zip(grid, total, strict=True):
        names = tuple(row["components"])
        if names != model.names:
            model = tf.gerg2008(names)
            engines = _engines([codes[name] for name in names])
        values = _compare(
            model, engines, row["T_K"], row["rho_mol_m3"], np.array(row["composition"])
        )
        np.testing.assert_allclose(values["torch_flash"], values["DEFAULT"], **_LIMITS)
        values["neqsim"] = neqsim[:2].tolist()
        mixtures.append(dict(case=row["case"], values=values, neqsim_total=neqsim[2:].tolist()))
    assert len(pure) == 21 and len(mixtures) == 50
    print(
        json.dumps(
            dict(
                generator=Path(__file__).name,
                versions=dict(
                    thermopack=version("thermopack"),
                    neqsim=version("neqsim"),
                    torch_flash=tf.__version__,
                    torch=str(torch.__version__),
                ),
                model="GERG2008",
                codes=codes,
                neqsim_order=_NEQSIM_ORDER,
                neqsim_total_fields=["enthalpy_J_mol", "entropy_J_mol_K", "pressure_Pa"],
                R_J_mol_K=gas,
                T0_K=t,
                P0_Pa=p,
                fields=["ideal_enthalpy_J_mol", "ideal_entropy_J_mol_K"],
                grid=_GRID.name,
                pure=pure,
                mixtures=mixtures,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
