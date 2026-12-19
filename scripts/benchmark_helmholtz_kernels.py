"""Compare homogeneous CPU GERG-2008 and EOS-CG-2021 kernels with teqp 0.23.2.

Run once per source revision with that revision on PYTHONPATH. The GERG
grid and timing protocol come from benchmark_gerg_teqp. CO2 + water uses
teqp's own multifluid tables. For mixtures containing CO2 + H2 we supply
that binary pair from EOS-CG-2021, so only the implementation is independent
for that pair. All EOS-CG runs use the common SI gas constant.
"""

from __future__ import annotations

import argparse
import json
import platform
from importlib.metadata import version
from itertools import combinations, product

import numpy as np
import teqp
import torch
from benchmark_gerg_teqp import ATOL, RTOL, _cases, _measure, _native_calls, _teqp_calls

import torch_flash as tf

EOSCG_STATES = ((300.0, 100.0), (320.0, 1000.0), (350.0, 3000.0), (380.0, 8000.0), (390.0, 14000.0))
FLUIDS = {"carbon_dioxide": "CarbonDioxide", "hydrogen": "Hydrogen", "water": "Water"}
PAIR_KEYS = {
    "betaT": "beta_temperature",
    "betaV": "beta_volume",
    "gammaT": "gamma_temperature",
    "gammaV": "gamma_volume",
    "F": "departure_scale",
}


def _co2_h2(pair):
    """Express the EOS-CG power and Gaussian groups in teqp's single array layout."""
    power, gaussian = pair["departure"]
    np.testing.assert_equal(power["type"], "ResidualHelmholtzPower")
    np.testing.assert_equal(gaussian["type"], "ResidualHelmholtzGaussian")
    # Neumann et al. (2023), Table 5. A zero l disables exponential damping.
    departure = dict(
        Name="EOS-CG-2021-CO2-H2",
        type="Gaussian+Exponential",
        Npower=len(power["n"]),
        aliases=[],
        BibTeX="Neumann-2023",
    )
    for key in ("n", "d", "t", "l", "eta", "epsilon", "beta", "gamma"):
        departure[key] = power.get(key, [0.0] * len(power["n"])) + gaussian.get(
            key, [0.0] * len(gaussian["n"])
        )
    return departure


def _eoscg_reference(names, data):
    """Verify the effective pure, reducing and departure parameters in teqp."""
    flags = {"Rmodel": "CODATA"}
    root = teqp.get_datapath()
    fluids = [FLUIDS[name] for name in names]
    model = teqp.build_multifluid_model(fluids, root, flags=flags)
    if "hydrogen" in names:
        stock = json.loads(model.get_meta())["mix"]
        pairs, terms = [], []
        for i, j in combinations(range(len(names)), 2):
            record = stock[str(i)][str(j)]
            binary = record["BIP"]
            if (names[i], names[j]) == ("carbon_dioxide", "hydrogen"):
                pair = data["pairs"]["carbon_dioxide|hydrogen"]
                departure = _co2_h2(pair)
                binary.update({k: pair[v] for k, v in PAIR_KEYS.items()})
                binary.update(function=departure["Name"], BibTeX=departure["BibTeX"])
                terms.append(departure)
            elif binary["F"]:
                terms.append(record["departure"])
            pairs.append(binary)
        model = teqp.build_multifluid_model(
            fluids, root, json.dumps(pairs), flags, json.dumps(terms)
        )

    meta = json.loads(model.get_meta())
    for name, pure in zip(names, meta["pures"], strict=True):
        eos = pure["EOS"][0]
        component = data["components"][name]
        reducing = eos["STATES"]["reducing"]
        np.testing.assert_equal(component["critical_temperature"], reducing["T"])
        np.testing.assert_equal(component["critical_density"], reducing["rhomolar"])
        np.testing.assert_equal(component["residual"], eos["alphar"])

    # The order is essential for the two beta coefficients (Neumann et al., Table 4).
    for i, j in combinations(range(len(names)), 2):
        pair = data["pairs"][f"{names[i]}|{names[j]}"]
        record = meta["mix"][str(i)][str(j)]
        binary = record["BIP"]
        np.testing.assert_equal((binary["Name1"], binary["Name2"]), (fluids[i], fluids[j]))
        np.testing.assert_equal(binary["swap_needed"], False)
        for key, native in PAIR_KEYS.items():
            np.testing.assert_equal(binary[key], pair[native])
        if binary["F"]:
            departure = record["departure"]
            if names[j] == "hydrogen":
                np.testing.assert_equal(departure, _co2_h2(pair))
            else:
                (power,) = pair["departure"]
                np.testing.assert_equal(departure["type"], "Exponential")
                for key in ("n", "d", "t", "l"):
                    np.testing.assert_equal(departure[key], power[key])
    return model


def _states():
    for names, reference, T, rho, x in _cases():
        yield "GERG-2008", "GERG2008resid", names, reference, T, rho, x
    data = tf.load_model_parameters("multiparameter.eos-cg-2021").as_dict()
    for names in (("carbon_dioxide", "water"), ("carbon_dioxide", "hydrogen"), tuple(FLUIDS)):
        reference = _eoscg_reference(names, data)
        source = "multifluid" if "hydrogen" not in names else "multifluid + EOS-CG CO2/H2"
        for co2, (T, rho) in product((0.98, 0.9), EOSCG_STATES):
            x = np.array([co2] + [(1 - co2) / (len(names) - 1)] * (len(names) - 1))
            yield "EOS-CG-2021", source, names, reference, T, rho, x


def _calls(model, reference, T, rho, x, cfg):
    t, r, z = map(cfg.tensor, (T, rho, x))
    native = _native_calls(model, t, r, z)
    external = _teqp_calls(reference, T, rho, x)
    tg, rg = t.clone().requires_grad_(), r.clone().requires_grad_()

    def alpha_grad():
        alpha = model.alpha_residual(tg, rg, z)
        dt, drho = torch.autograd.grad(alpha, (tg, rg))
        # teqp scales derivatives in 1/T and rho, hence Ar10 = -T d(alpha)/dT.
        return alpha.detach(), -t * dt, r * drho

    def alpha_reference():
        alpha, ar01 = reference.get_Ar01n(T, rho, x)
        return alpha, reference.get_Ar10(T, rho, x), ar01

    native["alpha_and_derivatives"] = alpha_grad
    external["alpha_and_derivatives"] = alpha_reference
    if hasattr(model, "pressure_and_derivatives"):
        native["pressure_fused"] = lambda: model.pressure_and_derivatives(t, r, z)
        external["pressure_fused"] = external["pressure_and_derivatives"]

        def alpha_fused():
            alpha, dt, drho = model.alpha_residual_and_derivatives(t, r, z)
            return alpha, -t * dt, r * drho

        native["alpha_fused"] = alpha_fused
        external["alpha_fused"] = alpha_reference
        native["log_phi_fused"] = lambda: model.log_fugacity_coefficients_at_density(t, r, z)
        external["log_phi_fused"] = external["log_phi"]
    return native, external


def main():
    """Print checked values, per-call first times and repeated block measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument(
        "--paired-calls", type=int, help="Use equal numbers of calls per warm block"
    )
    args = parser.parse_args()
    if args.paired_calls is not None and args.paired_calls < 1:
        parser.error("Use a positive number of calls")
    if args.repeats < 1 or teqp.__version__ != "0.23.2":
        parser.error("Use positive --repeats and teqp 0.23.2")
    cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1, num_interop_threads=1)
    checks, timings, models = [], [], {}
    for case, (family, source, names, reference, T, rho, x) in enumerate(_states()):
        key = family, names
        if key not in models:
            factory = tf.gerg2008 if family == "GERG-2008" else tf.eoscg2021
            models[key] = factory(names)
        model = models[key]
        np.testing.assert_equal(float(model.gas_constant), reference.get_R(x))
        tr, rhor = model.reducing_functions(cfg.tensor(x))
        np.testing.assert_allclose(
            [float(tr), float(rhor)],
            [reference.get_Tr(x), reference.get_rhor(x)],
            rtol=1e-14,
            atol=0,
        )
        np.testing.assert_equal(model.critical_temperature.numpy(), reference.get_Tcvec())
        np.testing.assert_allclose(
            model.critical_density.numpy(), 1 / np.array(reference.get_vcvec()), rtol=1e-14, atol=0
        )
        label = dict(case=case, model=family, ncomponents=len(names))
        row = dict(
            label,
            components=names,
            reference=source,
            R_J_mol_K=reference.get_R(x),
            T_K=T,
            rho_mol_m3=rho,
            composition=x.tolist(),
            torch_flash={},
            teqp={},
            max_abs_error={},
        )
        native, external = _calls(model, reference, T, rho, x, cfg)
        for operation in native:
            task = dict(label, operation=operation)
            a, b, samples = _measure(
                task,
                (native[operation], external[operation]),
                args.repeats,
                paired_calls=args.paired_calls,
            )
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                raise ArithmeticError(f"Nonfinite response at {task}")
            np.testing.assert_allclose(a, b, rtol=RTOL, atol=ATOL, err_msg=str(task))
            row["torch_flash"][operation] = a.tolist()
            row["teqp"][operation] = b.tolist()
            row["max_abs_error"][operation] = float(np.max(abs(a - b)))
            timings.extend(samples)
        for values in (row["torch_flash"], row["teqp"]):
            pressure, _, slope = values["pressure_and_derivatives"]
            if not (pressure > 0 and slope > 0):
                raise ArithmeticError(f"Nonpositive pressure or isothermal slope at {label}")
            np.testing.assert_allclose(pressure, values["pressure"], rtol=RTOL, atol=0)
            np.testing.assert_allclose(
                values["alpha_and_derivatives"][0], values["alpha_residual"], rtol=RTOL, atol=ATOL
            )
        checks.append(row)
    report = dict(
        versions=dict(
            python=platform.python_version(),
            torch=str(torch.__version__),
            teqp=teqp.__version__,
            numpy=np.__version__,
            torch_flash=version("torch-flash"),
        ),
        inputs=dict(
            dtype="float64",
            device="cpu",
            threads=1,
            repeats=args.repeats,
            paired_calls=args.paired_calls,
            warmups_after_first=1,
            rtol=RTOL,
            atol=ATOL,
            alpha_and_derivatives=["Ar00", "Ar10", "Ar01"],
            alpha_fused=["Ar00", "Ar10", "Ar01"],
            pressure_fused=["pressure_Pa", "dp_dT_Pa_K", "dp_drho_Pa_m3_mol"],
            pressure_and_derivatives=["pressure_Pa", "dp_dT_Pa_K", "dp_drho_Pa_m3_mol"],
        ),
        checks=checks,
        timings=timings,
    )
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
