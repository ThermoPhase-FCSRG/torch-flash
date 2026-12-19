"""Measure eleven homogeneous molar fields against teqp 0.23.2.

Run in the benchmarks environment. Use --smoke for one binary mixture per
family. The full run uses the prescribed temperatures, densities and mole
fractions of study 48. No value from torch-flash is used to set an energy
or entropy offset. The model tables supply the caloric reference.

Kunz and Wagner (2012), doi:10.1021/je300655b, Tables A1, B1, B2 and B6.
Neumann et al. (2023), doi:10.1007/s10765-023-03263-6, Eq. (2) and Table 1.
The teqp ideal term convention is documented at
https://pages.nist.gov/teqp-docs/en/latest/models/IdealGas.html.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
from decimal import Decimal
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import teqp
import torch
from benchmark_gerg_teqp import ATOL, RTOL
from benchmark_helmholtz_autograd import _check
from benchmark_helmholtz_generic import _check_model
from benchmark_helmholtz_kernels import FLUIDS, _states
from benchmark_helmholtz_operators import _values
from benchmark_molar_helmholtz import _FIELDS

import torch_flash as tf
from torch_flash.eos import _helmholtz_cpu

_REFERENCE = Path(__file__).resolve().parents[1] / (
    "notebooks/performance/results/molar_helmholtz/enthalpy_reference.json"
)


def _gerg_component(component, gas):
    """Express the GERG ideal coefficients in the temperature basis used by teqp."""
    ideal = component["ideal"]
    tc, rhoc = component["critical_temperature"], component["critical_density"]
    n, theta = ideal["n0"], ideal["theta0"]
    scale = ideal["source_gas_constant"] / gas
    # Kunz and Wagner, Eqs. (12)-(13), Table B6. For z > 0, both
    # ln(sinh z) and ln(cosh z) are z - ln 2 + ln(1 ∓ exp(-2z)).
    # The sign outside ln(cosh z) is negative. Skip zero-amplitude terms.
    active = [k for k in range(4, 8) if n[k]]
    signs = [1 if k % 2 == 0 else -1 for k in active]
    amplitudes = [sign * n[k] for sign, k in zip(signs, active, strict=True)]
    frequencies = [abs(theta[k]) for k in active]

    # Combine the constant and 1/T terms before rounding the transformed
    # coefficients to float64. Only the thermal part carries the R*/R factor.
    offset = sum(Decimal(a) for a in amplitudes)
    slope = sum(Decimal(a) * Decimal(f) for a, f in zip(amplitudes, frequencies, strict=True))
    constant = Decimal(n[1]) + Decimal(n[3]) * Decimal(tc).ln() - offset * Decimal(2).ln()
    lead = dict(
        type="Lead",
        R=gas,
        a_1=float(Decimal(scale) * constant - Decimal(rhoc).ln()),
        a_2=float(Decimal(scale) * Decimal(tc) * (Decimal(n[2]) + slope)),
    )
    terms = [lead, dict(type="LogT", R=gas, a=-scale * n[3])]
    if active:
        terms.append(
            dict(
                type="PlanckEinsteinGeneralized",
                R=gas,
                n=[scale * a for a in amplitudes],
                c=[1.0] * len(active),
                d=[-sign for sign in signs],
                theta=[-2 * tc * f for f in frequencies],
            )
        )
    return dict(R=gas, terms=terms)


def _eoscg_component(name, component, gas):
    """Verify and convert teqp's pure ideal model, retaining reference offsets."""
    path = Path(teqp.get_datapath()) / "dev" / "fluids" / f"{FLUIDS[name]}.json"
    eos = json.loads(path.read_text(encoding="utf-8"))["EOS"][0]
    np.testing.assert_equal(eos["alpha0"], component["ideal"])
    np.testing.assert_equal(eos["molar_mass"], component["molar_mass"])
    np.testing.assert_equal(eos["gas_constant"], component["source_gas_constant"])
    converted = teqp.convert_CoolProp_idealgas(str(path), 0)
    # Neumann et al., Eq. (2). Match the source R_i/R on thermal
    # coefficients only. The converted lead already includes -ln(rho_ci).
    scale = eos["gas_constant"] / gas
    for term in converted["terms"]:
        kind = term["type"]
        if kind == "Lead":
            log_rhoc = math.log(component["critical_density"])
            term["a_1"] = scale * (term["a_1"] + log_rhoc) - log_rhoc
            term["a_2"] *= scale
        elif kind in ("Constant", "LogT"):
            term["a"] *= scale
        elif kind in ("PlanckEinstein", "PowerT"):
            term["n"] = [scale * n for n in term["n"]]
        else:
            raise ValueError(f"Unexpected {kind} in {name}")
        term["R"] = gas
    converted["R"] = gas
    return converted


def _models(family, names):
    """Construct fixed models once per mixture, outside the paired timers."""
    stock = None
    if family == "GERG-2008":
        model = tf.gerg2008(names)
        data = tf.load_model_parameters("multiparameter.gerg-2008").as_dict()
        labels = [s.replace("_", "-") if s.startswith("n_") else s.replace("_", "") for s in names]
        components = [data["components"][name] for name in labels]
        terms = [_gerg_component(c, data["gas_constant"]) for c in components]
        stock = teqp.make_model({"kind": "GERG2008idealgas", "model": {"names": labels}})
    else:
        model = tf.eoscg2021(names)
        data = tf.load_model_parameters("multiparameter.eos-cg-2021").as_dict()
        components = [data["components"][name] for name in names]
        terms = [
            _eoscg_component(name, c, data["gas_constant"])
            for name, c in zip(names, components, strict=True)
        ]
    masses = np.array([c["molar_mass"] for c in components])
    np.testing.assert_equal(masses, model.molar_mass.numpy())
    return model, teqp.IdealHelmholtz(terms), masses, stock


def _reference_offsets(names):
    """Check the ideal reference of each pure gas, independently of the grid."""
    t, p = 298.15, 101325.0
    x = np.ones(1)
    offsets = {}
    for name in names:
        _, ideal, _, stock = _models("GERG-2008", [name])
        gas = stock.get_R(x)
        point = t, p / (gas * t), x
        # Kunz and Wagner, Table B1. At zero ideal h and s, both
        # alpha and its scaled inverse-temperature derivative equal -1.
        a, a10, _ = stock.get_Ar20n(*point)
        _check(np.array([a, a10]), -np.ones(2))
        b, b10, _ = ideal.get_Ar20n(*point)
        offsets[name] = dict(h_J_mol=gas * t * (b10 - a10), s_J_mol_K=gas * ((b10 - b) - (a10 - a)))
    return dict(
        source="Kunz and Wagner (2012), Eq. (12) and Table A1, doi:10.1021/je300655b",
        stock="GERG2008idealgas",
        T_K=t,
        P_Pa=p,
        matched_minus_stock=offsets,
    )


def _teqp_calls(residual, ideal, masses, t, rho, x):
    """Use scaled derivatives at fixed composition, with no state-dependent cache."""
    gas = residual.get_R(x)
    # IdealHelmholtz reports CODATA even for GERG. Only its dimensionless
    # derivatives enter the assembly. R is always the verified EOS constant.
    point = t, rho, x

    def joint():
        # Aij = (1/T)^i rho^j times the corresponding partial of alpha.
        # Only entries i+j <= 2 of the derivative matrix are defined.
        matrix = residual.get_deriv_mat2(*point)
        ar, r01, r02 = matrix[0].tolist()
        r10, r11 = matrix[1, :2].tolist()
        r20 = matrix.item(2, 0)
        a0, i10, i20 = ideal.get_Ar20n(*point).tolist()

        # Kunz and Wagner, Eqs. (18)-(21) and Tables B1-B2.
        alpha = a0 + ar
        a10 = i10 + r10
        z = 1 + r01
        stiffness = 1 + 2 * r01 + r02
        rt = gas * t
        p = rho * rt * z
        p_t = rho * gas * (z - r11)
        p_rho = rt * stiffness
        # Neumann et al., Table 1, Eqs. (12)-(14).
        cv = -gas * (i20 + r20)
        cp = cv + gas * (z - r11) ** 2 / stiffness
        w = math.sqrt((cp / cv) * p_rho / float(x @ masses))
        return (
            rt * alpha,
            gas * (a10 - alpha),
            rt * a10,
            rt * (a10 + z),
            rt * (alpha + z),
            p,
            p_t,
            p_rho,
            cv,
            cp,
            w,
        )

    def pressure_slopes():
        # Kunz and Wagner, Eq. (18) and Table B2.
        _, r01, r02 = residual.get_Ar02n(*point).tolist()
        z = 1 + r01
        return (
            rho * gas * t * z,
            rho * gas * (z - residual.get_Ar11(*point)),
            gas * t * (1 + 2 * r01 + r02),
        )

    def entropy():
        # Kunz and Wagner, Table B1.
        ar, r10 = residual.get_Ar10n(*point).tolist()
        a0, i10 = ideal.get_Ar10n(*point).tolist()
        return gas * ((i10 + r10) - (a0 + ar))

    def gibbs():
        ar, r01 = residual.get_Ar01n(*point).tolist()
        return gas * t * (ar + ideal.get_Ar00(*point) + 1 + r01)

    def enthalpy():
        return (
            gas
            * t
            * (ideal.get_Ar10(*point) + residual.get_Ar10(*point) + 1 + residual.get_Ar01(*point))
        )

    def heat(sound=False):
        # Neumann et al., Table 1, Eqs. (12)-(14).
        d = residual.get_deriv_mat2(*point)
        r01 = d.item(0, 1)
        stiffness = 1 + 2 * r01 + d.item(0, 2)
        cv = -gas * (ideal.get_Ar20(*point) + d.item(2, 0))
        cp = cv + gas * (1 + r01 - d.item(1, 1)) ** 2 / stiffness
        if sound:
            return math.sqrt((cp / cv) * gas * t * stiffness / float(x @ masses))
        return cp

    return dict(
        joint=joint,
        tracked=joint,
        molar_helmholtz_energy=lambda: (
            gas * t * (ideal.get_Ar00(*point) + residual.get_Ar00(*point))
        ),
        molar_entropy=entropy,
        molar_internal_energy=lambda: (
            gas * t * (ideal.get_Ar10(*point) + residual.get_Ar10(*point))
        ),
        molar_enthalpy=enthalpy,
        molar_gibbs_energy=gibbs,
        pressure=lambda: rho * gas * t * (1 + residual.get_Ar01(*point)),
        pressure_and_derivatives=pressure_slopes,
        molar_heat_capacity_cv=lambda: -gas * (ideal.get_Ar20(*point) + residual.get_Ar20(*point)),
        molar_heat_capacity_cp=heat,
        speed_of_sound=partial(heat, True),
    )


def _native_calls(model, t, rho, x):
    point = t, rho, x
    tracked = tuple(v.clone().requires_grad_() for v in point)
    calls = dict(
        joint=partial(model.molar_helmholtz_properties, *point),
        tracked=partial(model.molar_helmholtz_properties, *tracked),
        pressure=partial(model.pressure, t, rho.reciprocal(), x),
        pressure_and_derivatives=partial(model.pressure_and_derivatives, *point),
    )
    for field in (*_FIELDS[:5], *_FIELDS[8:]):
        calls[field] = partial(getattr(model, field), *point)
    return calls


def _measure(case, key, methods, args):
    """Alternate equal-sized blocks. Check all fields of the last call in each block."""
    samples = [[], []]
    first = {}
    for block in range(args.repeats + 2):
        count = 1 if block < 2 else args.paired_calls
        start = (block + case) % 2
        for k in (start, 1 - start):
            call = methods[k]
            begin = perf_counter_ns()
            for _ in range(count):
                result = call()
            elapsed = (perf_counter_ns() - begin) / (1000 * count)
            values = _values(result, "teqp" if k else "torch-flash", key)
            del result
            if block == 0:
                first[k] = values
            else:
                _check(values, first[k])
            samples[k].append(elapsed)
    _check(first[0], first[1])
    timings = {
        label: dict(first_us=v[0], samples_us=v[2:])
        for label, v in zip(("torch_flash", "teqp"), samples, strict=True)
    }
    return first[0], first[1], timings


def main():
    """Emit the coordinates, source identity, matched fields and paired latencies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--paired-calls", type=int, default=25)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.repeats = args.paired_calls = 1
    if min(args.repeats, args.paired_calls) < 1 or teqp.__version__ != "0.23.2":
        parser.error("Use positive counts and teqp 0.23.2")
    cfg = tf.configure(device="cpu", dtype=torch.float64, num_threads=1, num_interop_threads=1)
    assert tf.MolarHelmholtzProperties._fields == _FIELDS
    reference = json.loads(_REFERENCE.read_text(encoding="utf-8"))["checks"]
    checks = []
    for case, (family, source, names, residual, t, rho, x) in enumerate(_states()):
        if args.smoke and case not in (0, 50):
            continue
        if case % 10 == 0:
            model, ideal, masses, stock = _models(family, names)
        inputs = tuple(map(cfg.tensor, (t, rho, x)))
        _check_model(model, residual, inputs[2])
        row = dict(
            case=case,
            model=family,
            components=list(names),
            T_K=t,
            rho_mol_m3=rho,
            composition=x.tolist(),
            R_J_mol_K=residual.get_R(x),
        )
        target = reference[case]
        if any(target[k] != v for k, v in row.items()):
            raise ValueError(f"Unexpected input at case {case}")
        row.update(molar_masses_kg_mol=masses.tolist(), residual=source, timings={})
        row["teqp_ideal_R_J_mol_K"] = ideal.get_R(x)
        np.testing.assert_equal(ideal.get_R(x), 8.31446261815324)
        # The unscaled density logarithm contributes exactly one to Z.
        _check(
            np.array(
                [ideal.get_Ar01(t, rho, x), ideal.get_Ar02(t, rho, x), ideal.get_Ar11(t, rho, x)]
            ),
            np.array([1.0, -1.0, 0.0]),
        )
        native = _native_calls(model, *inputs)
        external = _teqp_calls(residual, ideal, masses, t, rho, x)
        for key, call in external.items():
            try:
                a, b, row["timings"][key] = _measure(case, key, (native[key], call), args)
                if key == "joint":
                    row.update(torch_flash=a.tolist(), teqp=b.tolist())
                    for values in (a, b):
                        _check(values[3:4], np.array([target["molar_enthalpy_J_mol"]]))
                        if len(values) != 11 or not (values[[5, 7, 8, 9, 10]] > 0).all():
                            raise ArithmeticError("Invalid homogeneous response")
                else:
                    indices = (
                        slice(None)
                        if key == "tracked"
                        else slice(5, 8)
                        if key == "pressure_and_derivatives"
                        else [_FIELDS.index(key)]
                    )
                    for values, library in ((a, "torch_flash"), (b, "teqp")):
                        _check(values, np.array(row[library])[indices])
            except (AssertionError, ArithmeticError) as exc:
                raise ArithmeticError(f"Case {case}, {key}") from exc

        if stock is not None:
            # Keep the unmodified teqp ideal reference as a separate diagnostic.
            # Its energy and entropy are never used to shift the timed outputs.
            raw = np.array(_teqp_calls(residual, stock, masses, t, rho, x)["joint"]())
            _check(raw[5:], np.array(row["teqp"][5:]))
            row["stock_gerg"] = raw.tolist()
        checks.append(row)
    if len(checks) != (2 if args.smoke else 80):
        raise ValueError("Incomplete grid")
    gerg_names = max((row["components"] for row in checks if "stock_gerg" in row), key=len)
    print(
        json.dumps(
            dict(
                generator=Path(__file__).name,
                versions=dict(
                    python=platform.python_version(),
                    torch=str(torch.__version__),
                    numpy=np.__version__,
                    teqp=teqp.__version__,
                    torch_flash=tf.__version__,
                ),
                protocol=dict(
                    device="cpu",
                    dtype="float64",
                    threads=1,
                    linked=hasattr(_helmholtz_cpu.Kernel, "operators"),
                    warmups=1,
                    fields=_FIELDS,
                    rtol=RTOL,
                    atol=ATOL,
                    **vars(args),
                ),
                gerg_ideal_reference=_reference_offsets(gerg_names),
                checks=checks,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
