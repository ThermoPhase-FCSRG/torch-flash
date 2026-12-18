"""Cross-check the CO2 + water pressure roots at 250 K with teqp 0.23.2.

Run with teqp installed and redirect stdout to JSON. The teqp multifluid
database supplies its own pure and binary parameters. Their equality for
this pair is checked here, independently of the pressure-root search.
Only homogeneous responses are tested. Neither phase splitting nor solids
are considered. See Neumann et al. (2023), doi:10.1007/s10765-023-03263-6,
Tables 1, 3-5 and supplementary Table S7 for equations, data and ranges.
"""

import json
from pathlib import Path

import numpy as np
import teqp
import torch

import torch_flash as tf

NAMES = ("carbon_dioxide", "water")
FLUIDS = ("CarbonDioxide", "Water")
X = np.array([0.98, 0.02])
T = 250.0
# Neumann et al. (2023), Sec. 2.1. Use the common SI R for the residual
# terms and the pure-fluid gas constants only for the ideal contributions.
R = 8.31446261815324


def _check_parameters(root):
    native = tf.load_model_parameters("multiparameter.eos-cg-2021").as_dict()
    np.testing.assert_equal(native["gas_constant"], R)
    for name, fluid in zip(NAMES, FLUIDS, strict=True):
        source = root / "dev" / "fluids" / f"{fluid}.json"
        eos = json.loads(source.read_text())["EOS"][0]
        component = native["components"][name]
        reducing = eos["STATES"]["reducing"]
        np.testing.assert_equal(component["critical_temperature"], reducing["T"])
        np.testing.assert_equal(component["critical_density"], reducing["rhomolar"])
        np.testing.assert_equal(component["source_gas_constant"], eos["gas_constant"])
        np.testing.assert_equal(component["ideal"], eos["alpha0"])
        np.testing.assert_equal(component["residual"], eos["alphar"])

    def records(table):
        return json.loads((root / "dev" / "mixtures" / f"mixture_{table}.json").read_text())

    # Neumann et al. (2023), Tables 4 and 5. The order fixes the beta convention.
    pair = native["pairs"]["|".join(NAMES)]
    binary = next(r for r in records("binary_pairs") if (r["Name1"], r["Name2"]) == FLUIDS)
    for key, external in (
        ("beta_temperature", "betaT"),
        ("gamma_temperature", "gammaT"),
        ("beta_volume", "betaV"),
        ("gamma_volume", "gammaV"),
        ("departure_scale", "F"),
    ):
        np.testing.assert_equal(pair[key], binary[external])
    departure = next(r for r in records("departure_functions") if r["Name"] == binary["function"])
    (terms,) = pair["departure"]
    for key in ("d", "t", "n", "l"):
        np.testing.assert_equal(terms[key], departure[key])


def _roots(oracle, pressure):
    """Find sign changes and bisect in density, independently of torch-flash."""

    def residual(rho):
        # Neumann et al. (2023), Eq. (11). Ar01 = delta * alpha_r,delta.
        return R * T * rho * (1 + oracle.get_Ar01(T, rho, X)) - pressure

    grid = np.geomspace(1e-4, 2e6, 8193)
    values = np.array([residual(rho) for rho in grid])
    if not np.isfinite(values).all():
        raise ArithmeticError("Nonfinite pressure on the oracle grid")
    for i in np.flatnonzero(np.diff(np.signbit(values))):
        low, high = grid[i : i + 2]
        for _ in range(64):
            mid = (low + high) / 2
            if mid == low or mid == high:
                break
            if np.signbit(residual(mid)) == np.signbit(values[i]):
                low = mid
            else:
                high = mid
        rho = min((low, high), key=lambda d: abs(residual(d)))
        np.testing.assert_allclose(residual(rho) / pressure, 0, atol=1e-9)
        yield rho


def _gaussian_cv(source, tau, delta):
    """Evaluate the pure-fluid Gaussian contribution to Cv at mixture coordinates."""
    # Span and Wagner (1996), Eq. (6.5), Table 31, terms 35-39 for CO2.
    # Wagner and Pruss (2002), Eq. (6.6), Table 6.2, terms 52-54 for water.
    series = json.loads(source.read_text())["EOS"][0]["alphar"]
    terms = next(row for row in series if row["type"] == "ResidualHelmholtzGaussian")
    n, d, t, eta, eps, beta, gamma = (
        np.asarray(terms[k]) for k in ("n", "d", "t", "eta", "epsilon", "beta", "gamma")
    )
    exponent = -eta * (delta - eps) ** 2 - beta * (tau - gamma) ** 2
    values = n * delta**d * tau**t * np.exp(exponent)
    # Apply -R tau² d²/dtau² to each term at fixed delta.
    derivative = t - 2 * beta * tau * (tau - gamma)
    return -R * np.sum(values * (derivative**2 - t - 2 * beta * tau**2))


def _cv_parts(root, oracle, rho):
    """Separate pure and binary contributions at the same reduced variables."""
    tau, delta = oracle.get_Tr(X) / T, rho / oracle.get_rhor(X)
    pure = []
    gaussian = []
    ideal = 0.0
    for fraction, fluid in zip(X, FLUIDS, strict=True):
        source = root / "dev" / "fluids" / f"{fluid}.json"
        gaussian.append(fraction * _gaussian_cv(source, tau, delta))
        ideal_terms = teqp.convert_CoolProp_idealgas(str(source), 0)
        gas = teqp.IdealHelmholtz([ideal_terms])
        one = np.ones(1)
        ideal -= fraction * ideal_terms["R"] * gas.get_Ar20(T, rho, one)
        # Neumann et al. (2023), Eqs. (3), (4), (12). Ar20 = tau² * alpha_r,tautau.
        model = teqp.build_multifluid_model([fluid], str(root))
        state = model.get_Tr(one) / tau, model.get_rhor(one) * delta, one
        pure.append(-fraction * R * model.get_Ar20(*state))
    residual = -R * oracle.get_Ar20(T, rho, X)
    return dict(
        teqp_cv=ideal + residual,
        cv_ideal=ideal,
        cv_pure_co2=pure[0],
        cv_pure_water=pure[1],
        cv_departure=residual - sum(pure),
        cv_gaussian_co2=gaussian[0],
        cv_gaussian_water=gaussian[1],
    )


def _audit(root, oracle, model, pressure):
    x = torch.from_numpy(X)
    t, p = x.new_tensor(T), x.new_tensor(pressure)
    selected = model.molar_volume(t, p, x).reciprocal()
    # Enumerate raw pressure crossings separately from stable-root selection.
    grid = torch.linspace(np.log(1e-4), np.log(2e6), 8193, dtype=x.dtype)
    roots = model._bracketed_log_densities(grid, model._density_residual(t, p, x)).exp()
    reference = list(_roots(oracle, pressure))
    np.testing.assert_equal(len(reference), 3)
    np.testing.assert_allclose(roots.numpy(), reference, rtol=2e-13, atol=0)
    for rho, expected in zip(roots, reference, strict=True):

        def pressure_at(density):
            return model.pressure(t, density.reciprocal(), x)

        error = float(pressure_at(rho) / p - 1)
        np.testing.assert_allclose(error, 0, atol=1e-8)
        slope = float(torch.func.grad(pressure_at)(rho))
        cv = float(model.molar_heat_capacity_cv(t, rho, x))
        z = pressure / (R * T * float(rho))
        gibbs = float(model.alpha_residual(t, rho, x)) + z - 1 - np.log(z)

        # Differentiate Neumann et al. (2023), Eq. (11) at constant T and x.
        dp_drho = (
            R * T * (1 + 2 * oracle.get_Ar01(T, expected, X) + oracle.get_Ar02(T, expected, X))
        )
        parts = _cv_parts(root, oracle, expected)
        z_ref = pressure / (R * T * expected)
        g_ref = oracle.get_Ar00(T, expected, X) + z_ref - 1 - np.log(z_ref)
        np.testing.assert_allclose(
            [slope, cv, gibbs], [dp_drho, parts["teqp_cv"], g_ref], rtol=2e-10, atol=0
        )
        yield dict(
            P_MPa=pressure / 1e6,
            rho_mol_m3=float(rho),
            relative_pressure_error=error,
            g_res_rt=gibbs,
            cv=cv,
            dp_drho=slope,
            admissible=cv > 0 and slope > 0,
            selected=bool(torch.isclose(selected, rho, rtol=2e-13, atol=0)),
            teqp_rho_mol_m3=expected,
            teqp_dp_drho=dp_drho,
            teqp_g_res_rt=g_ref,
            **parts,
        )


def main():
    """Write SI responses and one label per pressure crossing."""
    tf.configure(device="cpu", dtype=torch.float64, num_threads=1, num_interop_threads=1)
    root = Path(teqp.get_datapath())
    _check_parameters(root)
    oracle = teqp.build_multifluid_model(list(FLUIDS), str(root))
    model = tf.eoscg2021(NAMES)
    rows = []
    for pressure in (4e6, 15e6):
        candidates = list(_audit(root, oracle, model, pressure))
        best = min((r for r in candidates if r["admissible"]), key=lambda r: r["g_res_rt"])
        if not best["selected"] or sum(r["selected"] for r in candidates) != 1:
            raise ArithmeticError("Unexpected stable-root selection")
        rows.extend(candidates)
    print(
        json.dumps(
            dict(
                teqp=teqp.__version__,
                torch=str(torch.__version__),
                components=NAMES,
                composition=X.tolist(),
                T_K=T,
                R=R,
                rows=rows,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
