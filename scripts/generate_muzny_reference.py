"""Generate matched normal-hydrogen viscosity results from CoolProp and NeqSim.

Run ``pixi run -e benchmarks python scripts/generate_muzny_reference.py``.
HEOS::Hydrogen provides the mass density for each (T, P). Both transport
methods receive the same (T, mass density). The CSVs retain the unmodified
software outputs for verification of Muzny, Huber and Kazakov (2013),
doi:10.1021/je301273j, with correction doi:10.1021/acs.jced.2c00523.
"""

from __future__ import annotations

import csv
import math
import subprocess
from importlib.metadata import distribution, version
from pathlib import Path

from CoolProp import CoolProp

_DATA = Path(__file__).resolve().parents[1] / "tests/data"
_PRESSURES_MPA = (0.01, 0.1, 0.5, 1, 1.3, 2, 5, 10, 20, 40, 70, 100, 150, 200)
# Limit cryogenic pressures to sample fluid states. The grid includes
# both sides of the critical temperature and a state at 33.15 K, 1.3 MPa.
_ISOTHERMS_BY_MAX_MPA = {
    0.5: (15,),
    10: (18, 20),
    20: (25,),
    40: (30, 32, 33.15, 34),
    100: (40,),
    200: (50, 80, 100, 150, 200, 250, 298.15, 300, 350, 400, 500, 600, 800, 1000),
}


def _coolprop_state(
    fluid: CoolProp.AbstractState, temperature: float, pressure: float
) -> dict[str, float]:
    """Check the pressure round trip and resolve the HEOS viscosity terms in Pa s."""
    fluid.update(CoolProp.PT_INPUTS, pressure, temperature)
    density = fluid.rhomass()
    fluid.update(CoolProp.DmassT_INPUTS, density, temperature)
    residual = fluid.p() - pressure
    # Allow for cancellation when evaluating pressure in the cryogenic liquid.
    if fluid.phase() == CoolProp.iphase_twophase or not math.isclose(
        fluid.p(), pressure, rel_tol=1e-10
    ):
        raise ValueError(f"HEOS state mismatch at {temperature} K, {pressure} Pa: {residual} Pa")
    viscosity = fluid.viscosity()
    terms = fluid.viscosity_contributions()
    if not (
        0 < density < math.inf
        and 0 < viscosity < math.inf
        and terms["critical"] == 0
        and math.isclose(sum(terms.values()), viscosity, rel_tol=1e-14)
    ):
        raise ValueError(f"Unexpected CoolProp result at {temperature} K, {density} kg/m³")
    return {
        "temperature_K": temperature,
        "pressure_Pa": pressure,
        "mass_density_kg_m3": density,
        "pressure_residual_Pa": residual,
        "coolprop_viscosity_Pa_s": viscosity,
        "coolprop_dilute_Pa_s": terms["dilute"],
        "coolprop_initial_density_Pa_s": terms["initial_density"],
        "coolprop_residual_Pa_s": terms["residual"],
    }


def _neqsim(states: list[dict[str, float]]) -> list[float]:
    """Call the installed NeqSim MuznyViscosityMethod at the HEOS mass densities."""
    jar = distribution("neqsim").locate_file("neqsim/lib/neqsim-3.16.0.jar")
    source = Path(__file__).with_name("MuznyReferenceProbe.java")
    inputs = "".join(f"{s['temperature_K']} {s['mass_density_kg_m3']}\n" for s in states)
    output = subprocess.check_output(
        ["java", "-cp", str(jar), str(source)], input=inputs, text=True
    )
    return [float(value) for value in output.splitlines()]


def _write_reference(
    filename: str,
    fluid: CoolProp.AbstractState,
    versions: tuple[str, str],
    states: list[dict[str, float]],
) -> None:
    """Save the original predictions after checking their density dependence."""
    values = _neqsim(states)
    # CoolProp uses N_A sigma^3 rho/M in SI (TransportRoutines.cpp, v8.0.0).
    # NeqSim uses the numerical product sigma[nm]^3 rho[kg/m^3]
    # (MuznyViscosityMethod.java, v3.16.0). One cubic nm is 1e-27 m^3.
    factor = fluid.molar_mass() / (6.02214129e23 * 1e-27)
    for state, value in zip(states, values, strict=True):
        linear_shift = (factor - 1) * state["coolprop_initial_density_Pa_s"]
        # The residual density scales 1/0.011 and 90.909090909 kg/m³ differ
        # in the final digits. The largest relative effect is 1.17e-11 on the grid.
        error = value - state["coolprop_viscosity_Pa_s"] - linear_shift
        if not (value > 0 and abs(error) <= 2e-11 * state["coolprop_viscosity_Pa_s"]):
            raise ValueError(f"Unexpected NeqSim viscosity {value} Pa s for {state}")
        state["neqsim_viscosity_Pa_s"] = value
    with (_DATA / filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("coolprop_version", "neqsim_version", *states[0]))
        writer.writerows((*versions, *state.values()) for state in states)


def main() -> None:
    """Check the linear-density convention before writing raw results for both libraries."""
    versions = (version("CoolProp"), version("neqsim"))
    if versions != ("8.0.0", "3.16.0"):
        raise RuntimeError(f"Expected CoolProp 8.0.0 and NeqSim 3.16.0, got {versions}")
    fluid = CoolProp.AbstractState("HEOS", "Hydrogen")
    states = [
        _coolprop_state(fluid, temperature, pressure * 1e6)
        for limit, temperatures in _ISOTHERMS_BY_MAX_MPA.items()
        for temperature in temperatures
        for pressure in _PRESSURES_MPA
        if pressure <= limit
    ]
    _write_reference("muzny_hydrogen_viscosity.csv", fluid, versions, states)

    # Visit each printed row in order, retaining repeated experimental conditions.
    measured_states = []
    for file in ("hydrogen_viscosity_experiments.csv", "nist_thermoml_hydrogen_viscosity.csv"):
        with (_DATA / file).open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                measured_states.append(
                    _coolprop_state(fluid, float(row["temperature_K"]), float(row["pressure_Pa"]))
                )
    _write_reference("muzny_experimental_states.csv", fluid, versions, measured_states)


if __name__ == "__main__":
    main()
