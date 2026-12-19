"""Extract Sakoda et al.'s normal-hydrogen measurements from the NIST ThermoML archive.

Run from the project root in an isolated Pixi environment::

    pixi exec --spec thermoml-io=0.1.3 python scripts/extract_thermoml_hydrogen_viscosity.py

The NIST archive, doi:10.18434/mds2-2422 (2020-09-30 snapshot), contains
three pure H2 viscosity datasets. Select the study published after Muzny
et al. (2013). Sakoda et al., J. Chem. Thermodyn. 89 (2015), 22-26,
doi:10.1016/j.jct.2015.04.028, report 1.4% expanded uncertainty (k = 2)
in the abstract. The TRC compiler supplies a separate 95% estimate per row.
"""

from __future__ import annotations

import csv
import json
from decimal import Decimal
from pathlib import Path

from thermoml_io import fetch_thermoml_archive, get_archive_source, query_thermoml_archive

_TARGET = Path(__file__).resolve().parents[1] / "tests/data/nist_thermoml_hydrogen_viscosity.csv"
_ARCHIVE_SHA256 = "231161b5e443dc1ae0e5da8429d86a88474cb722016e5b790817bb31c58d7ec2"
_HYDROGEN = "UFHFLCQGNIYNRP-UHFFFAOYSA-N"
_DOI = "10.1016/j.jct.2015.04.028"


def main() -> None:
    """Normalize all 20 gas measurements in ThermoML dataset 1 to SI in archive order."""
    # fetch_thermoml_archive checks the cached or downloaded bytes against this digest.
    if get_archive_source().sha256 != _ARCHIVE_SHA256:
        raise ValueError("Expected the NIST 2020-09-30 archive")
    result = query_thermoml_archive(
        fetch_thermoml_archive(),
        components=_HYDROGEN,
        component_match="exact",
        serialized_prefilters=(_HYDROGEN,),
        property_name="viscosity",
        independent_variable="temperature",
        on_error="raise",
    )
    table = result.analysis_table
    records = []
    for row in table.rows:
        data = dict(zip(table.columns, row, strict=True))
        if data["DOI"] != _DOI:
            continue
        metadata = json.loads(data["metadata"])
        (uncertainty,) = metadata["property"]["uncertainties"]
        if not (
            data["Dataset"] == f"{_DOI}#pure-or-mixture-1"
            and data["Phases"] == "Gas"
            and data["Method"] == "Vibrating wire viscometry"
            and uncertainty["evaluator"] == "Data file compiler"
            and uncertainty["confidence_level"] == "95"
        ):
            raise ValueError("Unexpected Sakoda dataset or uncertainty assessment")
        viscosity = Decimal(data["Viscosity, Pa*s"])
        records.append(
            {
                "source": "sakoda2015",
                "temperature_K": data["Temperature, K"],
                "pressure_Pa": Decimal(data["Pressure, kPa"]) * 1000,
                "viscosity_Pa_s": viscosity,
                "expanded_uncertainty_Pa_s": Decimal("0.014") * viscosity,
                "trc_expanded_uncertainty_Pa_s": Decimal(uncertainty["expanded_value"]),
                "doi": _DOI,
                "dataset_number": metadata["dataset"]["number"],
                "point_number": len(records) + 1,
            }
        )
    if len(records) != 20 or len({(r["temperature_K"], r["pressure_Pa"]) for r in records}) != 20:
        raise ValueError("Expected 20 distinct Sakoda states")
    with _TARGET.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
