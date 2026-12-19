"""Normalize published pure H2 measurements and expanded uncertainties (k = 2).

Run ``pixi run python scripts/extract_hydrogen_viscosity.py`` to read the three
Springer table pages, or pass ``--input-dir DIR`` with their UTF-8 HTML files
named betken2024.html, betken2025.html and owuna2024.html. Each page contains
one table with XML-compatible markup. The article DOIs and table numbers
below identify the CC BY 4.0 sources (https://creativecommons.org/licenses/by/4.0/).
See THIRD_PARTY_NOTICES.md for attribution. We select the measured viscosity,
convert to SI and retain the authors' calculated densities and repeat runs.
"""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree

_OUTPUT = Path(__file__).resolve().parents[1] / "tests/data/hydrogen_viscosity_experiments.csv"
# Article DOI, table number, original series size and separately labelled checks.
_TABLES = {
    "betken2024": ("10.1007/s10765-023-03328-6", 10, 18, 3),
    "betken2025": ("10.1007/s10765-024-03492-3", 8, 89, 8),
    "owuna2024": ("10.1007/s10765-024-03394-4", 6, 57, 0),
}


def _cells(row: ElementTree.Element) -> list[str]:
    return ["".join(cell.itertext()).replace("\ufeff", "").strip() for cell in row]


def _measurements(source: str, html: str) -> list[dict[str, str | int | Decimal]]:
    """Read one article's measurement rows, numbered from one in printed order."""
    doi, number, count, checks = _TABLES[source]
    if doi not in html or f"<title>Table {number} |" not in html or html.count("<table ") != 1:
        raise ValueError(f"Expected the HTML page for {doi}, Table {number}")
    table = ElementTree.fromstring(html[html.index("<table ") : html.index("</table>") + 8])
    header = _cells(table.findall("thead/tr")[0])
    # Betken (2024) reports two reductions of the same observations. The unstarred
    # values use the authors' own experimental H2/He zero-density viscosity ratio.
    eta, unc = (4, 7) if source == "betken2024" else (3, 4)
    label = "ηexp" if source == "betken2024" else "η"
    if (
        header[0] != "T/K"
        or header[1].lower() != "p/mpa"
        or header[eta].replace("(", "").replace(")", "") != f"{label}/µPa·s"
        or header[unc].replace("(µPa·s)", "µPa·s") != f"Uc({label})/µPa·s"
    ):
        raise ValueError(f"Unexpected viscosity columns or units in {source}")
    # Leachman normal-H2 densities in mol/L or mol/dm³ times 2.01588 g/mol
    # give kg/m³. Owuna et al. already report EOS mass densities in kg/m³.
    density_unit = header[2].split("/", 1)[1].strip("()").replace("\N{MINUS SIGN}", "-")
    mass_factor = {
        "mol·l-1": Decimal("2.01588"),
        "mol·dm-3": Decimal("2.01588"),
        "kg·m-3": Decimal(1),
    }[density_unit]
    rows: list[dict[str, str | int | Decimal]] = []
    repeat = False
    for row in table.findall("tbody/tr"):
        cells = _cells(row)
        if cells == ["Reproducibility checks"]:
            repeat = True
            continue
        if source == "owuna2024" and cells[-2] == "AARD":
            continue
        # Footnote d marks isotherms discussed previously by Khosravi et al.
        temperature = cells[0].removesuffix("d") if source == "betken2025" else cells[0]
        rows.append(
            {
                "source": source,
                "source_row": len(rows) + 1,
                "is_reproducibility_check": int(repeat),
                "temperature_K": Decimal(temperature),
                "pressure_Pa": format(Decimal(cells[1]).scaleb(6), "f"),  # MPa to Pa
                "source_density_kg_m3": Decimal(cells[2]) * mass_factor,
                "viscosity_Pa_s": Decimal(cells[eta]).scaleb(-6),  # µPa s to Pa s
                "expanded_uncertainty_Pa_s": Decimal(cells[unc]).scaleb(-6),
            }
        )
    if (
        len(rows) != count + checks
        or sum(r["is_reproducibility_check"] == 1 for r in rows) != checks
    ):
        raise ValueError(f"Unexpected number of measurements or repeat runs in {source}")
    return rows


def main() -> None:
    """Write the three complete pure-fluid tables in source order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output", type=Path, default=_OUTPUT)
    args = parser.parse_args()
    records = []
    for source, (doi, number, _, _) in _TABLES.items():
        if args.input_dir is None:
            url = f"https://link.springer.com/article/{doi}/tables/{number}"
            with urlopen(url, timeout=30) as response:
                html = response.read().decode("utf-8")
        else:
            html = (args.input_dir / f"{source}.html").read_text(encoding="utf-8")
        records.extend(_measurements(source, html))
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
