import runpy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
AUDIT_MODULE = runpy.run_path(str(ROOT / "scripts" / "check_data_rights.py"))
audit_data_rights = AUDIT_MODULE["audit_data_rights"]
audit_public_figure_manifest = AUDIT_MODULE["audit_public_figure_manifest"]
audit_tracked_data_rights = AUDIT_MODULE["audit_tracked_data_rights"]


def test_research_data_rights_ledger_is_complete() -> None:
    assert not audit_data_rights(
        ROOT / "tests" / "data",
        ROOT / "tests" / "data" / "rights.yaml",
    )


def test_public_figures_stay_within_declared_release_boundary() -> None:
    assert not audit_public_figure_manifest(
        ROOT / "docs" / "assets" / "validation" / "manifest.yaml",
        ROOT / "tests" / "data" / "rights.yaml",
    )


def test_public_figure_audit_enforces_figure_only_boundary(tmp_path: Path) -> None:
    figure = {
        "evidence_class": "validation",
        "publication_form": "rendered-plot",
        "observation_level_markers": True,
        "machine_readable_observation_values": False,
        "data_tables_distributed": False,
        "data_artifacts": ["pedersen_2024_gerg_z.csv"],
    }
    manifest_path = tmp_path / "manifest.yaml"

    def audit(name, entry):
        (tmp_path / name).write_bytes(b"placeholder")
        manifest_path.write_text(yaml.safe_dump({"figures": {name: entry}}), encoding="utf-8")
        return audit_public_figure_manifest(manifest_path, ROOT / "tests" / "data" / "rights.yaml")

    assert not audit("plot.png", figure)
    with_table = audit("unsafe.png", {**figure, "data_tables_distributed": True})
    assert any("outside the declared figure-only boundary" in item for item in with_table)
    points = audit(
        "unsafe.png",
        {
            "evidence_class": "validation",
            "publication_form": "point-level",
            "observation_level_values": True,
            "data_artifacts": ["pedersen_2024_gerg_z.csv"],
        },
    )
    assert any("outside the declared figure-only boundary" in item for item in points)


def test_repository_audit_rejects_tracked_uncleared_csv() -> None:
    violations = audit_tracked_data_rights(
        ("tests/data/not-cleared/pedersen_2024_gerg_z.csv",),
        ROOT / "tests" / "data" / "rights.yaml",
    )

    assert violations == (
        "tests/data/not-cleared/pedersen_2024_gerg_z.csv: "
        "not-cleared research data must not be tracked",
    )


def test_ledger_restricts_uncleared_csv_to_dedicated_subdirectory(tmp_path: Path) -> None:
    ledger = {
        "artifacts": {
            "private.csv": {
                "status": "not-cleared",
                "basis": "permission not established",
                "source": "https://example.com/private",
            }
        }
    }
    ledger_path = tmp_path / "rights.yaml"
    ledger_path.write_text(yaml.safe_dump(ledger), encoding="utf-8")

    assert not audit_data_rights(tmp_path, ledger_path)
    private = tmp_path / "not-cleared" / "private.csv"
    private.parent.mkdir()
    private.write_text("value\n1\n", encoding="utf-8")
    assert not audit_data_rights(tmp_path, ledger_path)
    private.rename(tmp_path / private.name)
    assert audit_data_rights(tmp_path, ledger_path) == (
        "private.csv: not-cleared CSV must be under not-cleared/",
    )


def test_ledger_rejects_open_csv_in_not_cleared_subdirectory(
    tmp_path: Path,
) -> None:
    not_cleared = tmp_path / "not-cleared"
    not_cleared.mkdir()
    (not_cleared / "open.csv").write_text("value\n1\n", encoding="utf-8")
    ledger = {
        "artifacts": {
            "open.csv": {
                "status": "open",
                "basis": "reusable source",
                "license": "CC0-1.0",
                "source": "https://example.com/open",
            }
        }
    }
    ledger_path = tmp_path / "rights.yaml"
    ledger_path.write_text(yaml.safe_dump(ledger), encoding="utf-8")

    violations = audit_data_rights(tmp_path, ledger_path)

    assert violations == (f"not-cleared/open.csv: open CSV must be directly under {tmp_path}",)
