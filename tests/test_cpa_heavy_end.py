"""Heavy-end correlations and component construction for CPA."""

from __future__ import annotations

import pytest
import torch

import torch_flash.eos.cpa_heavy_end as cpa_heavy_module
from torch_flash import PseudoComponentCut
from torch_flash.database import ModelParameterSet, load_model_parameters
from torch_flash.eos.cpa import CPAEOS
from torch_flash.eos.cpa_heavy_end import (
    cpa_components_from_cuts,
    cpa_heavy_end_correlations,
    cpa_monomer_properties,
    cpa_pseudocomponent,
)
from torch_flash.exceptions import ConvergenceError, ParameterDatabaseError


def test_cpa_heavy_end_adapter_and_custom_correlation_set():
    correlations = cpa_heavy_end_correlations()
    assert correlations.srk_omega_a == pytest.approx(0.42748)
    normal = cpa_monomer_properties(371.58, 0.684)
    assert normal.used_boiling_point_match
    assert normal.critical_temperature > 500.0
    assert normal.critical_pressure > 1.0e6
    assert 0.0 < normal.acentric_factor < 1.0

    pseudo = cpa_pseudocomponent("C7-C10", 400.0, 0.75, 0.12)
    model = CPAEOS((pseudo,))
    assert model.names == ("C7-C10",)
    torch.testing.assert_close(model.molar_mass, torch.tensor([0.12], dtype=torch.float64))

    cuts = (
        PseudoComponentCut("C7-C10", 0.4, 400.0, 0.75, 0.12),
        PseudoComponentCut("C11+", 0.6, 550.0, 0.85, 0.25),
    )
    characterized = cpa_components_from_cuts(cuts, dtype=torch.float32)
    assert len(characterized.components) == len(characterized.monomer_properties) == 2
    assert characterized.mole_fractions.dtype == torch.float32
    torch.testing.assert_close(
        characterized.mole_fractions,
        torch.tensor([0.4, 0.6], dtype=torch.float32),
    )

    custom = load_model_parameters("cpa-yan-2009").as_dict()
    custom["heavy_end_correlations"]["srk_omega_a"] = 0.5
    parameter_set = ModelParameterSet(
        "cpa.custom-heavy-end",
        "cpa",
        "CPA",
        "1",
        custom,
    )
    changed = cpa_monomer_properties(371.58, 0.684, parameter_set)
    assert changed.a0 / normal.a0 == pytest.approx(0.5 / 0.42748)


def test_cpa_heavy_end_input_and_payload_errors():
    with pytest.raises(ValueError, match="name"):
        cpa_pseudocomponent("", 400.0, 0.8, 0.2)
    with pytest.raises(ValueError, match="molar mass"):
        cpa_pseudocomponent("bad", 400.0, 0.8, -1.0)
    with pytest.raises(ValueError, match="finite and positive"):
        cpa_monomer_properties(-1.0, 0.8)
    with pytest.raises(ValueError, match="at least one"):
        cpa_components_from_cuts(())
    bad_cut = PseudoComponentCut("bad", 0.0, 400.0, 0.8, 0.2)
    with pytest.raises(ValueError, match="positive sum"):
        cpa_components_from_cuts((bad_cut,))

    wrong_kind = ModelParameterSet("wrong.kind", "activity", "NRTL", "1", {})
    with pytest.raises(ParameterDatabaseError, match="not a CPA"):
        cpa_heavy_end_correlations(wrong_kind)
    base = load_model_parameters("cpa-yan-2009").as_dict()
    missing = dict(base)
    missing.pop("heavy_end_correlations")
    with pytest.raises(ParameterDatabaseError, match="heavy_end_correlations"):
        cpa_heavy_end_correlations(
            ModelParameterSet("cpa.missing-heavy", "cpa", "CPA", "1", missing)
        )
    malformed = load_model_parameters("cpa-yan-2009").as_dict()
    malformed["heavy_end_correlations"]["srk_m"] = [1.0]
    with pytest.raises(ParameterDatabaseError, match="requires 3"):
        cpa_heavy_end_correlations(ModelParameterSet("cpa.bad-heavy", "cpa", "CPA", "1", malformed))

    nonfinite = load_model_parameters("cpa-yan-2009").as_dict()
    nonfinite["heavy_end_correlations"]["srk_m"] = [1.0, float("nan"), 1.0]
    with pytest.raises(ParameterDatabaseError, match="must be finite"):
        cpa_heavy_end_correlations(
            ModelParameterSet("cpa.nonfinite-heavy", "cpa", "CPA", "1", nonfinite)
        )

    nonpositive = load_model_parameters("cpa-yan-2009").as_dict()
    nonpositive["heavy_end_correlations"]["srk_omega_a"] = 0.0
    with pytest.raises(ParameterDatabaseError, match="finite and positive"):
        cpa_heavy_end_correlations(
            ModelParameterSet("cpa.nonpositive-heavy", "cpa", "CPA", "1", nonpositive)
        )

    missing_ratio = load_model_parameters("cpa-yan-2009").as_dict()
    missing_ratio["heavy_end_correlations"].pop("critical_temperature_ratio")
    with pytest.raises(ParameterDatabaseError, match="critical_temperature_ratio"):
        cpa_heavy_end_correlations(
            ModelParameterSet("cpa.missing-ratio", "cpa", "CPA", "1", missing_ratio)
        )

    invalid_cut = PseudoComponentCut("C7+", 1.0, 400.0, 0.8, 0.2)
    object.__setattr__(invalid_cut, "mole_fraction", float("nan"))
    with pytest.raises(ValueError, match="finite and nonnegative"):
        cpa_components_from_cuts((invalid_cut,))


def test_cpa_heavy_end_correlation_domain_and_boiling_match_paths(monkeypatch):
    correlations = cpa_heavy_end_correlations()
    assert (
        cpa_heavy_module._pure_srk_fugacity_difference(
            0.1,
            100.0,
            correlations.normal_boiling_pressure,
            500.0,
            3.0e6,
            correlations,
        )
        is None
    )

    invalid_domain = load_model_parameters("cpa-yan-2009").as_dict()
    invalid_domain["heavy_end_correlations"]["critical_temperature_ratio"]["numerator"] = [
        -100.0,
        0.0,
        0.0,
    ]
    invalid_domain["heavy_end_correlations"]["critical_temperature_ratio"]["denominator"] = [
        0.0,
        0.0,
        0.0,
    ]
    with pytest.raises(ValueError, match="physical correlation domain"):
        cpa_monomer_properties(
            400.0,
            0.8,
            ModelParameterSet("cpa.invalid-domain", "cpa", "CPA", "1", invalid_domain),
        )

    extrapolated = load_model_parameters("cpa-yan-2009").as_dict()
    extrapolated["heavy_end_correlations"]["normal_alkane_temperature"] = [
        1.0,
        0.0,
        1.0,
    ]
    result = cpa_monomer_properties(
        400.0,
        0.8,
        ModelParameterSet("cpa.extrapolated", "cpa", "CPA", "1", extrapolated),
    )
    assert not result.used_boiling_point_match
    assert result.acentric_factor > 0.0

    monkeypatch.setattr(
        cpa_heavy_module,
        "_pure_srk_fugacity_difference",
        lambda *args: None,
    )
    with pytest.raises(ConvergenceError, match="could not match"):
        cpa_monomer_properties(371.58, 0.684)
