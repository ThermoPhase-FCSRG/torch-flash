"""Check joint and individual properties against the frozen teqp 0.23.2 grid."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from torch_flash import MolarHelmholtzProperties
from torch_flash.eos import eoscg2021, gerg2008

_LIMITS = {"rtol": 2e-12, "atol": 5e-14}
_DATA = Path(__file__).parents[1] / "notebooks/performance/results"


@pytest.fixture(scope="module")
def molar_report():
    """Read the frozen 80-state teqp grid without importing external software."""
    report = json.loads((_DATA / "molar_teqp/after.json").read_text(encoding="utf-8"))
    assert tuple(report["protocol"]["fields"]) == MolarHelmholtzProperties._fields
    assert report["versions"]["teqp"] == "0.23.2"
    assert len(report["checks"]) == 80
    return report


@pytest.fixture(scope="module")
def gerg_rows(molar_report):
    rows = [row for row in molar_report["checks"] if row["model"] == "GERG-2008"]
    assert len(rows) == 50
    return rows


def test_matched_molar_properties(num_regression, molar_report):
    reference = json.loads(
        (_DATA / "molar_helmholtz/enthalpy_reference.json").read_text(encoding="utf-8")
    )
    fields = MolarHelmholtzProperties._fields
    rows = []
    models = {}
    for case, (row, point) in enumerate(
        zip(molar_report["checks"], reference["checks"], strict=True)
    ):
        assert case == row["case"]
        for key in ("case", "model", "components", "T_K", "rho_mol_m3", "composition", "R_J_mol_K"):
            assert row[key] == point[key]
        key = row["model"], tuple(row["components"])
        if key not in models:
            factory = {"GERG-2008": gerg2008, "EOS-CG-2021": eoscg2021}[key[0]]
            models[key] = factory(key[1], device="cpu", dtype=torch.float64)
        model = models[key]
        tensor = model.gas_constant.new_tensor
        t, rho, x = (tensor(row[name]) for name in ("T_K", "rho_mol_m3", "composition"))
        target = tensor(row["teqp"])
        assert target.shape == (11,)
        state = model.molar_helmholtz_properties(t, rho, x)
        separate = (
            *(getattr(model, name)(t, rho, x) for name in fields[:5]),
            *model.pressure_and_derivatives(t, rho, x),
            *(getattr(model, name)(t, rho, x) for name in fields[8:]),
        )
        for values in (state, separate):
            torch.testing.assert_close(torch.stack(values), target, **_LIMITS)
        torch.testing.assert_close(model.pressure(t, rho.reciprocal(), x), target[5], **_LIMITS)
        torch.testing.assert_close(target[3], tensor(point["molar_enthalpy_J_mol"]), **_LIMITS)
        rows.append(torch.stack((t, rho, *state)))

    columns = ("T_K", "rho_mol_m3", *fields)
    num_regression.check(
        dict(zip(columns, torch.stack(rows).T.numpy(), strict=True)), default_tolerance=_LIMITS
    )


def test_gerg_reference_offsets_explain_stock_outputs(molar_report, gerg_rows):
    reference = molar_report["gerg_ideal_reference"]
    assert (reference["T_K"], reference["P_Pa"]) == (298.15, 101325.0)
    offsets = reference["matched_minus_stock"]
    assert len(offsets) == 21
    # At the stock ideal zero, h/(RT) = 1 + A10 and s/R = A10 - A00.
    # Compare the scaled derivatives so that near-zero h or s does not
    # subtract almost equal terms in the quantities under test.
    model = gerg2008(tuple(offsets), device="cpu", dtype=torch.float64)
    tensor = model.gas_constant.new_tensor
    t = tensor([reference["T_K"]] * len(offsets), requires_grad=True)
    rho = reference["P_Pa"] / (model.gas_constant * reference["T_K"])
    pure = torch.eye(len(offsets), dtype=t.dtype, device=t.device)
    alpha = model.alpha_ideal(t, rho, pure)
    (slope,) = torch.autograd.grad(alpha.sum(), t)
    h = tensor([c["h_J_mol"] for c in offsets.values()])
    s = tensor([c["s_J_mol_K"] for c in offsets.values()])
    a10 = h / (model.gas_constant * t) - 1.0
    torch.testing.assert_close(-t * slope, a10, **_LIMITS)
    torch.testing.assert_close(alpha, a10 - s / model.gas_constant, **_LIMITS)

    for row in gerg_rows:
        pure = [offsets[name] for name in row["components"]]
        dh, ds = np.array(row["composition"]) @ [[c["h_J_mol"], c["s_J_mol_K"]] for c in pure]
        # Kunz and Wagner (2012), Table B1. Only the first five fields
        # depend on the energy or entropy reference at fixed T, rho and x.
        da = dh - row["T_K"] * ds
        shift = np.zeros(11)
        shift[:5] = da, ds, dh, dh, da
        np.testing.assert_allclose(
            row["teqp"] - shift, row["stock_gerg"], **_LIMITS, equal_nan=False
        )


def test_gerg_ideal_mixtures_against_thermopack(molar_report):
    # The external engines run only in scripts/verify_gerg_ideal_reference.py.
    report = json.loads((_DATA / "molar_teqp/ideal_reference.json").read_text(encoding="utf-8"))
    assert report["versions"]["thermopack"] == "2.2.3"
    assert report["versions"]["neqsim"] == "3.16.0"
    assert len(report["pure"]) == 21
    assert [row["case"] for row in report["mixtures"]] == list(range(50))
    grid = molar_report["checks"]
    for start in range(0, 50, 10):
        rows = grid[start : start + 10]
        points = report["mixtures"][start : start + 10]
        model = gerg2008(tuple(rows[0]["components"]), device="cpu", dtype=torch.float64)
        tensor = model.gas_constant.new_tensor
        t = tensor([row["T_K"] for row in rows], requires_grad=True)
        rho = tensor([row["rho_mol_m3"] for row in rows])
        x = tensor([row["composition"] for row in rows])
        alpha = model.alpha_ideal(t, rho, x)
        (slope,) = torch.autograd.grad(alpha.sum(), t)
        gas = model.gas_constant
        # Kunz and Wagner (2012), Eqs. (19)-(21) with ideal Z = 1.
        pair = torch.stack((gas * t * (1 - t * slope), gas * (-t * slope - alpha)), dim=-1)
        for key in ("DEFAULT", "IDGAS"):
            target = tensor([point["values"][key] for point in points])
            torch.testing.assert_close(pair, target, **_LIMITS)
        # Pressure is independent of the reference for h and s.
        np.testing.assert_allclose(
            [p["neqsim_total"][2] for p in points],
            [r["teqp"][5] for r in rows],
            **_LIMITS,
            equal_nan=False,
        )


def test_gerg_iso_molar_properties(num_regression, gerg_rows):
    fields = MolarHelmholtzProperties._fields
    results = []
    for size in (2, 3, 5, 8, 21):
        group = [row for row in gerg_rows if len(row["components"]) == size]
        names = tuple(group[0]["components"])
        assert len(group) == 10 and all(tuple(row["components"]) == names for row in group)
        options = dict(dtype=torch.float64, device="cpu")
        iso = gerg2008(names, parameter_set="GERG-2008-ISO", **options)
        article = gerg2008(names, **options)
        tensor = iso.gas_constant.new_tensor
        inputs = [
            tensor([row[key] for row in group]) for key in ("T_K", "rho_mol_m3", "composition")
        ]
        expected = tensor([row["stock_gerg"] for row in group])
        batch = torch.stack(iso.molar_helmholtz_properties(*inputs), dim=-1)
        torch.testing.assert_close(batch, expected, **_LIMITS)
        original = torch.stack(article.molar_helmholtz_properties(*inputs), dim=-1)
        # Pressure and its derivatives depend only on the residual terms.
        torch.testing.assert_close(batch[:, 5:8], original[:, 5:8], rtol=0, atol=0)
        # Heat capacities and sound speed can round differently when
        # derivatives of the affine terms cancel in the thermal expression.
        torch.testing.assert_close(batch[:, 8:], original[:, 8:], **_LIMITS)
        for state, target in zip(zip(*inputs, strict=True), expected, strict=True):
            values = torch.stack(iso.molar_helmholtz_properties(*state))
            torch.testing.assert_close(values, target, **_LIMITS)
            results.append(values)
    num_regression.check(
        dict(zip(fields, torch.stack(results).T.numpy(), strict=True)), default_tolerance=_LIMITS
    )
