"""Verify both GERG-2008 reference conventions on pure gases and mixtures."""

import json
from pathlib import Path

import torch

import torch_flash as tf

_LIMITS = {"rtol": 2e-12, "atol": 5e-14}


def test_gerg_databases_differ_only_in_the_ideal_integration_constants():
    article = tf.load_model_parameters("gerg-2008")
    iso = tf.load_model_parameters("GERG-2008-ISO")
    assert iso.identifier == "multiparameter.gerg-2008-iso"
    assert iso.version == "2008-ISO-20765-2:2015"
    assert iso.units == article.units
    original, adjusted = article.as_dict(), iso.as_dict()
    assert len(original["components"]) == 21
    assert len(original["pairs"]) == 210
    assert "ISO 20765-2:2015" in adjusted.pop("reference")
    original.pop("reference")
    for name, component in original["components"].items():
        adjusted["components"][name]["ideal"]["n0"][1:3] = component["ideal"]["n0"][1:3]
    assert adjusted == original
    default = tf.gerg2008()
    alternative = tf.multiparameter_eos("gerg2008-iso")
    assert default.metadata.model == article.model == "GERG-2008"
    assert alternative.metadata.model == iso.model == "GERG-2008-ISO"
    assert default.ideal_lead_constant.data_ptr() != alternative.ideal_lead_constant.data_ptr()


def test_gerg_iso_pure_ideal_zero_and_entropy_of_mixing():
    model = tf.gerg2008(parameter_set="GERG-2008-ISO", dtype=torch.float64, device="cpu")
    # ISO 20765-2:2015, Annex B.1, after Eq. (B.4). At fixed ideal density
    # alpha^0 and -T*d(alpha^0)/dT both equal -1 for every pure component.
    pure = torch.eye(21, dtype=torch.float64)
    mixture = torch.arange(1, 22, dtype=torch.float64)
    mixture /= mixture.sum()
    x = torch.cat((pure, mixture[None]))
    temperature = x.new_full((22,), 298.15, requires_grad=True)
    density = 101325 / (model.gas_constant * 298.15)
    alpha = model.alpha_ideal(temperature, density, x)
    slope = -temperature * torch.autograd.grad(alpha.sum(), temperature)[0]
    # Cancellation of terms of order 100 limits accuracy near zero.
    torch.testing.assert_close(slope + 1, torch.zeros_like(slope), rtol=0, atol=2e-13)
    entropy_over_r = -torch.special.xlogy(x, x).sum(-1)
    torch.testing.assert_close(slope - alpha, entropy_over_r, rtol=0, atol=2e-13)


def test_gerg_iso_molar_properties(num_regression):
    path = Path(__file__).parents[1] / "notebooks/performance/results/molar_teqp/after.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["versions"]["teqp"] == "0.23.2"
    fields = tf.MolarHelmholtzProperties._fields
    assert tuple(report["protocol"]["fields"]) == fields
    rows = [row for row in report["checks"] if row["model"] == "GERG-2008"]
    assert len(rows) == 50
    results = []
    for size in (2, 3, 5, 8, 21):
        group = [row for row in rows if len(row["components"]) == size]
        names = tuple(group[0]["components"])
        assert len(group) == 10 and all(tuple(row["components"]) == names for row in group)
        options = dict(dtype=torch.float64, device="cpu")
        iso = tf.gerg2008(names, parameter_set="GERG-2008-ISO", **options)
        article = tf.gerg2008(names, **options)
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
