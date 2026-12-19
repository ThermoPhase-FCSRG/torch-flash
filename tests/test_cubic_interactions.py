"""Binary attraction and covolume parameter sets for cubic equations of state."""

from __future__ import annotations

import pytest
import torch

from torch_flash import (
    ModelParameterSet,
    component_set,
    cubic_interaction_parameters,
    peng_robinson_1978,
)
from torch_flash.exceptions import ParameterDatabaseError
from torch_flash.parameters import CubicInteractionParameters

DTYPE = torch.float64


def _cubic_interaction_set(
    parameters,
    *,
    model_kind="binary_interaction",
    model="cubic-vdw-one-fluid",
    units=None,
):
    return ModelParameterSet(
        "binary.cubic-custom",
        model_kind,
        model,
        "1",
        parameters,
        {"kij": "dimensionless", "lij": "dimensionless"} if units is None else units,
    )


def test_cubic_attraction_and_covolume_interaction_database_factory():
    components = component_set(("n_decane", "methane"))
    interactions = cubic_interaction_parameters(
        components,
        "methane-n-decane-covolume",
    )
    expected_kij = torch.tensor([[0.0, 0.0409], [0.0409, 0.0]], dtype=DTYPE)
    expected_lij = torch.tensor(
        [[0.0, 0.047567430964013162], [0.047567430964013162, 0.0]],
        dtype=DTYPE,
    )
    torch.testing.assert_close(interactions.kij, expected_kij)
    torch.testing.assert_close(interactions.lij, expected_lij)
    assert interactions.parameter_set == "binary-interaction.segovia-2017-methane-n-decane"
    model = peng_robinson_1978(
        components,
        kij=interactions.kij,
        lij=interactions.lij,
    )
    assert (
        model.select_z(
            torch.tensor(323.15, dtype=DTYPE),
            torch.tensor(80.0e6, dtype=DTYPE),
            torch.tensor([0.5, 0.5], dtype=DTYPE),
            "liquid",
        )
        > 0.0
    )


def test_cubic_interaction_database_defaults_subsets_and_validation():
    components = component_set(("methane", "n_decane"))
    base = {
        "component_order": ["methane", "n_decane", "ethane"],
        "defaults": {"kij": 0.01, "lij": -0.02},
        "pairs": {
            "methane|n_decane": {"kij": 0.04, "lij": 0.05},
            "methane|ethane": {"kij": 0.03},
        },
    }
    result = cubic_interaction_parameters(components, _cubic_interaction_set(base))
    assert result.kij[0, 1] == pytest.approx(0.04)
    assert result.lij[0, 1] == pytest.approx(0.05)

    cases = [
        (
            _cubic_interaction_set(base, model_kind="cubic"),
            "not 'binary_interaction'",
        ),
        (
            _cubic_interaction_set(base, model="other"),
            "cubic-vdw-one-fluid",
        ),
        (
            _cubic_interaction_set(base, units={"kij": "K", "lij": "dimensionless"}),
            "dimensionless",
        ),
        (
            _cubic_interaction_set({**base, "component_order": "methane"}),
            "string list",
        ),
        (
            _cubic_interaction_set({**base, "component_order": ["methane", 1]}),
            "string list",
        ),
        (
            _cubic_interaction_set({**base, "component_order": ["methane", "methane"]}),
            "duplicates",
        ),
        (
            _cubic_interaction_set({**base, "defaults": "bad"}),
            "defaults",
        ),
        (
            _cubic_interaction_set({**base, "defaults": {"kij": float("nan")}}),
            "default kij",
        ),
        (
            _cubic_interaction_set({**base, "pairs": "bad"}),
            "pairs",
        ),
        (
            _cubic_interaction_set({**base, "pairs": {"bad": {}}}),
            "first\\|second",
        ),
        (
            _cubic_interaction_set({**base, "pairs": {"methane|methane": {}}}),
            "self-pairs",
        ),
        (
            _cubic_interaction_set({**base, "pairs": {"methane|water": {}}}),
            "outside component_order",
        ),
        (
            _cubic_interaction_set(
                {
                    **base,
                    "pairs": {
                        "methane|n_decane": {},
                        "n_decane|methane": {},
                    },
                }
            ),
            "duplicate pair",
        ),
        (
            _cubic_interaction_set({**base, "pairs": {"methane|n_decane": "bad"}}),
            "must be a mapping",
        ),
        (
            _cubic_interaction_set({**base, "pairs": {"methane|n_decane": {"lij": float("inf")}}}),
            "lij must be finite",
        ),
    ]
    for source, message in cases:
        with pytest.raises(ParameterDatabaseError, match=message):
            cubic_interaction_parameters(components, source)

    unsupported = component_set(("methane", "water"))
    with pytest.raises(KeyError, match="water"):
        cubic_interaction_parameters(unsupported, _cubic_interaction_set(base))


def test_cubic_interaction_typed_container_validation():
    zeros = torch.zeros((2, 2), dtype=DTYPE)
    asymmetric = torch.tensor([[0.0, 0.1], [0.0, 0.0]], dtype=DTYPE)
    with pytest.raises(ValueError, match="square"):
        CubicInteractionParameters(torch.zeros(2), torch.zeros(2), "test")
    with pytest.raises(ValueError, match="same square shape"):
        CubicInteractionParameters(zeros, torch.zeros((3, 3)), "test")
    with pytest.raises(ValueError, match="finite"):
        CubicInteractionParameters(
            torch.tensor([[0.0, torch.inf], [torch.inf, 0.0]]),
            zeros,
            "test",
        )
    with pytest.raises(ValueError, match="finite"):
        CubicInteractionParameters(
            zeros,
            torch.tensor([[0.0, torch.inf], [torch.inf, 0.0]]),
            "test",
        )
    with pytest.raises(ValueError, match="kij must be symmetric"):
        CubicInteractionParameters(asymmetric, zeros, "test")
    with pytest.raises(ValueError, match="lij must be symmetric"):
        CubicInteractionParameters(zeros, asymmetric, "test")
    with pytest.raises(ValueError, match="zero diagonals"):
        CubicInteractionParameters(torch.eye(2), zeros, "test")
    with pytest.raises(ValueError, match="zero diagonals"):
        CubicInteractionParameters(zeros, torch.eye(2), "test")
