from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from torch_flash.material_balance.rachford_rice import rachford_rice_numpy


def _balance_failures(rows):
    """Check equal-length states together without padding or changing reduction order."""
    cases, composition, k_values, vapor, liquid, beta_v, beta_l = map(
        np.asarray, zip(*rows, strict=True)
    )
    assert vapor.shape == liquid.shape == composition.shape
    assert beta_v.shape == beta_l.shape == cases.shape
    phase_tolerance = 1.0e-15 + composition.shape[1] * np.finfo(float).eps
    vapor_flow = beta_v[:, None] * vapor
    liquid_flow = beta_l[:, None] * liquid
    expected_vapor = k_values * liquid
    normalized_residuals = (
        np.abs(1.0 - vapor.sum(axis=1)) / phase_tolerance,
        np.abs(1.0 - liquid.sum(axis=1)) / phase_tolerance,
        np.abs(beta_v + beta_l - 1.0) / (np.abs(beta_v) + np.abs(beta_l) + 1.0) / 1.0e-15,
        np.max(
            np.abs(vapor_flow + liquid_flow - composition)
            / (np.abs(vapor_flow) + np.abs(liquid_flow) + composition),
            axis=1,
        )
        / 1.0e-15,
        np.max(
            np.abs(vapor - expected_vapor) / (np.abs(vapor) + np.abs(expected_vapor)),
            axis=1,
        )
        / 1.0e-15,
    )
    lower = 1.0 / (1.0 - k_values.max(axis=1))
    upper = 1.0 / (1.0 - k_values.min(axis=1))
    # np.max propagates a NaN in any residual, so the positive acceptance test rejects it.
    largest = np.max(normalized_residuals, axis=0)
    valid = (largest <= 1.0) & (lower < beta_v) & (beta_v < upper)
    return zip(cases[~valid], largest[~valid], strict=True)


@pytest.mark.serial
@pytest.mark.slow
def test_all_10008_whitson_contest_cases(pytestconfig: pytest.Config):
    """Require all 10,008 balances to close whenever the contest data are supplied."""
    configured = os.environ.get("TORCH_FLASH_WHITSON_DATA")
    root = Path(configured) if configured else Path(__file__).parent / "data" / "whitson"
    if configured == "" or not root.is_dir():
        message = "set TORCH_FLASH_WHITSON_DATA to the Whitson contest checkout"
        if configured is not None or pytestconfig.getoption("--require-whitson"):
            pytest.fail(message)
        pytest.skip(message)

    # The numeric CSVs use trailing empty fields to pad each row.
    # Keep one scalar solve per case in the original order. Only group the checks.
    groups = {}
    with (root / "compositions.csv").open() as feeds, (root / "k-values.csv").open() as ratios:
        next(feeds)
        next(ratios)
        for case, (feed, ratio) in enumerate(zip(feeds, ratios, strict=True), 1):
            count, fractions = feed.rstrip(",\n").split(",", maxsplit=1)
            ncomponents = int(float(count))
            composition = np.asarray(fractions.split(","), dtype=float)
            k_values = np.asarray(ratio.rstrip(",\n").split(","), dtype=float)
            assert composition.size == k_values.size == ncomponents, case
            composition /= composition.sum()
            _, vapor, liquid, beta_v, beta_l = rachford_rice_numpy(composition, k_values)
            groups.setdefault(ncomponents, []).append(
                (case, composition, k_values, vapor, liquid, beta_v, beta_l)
            )

    assert sum(map(len, groups.values())) == 10_008
    failures = [failure for rows in groups.values() for failure in _balance_failures(rows)]
    assert not failures
