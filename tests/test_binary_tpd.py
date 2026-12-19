"""Verify binary tangent-plane minima against a synthetic regular solution."""

from math import log, log1p, nan

import pytest

from torch_flash.flash._binary_tpd import minimize_tpd


def regular(x, root):
    # Synthetic excess Gibbs energy g^E/(RT) = 3 x(1-x).
    assert root == "stable"
    return 1.0, 3.0 * (1.0 - x) ** 2, 3.0 * x**2


def gibbs(x):
    return x * log(x) + (1.0 - x) * log1p(-x) + 3.0 * x * (1.0 - x)


def slope(x):
    return log(x) - log1p(-x) + 3.0 * (1.0 - 2.0 * x)


@pytest.mark.parametrize("trial", [0.02, 0.5, 0.98])
def test_tpd_rejects_the_stationary_feed_maximum(trial):
    # At the symmetric feed the tangent is horizontal and g''(0.5) = -2.
    distance, x, iterations = minimize_tpd(regular, 0.5, (trial,), 1e-12, 40)
    assert 1 < iterations <= 40
    assert distance < gibbs(trial) - gibbs(0.5)
    assert distance == pytest.approx(gibbs(x) - gibbs(0.5), abs=1e-14)
    assert abs(slope(x)) <= 1e-12
    assert 1.0 / (x * (1.0 - x)) - 6.0 > 0.0
    assert (trial - 0.5) * (x - 0.5) >= 0.0


@pytest.mark.parametrize("trials", [(0.1, 0.02, 0.98), (0.98, 0.02, 0.1)])
def test_tpd_selects_the_lower_of_two_distinct_minima(trials):
    feed = 0.1
    distance, x, _ = minimize_tpd(regular, feed, trials, 1e-12, 40)
    assert x > 0.9
    assert distance < 0.0
    expected = gibbs(x) - gibbs(feed) - slope(feed) * (x - feed)
    assert distance == pytest.approx(expected, abs=1e-14)
    assert abs(slope(x) - slope(feed)) <= 1e-12


def test_tpd_requires_convergence_from_every_start():
    # A converged feed trial cannot mask a failed second trial.
    assert minimize_tpd(regular, 0.1, (0.1,), 1e-12, 40) == (0.0, 0.1, 1)
    assert minimize_tpd(regular, 0.1, (0.1, 0.98), 1e-12, 1) is None


@pytest.mark.parametrize(
    ("feed", "trials"),
    [(0.0, (0.1,)), (0.5, ()), (0.5, (1.0,)), (0.5, (1e-30,))],
)
def test_tpd_defers_singular_or_missing_trials(feed, trials):
    assert minimize_tpd(regular, feed, trials, 1e-12, 40) is None


@pytest.mark.parametrize("bad_fraction", [0.5, 0.9])
def test_tpd_defers_nonfinite_potentials(bad_fraction):
    def failed_phase(x, root):
        return (1.0, nan, 0.0) if x == bad_fraction else regular(x, root)

    assert minimize_tpd(failed_phase, 0.5, (0.9,), 1e-12, 40) is None


def test_tpd_requires_a_resolved_minimum():
    def flat(x, root):
        return 1.0, -log(x), -log1p(-x)

    assert minimize_tpd(flat, 0.5, (0.5,), 1e-12, 40) is None


def test_tpd_defers_when_every_line_search_step_fails():
    # Mock a failed EOS that supplies finite values only at the feed and start.
    def unavailable(x, root):
        return regular(x, root) if x in (0.5, 0.9) else (1.0, nan, nan)

    assert minimize_tpd(unavailable, 0.5, (0.9,), 1e-12, 40) is None
