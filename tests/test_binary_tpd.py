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


def test_tpd_rejects_the_stationary_feed_maximum(subtests):
    # At the symmetric feed the tangent is horizontal and g''(0.5) = -2.
    feed_gibbs = gibbs(0.5)
    minima = {}
    for trial in (0.02, 0.5, 0.98):
        with subtests.test(trial=trial):
            distance, x, iterations = minimize_tpd(regular, 0.5, (trial,), 1e-12, 40)
            minima[trial] = x
            assert 1 < iterations <= 40
            assert distance < gibbs(trial) - feed_gibbs
            assert distance == pytest.approx(gibbs(x) - feed_gibbs, abs=1e-14)
            assert abs(slope(x)) <= 1e-12
            assert 1.0 / (x * (1.0 - x)) - 6.0 > 0.0
            assert (trial - 0.5) * (x - 0.5) >= 0.0
    # The two asymmetric starts bracket symmetric minima of g(x) = g(1-x).
    assert minima[0.02] + minima[0.98] == pytest.approx(1.0, rel=0, abs=1e-12)


def test_tpd_selects_the_lower_of_two_distinct_minima(subtests):
    feed = 0.1
    feed_gibbs, tangent = gibbs(feed), slope(feed)
    starts = (feed, 0.02, 0.98)
    minima = []
    for trials in (starts, starts[::-1]):
        with subtests.test(trials=trials):
            distance, x, _ = minimize_tpd(regular, feed, trials, 1e-12, 40)
            minima.append(x)
            assert x > 0.9
            assert distance < 0.0
            expected = gibbs(x) - feed_gibbs - tangent * (x - feed)
            assert distance == pytest.approx(expected, abs=1e-14)
            assert abs(slope(x) - tangent) <= 1e-12
    assert minima[0] == pytest.approx(minima[1], rel=0, abs=1e-12)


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
