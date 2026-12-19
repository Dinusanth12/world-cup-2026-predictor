"""Offline unit tests for the model core. No network, no API keys, no cache.

smoke_test.py stays as the live end-to-end check; it needs the internet and a scheduled
tournament, so CI runs these instead.
"""

import math

import numpy as np
import pytest

from backtest.calibration import Calibration
from calibration.copula_scores import blended_score_matrix, gaussian_copula_score_matrix
from calibration.elo_engine import _expected, _goal_diff_multiplier, _match_weight
from models.predictor import _confidence, _outcome_from_score


# Elo update pieces --------------------------------------------------------------------------

def test_expected_score_is_half_for_equal_ratings():
    assert _expected(0) == pytest.approx(0.5)


def test_expected_score_is_symmetric_and_monotonic():
    for dr in (50, 100, 250, 400):
        assert _expected(dr) + _expected(-dr) == pytest.approx(1.0)
        assert _expected(dr) > _expected(dr - 10)
    assert _expected(400) == pytest.approx(10 / 11)


@pytest.mark.parametrize("gd, g", [(0, 1.0), (1, 1.0), (-1, 1.0), (2, 1.5), (-2, 1.5), (3, 1.75), (5, 2.0)])
def test_goal_difference_multiplier(gd, g):
    assert _goal_diff_multiplier(gd) == pytest.approx(g)


@pytest.mark.parametrize("label, k", [
    ("Friendly", 20.0),
    ("FIFA World Cup", 60.0),
    ("FIFA World Cup qualification", 40.0),
    ("UEFA Euro", 50.0),
    ("Copa América", 50.0),
    ("UEFA Nations League", 40.0),
    ("Kirin Cup", 30.0),
    ("", 20.0),
])
def test_match_weight_by_tournament(label, k):
    assert _match_weight(label) == k


# Score matrices -----------------------------------------------------------------------------

def _outcomes(m):
    home = float(np.tril(m, -1).sum())
    draw = float(np.trace(m))
    away = float(np.triu(m, 1).sum())
    return home, draw, away


def test_copula_matrix_is_a_distribution():
    m = gaussian_copula_score_matrix(1.6, 1.1)
    assert m.shape == (8, 8)
    assert (m >= 0).all()
    assert m.sum() == pytest.approx(1.0)


def test_stronger_attack_raises_win_probability():
    weak_home, _, _ = _outcomes(gaussian_copula_score_matrix(1.0, 1.4))
    strong_home, _, _ = _outcomes(gaussian_copula_score_matrix(2.2, 1.0))
    assert strong_home > weak_home


def test_blended_matrix_is_a_distribution():
    def poisson_grid(mu_h, mu_a, rho=0.0, max_goals=8):
        g = np.arange(max_goals)
        ph = np.exp(-mu_h) * mu_h ** g / np.array([math.factorial(int(i)) for i in g])
        pa = np.exp(-mu_a) * mu_a ** g / np.array([math.factorial(int(i)) for i in g])
        m = np.outer(ph, pa)
        return m / m.sum()

    m = blended_score_matrix(1.4, 1.2, rho_dc=-0.05, dc_matrix_fn=poisson_grid)
    assert (m >= 0).all()
    assert m.sum() == pytest.approx(1.0)


# Scoring rules ------------------------------------------------------------------------------

PERFECT = {"p_home_win": 1.0, "p_draw": 0.0, "p_away_win": 0.0}
THIRDS = {"p_home_win": 1 / 3, "p_draw": 1 / 3, "p_away_win": 1 / 3}


def test_brier_score_perfect_and_uniform():
    assert Calibration.brier_score([(PERFECT, "home_win")]) == pytest.approx(0.0)
    assert Calibration.brier_score([(PERFECT, "away_win")]) == pytest.approx(2.0)
    assert Calibration.brier_score([(THIRDS, "draw")]) == pytest.approx(2 / 3)


def test_log_loss_uniform_is_log_three():
    assert Calibration.log_loss([(THIRDS, "away_win")]) == pytest.approx(math.log(3))


def test_unknown_outcomes_are_skipped():
    assert Calibration.brier_score([(THIRDS, "abandoned")]) == 0.0


# Headline call ------------------------------------------------------------------------------

@pytest.mark.parametrize("h, a, out", [(2, 1, "home"), (0, 3, "away"), (1, 1, "draw")])
def test_outcome_from_score(h, a, out):
    assert _outcome_from_score(h, a) == out


def test_confidence_never_claims_certainty():
    pct, label = _confidence(0.995, 0.004, 0.001)
    assert pct < 100.0
    assert label == "High"


def test_confidence_toss_up_is_low():
    pct, label = _confidence(0.70, 0.20, 0.10, toss_up=True)
    assert label == "Low"
    pct2, label2 = _confidence(0.36, 0.33, 0.31)
    assert label2 == "Low"
