"""Offline tests for the 2026 scorecard: scoring rules, Elo, the no-lookahead guarantee,
joining and the report. Synthetic data only, so CI never touches the network."""
import math
import random
from datetime import date

import pytest

from backtest import scorecard as sc


def m(day, home, away, hg, ag, tournament="FIFA World Cup", neutral=True):
    return sc.Match(date.fromisoformat(day), home, away, hg, ag, tournament, neutral)


UNIFORM = (1 / 3, 1 / 3, 1 / 3)


def test_scoring_rules_on_known_values():
    assert sc.log_loss((1, 0, 0), "H") == pytest.approx(0)
    assert sc.log_loss(UNIFORM, "D") == pytest.approx(math.log(3))
    assert sc.brier(UNIFORM, "A") == pytest.approx(2 / 3)
    assert sc.brier((0, 0, 1), "A") == pytest.approx(0)
    # RPS rewards near misses: a draw call when home won costs less than an away call.
    assert sc.rps(UNIFORM, "H") == pytest.approx(5 / 18)
    assert sc.rps(UNIFORM, "D") == pytest.approx(1 / 9)
    assert sc.rps((0, 1, 0), "H") < sc.rps((0, 0, 1), "H")
    assert sc.hit((0.5, 0.3, 0.2), "H") == 1 and sc.hit((0.5, 0.3, 0.2), "A") == 0


def test_elo_update_is_zero_sum_and_weights_margin():
    elo = sc.Elo()
    elo.update(m("2020-01-01", "A", "B", 3, 0, tournament="Friendly"))
    assert elo.get("A") + elo.get("B") == pytest.approx(3000)
    gain_three = elo.get("A") - 1500
    elo2 = sc.Elo()
    elo2.update(m("2020-01-01", "A", "B", 1, 0, tournament="Friendly"))
    assert gain_three == pytest.approx((elo2.get("A") - 1500) * sc.goal_multiplier(3))
    assert sc.goal_multiplier(2) == 1.5 and sc.goal_multiplier(5) == 2.0


def test_home_advantage_only_off_neutral_ground():
    elo = sc.Elo()
    assert elo.diff(m("2020-01-01", "A", "B", 0, 0, neutral=True)) == 0
    assert elo.diff(m("2020-01-01", "A", "B", 0, 0, neutral=False)) == sc.HOME_ADVANTAGE


def test_ordered_probs_are_a_distribution_and_symmetric():
    for dr in (-400, -50, 0, 120, 600):
        p = sc.ordered_probs(dr, 0.0058, 0.5)
        assert sum(p) == pytest.approx(1)
        assert all(0 < x < 1 for x in p)
    h, _, a = sc.ordered_probs(0, 0.0058, 0.5)
    assert h == pytest.approx(a)


def test_fit_ordered_recovers_known_parameters():
    rng = random.Random(7)
    true_s, true_w = 0.006, 0.55
    samples = []
    for _ in range(3000):
        dr = rng.uniform(-500, 500)
        p = sc.ordered_probs(dr, true_s, true_w)
        u = rng.random()
        samples.append((dr, "H" if u < p[0] else "D" if u < p[0] + p[1] else "A"))
    s, w = sc.fit_ordered(samples)
    assert s == pytest.approx(true_s, rel=0.15)
    assert w == pytest.approx(true_w, rel=0.15)


def _history():
    rng = random.Random(1)
    teams = ["A", "B", "C", "D"]
    out = []
    for year in range(2010, 2026):
        for i, h in enumerate(teams):
            for a in teams[i + 1:]:
                strength = {"A": 2.0, "B": 1.4, "C": 1.0, "D": 0.6}
                hg = sum(rng.random() < strength[h] / 4 for _ in range(4))
                ag = sum(rng.random() < strength[a] / 4 for _ in range(4))
                out.append(m(f"{year}-03-01", h, a, hg, ag, tournament="Friendly"))
    return out


def test_elo_walk_forward_never_sees_later_results():
    history = _history()
    early = m("2026-06-12", "A", "D", 1, 0)
    later = m("2026-06-20", "B", "C", 0, 0)
    base = sc.elo_walk_forward(history + [early, later])
    flipped = sc.elo_walk_forward(history + [early, m("2026-06-20", "B", "C", 9, 0)])
    key = (early.day, "A", "D")
    assert base[key] == pytest.approx(flipped[key])
    assert base[key][0] > base[key][2]  # the stronger side is favoured
    # The tournament's own earlier results do feed later chances, as they would live.
    b_lost = sc.elo_walk_forward(history + [m("2026-06-12", "B", "D", 0, 5), later])
    b_won = sc.elo_walk_forward(history + [m("2026-06-12", "B", "D", 5, 0), later])
    k2 = (later.day, "B", "C")
    assert b_won[k2][0] > b_lost[k2][0]


def test_join_flips_reversed_fixtures_and_reports_strays():
    results = [m("2026-06-12", "Mexico", "DR Congo", 2, 1)]
    elo = {(date(2026, 6, 12), "Mexico", "DR Congo"): UNIFORM}
    preds = [
        sc.Prediction(date(2026, 6, 12), "DR Congo", "Mexico", (0.1, 0.2, 0.7)),
        sc.Prediction(date(2026, 6, 13), "Spain", "Italy", (0.5, 0.3, 0.2)),
    ]
    scored, unmatched = sc.join(preds, results, elo)
    assert len(scored) == 1 and len(unmatched) == 1
    assert scored[0].model == (0.7, 0.2, 0.1)


def test_read_predictions_normalises_and_maps_names(tmp_path):
    f = tmp_path / "p.csv"
    f.write_text("date,home,away,p_home,p_draw,p_away\n"
                 "2026-06-12,Democratic Republic of the Congo,Mexico,0.2,0.2,0.4\n", encoding="utf-8")
    (p,) = sc.read_predictions(f)
    assert p.home == "DR Congo"
    assert sum(p.probs) == pytest.approx(1)
    assert p.probs[2] == pytest.approx(0.5)


def test_paired_bootstrap_is_deterministic_and_brackets_the_mean():
    a = [0.5, 0.7, 0.9, 0.4, 0.6] * 10
    b = [0.6, 0.6, 1.0, 0.5, 0.8] * 10
    first = sc.paired_bootstrap(a, b, n=500)
    assert first == sc.paired_bootstrap(a, b, n=500)
    mean, lo, hi = first
    assert lo <= mean <= hi


def test_report_renders_every_section():
    history = _history()
    wc = [m("2026-06-12", "A", "D", 1, 0), m("2026-06-20", "B", "C", 1, 1),
          m("2026-06-30", "A", "B", 2, 1), m("2026-07-19", "A", "C", 1, 0)]
    results = history + wc
    elo = sc.elo_walk_forward(results)
    preds = [sc.Prediction(x.day, x.home, x.away, (0.5, 0.3, 0.2)) for x in wc[:3]]
    scored, unmatched = sc.join(preds, results, elo)
    text = sc.report(scored, wc, unmatched)
    for heading in ("## Headline", "## Group stage and knockouts", "## Calibration",
                    "## Biggest surprises", "## Read this before quoting the numbers"):
        assert heading in text
    assert "1 match has no model prediction" in text
    assert "A v C (2026-07-19)" in text
