"""Sweep elo_coef on martj42 international history (proper scoring rules).

Chooses a defensible Elo->goal-supremacy sensitivity by measuring 1X2 log-loss /
Brier / accuracy over hundreds-to-thousands of real internationals, NOT the 3 WC
games. Also reports the implied expected-points share at a 100-Elo edge vs the
canonical Elo curve E = 1/(1+10^(-dElo/400)) as a calibration sanity check.
"""
from __future__ import annotations

import math
from datetime import date

import numpy as np

from ingestion.elo import EloRatingFetcher
from ingestion.history import HistoricalResultsFetcher
from calibration.wc_goals import predict_scoreline, default_elo_params

GENERIC_HOME_ADV = 65.0


def _elo_lookup():
    f = EloRatingFetcher()
    rankings = f._load_world_rankings()
    return {r["name_norm"]: r["elo"] for r in rankings}


def _outcome(hg, ag):
    return "home" if hg > ag else ("away" if hg < ag else "draw")


def _scores(p, actual):
    eps = 1e-12
    p = {k: min(1 - eps, max(eps, v)) for k, v in p.items()}
    s = sum(p.values())
    p = {k: v / s for k, v in p.items()}
    ll = -math.log(p[actual])
    brier = sum((p[k] - (1.0 if k == actual else 0.0)) ** 2 for k in p)
    hit = max(p, key=p.get) == actual
    return ll, brier, hit


def _predict(eh, ea, neutral, params):
    adv = 0.0 if neutral else GENERIC_HOME_ADV
    res = predict_scoreline(eh + adv, ea, "H", "A", params, use_profiles=False)
    return {"home": res["p_home_win"], "draw": res["p_draw"], "away": res["p_away_win"]}


def _elo_curve(d):
    return 1.0 / (1.0 + 10 ** (-d / 400.0))


def main():
    elo = _elo_lookup()
    rows = HistoricalResultsFetcher()._load_rows()

    for start in (date(2021, 1, 1), date(2018, 1, 1)):
        games = []
        for r in rows:
            if r["date"] < start:
                continue
            eh, ea = elo.get(r["home_fold"]), elo.get(r["away_fold"])
            if eh is None or ea is None:
                continue
            games.append((r, eh, ea))
        n = len(games)
        print(f"\n=== martj42 internationals {start}+  (n={n}) ===")
        print(f"{'coef':>5} | {'logloss':>8} {'brier':>7} {'acc':>6} | {'EPS@100':>8} (Elo curve {_elo_curve(100):.3f})")
        for coef in [0.55, 0.65, 0.75, 0.85, 0.95, 1.05]:
            params = default_elo_params()
            params["elo_coef"] = coef
            arr = []
            for r, eh, ea in games:
                actual = _outcome(r["home_score"], r["away_score"])
                arr.append(_scores(_predict(eh, ea, r["neutral"], params), actual))
            arr = np.array(arr)
            # Implied expected-points share at a clean +100 Elo edge (neutral).
            pp = _predict(1600 + 100, 1600, True, params)
            eps = pp["home"] + 0.5 * pp["draw"]
            print(f"{coef:>5.2f} | {arr[:,0].mean():>8.4f} {arr[:,1].mean():>7.4f} "
                  f"{arr[:,2].mean():>6.3f} | {eps:>8.3f}")


if __name__ == "__main__":
    main()
