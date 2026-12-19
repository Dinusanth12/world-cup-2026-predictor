"""Large-sample validation of the squad-value blend on martj42 history.

Compares Elo-only vs Elo+squad-value 1X2 predictions over recent internationals
among WC nations, using proper scoring rules (log-loss, Brier) and outcome
accuracy. Everything except the rating input is held equal (same Dixon-Coles
map, same generic home advantage), so this isolates the squad-value effect.

LIMITATION (stated honestly): we only have CURRENT Elo and CURRENT squad values,
not point-in-time, so we restrict to recent matches (default 2023+) where current
ratings are roughly contemporaneous. This is a generalization test across
hundreds of matches and many teams (NOT the 3 WC games, NOT USA-specific), but it
is not a fully clean walk-forward.
"""
from __future__ import annotations

import math
from datetime import date

import numpy as np

from ingestion.elo import EloRatingFetcher
from ingestion.history import HistoricalResultsFetcher, _fold
from ingestion.squad_value import build_value_elo_table, _norm
from calibration.wc_goals import predict_scoreline, default_elo_params

GENERIC_HOME_ADV = 65.0  # neutral-football home advantage for non-neutral games
START = date(2023, 1, 1)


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
    host = 0.0 if neutral else None
    vc = None
    # Use signed host via generic home adv: emulate by adding to home elo.
    adv = 0.0 if neutral else GENERIC_HOME_ADV
    res = predict_scoreline(eh + adv, ea, "H", "A", params,
                            use_profiles=False, venue_country=vc)
    return {"home": res["p_home_win"], "draw": res["p_draw"], "away": res["p_away_win"]}


def main():
    params = default_elo_params()
    elo = _elo_lookup()
    table = build_value_elo_table()
    velo = {k: v["value_elo"] for k, v in table.get("teams", {}).items()}
    weight = 0.30
    cap = 100.0

    def reff(team_fold):
        e = elo.get(team_fold)
        if e is None:
            return None
        v = velo.get(team_fold)
        if v is None:
            return e
        return e + max(-cap, min(cap, weight * (v - e)))

    rows = HistoricalResultsFetcher()._load_rows()

    def reff_w(team_fold, w):
        e = elo.get(team_fold)
        if e is None:
            return None
        v = velo.get(team_fold)
        if v is None:
            return e
        return e + max(-cap, min(cap, w * (v - e)))

    # Collect eligible matches once.
    games = []
    for r in rows:
        if r["date"] < START:
            continue
        hf, af = r["home_fold"], r["away_fold"]
        eh, ea = elo.get(hf), elo.get(af)
        vh, vaa = velo.get(hf), velo.get(af)
        if eh is None or ea is None or vh is None or vaa is None:
            continue
        games.append((r, hf, af, eh, ea))

    n = len(games)
    print(f"Validation matches (WC nations, {START}+): {n}\n")

    # Weight sweep on the full sample.
    print(f"{'weight':>7} | {'logloss':>8} {'brier':>7} {'acc':>6}")
    for w in [0.0, 0.10, 0.20, 0.30, 0.50]:
        arr = []
        for r, hf, af, eh, ea in games:
            actual = _outcome(r["home_score"], r["away_score"])
            rh = reff_w(hf, w) if w > 0 else eh
            ra = reff_w(af, w) if w > 0 else ea
            arr.append(_scores(_predict(rh, ra, r["neutral"], params), actual))
        arr = np.array(arr)
        print(f"{w:>7.2f} | {arr[:,0].mean():>8.4f} {arr[:,1].mean():>7.4f} {arr[:,2].mean():>6.3f}")

    # High-disagreement subset: |value_elo - Elo| large for at least one side.
    print("\nHigh-disagreement subset (|value_elo - Elo| >= 60 either side):")
    sub = [(r, hf, af, eh, ea) for (r, hf, af, eh, ea) in games
           if abs(velo[hf] - eh) >= 60 or abs(velo[af] - ea) >= 60]
    print(f"  n = {len(sub)}")
    print(f"{'variant':>12} | {'logloss':>8} {'brier':>7} {'acc':>6}")
    for label, w in [("Elo-only", 0.0), ("Elo+value", 0.30)]:
        arr = []
        for r, hf, af, eh, ea in sub:
            actual = _outcome(r["home_score"], r["away_score"])
            rh = reff_w(hf, w) if w > 0 else eh
            ra = reff_w(af, w) if w > 0 else ea
            arr.append(_scores(_predict(rh, ra, r["neutral"], params), actual))
        arr = np.array(arr)
        print(f"{label:>12} | {arr[:,0].mean():>8.4f} {arr[:,1].mean():>7.4f} {arr[:,2].mean():>6.3f}")


if __name__ == "__main__":
    main()
