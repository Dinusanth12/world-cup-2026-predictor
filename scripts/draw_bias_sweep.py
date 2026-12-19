"""Sweep draw_bias for WC forward outcome accuracy (dev tool)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibration.wc_goals import _elo_pair, load_calibration, predict_scoreline
from factors import compute_adjustments
from ingestion.squad_value import effective_elo
from ingestion.worldcup import WorldCupFetcher
from utils import load_config

load_config()
params = load_calibration()
wc = WorldCupFetcher()
games = wc.all_fixtures(finished_only=True)


def eval_draw_bias(bias: float) -> int:
    p = dict(params)
    dec = dict(p.get("decoupled") or {})
    dec["draw_bias"] = bias
    p["decoupled"] = dec
    hits = 0
    for g in games:
        home, away = g["home_team_name_en"], g["away_team_name_en"]
        hg, ag = int(g["home_score"]), int(g["away_score"])
        ctx = wc.fixture_context(home, away)
        md = ctx.get("match_date")
        hr, ar = _elo_pair(home, away)
        he, _ = effective_elo(home, hr, as_of=md)
        ae, _ = effective_elo(away, ar, as_of=md)
        adj = compute_adjustments(home, away, match_date=md, home_elo=hr, away_elo=ar)
        r = predict_scoreline(
            he, ae, home, away, p, use_profiles=False,
            mu_mult=(adj.mu_home_mult, adj.mu_away_mult),
            venue_country=ctx.get("venue_country"),
        )
        act = "H" if hg > ag else ("A" if hg < ag else "D")
        pick = max(
            (("H", r["p_home_win"]), ("D", r["p_draw"]), ("A", r["p_away_win"])),
            key=lambda x: x[1],
        )[0]
        hits += pick == act
    return hits


def main() -> None:
    best = (0, 0.0)
    n = len(games)
    for b in [i / 100 for i in range(0, 45, 2)]:
        h = eval_draw_bias(b)
        if h >= best[0]:
            best = (h, b)
        print(f"draw_bias={b:.2f} -> {h}/{n}")
    print("best", best)


if __name__ == "__main__":
    main()
