"""Compare forward pre-match predictions to actual finished WC scores."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibration.wc_goals import _elo_pair
from ingestion.worldcup import WorldCupFetcher
from main import predict


def main() -> None:
    wc = WorldCupFetcher()
    games = wc.all_fixtures(finished_only=True)
    print("FORWARD PRE-MATCH vs ACTUAL (use_profiles=False)")
    print("=" * 72)
    out_ok = score_ok = 0
    for g in games:
        home = g["home_team_name_en"]
        away = g["away_team_name_en"]
        hg, ag = int(g["home_score"]), int(g["away_score"])
        eh, ea = _elo_pair(home, away)
        pred = predict(home, away, use_profiles=False)["prediction"]
        act = "H" if hg > ag else ("A" if hg < ag else "D")
        pick = (
            "H" if pred.p_home_win >= max(pred.p_draw, pred.p_away_win)
            else ("D" if pred.p_draw >= pred.p_away_win else "A")
        )
        o_ok = pick == act
        s_ok = (pred.pred_score_home, pred.pred_score_away) == (hg, ag)
        out_ok += o_ok
        score_ok += s_ok
        print(f"{home} vs {away}")
        print(f"  Actual:  {hg}-{ag} ({act})  |  Elo {eh:.0f} vs {ea:.0f}")
        print(
            f"  Forward: {pred.pred_score_home}-{pred.pred_score_away}  |  "
            f"1X2 {pred.p_home_win:.0%}/{pred.p_draw:.0%}/{pred.p_away_win:.0%}  |  "
            f"xG {pred.expected_score_home:.2f}-{pred.expected_score_away:.2f}"
        )
        print(f"  Outcome {'OK' if o_ok else 'MISS'} | Exact score {'OK' if s_ok else 'MISS'}")
        print()

    n = len(games)
    print(f"Forward on {n} WC games: outcome {out_ok}/{n}, exact score {score_ok}/{n}")


if __name__ == "__main__":
    main()
