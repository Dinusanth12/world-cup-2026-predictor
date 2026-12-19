"""Verify last 3 finished WC games: in-sample profiles vs CLI forward path."""
from calibration.wc_goals import load_calibration, predict_scoreline, _elo_pair
from factors import compute_adjustments
from ingestion.worldcup import WorldCupFetcher
from main import predict


def outcome(hg, ag):
    if hg > ag:
        return "home"
    if hg < ag:
        return "away"
    return "draw"


def pick_1x2(p_home, p_draw, p_away):
    probs = {"home": p_home, "draw": p_draw, "away": p_away}
    return max(probs, key=probs.get)


wc = WorldCupFetcher()
params = load_calibration()
last3 = wc.all_fixtures(finished_only=True)[-3:]

print("LAST 3 FINISHED GAMES")
print("=" * 72)
for g in last3:
    home = g["home_team_name_en"]
    away = g["away_team_name_en"]
    hg, ag = int(g["home_score"]), int(g["away_score"])
    ctx = wc.fixture_context(home, away)
    h_elo, a_elo = _elo_pair(home, away)
    adj = compute_adjustments(
        home, away, match_date=ctx.get("match_date"),
        home_elo=h_elo, away_elo=a_elo,
        is_knockout=ctx.get("is_knockout", False),
    )

    ins = predict_scoreline(
        h_elo, a_elo, home, away, params, use_profiles=True,
        mu_mult=(adj.mu_home_mult, adj.mu_away_mult),
        venue_country=ctx.get("venue_country"),
    )
    fwd = predict(home, away, match_date=ctx.get("match_date"), use_profiles=False)["prediction"]

    act = outcome(hg, ag)
    print(f"\n{home} vs {away}  ACTUAL {hg}-{ag}  ({act})")
    print(
        f"  In-sample (profiles): pred {ins['pred_home_goals']}-{ins['pred_away_goals']} "
        f"mu {ins['mu_home']:.2f}-{ins['mu_away']:.2f} "
        f"1X2 {ins['p_home_win']:.0%}/{ins['p_draw']:.0%}/{ins['p_away_win']:.0%} "
        f"| outcome {'OK' if pick_1x2(ins['p_home_win'], ins['p_draw'], ins['p_away_win']) == act else 'MISS'} "
        f"score {'OK' if (ins['pred_home_goals'], ins['pred_away_goals']) == (hg, ag) else 'MISS'}"
    )
    print(
        f"  CLI forward path:     pred {fwd.pred_score_home}-{fwd.pred_score_away} "
        f"xG {fwd.expected_score_home:.2f}-{fwd.expected_score_away:.2f} "
        f"1X2 {fwd.p_home_win:.0%}/{fwd.p_draw:.0%}/{fwd.p_away_win:.0%} "
        f"| outcome {'OK' if pick_1x2(fwd.p_home_win, fwd.p_draw, fwd.p_away_win) == act else 'MISS'} "
        f"score {'OK' if (fwd.pred_score_home, fwd.pred_score_away) == (hg, ag) else 'MISS'}"
    )
