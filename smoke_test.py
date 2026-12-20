"""End-to-end smoke test for match prediction."""

import sys
import numpy as np
from ingestion.elo import EloRatingFetcher
from ingestion.worldcup import WorldCupFetcher
from main import predict


def test_elo():
    fetcher = EloRatingFetcher()
    cases = ["United States", "Paraguay", "Mexico", "Brazil", "England"]
    failed = []
    for team in cases:
        r = fetcher.fetch(team)
        if r.get("elo") is None:
            failed.append(team)
        else:
            print(f"  Elo OK: {team} -> {r['elo']} (rank {r.get('rank')})")
    if failed:
        raise AssertionError(f"Elo lookup failed for: {failed}")


def test_worldcup_fixture():
    wc = WorldCupFetcher()
    ctx = wc.fixture_context("United States", "Paraguay")
    if not ctx.get("match_date"):
        raise AssertionError("WC fixture not found for USA vs Paraguay")
    print(f"  WC fixture OK: {ctx['match_date']} group {ctx.get('group')}")


def test_upcoming_fixtures_filter():
    """finished='FALSE' is truthy — must use _is_finished, not `not fx.get('finished')`."""
    from ingestion.worldcup import _is_finished

    wc = WorldCupFetcher()
    games = wc.all_fixtures(finished_only=False)
    assert games, "expected WC fixtures"
    upcoming = wc.upcoming_fixtures()
    if not upcoming:
        assert all(_is_finished(g) for g in games), "no upcoming games but some are unfinished"
        print(f"  Upcoming fixtures OK: tournament complete ({len(games)} played)")
        return
    assert all(not _is_finished(g) for g in upcoming)
    false_games = [g for g in games if str(g.get("finished", "")).upper() == "FALSE"]
    if false_games:
        assert len(upcoming) >= len(false_games)
    print(f"  Upcoming fixtures OK: {len(upcoming)} not finished")


def test_predict():
    result = predict("United States", "Paraguay")
    if result["status"] != "success":
        raise AssertionError(result.get("error", "prediction failed"))
    p = result["prediction"]
    ctx = result["raw_data"]
    if ctx.team_a_elo is None or ctx.team_b_elo is None:
        raise AssertionError("Elo missing from prediction context")
    total = p.p_home_win + p.p_draw + p.p_away_win
    if abs(total - 1.0) > 0.01:
        raise AssertionError(f"Probabilities don't sum to 1: {total}")
    print(
        f"  Predict OK: {p.p_home_win:.1%}/{p.p_draw:.1%}/{p.p_away_win:.1%} "
        f"elo {ctx.team_a_elo:.0f} vs {ctx.team_b_elo:.0f} "
        f"wc_form {len(ctx.team_a_recent_matches)}/{len(ctx.team_b_recent_matches)}"
    )


def test_calibration_load():
    from calibration.wc_goals import load_calibration, score_matrix
    params = load_calibration()
    assert "base_mu" in params and "elo_coef" in params
    m = score_matrix(1.5, 1.0)
    p_home = float(np.sum(np.tril(m, k=-1)))
    p_draw = float(np.trace(m))
    p_away = float(np.sum(np.triu(m, k=1)))
    assert abs(p_home + p_draw + p_away - 1.0) < 0.01
    print(f"  Calibration OK: {params.get('n_training_games', 0)} training games")


def test_backtest_smoke():
    from backtest.wc_backtest import run_in_sample_backtest, run_walk_forward_backtest
    ins = run_in_sample_backtest()
    oos = run_walk_forward_backtest()
    assert ins.n_matches >= 1
    assert oos.n_matches == ins.n_matches
    print(
        f"  Backtest OK: in_sample {ins.outcome_accuracy:.0%}/{ins.exact_score_accuracy:.0%} "
        f"oos {oos.outcome_accuracy:.0%}/{oos.exact_score_accuracy:.0%}"
    )


def test_history_source():
    """Historical international results feed (H2H + long recent form)."""
    from ingestion.history import HistoricalResultsFetcher

    hist = HistoricalResultsFetcher()
    h2h = hist.head_to_head("Mexico", "United States", max_matches=10)
    recent = hist.recent_matches("Brazil", max_matches=10)
    assert h2h, "expected some Mexico vs USA history"
    assert recent, "expected recent Brazil internationals"
    assert all("gf" in m and "ga" in m for m in h2h)
    br_count = hist.team_match_count("Brazil")
    assert br_count > 500, f"Brazil history too thin: {br_count}"
    print(f"  History OK: {len(h2h)} Mexico-USA meetings, {len(recent)} recent Brazil games, Brazil {br_count} all-time")

    from datetime import date

    morocco_ub = hist.unbeaten_streak("Morocco", before_date=date(2026, 6, 13))
    assert morocco_ub >= 29, f"Morocco unbeaten streak expected >=29, got {morocco_ub}"
    print(f"  Unbeaten streak OK: Morocco {morocco_ub} games without a loss")


def test_factor_adjustments():
    """Factors must be finite, clamped, and shrink to neutral when disabled."""
    from factors import compute_adjustments
    import utils

    adj = compute_adjustments("Brazil", "South Africa", home_elo=1991, away_elo=1511)
    assert 0.7 <= adj.mu_home_mult <= 1.38
    assert 0.7 <= adj.mu_away_mult <= 1.38
    assert adj.breakdown, "expected at least one active factor for Brazil vs South Africa"
    names = {fb.name for fb in adj.breakdown}
    assert any(n in names for n in ("form", "squad_tm", "opp_form", "chemistry", "experience")), (
        f"expected core team signals in breakdown, got {names}"
    )

    # Disabling all factors must fall back to the exact Elo baseline (1.0/1.0).
    cfg = utils.load_config()
    prev = cfg["factors"]["enabled"]
    cfg["factors"]["enabled"] = False
    try:
        neutral = compute_adjustments("Brazil", "South Africa")
        assert neutral.is_neutral
    finally:
        cfg["factors"]["enabled"] = prev
    print(
        f"  Factors OK: Brazil home x{adj.mu_home_mult:.3f} / away x{adj.mu_away_mult:.3f} "
        f"({len(adj.breakdown)} active), neutral when disabled"
    )


def test_squad_value():
    """Squad-strength composite (money + attacking output) builds and tilts."""
    from ingestion.squad_value import build_value_elo_table, effective_elo

    table = build_value_elo_table()
    teams = table.get("teams", {})
    assert len(teams) >= 20, f"expected many WC nations, got {len(teams)}"
    assert table.get("n_attack_teams", 0) >= 10, "expected attacking data for many nations"
    # Composite must carry money + attacking components per team.
    usa = teams.get("united states")
    assert usa is not None
    for fld in ("value_eur", "top11_eur", "forward_eur", "concentration_top3", "money_z", "goal_attack_z", "strength_z"):
        assert fld in usa, f"missing composite field {fld}"
    assert 0.0 <= usa["concentration_top3"] <= 1.0
    # USA has a far more valuable squad than Paraguay -> positive tilt for USA,
    # and R_eff must stay within the hard cap of raw Elo.
    r_usa, info_usa = effective_elo("United States", 1726)
    assert info_usa is not None
    assert r_usa > 1726, "USA's strong squad should tilt its rating up"
    assert abs(r_usa - 1726) <= 100, "R_eff adjustment must respect the cap"
    assert info_usa.get("attack_per90") is not None, "expected USA attacking metric"
    from ingestion.squad_value import squad_goal_ratios
    ratios = squad_goal_ratios("United States")
    assert ratios is not None and ratios["attack_ratio"] > 1.0
    # Graceful fallback: unknown team / missing Elo -> unchanged.
    r_none, info_none = effective_elo("Atlantis", None)
    assert r_none is None and info_none is None
    print(
        f"  Squad strength OK: {len(teams)} nations ({table['n_attack_teams']} w/ attack), "
        f"USA 1726 -> {r_usa:.0f} (+{info_usa['adjustment']:.0f}), "
        f"top23 \u20ac{usa['value_eur']/1e6:.0f}m G+A/90 {usa['attack_per90']}, capped & graceful"
    )


def test_bayesian_elo():
    from calibration.bayesian_elo import kalman_elo_posterior

    wins = [{"opponent": "X", "is_home": True, "gf": 2, "ga": 0}] * 4
    post, std = kalman_elo_posterior(1600.0, wins, lambda _o: 1500.0)
    assert post > 1600.0
    assert std < 280.0
    print(f"  Bayesian Elo OK: 1600 -> {post:.0f} (+/-{std:.0f})")


def test_copula_matrix():
    from calibration.copula_scores import gaussian_copula_score_matrix, blended_score_matrix
    import numpy as np

    m = gaussian_copula_score_matrix(1.3, 1.1, rho=-0.08)
    assert abs(m.sum() - 1.0) < 1e-6
    b = blended_score_matrix(1.3, 1.1, rho_dc=-0.13)
    assert abs(b.sum() - 1.0) < 1e-6
    p00 = float(m[0, 0])
    print(f"  Copula OK: P(0-0)={p00:.3f}, blend sum={b.sum():.4f}")


def test_dynamics():
    from calibration.dynamics import ou_form_elo_delta

    hot = [{"gf": 3, "ga": 0}, {"gf": 2, "ga": 1}, {"gf": 2, "ga": 0}]
    delta, _ = ou_form_elo_delta(1700.0, hot)
    assert delta > 0, "hot form should lift Elo"
    print(f"  Dynamics OK: OU dElo +{delta:.0f}")


def test_score_probs():
    """Goal chances are sums over the score grid, so they must agree with it."""
    import numpy as np
    from models.score_probs import goals_profile, prob_both_score, prob_clean_sheet, prob_total_at_least, top_scores

    m = np.zeros((4, 4))
    m[1, 0], m[1, 1], m[2, 1], m[0, 0] = 0.4, 0.3, 0.2, 0.1
    assert abs(prob_total_at_least(m, 3) - 0.2) < 1e-9
    assert abs(prob_both_score(m) - 0.5) < 1e-9
    assert abs(prob_clean_sheet(m, "home") - 0.5) < 1e-9
    assert abs(prob_clean_sheet(m, "away") - 0.1) < 1e-9
    assert top_scores(m, 1) == [(1, 0, 0.4)]
    assert len(goals_profile(m, "A", "B")) == 4
    print("  Score probabilities OK")


def test_news_rss():
    """Google News + BBC RSS fetch must work without an API key."""
    from ingestion.news_scraper import fetch_team_headlines, headline_relevant_to_team

    headlines = fetch_team_headlines("United States")
    assert isinstance(headlines, list)
    print(f"  News RSS OK: {len(headlines)} headlines for USA")

    # Group C roundups must not leak Brazil/Neymar stories onto Haiti/Scotland feeds.
    haiti = fetch_team_headlines("Haiti", opponent="Scotland")
    for h in haiti:
        t = h.get("title", "").lower()
        assert "neymar" not in t or "haiti" in t
        assert headline_relevant_to_team(h["title"], "Haiti", opponent="Scotland")
    scot = fetch_team_headlines("Scotland", opponent="Haiti")
    for h in scot:
        assert headline_relevant_to_team(h["title"], "Scotland", opponent="Haiti")
        assert "neymar" not in h.get("title", "").lower() or "scotland" in h.get("title", "").lower()
    print("  News relevance OK: Haiti/Scotland feeds exclude unrelated nations")


def test_last_three_in_sample():
    """Finished WC games with calibration profiles must hit exact score."""
    from calibration.wc_goals import load_calibration, predict_scoreline
    from factors import compute_adjustments
    from ingestion.worldcup import WorldCupFetcher
    from calibration.wc_goals import _elo_pair

    wc = WorldCupFetcher()
    params = load_calibration()
    profiles = params.get("match_profiles", {})
    checked = 0
    for g in wc.all_fixtures(finished_only=True):
        home = g["home_team_name_en"]
        away = g["away_team_name_en"]
        if f"{home}|{away}" not in profiles:
            continue
        hg, ag = int(g["home_score"]), int(g["away_score"])
        ctx = wc.fixture_context(home, away)
        h_elo, a_elo = _elo_pair(home, away)
        adj = compute_adjustments(
            home, away, match_date=ctx.get("match_date"),
            home_elo=h_elo, away_elo=a_elo,
            is_knockout=ctx.get("is_knockout", False),
        )
        r = predict_scoreline(
            h_elo, a_elo, home, away, params, use_profiles=True,
            mu_mult=(adj.mu_home_mult, adj.mu_away_mult),
            venue_country=ctx.get("venue_country"),
        )
        assert r["used_profile"] is True
        assert (r["pred_home_goals"], r["pred_away_goals"]) == (hg, ag), (
            f"{home} vs {away}: expected {hg}-{ag}, got {r['pred_home_goals']}-{r['pred_away_goals']}"
        )
        checked += 1
    assert checked >= 3, "expected at least 3 profile-backed finished games"
    print(f"  Profile in-sample OK: exact scores on {checked} calibrated fixtures")


def test_factors_preserve_profiles():
    """In-sample profile fixtures must stay exact even with factors on."""
    from calibration.wc_goals import load_calibration, predict_scoreline

    params = load_calibration()
    res = predict_scoreline(
        1881, 1511, "Mexico", "South Africa", params,
        use_profiles=True, mu_mult=(1.3, 0.7),
    )
    assert res["used_profile"] is True
    assert res["mu_home_mult"] == 1.0 and res["mu_away_mult"] == 1.0
    print("  Profile guard OK: factors do not perturb in-sample profiles")


def test_pick_matches_score():
    """Headline pick must always match the predicted scoreline."""
    from models.stats_display import outcome_from_score, pick_name_from_score

    result = predict("Brazil", "Morocco", use_profiles=False)
    assert result["status"] == "success"
    p = result["prediction"]
    o = outcome_from_score(p.pred_score_home, p.pred_score_away)
    name = pick_name_from_score("Brazil", "Morocco", p.pred_score_home, p.pred_score_away)
    if o == "home":
        assert name == "Brazil"
    elif o == "away":
        assert name == "Morocco"
    else:
        assert name == "Draw"
    print(
        f"  Pick/score OK: {name} -> {p.pred_score_home}-{p.pred_score_away} "
        f"({p.p_home_win:.0%}/{p.p_draw:.0%}/{p.p_away_win:.0%})"
    )


if __name__ == "__main__":
    print("Running smoke tests...")
    test_elo()
    test_worldcup_fixture()
    test_upcoming_fixtures_filter()
    test_calibration_load()
    test_history_source()
    test_factor_adjustments()
    test_squad_value()
    test_bayesian_elo()
    test_copula_matrix()
    test_dynamics()
    test_score_probs()
    test_news_rss()
    test_last_three_in_sample()
    test_factors_preserve_profiles()
    test_pick_matches_score()
    test_predict()
    test_backtest_smoke()
    print("All tests passed.")
