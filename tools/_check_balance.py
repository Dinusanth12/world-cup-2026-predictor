"""Quick check: Iran vs NZ + forward/calibrated backtest."""
from calibration.wc_goals import predict_scoreline, load_calibration, with_forward_decoupled, _elo_pair
from factors import compute_adjustments
from ingestion.worldcup import WorldCupFetcher
from ingestion.squad_value import effective_elo
from backtest.wc_backtest import run_walk_forward_backtest, run_in_sample_backtest, _pred_outcome, _outcome_label

params = with_forward_decoupled(load_calibration())
wc = WorldCupFetcher()
home, away = "Iran", "New Zealand"
he, ae = _elo_pair(home, away)
ctx = wc.fixture_context(home, away)
md = ctx.get("match_date")
he2, _ = effective_elo(home, he, as_of=md)
ae2, _ = effective_elo(away, ae, as_of=md)
adj = compute_adjustments(home, away, match_date=md, home_elo=he, away_elo=ae, is_wc_group=True)
r = predict_scoreline(
    he2, ae2, home, away, params, use_profiles=False,
    mu_mult=(adj.mu_home_mult, adj.mu_away_mult),
    venue_country=ctx.get("venue_country"),
)
print(
    "Iran vs NZ:",
    r["pred_home_goals"], r["pred_away_goals"],
    f"P {r['p_home_win']:.1%}/{r['p_draw']:.1%}/{r['p_away_win']:.1%}",
    f"mu {r['mu_home']:.2f}-{r['mu_away']:.2f}",
    "toss_up", r["toss_up"], "dr", r["elo_dr"],
)

fwd = run_walk_forward_backtest()
ins = run_in_sample_backtest()
oh = sum(
    1 for m in fwd.matches
    if _pred_outcome(m.p_home, m.p_draw, m.p_away) == _outcome_label(m.actual_h, m.actual_a)
)
sh = sum(1 for m in fwd.matches if m.pred_h == m.actual_h and m.pred_a == m.actual_a)
print(f"Forward: {oh}/{len(fwd.matches)} outcome, {sh}/{len(fwd.matches)} exact score")
oh2 = sum(
    1 for m in ins.matches
    if _pred_outcome(m.p_home, m.p_draw, m.p_away) == _outcome_label(m.actual_h, m.actual_a)
)
sh2 = sum(1 for m in ins.matches if m.pred_h == m.actual_h and m.pred_a == m.actual_a)
print(f"Calibrated: {oh2}/{len(ins.matches)} outcome, {sh2}/{len(ins.matches)} exact score")

print("\nForward per-game:")
for m in fwd.matches:
    act = _outcome_label(m.actual_h, m.actual_a)
    pred = _pred_outcome(m.p_home, m.p_draw, m.p_away)
    ok = "Y" if pred == act else "N"
    print(ok, f"{m.home} vs {m.away}", f"actual {m.actual_h}-{m.actual_a}", f"pred {m.pred_h}-{m.pred_a}")
