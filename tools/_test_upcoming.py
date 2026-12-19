"""Forward predictions on upcoming WC fixtures."""
from ingestion.worldcup import WorldCupFetcher
from main import predict

wc = WorldCupFetcher()
for g in wc.all_fixtures(finished_only=False):
    h = g.get("home_team_name_en")
    a = g.get("away_team_name_en")
    if not h or not a:
        continue
    ctx = wc.fixture_context(h, a)
    if ctx.get("finished"):
        continue
    md = ctx.get("match_date")
    r = predict(h, a, match_date=md, use_profiles=False)
    if r.get("status") != "success":
        continue
    p = r["prediction"]
    print(
        f"{h} vs {a} ({md}) -> {p.pred_score_home}-{p.pred_score_away}  "
        f"D={p.p_draw:.0%} pick={p.pick_outcome_key}  {p.confidence_label}"
    )
