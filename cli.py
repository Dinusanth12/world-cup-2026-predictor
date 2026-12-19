"""CLI: predict single matches, all World Cup fixtures, or finished-game backtest."""

import argparse
import logging
import os
import sys
from datetime import date, datetime
from typing import List, Optional

from ingestion.worldcup import WorldCupFetcher
from main import predict
from match_input import parse_match_input
from utils import setup_logger

logger = setup_logger(__name__)


def _sv_note(sv: Optional[dict]) -> str:
    if not sv:
        return ""
    adj = sv.get("adjustment", 0.0)
    return f" ({adj:+.0f})"


def _sv_detail(sv: Optional[dict]) -> str:
    """One-line breakdown of the squad-strength composite for a team."""
    if not sv:
        return ""
    bits = []
    val = sv.get("value_eur")
    if val:
        bits.append(f"top23 \u20ac{val / 1e6:.0f}m")
    t11 = sv.get("top11_eur")
    if t11:
        bits.append(f"top11 \u20ac{t11 / 1e6:.0f}m")
    fwd = sv.get("forward_eur")
    if fwd:
        bits.append(f"top5 FWD \u20ac{fwd / 1e6:.0f}m")
    conc = sv.get("concentration_top3")
    if conc is not None:
        bits.append(f"top3 share {conc:.0%}")
    atk = sv.get("attack_per90")
    if atk is not None:
        bits.append(f"squad G+A/90 {atk:.2f}")
    fin = sv.get("finisher_goals_per90")
    if fin is not None:
        bits.append(f"FWD goals/90 {fin:.2f}")
    gz = sv.get("goal_attack_z")
    if gz is not None:
        bits.append(f"goal z {gz:+.2f}")
    mz, az, sz = sv.get("money_z"), sv.get("attack_z"), sv.get("strength_z")
    zbits = []
    if mz is not None:
        zbits.append(f"money z {mz:+.2f}")
    if az is not None:
        zbits.append(f"attack z {az:+.2f}")
    if sz is not None:
        zbits.append(f"strength z {sz:+.2f}")
    if zbits:
        bits.append(" / ".join(zbits))
    return " | ".join(bits)


def _actual_outcome(home_goals: int, away_goals: int) -> str:
    if home_goals > away_goals:
        return "home"
    if home_goals < away_goals:
        return "away"
    return "draw"


def _predicted_outcome(p_home: float, p_draw: float, p_away: float) -> str:
    probs = {"home": p_home, "draw": p_draw, "away": p_away}
    return max(probs, key=probs.get)


def print_prediction(
    home: str,
    away: str,
    result: dict,
    wc_ctx: Optional[dict] = None,
    show_actual: bool = False,
    verbose: bool = False,
) -> None:
    if result["status"] != "success":
        print(f"ERROR: {result.get('error', 'unknown')}")
        return

    from models.stats_display import print_prediction_report

    pred = result["prediction"]
    print_prediction_report(
        home,
        away,
        pred,
        wc_ctx=wc_ctx,
        show_actual=show_actual,
        verbose=verbose,
        sv_detail_fn=_sv_detail,
    )


def predict_matchup(
    team_a: str,
    team_b: str,
    verbose: bool = False,
    forward_only: bool = False,
    *,
    live_override: Optional[dict] = None,
) -> dict:
    from models.inplay_sim import _CLI_LIVE_OVERRIDE, inplay_outcome_probs, parse_live_from_wc_ctx

    prev_override = _CLI_LIVE_OVERRIDE
    if live_override is not None:
        import models.inplay_sim as ips

        ips._CLI_LIVE_OVERRIDE = live_override
    try:
        wc = WorldCupFetcher()
        home, away, fx = wc.resolve_home_away(team_a, team_b)
        wc_ctx = wc.fixture_context(home, away)
        match_date = wc_ctx.get("match_date")

        use_prof = False if forward_only else None
        result = predict(home, away, match_date=match_date, verbose=verbose, use_profiles=use_prof)
        print_prediction(home, away, result, wc_ctx, show_actual=wc_ctx.get("finished", False), verbose=verbose)

        if result.get("status") == "success":
            pred = result["prediction"]
            live = parse_live_from_wc_ctx(wc_ctx)
            matrix = getattr(pred, "score_matrix", None)
            mu_h = getattr(pred, "expected_score_home", None)
            mu_a = getattr(pred, "expected_score_away", None)
            if live_override:
                hg = int(live_override.get("home_goals", 0))
                ag = int(live_override.get("away_goals", 0))
                minute = int(live_override.get("minute", 84))
                live = (hg, ag, minute)
            if live and (matrix is not None or (mu_h is not None and mu_a is not None)):
                hg, ag, minute = live
                ip = inplay_outcome_probs(
                    matrix, home=home, away=away,
                    home_goals=hg, away_goals=ag, minute=minute,
                    mu_home=mu_h, mu_away=mu_a,
                )
                print("")
                print(f"  IN-PLAY {ip.get('score_line')} · {minute}'")
                print(
                    f"    {home} {100 * ip['p_home_win']:.0f}% · "
                    f"Draw {100 * ip['p_draw']:.0f}% · "
                    f"{away} {100 * ip['p_away_win']:.0f}% · "
                    f"Exp. {ip['exp_final_home']}-{ip['exp_final_away']}"
                )
        return result
    finally:
        if live_override is not None:
            import models.inplay_sim as ips

            ips._CLI_LIVE_OVERRIDE = prev_override


def _parse_live_score_arg(text: str) -> tuple[int, int]:
    if "-" not in text:
        raise ValueError("live score must be HOME-AWAY, e.g. 2-1")
    parts = text.strip().split("-", 1)
    return int(parts[0]), int(parts[1])


def _fixtures_on_date(wc: WorldCupFetcher, target: date, finished_only: bool = False) -> List[dict]:
    fixtures = wc.all_fixtures(finished_only=finished_only)
    out = []
    for fx in fixtures:
        ctx = wc.fixture_context(fx["home_team_name_en"], fx["away_team_name_en"])
        md = ctx.get("match_date")
        if isinstance(md, date) and md == target:
            out.append(fx)
    return out


def _partition_fixtures_on_date(
    wc: WorldCupFetcher, target: date,
) -> tuple[List[dict], List[dict]]:
    """Split today's (or any date's) fixtures into finished vs still to play."""
    finished: List[dict] = []
    upcoming: List[dict] = []
    for fx in _fixtures_on_date(wc, target, finished_only=False):
        ctx = wc.fixture_context(fx["home_team_name_en"], fx["away_team_name_en"])
        if ctx.get("finished"):
            finished.append(fx)
        else:
            upcoming.append(fx)
    return finished, upcoming


def _prefetch_odds() -> bool:
    """Optional odds warm-cache (skipped when odds.enabled=false)."""
    try:
        from utils import get_config
        if not bool(get_config("odds.enabled", False)):
            return False
        from ingestion.odds import has_odds_data, _fetch_all_odds
        if not has_odds_data():
            return False
        n = len(_fetch_all_odds())
        return n > 0
    except Exception as e:
        logger.debug("Odds prefetch failed: %s", e)
    return False


def predict_all_tournament(
    finished_only: bool = False,
    verbose: bool = False,
    on_date: Optional[date] = None,
    forward_only: bool = False,
    remaining_only: bool = False,
) -> None:
    wc = WorldCupFetcher()
    skipped_finished: List[dict] = []
    if on_date is not None:
        if remaining_only:
            skipped_finished, fixtures = _partition_fixtures_on_date(wc, on_date)
            label = f"remaining on {on_date.isoformat()}"
        else:
            fixtures = _fixtures_on_date(wc, on_date, finished_only=finished_only)
            label = f"on {on_date.isoformat()}"
    else:
        fixtures = wc.all_fixtures(finished_only=finished_only)
        label = "finished" if finished_only else "all"

    print(f"\n=== World Cup 2026 predictions ({len(fixtures)} {label} matches) ===")

    if skipped_finished:
        print(f"  Skipping {len(skipped_finished)} finished match(es) already played today:")
        for fx in skipped_finished:
            ctx = wc.fixture_context(fx["home_team_name_en"], fx["away_team_name_en"])
            score = ctx.get("score") or "FT"
            print(f"    • {fx['home_team_name_en']} vs {fx['away_team_name_en']}  ({score})")

    if not fixtures:
        if skipped_finished:
            print("  All of today's fixtures have finished — nothing left to predict.")
        else:
            print("  No fixtures found for that date.")
        return

    # Preload Elo once for batch speed.
    from ingestion.elo import EloRatingFetcher
    EloRatingFetcher().fetch("Brazil")

    correct = total = score_hits = 0
    recommended_entries: List[tuple] = []
    for i, fx in enumerate(fixtures, 1):
        home = fx["home_team_name_en"]
        away = fx["away_team_name_en"]
        wc_ctx = wc.fixture_context(home, away)
        finished = bool(wc_ctx.get("finished"))
        use_prof = False if forward_only else (finished_only or finished)
        if on_date is not None and not forward_only and not finished:
            use_prof = False
        result = predict(
            home, away, match_date=wc_ctx.get("match_date"), verbose=verbose,
            use_profiles=use_prof,
        )
        print(f"\n[{i}/{len(fixtures)}]")
        show_actual = finished_only or finished
        print_prediction(home, away, result, wc_ctx, show_actual=show_actual, verbose=verbose)

        if result.get("status") == "success":
            pred = result["prediction"]
            ba = getattr(pred, "betting_analysis", None)
            if ba:
                pool = ba.picks or ba.recommended
                for pick in pool:
                    recommended_entries.append((home, away, pick))

        if show_actual and wc_ctx.get("home_goals") is not None and result["status"] == "success":
            total += 1
            pred = result["prediction"]
            actual = _actual_outcome(wc_ctx["home_goals"], wc_ctx["away_goals"])
            predicted = _actual_outcome(pred.pred_score_home, pred.pred_score_away)
            if actual == predicted:
                correct += 1
            pred_score = (pred.pred_score_home, pred.pred_score_away)
            if pred_score == (wc_ctx["home_goals"], wc_ctx["away_goals"]):
                score_hits += 1

    if finished_only and total:
        print(f"\nOutcome accuracy on finished games: {correct}/{total} ({100*correct/total:.0f}%)")
        print(f"Exact score accuracy: {score_hits}/{total} ({100*score_hits/total:.0f}%)")
        print("Note: uses in-sample match_profiles (calibrated mu). See --backtest for honest OOS metrics.")

    if recommended_entries:
        from models.betting_analysis import build_parlays
        from models.stats_display import render_parlays, render_recommended_list

        parlays = build_parlays(recommended_entries)
        for line in render_parlays(parlays):
            print(line)
        for line in render_recommended_list(recommended_entries):
            print(line)
    elif fixtures and not finished_only:
        print("\n  No high-confidence model picks for these fixtures.")

    tbd = wc.tbd_fixtures()
    if tbd and not finished_only:
        print(f"\n({len(tbd)} knockout slots TBD — teams not confirmed yet, skipped)")


def print_odds_check(sample_bets: int = 5) -> None:
    """Audit odds coverage and sample model picks vs book prices."""
    import random

    from ingestion.odds import (
        best_price_for_bet,
        bookmaker_snapshot,
        market_lines,
        odds_coverage,
    )
    from models.betting_analysis import describe_pick

    wc = WorldCupFetcher()
    upcoming = wc.upcoming_fixtures()
    _prefetch_odds()
    report = odds_coverage(upcoming)

    print(f"\n=== Odds coverage ({report['n_with_odds']}/{report['n_fixtures']} upcoming) ===")
    print(f"  API/cache events: {report['n_events_in_cache']}")
    if report["matched"]:
        avg = sum(x["n_books"] for x in report["matched"]) / len(report["matched"])
        print(f"  Avg sportsbooks per match: {avg:.0f}")
    if report["missing"]:
        print(f"  Missing ({report['n_missing']}) — not listed by books yet or name mismatch:")
        for m in report["missing"]:
            print(f"    • {m['home']} vs {m['away']}")

    for s in report["matched"][:3]:
        h, a = s["home"], s["away"]
        snap = bookmaker_snapshot(h, a)
        if not snap:
            continue
        print(f"\n  {h} vs {a} — {snap['n_bookmakers_h2h']} books (1X2 spread):")
        h2h = snap["h2h"]
        for side, key in ((h, "decimal_home"), ("Draw", "decimal_draw"), (a, "decimal_away")):
            prices = [r[key] for r in h2h]
            print(f"    {side:14}  low {min(prices):.2f}  avg {sum(prices)/len(prices):.2f}  high {max(prices):.2f}")

    pool: List[tuple] = []
    for fx in report["matched"]:
        h, a = fx["home"], fx["away"]
        wc_ctx = wc.fixture_context(h, a)
        result = predict(h, a, match_date=wc_ctx.get("match_date"), use_profiles=False)
        if result.get("status") != "success":
            continue
        ba = getattr(result["prediction"], "betting_analysis", None)
        if not ba:
            continue
        for pick in (ba.recommended or ba.picks[:1]):
            pool.append((h, a, pick))

    if not pool:
        print("\n  No model picks to sample.")
        return

    from models.betting_analysis import fair_odds

    random.shuffle(pool)
    n = min(sample_bets, len(pool))
    print(f"\n=== Random bet price check ({n} picks) ===")
    for h, a, pick in pool[:n]:
        detail = describe_pick(h, a, pick)
        best = best_price_for_bet(h, a, pick.market, pick.selection)
        ml = market_lines(h, a)
        avg_note = ""
        if ml and best:
            if pick.market == "1X2":
                key = "draw" if pick.selection == "Draw" else (
                    "home" if pick.selection == h else "away"
                )
                avg = ml.get(f"decimal_{key}")
                if avg:
                    avg_note = f" (avg {avg:.2f})"
            elif pick.market.startswith("O/U"):
                side = "under" if pick.selection.lower().startswith("under") else "over"
                avg = ml.get(f"decimal_{side}")
                if avg:
                    avg_note = f" (avg {avg:.2f})"
        book = (best or {}).get("bookmaker", "?")
        price = (best or {}).get("decimal_odds", pick.decimal_odds)
        print(f"  • {h} vs {a}")
        print(
            f"      {detail['bet']}  model {100 * pick.model_prob:.0f}%  "
            f"fair {fair_odds(pick.model_prob):.2f}  book @{price:.2f} on {book}{avg_note}"
        )


def print_model_picks(
    on_date: Optional[date] = None,
    forward_only: bool = True,
) -> None:
    """Scan fixtures and rank model-aligned picks by confidence."""
    from models.betting_analysis import build_parlays
    from models.stats_display import render_parlays, render_recommended_list

    wc = WorldCupFetcher()
    if on_date is not None:
        fixtures = _fixtures_on_date(wc, on_date, finished_only=False)
        label = on_date.isoformat()
    else:
        fixtures = wc.upcoming_fixtures()
        label = "upcoming"

    recommended_entries: List[tuple] = []
    for fx in fixtures:
        home = fx["home_team_name_en"]
        away = fx["away_team_name_en"]
        wc_ctx = wc.fixture_context(home, away)
        if wc_ctx.get("finished"):
            continue
        result = predict(
            home, away, match_date=wc_ctx.get("match_date"), use_profiles=False if forward_only else None,
        )
        if result.get("status") != "success":
            continue
        ba = getattr(result["prediction"], "betting_analysis", None)
        if not ba:
            continue
        pool = ba.picks or ba.recommended
        for pick in pool:
            recommended_entries.append((home, away, pick))

    print(f"\n=== Model picks ({label}, {len(fixtures)} fixtures scanned) ===")
    if not recommended_entries:
        print("  No high-confidence model picks found.")
        return

    parlays = build_parlays(recommended_entries)
    for line in render_parlays(parlays):
        print(line)
    for line in render_recommended_list(recommended_entries):
        print(line)


def interactive_loop() -> None:
    wc = WorldCupFetcher()
    teams = wc.list_teams()
    print("\n=== FIFA 2026 Match Predictor ===")
    print("Enter:  Mexico vs South Africa")
    print("Commands:  all | today | finished | teams | picks | quit")
    print(f"({len(teams)} teams in tournament)\n")

    while True:
        try:
            raw = input("Match> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not raw:
            continue
        low = raw.lower()
        if low in ("q", "quit", "exit"):
            break
        if low == "all":
            predict_all_tournament(finished_only=False)
            continue
        if low == "today":
            predict_all_tournament(finished_only=False, on_date=date.today(), remaining_only=True)
            continue
        if low == "picks":
            print_model_picks(on_date=date.today())
            continue
        if low == "finished":
            predict_all_tournament(finished_only=True)
            continue
        if low == "teams":
            for i, t in enumerate(teams, 1):
                print(f"  {t}", end="\n" if i % 4 == 0 else "\t")
            print()
            continue

        parsed = parse_match_input(raw)
        if not parsed:
            print("  Could not parse. Try: Mexico vs South Africa")
            continue
        predict_matchup(parsed[0], parsed[1])


def launch_gui() -> int:
    """Start the Streamlit dashboard."""
    import subprocess
    from pathlib import Path

    app = Path(__file__).resolve().parent / "gui" / "app.py"
    try:
        import streamlit  # noqa: F401
    except ImportError:
        print("Streamlit not installed. Run:  pip install streamlit")
        print("Or:  pip install -e \".[gui]\"")
        return 1
    env = os.environ.copy()
    env.setdefault("FIFA_FAST", "1")
    env.setdefault("FIFA_GUI", "1")
    print("Opening WC 2026 Predictor GUI (fast mode)…")
    return subprocess.call(
        [sys.executable, "-m", "streamlit", "run", str(app), "--server.headless", "true"],
        cwd=str(app.parent.parent),
        env=env,
    )


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="FIFA World Cup 2026 match predictor")
    parser.add_argument("match", nargs="?", help='e.g. "Mexico vs South Africa"')
    parser.add_argument("--all", action="store_true", help="Predict every WC 2026 fixture")
    parser.add_argument(
        "--today", action="store_true",
        help="Predict remaining (not yet finished) fixtures on today's date",
    )
    parser.add_argument("--date", metavar="YYYY-MM-DD", help="Predict all fixtures on a specific date")
    parser.add_argument("--forward", action="store_true",
                        help="Pre-match model only (skip calibrated profiles on finished games)")
    parser.add_argument("--finished", action="store_true", help="Predict & score finished games only")
    parser.add_argument("--teams", action="store_true", help="List all tournament teams")
    parser.add_argument(
        "--auto-calibrate",
        action="store_true",
        help="Run WC + history calibration (refit goal model on all available data)",
    )
    parser.add_argument("--calibrate", action="store_true", help="Refit goal model on finished WC games")
    parser.add_argument(
        "--calibrate-history",
        action="store_true",
        help="Fit decoupled totals+supremacy model on martj42 history (cache/history_calibration.json)",
    )
    parser.add_argument(
        "--validate-history",
        action="store_true",
        help="Walk-forward validation on martj42 history (OLD vs NEW model, incl. RPS)",
    )
    parser.add_argument("--backtest", action="store_true", help="WC forward backtest (fast, honest OOS)")
    parser.add_argument(
        "--backtest-full",
        action="store_true",
        help="WC backtest in-sample + forward (slower; calibrated replay)",
    )
    parser.add_argument(
        "--picks",
        action="store_true",
        help="Rank model-aligned picks for upcoming fixtures",
    )
    parser.add_argument(
        "--fetch-injuries",
        action="store_true",
        help="Fetch live WC injuries (API-Football if keyed + free news RSS) -> data/injuries.json",
    )
    parser.add_argument(
        "--fetch-squads",
        action="store_true",
        help="Refresh official WC 2026 squads from Wikipedia -> data/wc_squads_2026.json",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch the Streamlit dashboard (pip install streamlit)",
    )
    parser.add_argument(
        "--odds-check",
        action="store_true",
        help="Audit odds coverage, multi-book spreads, and sample random bet prices",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Fast predict: skip live injury API, player props, API stat pulls (~same 1X2/xG)",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Show factor/squad detail + debug logs")
    parser.add_argument(
        "--live-score",
        metavar="H-A",
        help="Manual live score override (fixture home-away order), e.g. 2-1",
    )
    parser.add_argument(
        "--live-minute",
        type=int,
        metavar="MIN",
        help="Minute for in-play model when APIs lag (e.g. 70)",
    )
    args = parser.parse_args(argv)

    if getattr(args, "fast", False):
        import os
        os.environ["FIFA_FAST"] = "1"

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if args.gui:
        return launch_gui()

    if args.odds_check:
        print_odds_check()
        return 0

    if args.fetch_injuries:
        from ingestion.squad_news import fetch_and_save_injuries

        info = fetch_and_save_injuries()
        print(
            f"Updated {info['teams_updated']} teams "
            f"(API: {info.get('api_teams', 0)}, news RSS: {info.get('news_teams', 0)})"
        )
        print(f"Saved -> {info['path']}")
        if info["teams_updated"] == 0:
            print("No absences detected. Add API_FOOTBALL_KEY for structured data, or edit data/injuries.json.")
        return 0

    if args.fetch_squads:
        from ingestion.squad_value import build_value_elo_table
        from ingestion.wc_squads_fetch import fetch_and_save_wc_squads

        squads, meta = fetch_and_save_wc_squads()
        print(f"Saved {meta['_teams']} WC squads -> data/wc_squads_2026.json")
        if meta.get("_missing"):
            print(f"Missing/incomplete: {', '.join(meta['_missing'])}")
        build_value_elo_table(force=True)
        print("Rebuilt squad-strength table (all matches use new rosters).")
        return 0

    if args.teams:
        for t in WorldCupFetcher().list_teams():
            print(t)
        return 0

    if args.all:
        predict_all_tournament(finished_only=False, verbose=args.verbose, forward_only=args.forward)
        return 0

    if getattr(args, "picks", False):
        on_date = None
        if args.today:
            on_date = date.today()
        elif args.date:
            try:
                on_date = datetime.strptime(args.date, "%Y-%m-%d").date()
            except ValueError:
                print("ERROR: --date must be YYYY-MM-DD")
                return 1
        print_model_picks(on_date=on_date, forward_only=args.forward)
        return 0

    if args.today:
        predict_all_tournament(
            finished_only=False,
            verbose=args.verbose,
            on_date=date.today(),
            forward_only=args.forward,
            remaining_only=True,
        )
        return 0

    if args.date:
        try:
            on_date = datetime.strptime(args.date, "%Y-%m-%d").date()
        except ValueError:
            print("ERROR: --date must be YYYY-MM-DD")
            return 1
        predict_all_tournament(
            finished_only=False, verbose=args.verbose, on_date=on_date, forward_only=args.forward,
        )
        return 0

    if args.finished:
        predict_all_tournament(finished_only=True, verbose=args.verbose, forward_only=args.forward)
        return 0

    if args.auto_calibrate:
        import main as main_mod
        from calibration.wc_goals import fit_from_finished_games
        from calibration.history_fit import calibrate_and_save

        print("=== Auto-calibrate: WC finished games ===")
        wc_params = fit_from_finished_games()
        print(f"  WC: {wc_params['n_training_games']} games -> cache/wc_calibration.json")
        print("=== Auto-calibrate: international history ===")
        hist_payload = calibrate_and_save()
        p = hist_payload["params"]
        n = hist_payload["meta"]["n_games"]
        print(f"  History: {n} games -> cache/history_calibration.json")
        print(
            f"  totals b0={p['lambda_b0']:.3f}  supremacy c={p['sup_c']:.3f}  "
            f"rho={p['rho']:.3f}  T={p['temperature']:.3f}"
        )
        main_mod._predictor = None
        return 0

    if args.calibrate:
        from calibration.wc_goals import fit_from_finished_games
        import main as main_mod
        params = fit_from_finished_games()
        main_mod._predictor = None  # force reload on next predict
        print(f"Calibrated on {params['n_training_games']} finished games -> cache/wc_calibration.json")
        for row in params.get("training", []):
            print(
                f"  • {row['home']} {row['home_goals']}-{row['away_goals']} {row['away']}"
            )
        return 0

    if args.calibrate_history:
        from calibration.history_fit import calibrate_and_save
        import main as main_mod
        payload = calibrate_and_save()
        main_mod._predictor = None
        n = payload["meta"]["n_games"]
        p = payload["params"]
        print(f"History calibration saved ({n} games) -> cache/history_calibration.json")
        print(
            f"  totals: b0={p['lambda_b0']:.3f} mean={p['lambda_mean']:.3f} home={p['lambda_home']:.3f}"
        )
        print(
            f"  supremacy: c={p['sup_c']:.3f} ha={p['sup_ha']:.3f}  "
            f"rho={p['rho']:.3f}  T={p['temperature']:.3f}  draw_bias={p['draw_bias']:.3f}"
        )
        return 0

    if args.validate_history:
        from calibration.history_fit import walk_forward, print_walk_forward
        print_walk_forward(walk_forward())
        return 0

    if getattr(args, "backtest", False) or getattr(args, "backtest_full", False):
        from backtest.wc_backtest import run_backtest
        run_backtest(full=bool(getattr(args, "backtest_full", False)))
        return 0

    if not args.match:
        interactive_loop()
        return 0

    parsed = parse_match_input(args.match)
    if not parsed:
        print(f"Could not parse match: {args.match!r}")
        print('Use format: Mexico vs South Africa')
        return 1

    live_override = None
    if args.live_score or args.live_minute is not None:
        live_override = {}
        if args.live_score:
            try:
                hg, ag = _parse_live_score_arg(args.live_score)
                live_override["home_goals"] = hg
                live_override["away_goals"] = ag
            except ValueError as e:
                print(f"ERROR: --live-score: {e}")
                return 1
        if args.live_minute is not None:
            live_override["minute"] = int(args.live_minute)

    predict_matchup(
        parsed[0], parsed[1],
        verbose=args.verbose,
        forward_only=args.forward,
        live_override=live_override,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
