"""Readable prediction + match-stat tables for CLI output."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from models.match_stats import MatchStatsEstimate


def _line(widths: List[int], char: str = "-") -> str:
    return "+" + "+".join(char * (w + 2) for w in widths) + "+"


def _row(cells: List[str], widths: List[int], aligns: List[str]) -> str:
    out = []
    for text, w, align in zip(cells, widths, aligns):
        if align == "r":
            out.append(f" {text:>{w}} ")
        elif align == "c":
            out.append(f" {text:^{w}} ")
        else:
            out.append(f" {text:<{w}} ")
    return "|" + "|".join(out) + "|"


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def outcome_from_score(home_goals: int, away_goals: int) -> str:
    if home_goals > away_goals:
        return "home"
    if home_goals < away_goals:
        return "away"
    return "draw"


def pick_name_from_score(home: str, away: str, home_goals: int, away_goals: int) -> str:
    o = outcome_from_score(home_goals, away_goals)
    if o == "home":
        return home
    if o == "away":
        return away
    return "Draw"


def pick_prob_from_score(
    home_goals: int,
    away_goals: int,
    p_home: float,
    p_draw: float,
    p_away: float,
) -> float:
    o = outcome_from_score(home_goals, away_goals)
    return {"home": p_home, "draw": p_draw, "away": p_away}[o]


def _fmt_cards(yellow: float, red: float, *, forecast: bool) -> str:
    if forecast:
        return f"{yellow:.1f} / {red:.1f}"
    return f"{int(round(yellow))} / {int(round(red))}"


def render_match_header(
    home: str,
    away: str,
    *,
    group: str = "?",
    match_date: Any = None,
    status: str = "UPCOMING",
    venue: Optional[str] = None,
) -> List[str]:
    lines = [
        "",
        f"  {home}  vs  {away}",
        f"  Group {group}  |  {match_date}  |  {status}",
    ]
    if venue:
        lines.append(f"  Venue: {venue}")
    return lines


def render_score_line(
    home: str,
    away: str,
    home_goals: int,
    away_goals: int,
    score_prob: float,
) -> List[str]:
    return [
        "",
        "  PREDICTED SCORE",
        f"    {home}  {home_goals}  -  {away_goals}  {away}",
        f"    ({_pct(score_prob)} chance of this exact scoreline)",
    ]


def render_outcome_table(
    home: str,
    away: str,
    p_home: float,
    p_draw: float,
    p_away: float,
    pick_name: str,
    pred_home: int,
    pred_away: int,
    confidence_pct: float,
    confidence_label: str,
    *,
    p_home_model: Optional[float] = None,
    p_draw_model: Optional[float] = None,
    p_away_model: Optional[float] = None,
) -> List[str]:
    label_w = max(len(home), len(away), len("Draw"), len("Outcome"), 10)
    pct_w = 6
    widths = [label_w, pct_w]
    aligns = ["l", "r"]

    use_model = p_home_model is not None
    disp_h, disp_d, disp_a = (
        (p_home_model, p_draw_model, p_away_model) if use_model else (p_home, p_draw, p_away)
    )

    lines = ["", "  WIN PROBABILITIES (model)", _line(widths)]
    lines.append(_row(["Outcome", "Chance"], widths, aligns))
    lines.append(_line(widths))
    for name, prob in ((home, disp_h), ("Draw", disp_d), (away, disp_a)):
        lines.append(_row([name, _pct(prob or 0)], widths, aligns))
    lines.append(_line(widths))

    pick_prob = pick_prob_from_score(
        pred_home, pred_away,
        disp_h or p_home, disp_d or p_draw, disp_a or p_away,
    )
    lines.append(
        f"  Pick: {pick_name} ({_pct(pick_prob)}) | "
        f"Confidence {confidence_pct:.0f}% ({confidence_label})"
    )
    return lines


def render_compact_1x2(home: str, away: str, pred: Any) -> List[str]:
    """Win / draw / loss chances straight from the model."""
    ph = pred.p_home_model if pred.p_home_model is not None else pred.p_home_win
    pd = pred.p_draw_model if pred.p_draw_model is not None else pred.p_draw
    pa = pred.p_away_model if pred.p_away_model is not None else pred.p_away_win
    label_w = max(len(home), len(away), 7)
    widths = [label_w, 6]
    lines = ["", "  RESULT", _line(widths)]
    lines.append(_row(["Outcome", "Chance"], widths, ["l", "r"]))
    lines.append(_line(widths))
    for name, prob in ((home, ph), ("Draw", pd), (away, pa)):
        lines.append(_row([name, _pct(prob or 0)], widths, ["l", "r"]))
    lines.append(_line(widths))
    return lines


def render_goals_profile(home: str, away: str, pred: Any) -> List[str]:
    """3+ goals, both teams score, clean sheets, from the score matrix."""
    matrix = getattr(pred, "score_matrix", None)
    if matrix is None:
        return []
    from models.score_probs import goals_profile

    parts = [f"{label} {_pct(p)}" for label, p in goals_profile(matrix, home, away)]
    return ["", "  GOALS", "    " + "   |   ".join(parts)]


def model_recommendation_text(home: str, away: str, pred: Any) -> str:
    """Plain-English model pick aligned with score + xG."""
    from models.headline import build_match_headline

    return build_match_headline(home, away, pred).summary


def render_forecast_table(
    home: str,
    away: str,
    stats: MatchStatsEstimate,
    *,
    p_home: float,
    p_draw: float,
    p_away: float,
    pred_home: int,
    pred_away: int,
) -> List[str]:
    """Team table: xG, shots, SOT, corners, cards."""
    label_w = max(len(home), len(away), 11)
    col_w = 6
    widths = [label_w, col_w, col_w, col_w, col_w, col_w]
    aligns = ["l"] + ["r"] * 5

    forecast = stats.kind == "forecast"
    g_dec = 1 if forecast else 0
    goal_hdr = "xG" if forecast else "G"

    if stats.kind == "actual":
        title = "MATCH STATS"
    elif stats.source.startswith("model+"):
        title = "MATCH FORECAST"
    else:
        title = "MATCH FORECAST"

    headers = ["Team", goal_hdr, "Shots", "SOT", "Corn", "Cards"]

    lines = ["", f"  {title}", _line(widths)]
    lines.append(_row(headers, widths, aligns))
    lines.append(_line(widths))

    def _fmt(v: float, *, dec: bool = True) -> str:
        if forecast and dec:
            return f"{v:.1f}"
        return str(int(round(v)))

    rows = (
        (home, stats.home_goals, stats.home_shots, stats.home_sot,
         stats.home_corners, stats.home_yellow, stats.home_red),
        (away, stats.away_goals, stats.away_shots, stats.away_sot,
         stats.away_corners, stats.away_yellow, stats.away_red),
    )
    for team, xg, shots, sot, corners, yel, red in rows:
        lines.append(
            _row(
                [
                    team,
                    f"{xg:.{g_dec}f}",
                    _fmt(shots, dec=False),
                    _fmt(sot),
                    _fmt(corners),
                    _fmt_cards(yel, red, forecast=forecast),
                ],
                widths,
                aligns,
            )
        )

    lines.append(_line(widths))
    lines.append(
        _row(
            [
                "Total",
                f"{stats.total_goals:.{g_dec}f}",
                str(int(round(stats.total_shots))),
                _fmt(stats.total_sot),
                _fmt(stats.total_corners),
                _fmt_cards(stats.total_yellow, stats.total_red, forecast=forecast),
            ],
            widths,
            aligns,
        )
    )
    lines.append(_line(widths))
    if p_draw:
        lines.append(f"  Draw {_pct(p_draw)} | predicted score {pred_home}-{pred_away}")
    return lines


def team_stats_rows(
    home: str,
    away: str,
    stats: MatchStatsEstimate,
    *,
    p_home: float = 0.0,
    p_draw: float = 0.0,
    p_away: float = 0.0,
    pred_home: int = 0,
    pred_away: int = 0,
) -> List[dict]:
    """DataFrame-friendly team stat rows for GUI."""
    forecast = stats.kind == "forecast"
    goal_col = "xG" if forecast else "G"

    def row(team, xg, shots, sot, corners, yel, red):
        return {
            "Team": team,
            goal_col: round(xg, 1) if forecast else int(round(xg)),
            "Shots": int(round(shots)),
            "SOT": round(sot, 1) if forecast else int(round(sot)),
            "Corn": round(corners, 1) if forecast else int(round(corners)),
            "Cards": _fmt_cards(yel, red, forecast=forecast),
        }

    out = [
        row(home, stats.home_goals, stats.home_shots, stats.home_sot,
            stats.home_corners, stats.home_yellow, stats.home_red),
        row(away, stats.away_goals, stats.away_shots, stats.away_sot,
            stats.away_corners, stats.away_yellow, stats.away_red),
    ]
    total = {
        "Team": "Total",
        goal_col: round(stats.total_goals, 1) if forecast else int(round(stats.total_goals)),
        "Shots": int(round(stats.total_shots)),
        "SOT": round(stats.total_sot, 1) if forecast else int(round(stats.total_sot)),
        "Corn": round(stats.total_corners, 1) if forecast else int(round(stats.total_corners)),
        "Cards": _fmt_cards(stats.total_yellow, stats.total_red, forecast=forecast),
    }
    out.append(total)
    return out


def side_by_side_stats(
    home: str,
    away: str,
    stats: MatchStatsEstimate,
    *,
    home_profile=None,
    away_profile=None,
    xg_home: Optional[float] = None,
    xg_away: Optional[float] = None,
) -> List[dict]:
    """Home | stat | Away columns for a compact match digest."""
    forecast = stats.kind == "forecast"

    def fmt_xg(v: float) -> str:
        from calibration.xg_utils import format_xg
        return format_xg(v)

    def fmt(v: float, *, integer: bool = False) -> str:
        if integer:
            return str(int(round(v)))
        return f"{v:.1f}"

    mu_h = float(xg_home) if xg_home is not None else float(stats.home_goals)
    mu_a = float(xg_away) if xg_away is not None else float(stats.away_goals)
    rows = [
        ("xG", mu_h, mu_a, False, True),
        ("Shots", stats.home_shots, stats.away_shots, True, False),
        ("SOT", stats.home_sot, stats.away_sot, False, False),
        ("Corners", stats.home_corners, stats.away_corners, False, False),
        ("Tackles", stats.home_tackles, stats.away_tackles, True, False),
    ]
    out: List[dict] = []
    for label, hv, av, as_int, is_xg in rows:
        if is_xg:
            h_txt, a_txt = fmt_xg(hv), fmt_xg(av)
        else:
            h_txt, a_txt = fmt(hv, integer=as_int), fmt(av, integer=as_int)
        out.append({
            home: h_txt,
            "Stat": label,
            away: a_txt,
        })
    out.append({
        home: _fmt_cards(stats.home_yellow, stats.home_red, forecast=forecast),
        "Stat": "Cards (Y/R)",
        away: _fmt_cards(stats.away_yellow, stats.away_red, forecast=forecast),
    })

    if home_profile or away_profile:
        def _prof_val(prof, attr: str) -> str:
            if prof is None or prof.n_matches < 1:
                return "—"
            return f"{getattr(prof, attr):.1f}"

        profile_rows = [
            ("GF (recent)", "gf", "gf"),
            ("GA (recent)", "ga", "ga"),
            ("Shots For", "shots_for", "shots_for"),
            ("Shots Agst", "shots_against", "shots_against"),
            ("SOT For", "sot_for", "sot_for"),
            ("Corners For", "corners_for", "corners_for"),
            ("Fouls Com.", "fouls_committed", "fouls_committed"),
            ("Fouls Won", "fouls_won", "fouls_won"),
            ("Yel For", "yellow_for", "yellow_for"),
        ]
        for label, h_attr, a_attr in profile_rows:
            h_val, a_val = _prof_val(home_profile, h_attr), _prof_val(away_profile, a_attr)
            if all(v in ("—", "0.0") for v in (h_val, a_val)):
                continue  # no data for this stat; skip the empty row
            out.append({
                home: _prof_val(home_profile, h_attr),
                "Stat": label,
                away: _prof_val(away_profile, a_attr),
            })
    return out


def team_intel_row(
    team: str,
    *,
    elo_raw: Optional[float] = None,
    elo_eff: Optional[float] = None,
    squad: Optional[dict] = None,
    composition: Optional[dict] = None,
    coach_name: str = "",
    coach_note: str = "",
    unavailable: Optional[List[str]] = None,
) -> dict:
    """One row for team intelligence panel."""
    sv_m = (squad or {}).get("value_eur")
    if sv_m is not None:
        if sv_m >= 1e9:
            worth = f"€{sv_m / 1e9:.2f}B"
        elif sv_m >= 1e6:
            worth = f"€{sv_m / 1e6:.0f}M"
        else:
            worth = f"€{sv_m:,.0f}"
    else:
        worth = "—"
    comp = composition or {}
    avg_age = comp.get("avg_age")
    age_str = f"{avg_age:.1f}" if avg_age is not None else "—"
    youth_pct = comp.get("youth_share")
    youth_str = f"{100*youth_pct:.0f}%" if youth_pct is not None else "—"
    league_t = comp.get("league_tier")
    top_l = comp.get("top_league_share")
    if league_t is not None and top_l is not None:
        league_str = f"tier {league_t:.2f}, top-5 {100*top_l:.0f}%"
    elif league_t is not None:
        league_str = f"tier {league_t:.2f}"
    else:
        league_str = "—"
    clubmates = comp.get("max_clubmates")
    club_str = f"{clubmates} max clubmates" if clubmates else "—"
    out_list = unavailable or []
    return {
        "Team": team,
        "Elo": int(round(elo_raw)) if elo_raw else "—",
        "Eff Elo": int(round(elo_eff)) if elo_eff else "—",
        "Squad": worth,
        "Age": age_str,
        "U23": youth_str,
        "League": league_str,
        "Club": club_str,
        "Coach": coach_name or "—",
        "Out": ", ".join(out_list[:4]) + ("…" if len(out_list) > 4 else "") if out_list else "—",
        "_coach_note": coach_note,
        "_composition_detail": comp.get("detail", ""),
    }


def build_team_intel(
    home: str,
    away: str,
    pred: Any,
    *,
    match_date=None,
) -> List[dict]:
    """Squad worth, coach, Elo for both sides."""
    rows: List[dict] = []
    try:
        from ingestion.coaches import coach_profile
        from ingestion.history import HistoricalResultsFetcher
        from ingestion.squad_value import squad_composition_profile

        hist = HistoricalResultsFetcher()
    except Exception:
        hist = None
        squad_composition_profile = None  # type: ignore

    for team, sv, elo_r, elo_e, outs in (
        (home, pred.squad_value_home, pred.home_elo_raw, pred.home_elo_eff, pred.unavailable_home),
        (away, pred.squad_value_away, pred.away_elo_raw, pred.away_elo_eff, pred.unavailable_away),
    ):
        coach_name, coach_note = "", ""
        composition = None
        if squad_composition_profile is not None:
            try:
                composition = squad_composition_profile(team, as_of=match_date)
            except Exception:
                pass
        if hist is not None:
            try:
                prof = coach_profile(team, match_date, hist)
                if prof:
                    coach_name = prof.get("coach") or prof.get("name") or ""
                    coach_note = prof.get("detail") or prof.get("summary") or ""
            except Exception:
                pass
        rows.append(
            team_intel_row(
                team,
                elo_raw=elo_r,
                elo_eff=elo_e,
                squad=sv,
                composition=composition,
                coach_name=coach_name,
                coach_note=coach_note,
                unavailable=list(outs or []),
            )
        )
    return rows


def render_alt_scores(
    home: str,
    away: str,
    scores: List[tuple],
) -> List[str]:
    if not scores:
        return []
    parts = [f"{home} {h}-{a} {away} ({_pct(p)})" for h, a, p in scores]
    return ["", "  OTHER LIKELY SCORES", "    " + "   |   ".join(parts)]


def render_unavailable(home: str, away: str, pred: Any) -> List[str]:
    lines = []
    if pred.unavailable_home:
        lines.append(f"  Out ({home}): {', '.join(pred.unavailable_home)}")
    if pred.unavailable_away:
        lines.append(f"  Out ({away}): {', '.join(pred.unavailable_away)}")
    return lines


def render_result_check(
    home: str,
    away: str,
    pred_home: int,
    pred_away: int,
    actual_home: int,
    actual_away: int,
    pick_ok: bool,
    score_ok: bool,
    used_profile: bool,
) -> List[str]:
    lines = [
        "",
        "  RESULT CHECK",
        f"    Predicted: {home} {pred_home}-{pred_away} {away}",
        f"    Actual:    {home} {actual_home}-{actual_away} {away}",
        f"    Outcome: {'OK' if pick_ok else 'MISS'}  |  Exact score: {'OK' if score_ok else 'MISS'}",
    ]
    if not used_profile:
        lines.append("    (pre-match model, no per-match profiles)")
    return lines


def render_verbose_detail(pred: Any, home: str, away: str, sv_detail_fn) -> List[str]:
    lines = [
        "",
        "  DETAIL",
        f"    xG estimate: {home} {pred.expected_score_home:.2f}  -  "
        f"{away} {pred.expected_score_away:.2f}  "
        f"(total {pred.expected_score_home + pred.expected_score_away:.2f})",
    ]
    if pred.factor_breakdown:
        for fb in pred.factor_breakdown:
            lines.append(f"    - {fb['name']}: {fb['detail']}")
    if pred.squad_value_home or pred.squad_value_away:
        for side, sv in ((home, pred.squad_value_home), (away, pred.squad_value_away)):
            detail = sv_detail_fn(sv)
            if detail:
                lines.append(f"    - squad {side}: {detail}")
    return lines


def print_prediction_report(
    home: str,
    away: str,
    pred: Any,
    *,
    wc_ctx: Optional[dict] = None,
    show_actual: bool = False,
    verbose: bool = False,
    sv_detail_fn=None,
) -> None:
    wc_ctx = wc_ctx or {}
    group = wc_ctx.get("group", "?")
    status = "FINAL" if wc_ctx.get("finished") else "UPCOMING"
    if wc_ctx.get("finished") and wc_ctx.get("score_line"):
        status = f"FINAL {wc_ctx['score_line']}"
    elif wc_ctx.get("score") and wc_ctx.get("finished"):
        status = f"FINAL {wc_ctx['score']}"
    try:
        from ingestion.live_scores import is_in_progress, match_status_text

        if is_in_progress(wc_ctx):
            status = match_status_text(wc_ctx, home, away)
    except Exception:
        pass
    ph, pa = pred.pred_score_home, pred.pred_score_away

    if verbose:
        match_date = wc_ctx.get("match_date")
        venue = wc_ctx.get("venue_city")
        pick_name = pick_name_from_score(home, away, ph, pa)
        top_prob = pred.most_likely_scores[0][2] if pred.most_likely_scores else 0.0
        for line in render_match_header(
            home, away, group=group, match_date=match_date, status=status, venue=venue,
        ):
            print(line)
        for line in render_score_line(home, away, ph, pa, top_prob):
            print(line)
        for line in render_outcome_table(
            home, away, pred.p_home_win, pred.p_draw, pred.p_away_win,
            pick_name, ph, pa, pred.confidence_pct, pred.confidence_label,
            p_home_model=pred.p_home_model, p_draw_model=pred.p_draw_model,
            p_away_model=pred.p_away_model,
        ):
            print(line)
        if pred.match_stats is not None:
            for line in render_forecast_table(
                home, away, pred.match_stats,
                p_home=pred.p_home_model or pred.p_home_win,
                p_draw=pred.p_draw_model or pred.p_draw,
                p_away=pred.p_away_model or pred.p_away_win,
                pred_home=ph, pred_away=pa,
            ):
                print(line)
        if sv_detail_fn:
            for line in render_verbose_detail(pred, home, away, sv_detail_fn):
                print(line)
    else:
        print("")
        print(f"  {home} vs {away}  |  Group {group}  |  {status}")
        mu_h = float(getattr(pred, "expected_score_home", 0) or 0)
        mu_a = float(getattr(pred, "expected_score_away", 0) or 0)
        if mu_h > 0 or mu_a > 0:
            from calibration.xg_utils import format_xg, rounded_scoreline, xg_total

            rnd_h, rnd_a = rounded_scoreline(mu_h, mu_a)
            pick_s = f"{ph}-{pa}"
            rnd_s = f"{rnd_h}-{rnd_a}"
            note = f"  (xG rounds to {rnd_s})" if rnd_s != pick_s else ""
            print(
                f"  xG: {home} {format_xg(mu_h)} - {format_xg(mu_a)} {away}  "
                f"(total {format_xg(xg_total(mu_h, mu_a))}) | model pick {pick_s}{note}"
            )
        for line in render_compact_1x2(home, away, pred):
            print(line)
        alts = [s for s in (pred.most_likely_scores or [])[1:4]]
        for line in render_alt_scores(home, away, alts):
            print(line)
        for line in render_goals_profile(home, away, pred):
            print(line)

    for line in render_unavailable(home, away, pred):
        print(line)

    if show_actual and wc_ctx.get("home_goals") is not None:
        actual_h, actual_a = wc_ctx["home_goals"], wc_ctx["away_goals"]
        actual = outcome_from_score(actual_h, actual_a)
        predicted = outcome_from_score(ph, pa)
        for line in render_result_check(
            home, away, ph, pa, actual_h, actual_a,
            pick_ok=(actual == predicted),
            score_ok=((ph, pa) == (actual_h, actual_a)),
            used_profile=bool(getattr(pred, "used_profile", False)),
        ):
            print(line)

    print("")


# Backwards-compatible aliases
def render_stats_table(home: str, away: str, stats: MatchStatsEstimate) -> List[str]:
    return render_forecast_table(
        home, away, stats,
        p_home=0.0, p_draw=0.0, p_away=0.0, pred_home=0, pred_away=0,
    )


def print_stats_table(home: str, away: str, stats: MatchStatsEstimate) -> None:
    for line in render_stats_table(home, away, stats):
        print(line)


def format_stats_log(home: str, away: str, stats: MatchStatsEstimate) -> str:
    kind = "actual" if stats.kind == "actual" else "forecast"
    if stats.kind == "forecast":
        cards = (
            f"cards {stats.home_yellow:.1f}Y/{stats.home_red:.1f}R-"
            f"{stats.away_yellow:.1f}Y/{stats.away_red:.1f}R"
        )
    else:
        cards = (
            f"cards {int(round(stats.home_yellow))}Y/{int(round(stats.home_red))}R-"
            f"{int(round(stats.away_yellow))}Y/{int(round(stats.away_red))}R"
        )
    return (
        f"[{kind}/{stats.source}] xG {stats.home_goals:.1f}-{stats.away_goals:.1f} "
        f"shots {int(round(stats.home_shots))}-{int(round(stats.away_shots))} "
        f"corners {stats.home_corners:.1f}-{stats.away_corners:.1f} "
        f"{cards}"
    )
