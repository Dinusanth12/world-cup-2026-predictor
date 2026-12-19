"""Streamlit dashboard — WC 2026 model predictions (Poisson/Elo, no book odds)."""

from __future__ import annotations

import os
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# GUI defaults to fast predict (same 1X2/xG; skips slow API layers).
try:
    from utils import get_config

    os.environ.setdefault("FIFA_GUI", "1")
    if bool(get_config("runtime.gui_fast", True)):
        os.environ.setdefault("FIFA_FAST", "1")
except Exception:
    pass

import pandas as pd
import streamlit as st

from gui.services import (
    GUI_LAYOUT_VERSION,
    ensure_gui_predictions,
    list_teams,
    predict_match,
    resolve_match_detail_view,
)
from models.betting_analysis import win_return_at_fair
from models.match_view import MatchView

st.set_page_config(
    page_title="WC 2026 Predictor",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1200px; }
    .hdr { font-weight: 700; font-size: 1.15rem; margin: 0; letter-spacing: -0.02em; }
    .sub { color: #6b7280; font-size: 0.85rem; margin: 0; }
    .pill {
        font-weight: 800; font-size: 1.5rem; text-align: center; margin: 0;
        background: linear-gradient(135deg, #0f766e 0%, #115e59 100%);
        color: white; border-radius: 10px; padding: 0.35rem 0.75rem;
    }
    div[data-testid="stMetric"] { background: #f8fafc; border-radius: 8px; padding: 0.4rem; }
    .stTabs [data-baseweb="tab"] { font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def _bootstrap_runtime():
    """Once per server process: history, Elo, squad table."""
    try:
        from runtime_perf import warm_runtime_caches
        return warm_runtime_caches()
    except Exception as exc:
        return {"error": str(exc)}


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def _model_table(rows, cols=("Outcome", "Model", "Fair")) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=list(cols))
    out = []
    for r in rows:
        model_pct = r.model_pct
        fair = 1.0 / model_pct if model_pct > 0 else None
        out.append({
            cols[0]: r.label if hasattr(r, "label") else r.score,
            cols[1]: _pct(model_pct),
            cols[2]: f"{fair:.2f}" if fair else "—",
        })
    return pd.DataFrame(out)


def _is_player_bet(b) -> bool:
    market = (b.bet_type or b.market or "")
    return market.startswith("Player ") or market == "Player props"


def _is_stat_market_bet(b) -> bool:
    market = (b.bet_type or b.market or "")
    if _is_player_bet(b):
        return False
    return any(
        k in market
        for k in (
            "Corners", "Shots", "SOT", "Cards", "Tackles", "Saves",
            "goals O/U", "Goals O/U",
        )
    )


def _match_market_picks(view: MatchView) -> tuple[list, list]:
    """Split best picks into core match markets vs stat O/U props."""
    core: list = []
    stats: list = []
    for b in view.best_bets:
        if _is_player_bet(b):
            continue
        if _is_stat_market_bet(b):
            stats.append(b)
        else:
            core.append(b)
    stats.sort(key=lambda b: (-b.model_pct, b.bet_type or b.market or ""))
    return core, stats


def _gui_display_min_prob() -> float:
    try:
        from utils import get_config
        return float(get_config("runtime.gui.display_min_prob", 0.80))
    except Exception:
        return 0.80


def _picks_for_display(bets) -> tuple[list, float]:
    """Return (picks, threshold_used). Prefer ≥80%; step down if none qualify."""
    if not bets:
        return [], _gui_display_min_prob()
    floor = _gui_display_min_prob()
    steps = [floor, 0.75, 0.70, 0.65, 0.62, 0.58]
    for thresh in steps:
        eligible = [b for b in bets if b.model_pct >= thresh]
        if eligible:
            return sorted(eligible, key=lambda b: -b.model_pct), thresh
    ranked = sorted(bets, key=lambda b: -b.model_pct)
    return ranked, ranked[0].model_pct if ranked else floor


def _bets_table(bets, *, include_market: bool = False) -> pd.DataFrame:
    cols = ["Market", "Bet", "Model", "Fair", "Win @ fair", "Tier"] if include_market else [
        "Bet", "Model", "Fair", "Win @ fair", "Tier",
    ]
    if not bets:
        return pd.DataFrame(columns=cols)
    rows = []
    for b in bets:
        row = {
            "Bet": b.bet,
            "Model": _pct(b.model_pct),
            "Fair": f"{b.fair_odds:.2f}",
            "Win @ fair": f"{100 * win_return_at_fair(b.model_pct):.0f}%",
            "Tier": b.confidence_tier or "—",
        }
        if include_market:
            row = {
                "Market": b.bet_type or b.market or "—",
                **row,
            }
        rows.append(row)
    return pd.DataFrame(rows, columns=cols)


def _player_props_table(bets) -> pd.DataFrame:
    from models.betting_analysis import parse_player_prop_selection, player_prop_stat_label

    cols = ["Player", "Stat", "Line", "Model", "Fair"]
    if not bets:
        return pd.DataFrame(columns=cols)
    rows = []
    for b in bets:
        player, line, hint = parse_player_prop_selection(getattr(b, "selection", b.bet))
        stat = player_prop_stat_label(getattr(b, "market", "")) or getattr(b, "bet_type", "")
        line_text = line or "—"
        if hint and line_text != "—":
            line_text = f"{line_text} ({hint})"
        rows.append({
            "Player": player,
            "Stat": stat,
            "Line": line_text,
            "Model": _pct(b.model_pct),
            "Fair": f"{b.fair_odds:.2f}",
        })
    return pd.DataFrame(rows)


def _filter_views(
    views: list[MatchView],
    *,
    group: str | None,
    team_query: str,
    market_type: str,
    filter_date: date | None = None,
) -> list[MatchView]:
    out = views
    if filter_date is not None:
        out = [v for v in out if v.match_date == filter_date]
    if group and group != "All":
        out = [v for v in out if str(v.group).upper() == group.upper()]
    if team_query:
        q = team_query.lower().strip()
        out = [v for v in out if q in v.home.lower() or q in v.away.lower()]
    if market_type and market_type != "All":
        filtered = []
        for v in out:
            pools = list(v.best_bets)
            if market_type == "Player props":
                pools = list(v.player_prop_bets)
            for b in pools:
                if b.bet_type == market_type or b.market == market_type:
                    filtered.append(v)
                    break
                if market_type == "Player props" and b.market.startswith("Player "):
                    filtered.append(v)
                    break
        out = filtered
    return out


def render_match_header(view: MatchView) -> None:
    c1, c2, c3, c4 = st.columns([3, 1, 3, 2])
    center_score = view.live_score_line if view.inplay and view.live_score_line else view.pred_score
    with c1:
        st.markdown(f'<p class="hdr">{view.home}</p>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<p class="pill">{center_score}</p>', unsafe_allow_html=True)
        if (
            not view.inplay
            and view.xg_whole
            and view.xg_whole != view.pred_score
            and not view.finished
        ):
            st.caption(f"xG→{view.xg_whole}")
    with c3:
        st.markdown(f'<p class="hdr" style="text-align:right">{view.away}</p>', unsafe_allow_html=True)
    with c4:
        meta = f"{view.status} · G{view.group}"
        st.markdown(f'<p class="sub">{meta}</p>', unsafe_allow_html=True)
        st.caption(view.model_rec)


def _render_xg_banner(view: MatchView) -> None:
    """Headline: xG, model score, and 1X2 pick."""
    if view.xg_home <= 0 and view.xg_away <= 0 and not view.pred_score:
        return
    total = view.xg_total if view.xg_total > 0 else view.xg_home + view.xg_away
    pred_score = view.pred_score or "—"
    exact_suffix = f" ({100 * view.pred_score_prob:.0f}%)" if view.pred_score_prob > 0 else ""
    pick_name = view.pick_label or _outcome_label(view)
    pick_line = pick_name
    if view.outcome_prob > 0:
        pick_line = f"{pick_name} ({100 * view.outcome_prob:.0f}%)"

    with st.container(border=True):
        top_l, top_r = st.columns(2)
        with top_l:
            st.caption(f"{view.home} vs {view.away}")
            st.markdown(
                f"**Expected goals** · {view.xg_home:.1f} – {view.xg_away:.1f} · "
                f"total **{total:.1f}**"
            )
        with top_r:
            st.caption("Model headline")
            st.markdown(f"**Score {pred_score}**{exact_suffix} · **1X2** {pick_line}")

    if view.xg_note:
        st.caption(view.xg_note)
    elif view.modal_label and view.pick_label and view.modal_label != view.pick_label:
        st.caption(
            f"xG {view.xg_home:.1f}–{view.xg_away:.1f} (whole-goal ≈ {view.xg_whole}) · "
            f"tight match → score pick {view.pred_score} ({view.pick_label} {100 * view.outcome_prob:.0f}%)."
        )


def _render_match_forecast(view: MatchView) -> None:
    """Home vs away forecast table (xG, shots, corners, cards)."""
    if not view.side_stats_rows:
        return
    st.markdown("**Match forecast**")
    df = pd.DataFrame(view.side_stats_rows)
    try:
        num_cols = [c for c in df.columns if c not in ("Metric", "Stat")]
        styler = (
            df.style
            .format(precision=2)
            .background_gradient(subset=num_cols, cmap="Blues")
        )
        st.dataframe(styler, hide_index=True, use_container_width=True)
    except Exception:
        st.dataframe(df, hide_index=True, use_container_width=True)


def _render_outcome_digest(view: MatchView) -> None:
    _render_xg_banner(view)
    if len(view.outcomes) < 3:
        return
    h, d, a = view.outcomes[0], view.outcomes[1], view.outcomes[2]
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric(view.home, _pct(h.model_pct))
    with c2:
        st.metric("Draw", _pct(d.model_pct))
    with c3:
        st.metric(view.away, _pct(a.model_pct))


def _render_event_timeline(view: MatchView) -> None:
    tl = view.event_timeline
    if not tl:
        return

    goals_only = bool(tl.get("goals_only"))
    title = "**Predicted goal timeline**" if goals_only else "**Predicted timeline**"
    st.markdown(title)

    if goals_only and not tl.get("events"):
        st.caption("0' 0-0 — model expects a low-scoring draw or shutout in this sample.")
        et = tl.get("expected_totals") or {}
        if et.get("goals") is not None:
            st.caption(f"Expected goals: {et.get('goals')}")
        st.caption(tl.get("note", ""))
        return

    if not tl.get("events"):
        return

    st.caption(tl.get("timeline_text", ""))

    fmt_note = tl.get("note", "")
    if fmt_note:
        st.caption(fmt_note)

    meetings = tl.get("strategy_meetings") or []
    if meetings:
        st.markdown("**Coach strategy windows (WC 2026)**")
        st.dataframe(
            pd.DataFrame([
                {
                    "Min": m.get("minute_display", m.get("minute")),
                    "Type": m.get("kind", "").title(),
                    "Purpose": m.get("label", ""),
                    "Duration": f"{m.get('duration_min', '—')} min",
                }
                for m in meetings
            ]),
            hide_index=True,
            use_container_width=True,
        )

    et = tl.get("expected_totals") or {}
    if goals_only:
        if et.get("goals") is not None:
            st.caption(f"Expected goals: {et.get('goals')}")
    elif et:
        st.caption(
            f"Expected totals — goals {et.get('goals', '—')}, "
            f"corners {et.get('corners', '—')}, "
            f"yellows {et.get('yellow_cards', '—')}, "
            f"reds {et.get('red_cards', '—')}"
        )

    icon = {"goal": "⚽", "corner": "🚩", "yellow": "🟨", "red": "🟥", "break": "☕"}
    rows = []
    for br in tl.get("scheduled_breaks") or []:
        rows.append({
            "_sort": int(br.get("minute") or 0),
            "Min": br.get("minute_display") or f"{br.get('minute')}'",
            "": icon.get("break", "•"),
            "Event": br.get("event", "Hydration break"),
            "Team": "—",
        })
    for ev in tl["events"]:
        rows.append({
            "_sort": int(ev.get("minute") or 0),
            "Min": ev.get("minute_display") or f"{ev['minute']}'",
            "": icon.get(ev.get("type", ""), "•"),
            "Event": ev.get("event", ""),
            "Team": ev.get("team", ""),
        })
    rows.sort(key=lambda r: r["_sort"])
    st.dataframe(
        pd.DataFrame([{k: v for k, v in r.items() if k != "_sort"} for r in rows]),
        hide_index=True,
        use_container_width=True,
    )


def _unified_picks_table(view: MatchView) -> pd.DataFrame:
    """Match-market best picks (excludes player props)."""
    core, stats = _match_market_picks(view)
    match_picks, _ = _picks_for_display(core)
    match_picks = match_picks + stats
    return _bets_table(match_picks, include_market=True)


def _render_best_picks_section(view: MatchView) -> None:
    floor = _gui_display_min_prob()
    core_pool, stat_picks = _match_market_picks(view)
    match_picks, match_thresh = _picks_for_display(core_pool)
    match_picks = match_picks + stat_picks
    match_picks.sort(key=lambda b: (-b.model_pct, b.bet_type or b.market or ""))

    player_pool = list(view.player_prop_bets) or [b for b in view.best_bets if _is_player_bet(b)]
    player_picks, player_thresh = _picks_for_display(player_pool)

    if match_picks:
        st.markdown("**Best picks — match markets**")
        if stat_picks:
            st.caption(
                f"Stat props use the highest-probability line per market · "
                f"core picks target ≥ {_pct(floor)}"
                + (f" (showing ≥ {_pct(match_thresh)})" if match_thresh < floor and core_pool else "")
            )
        elif match_thresh < floor:
            st.caption(f"No picks ≥ {_pct(floor)} — showing ≥ {_pct(match_thresh)}")
        else:
            st.caption(f"Showing model picks ≥ {_pct(match_thresh)}")
        st.dataframe(_bets_table(match_picks, include_market=True), hide_index=True, use_container_width=True)
    elif view.bets_note:
        st.caption(view.bets_note)

    if player_picks:
        st.markdown("**Player props**")
        if player_thresh < floor:
            st.caption(f"No player props ≥ {_pct(floor)} — showing ≥ {_pct(player_thresh)}")
        st.dataframe(_player_props_table(player_picks), hide_index=True, use_container_width=True)


def _render_team_intel_section(view: MatchView) -> None:
    """Elo/squad/coach plus rest, travel, and altitude factor notes."""
    schedule_names = {"rest", "travel", "altitude"}
    schedule_rows = [
        fb for fb in (view.factor_breakdown or [])
        if fb.get("name") in schedule_names
    ]
    if not view.team_intel and not schedule_rows and not view.injury_note:
        return
    with st.expander("Team intel & schedule", expanded=False):
        if view.team_intel:
            st.dataframe(pd.DataFrame(view.team_intel), hide_index=True, use_container_width=True)
        if schedule_rows:
            st.markdown("**Rest · travel · altitude**")
            st.dataframe(
                pd.DataFrame([
                    {
                        "Factor": str(fb.get("name", "")).title(),
                        "Effect (home / away)": (
                            f"{fb.get('home_mult', 1):.3f} / {fb.get('away_mult', 1):.3f}"
                        ),
                        "Detail": fb.get("detail", ""),
                    }
                    for fb in schedule_rows
                ]),
                hide_index=True,
                use_container_width=True,
            )
        if view.injury_note:
            st.caption(f"**Injuries:** {view.injury_note}")


def render_match_detail(view: MatchView, *, compact_markets: bool = True) -> None:
    view = resolve_match_detail_view(view)
    if view.inplay:
        ip = view.inplay
        score_line = ip.get("score_line") or ip.get("score", "")
        st.warning(
            f"**LIVE {score_line} · {ip.get('minute')}'** — "
            f"{view.home} {_pct(ip.get('p_home_win', 0))} · "
            f"Draw {_pct(ip.get('p_draw', 0))} · "
            f"{view.away} {_pct(ip.get('p_away_win', 0))}"
        )

    if view.outcomes or view.xg_home or view.xg_away or view.pred_score:
        _render_outcome_digest(view)

    _render_match_forecast(view)
    _render_best_picks_section(view)
    _render_team_intel_section(view)

    with st.expander("Timeline", expanded=False):
        _render_event_timeline(view)

    if compact_markets and (view.outcomes or view.totals_rows):
        with st.expander("All model markets", expanded=False):
            if view.outcomes:
                st.markdown("**1X2**")
                st.dataframe(_model_table(view.outcomes), hide_index=True, use_container_width=True)
            if view.totals_rows:
                st.markdown("**Totals**")
                st.dataframe(
                    _model_table(view.totals_rows, ("Line", "Model", "Fair")),
                    hide_index=True, use_container_width=True,
                )
            if view.btts_rows:
                st.markdown("**Both teams score**")
                st.dataframe(
                    _model_table(view.btts_rows, ("Pick", "Model", "Fair")),
                    hide_index=True, use_container_width=True,
                )

    if view.actual_score and view.finished:
        st.success(f"Final: {view.actual_score}")


def render_picks_board(views: list[MatchView], title: str = "Model picks") -> None:
    floor = _gui_display_min_prob()
    rows = []
    player_rows = []
    match_thresh_used = floor
    player_thresh_used = floor
    for v in views:
        detail = resolve_match_detail_view(v)
        core_pool, stat_picks = _match_market_picks(detail)
        match_batch, mt = _picks_for_display(core_pool)
        match_batch = match_batch + stat_picks
        match_thresh_used = min(match_thresh_used, mt) if match_batch else match_thresh_used
        for b in match_batch:
            rows.append({
                "Match": f"{detail.home} vs {detail.away}",
                "Market": b.bet_type or b.market or "—",
                "Bet": b.bet,
                "Model": _pct(b.model_pct),
                "Fair": f"{b.fair_odds:.2f}",
                "Win @ fair": f"{100 * win_return_at_fair(b.model_pct):.0f}%",
                "Tier": b.confidence_tier or "—",
            })
        player_pool = list(detail.player_prop_bets) or [
            x for x in detail.best_bets if _is_player_bet(x)
        ]
        prop_batch, pt = _picks_for_display(player_pool)
        player_thresh_used = min(player_thresh_used, pt) if prop_batch else player_thresh_used
        for b in prop_batch:
            from models.betting_analysis import parse_player_prop_selection, player_prop_stat_label
            player, line, hint = parse_player_prop_selection(getattr(b, "selection", b.bet))
            stat = player_prop_stat_label(getattr(b, "market", "")) or getattr(b, "bet_type", "")
            line_text = line or "—"
            if hint and line_text != "—":
                line_text = f"{line_text} ({hint})"
            player_rows.append({
                "Match": f"{detail.home} vs {detail.away}",
                "Player": player,
                "Stat": stat,
                "Line": line_text,
                "Model": _pct(b.model_pct),
                "Fair": f"{b.fair_odds:.2f}",
            })
    if not rows and not player_rows:
        st.warning("No picks meet the confidence floor.")
        return
    st.markdown(f"**{title}**")
    if rows:
        cap = f"Match markets · picks ≥ {_pct(floor)}"
        if match_thresh_used < floor:
            cap = f"Match markets · no picks ≥ {_pct(floor)} — showing ≥ {_pct(match_thresh_used)}"
        st.caption(cap)
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    if player_rows:
        st.markdown("**Player props**")
        if player_thresh_used < floor:
            st.caption(f"No player props ≥ {_pct(floor)} — showing ≥ {_pct(player_thresh_used)}")
        st.dataframe(pd.DataFrame(player_rows), hide_index=True, use_container_width=True)


def sidebar_filters(views: list[MatchView] | None = None) -> dict:
    with st.sidebar:
        st.markdown("### Filters")
        all_dates = st.checkbox("All dates", value=True, key="filter_all_dates")
        selected_date = st.date_input(
            "Date",
            value=st.session_state.get("fixture_date", date.today()),
            disabled=all_dates,
        )
        if not all_dates:
            st.session_state["fixture_date"] = selected_date
        filter_date = None if all_dates else selected_date

        groups = ["All"]
        if views:
            groups += sorted({v.group for v in views if v.group and v.group != "?"})
        group = st.selectbox("Group", groups, index=0)
        team_query = st.text_input("Team search", placeholder="e.g. Brazil")
        market_types = [
            "All", "Match result", "Total goals", "Team goals", "Both teams score",
            "Double chance", "Correct score",
            "Corners", "Shots", "SOT", "Cards", "Tackles", "Saves",
            "Player props",
        ]
        market_type = st.selectbox("Market", market_types)
        st.divider()
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Reload fixtures", type="secondary", use_container_width=True):
                ensure_gui_predictions(force_reload=True)
                st.rerun()
        with col_b:
            if st.button("Recalibrate (~30s)", type="secondary", use_container_width=True):
                ensure_gui_predictions(force_recalibrate=True)
                st.rerun()
        st.caption("Reload = re-predict today/tomorrow (~2 min). Recalibrate = refit model on all finished games.")
        cal_info = st.session_state.get("gui_cal_info") or {}
        if cal_info.get("refit"):
            st.caption(f"Calibrated: {cal_info.get('trained', cal_info.get('n_games', '—'))} games")
        elif cal_info.get("n_games"):
            st.caption(f"Calibration current ({cal_info.get('n_games')} finished)")
        st.caption("Finished games use exact calibrated scores.")
        win = st.session_state.get("gui_window_label", "today + tomorrow")
        st.caption(f"Loaded window: {win}")
        st.divider()
        st.caption("Fair odds = 1 / model win %.")
    return {
        "filter_date": filter_date,
        "group": group,
        "team_query": team_query,
        "market_type": market_type,
    }


def _outcome_label(view: MatchView) -> str:
    """1X2 column — matches score pick, not raw modal probability."""
    if view.pick_label:
        return view.pick_label
    if len(view.outcomes) < 3:
        return "—"
    probs = {
        view.home: view.outcomes[0].model_pct,
        "Draw": view.outcomes[1].model_pct,
        view.away: view.outcomes[2].model_pct,
    }
    return max(probs, key=probs.get)


def page_today_tomorrow(filters: dict) -> None:
    label = st.session_state.get("gui_window_label", "today & tomorrow")
    st.subheader("Today & tomorrow")
    st.caption(f"Window: {label} · finished = exact calibrated scores · upcoming = forward model")

    views = st.session_state.get("window_views") or st.session_state.get("all_views", [])
    if not views:
        st.warning("No fixtures loaded yet.")
        return

    views = _filter_views(
        views,
        group=filters["group"],
        team_query=filters["team_query"],
        market_type=filters["market_type"],
        filter_date=filters.get("filter_date"),
    )
    if not views:
        st.warning("No fixtures match your filters.")
        return

    rows = []
    for v in views:
        rows.append({
            "Date": v.match_date.isoformat() if v.match_date else "",
            "Match": f"{v.home} vs {v.away}",
            "Grp": v.group,
            "Status": "FT" if v.finished else "Upcoming",
            "Score": v.pred_score,
            "xG": f"{v.xg_home:.1f}-{v.xg_away:.1f}" if v.xg_home or v.xg_away else "—",
            "1X2": _outcome_label(v),
            "1X2 %": f"{100 * v.outcome_prob:.0f}%" if v.outcome_prob else "—",
            "Actual": v.actual_score or "—",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    pick = st.selectbox(
        "Expand match",
        options=range(len(views)),
        format_func=lambda i: f"{views[i].home} vs {views[i].away}",
    )
    render_match_detail(views[pick])


def page_results(filters: dict) -> None:
    st.subheader("Results check — finished WC games")
    st.caption("Finished games in the today/tomorrow window — calibrated exact scores.")

    views = st.session_state.get("result_views", [])
    if not views:
        st.info("No finished games in the dataset yet.")
        return

    views = _filter_views(
        views,
        group=filters["group"],
        team_query=filters["team_query"],
        market_type=filters["market_type"],
        filter_date=filters.get("filter_date"),
    )
    if not views:
        st.warning("No finished games match your filters.")
        return

    outcome_hits = score_hits = 0
    for v in views:
        if not v.finished or not v.actual_score or "-" not in v.actual_score:
            continue
        try:
            hg, ag = [int(x) for x in v.actual_score.split("-", 1)]
        except ValueError:
            continue
        pick = _outcome_label(v)
        if hg > ag:
            actual_pick = v.home
        elif hg < ag:
            actual_pick = v.away
        else:
            actual_pick = "Draw"
        if pick == actual_pick:
            outcome_hits += 1
        if v.pred_score == v.actual_score:
            score_hits += 1
    total = len(views)

    c1, c2, c3 = st.columns(3)
    c1.metric("Games", total)
    c2.metric("1X2 accuracy", f"{outcome_hits}/{total}", f"{100 * outcome_hits / total:.0f}%" if total else "—")
    c3.metric("Exact score", f"{score_hits}/{total}", f"{100 * score_hits / total:.0f}%" if total else "—")

    rows = []
    for v in views:
        actual = v.actual_score or "—"
        pick = _outcome_label(v)
        actual_pick = "—"
        if v.finished and v.actual_score and "-" in v.actual_score:
            parts = v.actual_score.split("-", 1)
            try:
                hg, ag = int(parts[0]), int(parts[1])
                if hg > ag:
                    actual_pick = v.home
                elif hg < ag:
                    actual_pick = v.away
                else:
                    actual_pick = "Draw"
            except ValueError:
                pass
        outcome_ok = pick == actual_pick if actual_pick != "—" else False
        score_ok = actual == v.pred_score
        rows.append({
            "Date": v.match_date.isoformat() if v.match_date else "",
            "Match": f"{v.home} vs {v.away}",
            "Actual": actual,
            "Model score": v.pred_score,
            "1X2 pick": pick,
            "1X2": "✓" if outcome_ok else "✗",
            "Score": "✓" if score_ok else "✗",
        })

    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    pick_idx = st.selectbox(
        "Expand match",
        options=range(len(views)),
        format_func=lambda i: f"{views[i].home} vs {views[i].away}",
    )
    render_match_detail(views[pick_idx])


def page_upcoming(filters: dict) -> None:
    use_all = filters.get("filter_date") is None
    st.subheader("Upcoming fixtures")
    if use_all:
        st.caption("Forward model on matches not yet finished.")
    else:
        st.caption(f"Fixtures on {filters['filter_date'].isoformat()}.")

    views = [v for v in st.session_state.get("upcoming_views", []) if not v.finished]
    if not views and filters.get("filter_date"):
        views = _filter_views(
            st.session_state.get("all_views", []),
            group=filters["group"],
            team_query=filters["team_query"],
            market_type=filters["market_type"],
            filter_date=filters.get("filter_date"),
        )
        views = [v for v in views if not v.finished]
    if not views:
        st.info("No upcoming fixtures match your filters.")
        return

    views = _filter_views(
        views,
        group=filters["group"],
        team_query=filters["team_query"],
        market_type=filters["market_type"],
        filter_date=filters.get("filter_date"),
    )
    if not views:
        st.warning("No fixtures match your filters.")
        return

    summary = pd.DataFrame(
        [
            {
                "Date": v.match_date.isoformat() if v.match_date else "",
                "Match": f"{v.home} vs {v.away}",
                "Grp": v.group,
                "Score": v.pred_score,
                "xG": f"{v.xg_home:.1f}-{v.xg_away:.1f}" if v.xg_home or v.xg_away else "—",
                "1X2": _outcome_label(v),
                "Top pick": v.top_pick.bet if v.top_pick else "—",
                "Conf": _pct(v.top_pick.model_pct) if v.top_pick else "—",
            }
            for v in views
        ]
    )
    st.dataframe(summary, hide_index=True, use_container_width=True)

    pick = st.selectbox(
        "Expand match",
        options=range(len(views)),
        format_func=lambda i: f"{views[i].home} vs {views[i].away}",
    )
    render_match_detail(views[pick])


def page_best_picks(filters: dict) -> None:
    use_all = filters.get("filter_date") is None
    st.subheader("Best picks — model confidence")
    if use_all:
        st.caption("Upcoming fixtures with high-confidence model picks.")
    else:
        st.caption(f"Fixtures on {filters['filter_date'].isoformat()} · fair odds = 1/P.")

    views = [
        v for v in st.session_state.get("pick_views", [])
        if (use_all or v.match_date == filters.get("filter_date"))
        and (
            _picks_for_display([b for b in v.best_bets if not _is_player_bet(b)])[0]
            or _picks_for_display(
                list(v.player_prop_bets) or [b for b in v.best_bets if _is_player_bet(b)]
            )[0]
        )
    ]
    views = _filter_views(
        views,
        group=filters["group"],
        team_query=filters["team_query"],
        market_type=filters["market_type"],
        filter_date=filters.get("filter_date"),
    )
    views.sort(key=lambda v: -(v.top_pick.model_pct if v.top_pick else 0))

    if not views:
        st.warning("No high-confidence picks match your filters.")
        return

    render_picks_board(views)

    with st.expander("Match cards", expanded=False):
        for v in views[:12]:
            with st.container(border=True):
                render_match_header(v)
                if v.top_pick:
                    b = v.top_pick
                    st.caption(
                        f"Top: {b.bet} · {_pct(b.model_pct)} · fair {b.fair_odds:.2f} · "
                        f"win return {100 * win_return_at_fair(b.model_pct):.0f}%"
                    )
                with st.expander("Details", expanded=False):
                    render_match_detail(v)


def page_single() -> None:
    teams = list_teams()
    st.subheader("Single match")
    c1, c2, c3 = st.columns([2, 1, 2])
    with c1:
        home = st.selectbox(
            "Home", teams,
            index=teams.index("Brazil") if "Brazil" in teams else 0,
            key="home",
        )
    with c2:
        st.markdown("<div style='text-align:center;padding-top:1.8rem;font-weight:700'>vs</div>", unsafe_allow_html=True)
    with c3:
        away = st.selectbox(
            "Away", teams,
            index=teams.index("Morocco") if "Morocco" in teams else 1,
            key="away",
        )

    cache_key = f"{home}|{away}"
    if st.button("Predict", type="primary"):
        with st.spinner("Running model…"):
            try:
                st.session_state["single_view"] = predict_match(home, away)
                st.session_state["single_key"] = cache_key
            except Exception as e:
                st.error(str(e))

    if st.session_state.get("single_key") == cache_key and "single_view" in st.session_state:
        view = st.session_state["single_view"]
        render_match_header(view)
        render_match_detail(view)


def main() -> None:
    st.title("FIFA World Cup 2026")
    st.caption(
        f"Auto-calibrated · loads today & tomorrow · layout {GUI_LAYOUT_VERSION}"
    )

    if st.session_state.get("gui_layout_key") != GUI_LAYOUT_VERSION:
        from gui.services import clear_gui_view_cache
        clear_gui_view_cache()
        st.session_state["gui_layout_key"] = GUI_LAYOUT_VERSION

    _bootstrap_runtime()
    cal = ensure_gui_predictions()
    if st.session_state.get("window_views") and not cal.get("refit"):
        n = len(st.session_state["window_views"])
        win = st.session_state.get("gui_window_label", "")
        st.caption(f"Loaded {n} match(es) · {win} · cached for this session (use sidebar to reload)")

    if not (st.session_state.get("window_views") or st.session_state.get("all_views")):
        st.warning(
            "No fixtures loaded for today/tomorrow. "
            "Try **Single match** or check the date window in the sidebar."
        )
        page = "Single match"
    else:
        page = st.radio(
            "Navigate",
            ["Today & tomorrow", "Results check", "Upcoming", "Best picks", "Single match"],
            horizontal=True,
            label_visibility="collapsed",
        )

    cached_views = st.session_state.get("window_views") or st.session_state.get("all_views") or (
        st.session_state.get("pick_views")
        or st.session_state.get("upcoming_views")
        or st.session_state.get("result_views")
    )
    filters = sidebar_filters(cached_views)

    if page == "Today & tomorrow":
        page_today_tomorrow(filters)
    elif page == "Results check":
        page_results(filters)
    elif page == "Upcoming":
        page_upcoming(filters)
    elif page == "Best picks":
        page_best_picks(filters)
    else:
        page_single()


if __name__ == "__main__":
    main()
