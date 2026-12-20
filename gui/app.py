"""Streamlit dashboard: World Cup 2026 model forecasts (Dixon-Coles + Elo)."""

from __future__ import annotations

import os
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# GUI defaults to fast predict (same result chances and xG; skips slow API layers).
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
    div[data-testid="stMetric"] { background: rgba(148, 163, 184, 0.12); border-radius: 8px; padding: 0.4rem 0.6rem; }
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


def _chance_table(rows, cols=("Outcome", "Chance")) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=list(cols))
    return pd.DataFrame([
        {cols[0]: r.label if hasattr(r, "label") else r.score, cols[1]: _pct(r.model_pct)}
        for r in rows
    ])


def _filter_views(
    views: list[MatchView],
    *,
    group: str | None,
    team_query: str,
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
        meta = f"{view.status} · Group {view.group}"
        st.markdown(f'<p class="sub">{meta}</p>', unsafe_allow_html=True)
        st.caption(view.model_rec)


def _render_xg_banner(view: MatchView) -> None:
    """Headline: xG, model score, and result pick."""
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
            st.markdown(f"**Score {pred_score}**{exact_suffix} · **Result** {pick_line}")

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


def _render_scores_and_goals(view: MatchView) -> None:
    """Most likely scorelines next to the goal questions fans ask."""
    if not view.likely_scores and not view.goals_rows:
        return
    left, right = st.columns(2)
    with left:
        st.markdown("**Most likely scores**")
        st.dataframe(_chance_table(view.likely_scores, ("Score", "Chance")), hide_index=True, use_container_width=True)
    with right:
        st.markdown("**Goals**")
        st.dataframe(_chance_table(view.goals_rows, ("Question", "Chance")), hide_index=True, use_container_width=True)
    if view.profile_notes:
        st.caption(" · ".join(view.profile_notes))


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


def render_match_detail(view: MatchView) -> None:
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

    _render_scores_and_goals(view)
    _render_match_forecast(view)
    _render_team_intel_section(view)

    with st.expander("Timeline", expanded=False):
        _render_event_timeline(view)

    if view.actual_score and view.finished:
        st.success(f"Final: {view.actual_score}")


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
        st.caption("Finished games show the pre-match forecast next to the real score.")
        win = st.session_state.get("gui_window_label", "today + tomorrow")
        st.caption(f"Loaded window: {win}")
        st.divider()
        st.caption("Every chance on this page is read off the model's score grid.")
    return {
        "filter_date": filter_date,
        "group": group,
        "team_query": team_query,
    }


def _outcome_label(view: MatchView) -> str:
    """Result column: follows the score pick, not the raw most likely outcome."""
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
    st.caption(f"Window: {label} · pre-match forecasts, with real scores once a game is played")

    views = st.session_state.get("window_views") or st.session_state.get("all_views", [])
    if not views:
        st.warning("No fixtures loaded yet.")
        return

    views = _filter_views(
        views,
        group=filters["group"],
        team_query=filters["team_query"],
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
            "Pick": _outcome_label(v),
            "Chance": f"{100 * v.outcome_prob:.0f}%" if v.outcome_prob else "—",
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
    st.caption("Finished games in the window, marked against the pre-match forecast.")

    views = st.session_state.get("result_views", [])
    if not views:
        st.info("No finished games in the dataset yet.")
        return

    views = _filter_views(
        views,
        group=filters["group"],
        team_query=filters["team_query"],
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
    c2.metric("Result accuracy", f"{outcome_hits}/{total}", f"{100 * outcome_hits / total:.0f}%" if total else "—")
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
            "Result pick": pick,
            "Result": "✓" if outcome_ok else "✗",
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
                "Pick": _outcome_label(v),
                "Chance": _pct(v.outcome_prob) if v.outcome_prob else "—",
                "3+ goals": _pct(v.goals_rows[0].model_pct) if v.goals_rows else "—",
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
            ["Today & tomorrow", "Results check", "Upcoming", "Single match"],
            horizontal=True,
            label_visibility="collapsed",
        )

    cached_views = st.session_state.get("window_views") or st.session_state.get("all_views") or (
        st.session_state.get("upcoming_views")
        or st.session_state.get("result_views")
    )
    filters = sidebar_filters(cached_views)

    if page == "Today & tomorrow":
        page_today_tomorrow(filters)
    elif page == "Results check":
        page_results(filters)
    elif page == "Upcoming":
        page_upcoming(filters)
    else:
        page_single()


if __name__ == "__main__":
    main()
