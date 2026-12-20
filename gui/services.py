"""Data loading for the GUI — wraps predict + match views (model-only)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

from ingestion.worldcup import WorldCupFetcher
from main import predict
from models.match_view import MatchView, build_match_view

# Bump when prediction/score logic or GUI layout contract changes.
PRED_CACHE_VERSION = "v25"
GUI_LAYOUT_VERSION = "forecast-v2"


def list_teams() -> List[str]:
    return WorldCupFetcher().list_teams()


def _outcome_from_score(home_goals: int, away_goals: int) -> str:
    if home_goals > away_goals:
        return "home"
    if home_goals < away_goals:
        return "away"
    return "draw"


def _predicted_outcome(view: MatchView) -> str:
    """Outcome key from score pick (home / draw / away)."""
    if view.pick_outcome:
        return view.pick_outcome
    if len(view.outcomes) < 3:
        return "draw"
    probs = {
        "home": view.outcomes[0].model_pct,
        "draw": view.outcomes[1].model_pct,
        "away": view.outcomes[2].model_pct,
    }
    return max(probs, key=probs.get)


def _use_profiles_for(wc_ctx: dict, *, forward: bool) -> bool | None:
    """Pre-match model everywhere, so a finished game shows what was forecast beforehand.

    Per-match profiles are fitted to the real result; they are only used when forward=False
    (a deliberate replay), never as the default view.
    """
    if forward:
        return False
    if wc_ctx.get("finished"):
        return True
    return None


def _fixtures_for_dates(wc: WorldCupFetcher, dates: set[date]) -> List[dict]:
    out: List[dict] = []
    for fx in wc.all_fixtures(finished_only=False) or []:
        home = fx.get("home_team_name_en", "")
        away = fx.get("away_team_name_en", "")
        ctx = wc.fixture_context(home, away)
        md = ctx.get("match_date")
        if isinstance(md, date) and md in dates:
            out.append(fx)
    return out


def load_window_fixture_views(
    *,
    forward_upcoming: bool = True,
    anchor: Optional[date] = None,
    days: int = 2,
) -> List[MatchView]:
    """Predict fixtures on anchor date and the next ``days - 1`` days (default: today + tomorrow)."""
    wc = WorldCupFetcher()
    start = anchor or date.today()
    span = max(1, int(days))
    target_dates = {start + timedelta(days=i) for i in range(span)}

    fixtures = _fixtures_for_dates(wc, target_dates)
    views: List[MatchView] = []
    for fx in fixtures:
        home = fx["home_team_name_en"]
        away = fx["away_team_name_en"]
        wc_ctx = wc.fixture_context(home, away)
        use_prof = _use_profiles_for(wc_ctx, forward=forward_upcoming)
        view = _predict_view(home, away, wc_ctx, use_prof=use_prof)
        if view is not None:
            views.append(view)
    views.sort(key=lambda v: (v.match_date or date.min, v.home, v.away))
    return views


def load_all_fixture_views(*, forward_upcoming: bool = True) -> List[MatchView]:
    """Full tournament load (CLI/backtest only — not used by default GUI)."""
    wc = WorldCupFetcher()
    fixtures = wc.all_fixtures(finished_only=False) or []
    views: List[MatchView] = []
    for fx in fixtures:
        home = fx["home_team_name_en"]
        away = fx["away_team_name_en"]
        wc_ctx = wc.fixture_context(home, away)
        use_prof = _use_profiles_for(wc_ctx, forward=forward_upcoming)
        view = _predict_view(home, away, wc_ctx, use_prof=use_prof)
        if view is not None:
            views.append(view)
    views.sort(key=lambda v: (v.match_date or date.min, v.home, v.away))
    return views


def _parse_window_key(window_key: str) -> Tuple[date, int]:
    parts = window_key.split("+")
    anchor = date.fromisoformat(parts[0])
    days = int(parts[1]) if len(parts) > 1 else 2
    return anchor, max(1, days)


def _load_window_views_impl(days: int, anchor: date) -> Tuple[List[MatchView], str]:
    """Predict fixtures for a date window (no Streamlit — safe for cache_data)."""
    import os

    wc = WorldCupFetcher()
    target_dates = {anchor + timedelta(days=i) for i in range(max(1, days))}
    fixtures = _fixtures_for_dates(wc, target_dates)
    views: List[MatchView] = []
    os.environ["FIFA_GUI_BATCH"] = "1"
    try:
        for fx in fixtures:
            home = fx["home_team_name_en"]
            away = fx["away_team_name_en"]
            wc_ctx = wc.fixture_context(home, away)
            use_prof = _use_profiles_for(wc_ctx, forward=True)
            view = _predict_view(home, away, wc_ctx, use_prof=use_prof, light=True)
            if view is not None:
                views.append(view)
    finally:
        os.environ.pop("FIFA_GUI_BATCH", None)
    views.sort(key=lambda v: (v.match_date or date.min, v.home, v.away))
    end = anchor + timedelta(days=max(1, days) - 1)
    label = f"{anchor.isoformat()} – {end.isoformat()}"
    return views, label


try:
    import streamlit as _st

    @_st.cache_data(show_spinner="Loading today & tomorrow (once per session)…", ttl=3600)
    def _cached_window_views(cache_ver: str, window_key: str) -> Tuple[List[MatchView], str]:
        anchor, days = _parse_window_key(window_key)
        return _load_window_views_impl(days, anchor)
except ImportError:
    def _cached_window_views(cache_ver: str, window_key: str) -> Tuple[List[MatchView], str]:
        anchor, days = _parse_window_key(window_key)
        return _load_window_views_impl(days, anchor)


def _apply_views_to_session(views: List[MatchView], cal: Dict[str, Any], window_key: str, label: str) -> None:
    import streamlit as st

    st.session_state["window_views"] = views
    st.session_state["all_views"] = views
    st.session_state["result_views"] = [v for v in views if v.finished]
    st.session_state["upcoming_views"] = [v for v in views if not v.finished]
    st.session_state["gui_cal_n"] = int(cal.get("n_games") or cal.get("trained") or 0)
    st.session_state["gui_window_key"] = window_key
    st.session_state["gui_loaded_key"] = f"{PRED_CACHE_VERSION}|{window_key}"
    st.session_state["gui_cal_info"] = cal
    st.session_state["gui_window_label"] = label
    st.session_state["pred_cache_ver"] = PRED_CACHE_VERSION


def clear_gui_view_cache() -> None:
    """Drop Streamlit + session prediction caches (reload fixtures)."""
    clear_prediction_cache()
    try:
        import streamlit as st

        st.cache_data.clear()
        for key in (
            "window_views", "all_views", "result_views", "upcoming_views",
            "gui_loaded_key", "gui_window_key", "gui_cal_n",
        ):
            st.session_state.pop(key, None)
    except Exception:
        pass


def ensure_gui_predictions(*, force_recalibrate: bool = False, force_reload: bool = False) -> Dict[str, Any]:
    """Load cached calibration + today/tomorrow fixtures (once per session)."""
    try:
        import streamlit as st
    except Exception:
        return {"error": "no streamlit"}

    from utils import get_config

    def _cal_status(*, refit: bool = False) -> Dict[str, Any]:
        if refit:
            from calibration.auto_calibrate import maybe_auto_calibrate
            return maybe_auto_calibrate(force=True)
        if bool(get_config("runtime.gui.auto_calibrate_on_start", False)):
            from calibration.auto_calibrate import maybe_auto_calibrate
            return maybe_auto_calibrate(force=False)
        from calibration.wc_goals import CALIBRATION_PATH, load_calibration
        if not CALIBRATION_PATH.exists():
            from calibration.auto_calibrate import maybe_auto_calibrate
            return maybe_auto_calibrate(force=True)
        try:
            cached = load_calibration()
            n = int(cached.get("n_training_games", 0))
        except Exception:
            from calibration.auto_calibrate import maybe_auto_calibrate
            return maybe_auto_calibrate(force=True)
        return {"refit": False, "n_games": n, "message": "using cached calibration"}

    days = max(1, int(get_config("runtime.gui_load_days", 2)))
    today = date.today()
    window_key = f"{today.isoformat()}+{days}"
    loaded_key = f"{PRED_CACHE_VERSION}|{window_key}"

    if force_recalibrate:
        clear_gui_view_cache()
        with st.status("Recalibrating model (~30s)…", expanded=True) as status:
            status.write("Refitting on finished WC games…")
            cal = _cal_status(refit=True)
            status.write("Reloading fixture predictions…")
            views, label = _cached_window_views(PRED_CACHE_VERSION, window_key)
            _apply_views_to_session(views, cal, window_key, label)
            status.update(label=f"Ready — {len(views)} match(es)", state="complete")
        return cal

    if force_reload:
        clear_gui_view_cache()

    if (
        not force_reload
        and st.session_state.get("gui_loaded_key") == loaded_key
        and st.session_state.get("window_views")
    ):
        return st.session_state.get("gui_cal_info") or _cal_status()

    cal = _cal_status()
    views, label = _cached_window_views(PRED_CACHE_VERSION, window_key)
    _apply_views_to_session(views, cal, window_key, label)
    return cal


def st_session_cache() -> dict:
    try:
        import streamlit as st

        if "prediction_cache" not in st.session_state:
            st.session_state["prediction_cache"] = {}
        return st.session_state["prediction_cache"]
    except Exception:
        return {}


def clear_prediction_cache() -> None:
    cache = st_session_cache()
    cache.clear()
    try:
        import streamlit as st

        st.session_state.pop("injury_refresh_done", None)
    except Exception:
        pass


def refresh_injuries_for_fixtures(fixtures, *, force: bool = False) -> Dict[str, Any]:
    """Optional injury refresh — skipped in GUI fast mode and once per session."""
    try:
        from runtime_perf import is_fast_predict, fast_cfg

        if is_fast_predict() and bool(fast_cfg("skip_injury_refresh", True)):
            return {"refreshed": [], "skipped": "gui_fast"}
    except Exception:
        pass

    try:
        import streamlit as st

        if not force and st.session_state.get("injury_refresh_done"):
            return {"refreshed": [], "skipped": "session"}
    except Exception:
        pass

    teams = _teams_from_fixtures(fixtures)
    if not teams:
        return {"refreshed": [], "skipped": "no_teams"}
    try:
        try:
            from ingestion.injury_refresh import ensure_injuries_fresh
        except ImportError:
            from ingestion.squad_news import ensure_injuries_fresh

        info = ensure_injuries_fresh(teams, force=force)
    except Exception as exc:
        logger = __import__("logging").getLogger(__name__)
        logger.warning("Injury refresh failed: %s", exc)
        return {"refreshed": [], "error": str(exc)}
    if info.get("refreshed"):
        clear_prediction_cache()
    try:
        import streamlit as st

        st.session_state["injury_refresh"] = info
        st.session_state["injury_refresh_done"] = True
    except Exception:
        pass
    return info


def _teams_from_fixtures(fixtures) -> List[str]:
    teams: List[str] = []
    seen = set()
    for fx in fixtures:
        for key in ("home_team_name_en", "away_team_name_en"):
            name = fx.get(key)
            if name and name not in seen:
                seen.add(name)
                teams.append(name)
    return teams


def _predict_view(
    home: str,
    away: str,
    wc_ctx: dict,
    *,
    use_prof: bool | None,
    light: bool = False,
) -> MatchView | None:
    md = wc_ctx.get("match_date")
    cache = st_session_cache()
    key = f"pred|{PRED_CACHE_VERSION}|{home}|{away}|{use_prof}|{md}|{'L' if light else 'F'}"
    if key in cache:
        return cache[key]
    result = predict(home, away, match_date=md, use_profiles=use_prof)
    if result.get("status") != "success":
        return None
    view = build_match_view(home, away, result["prediction"], wc_ctx, include_timeline=not light)
    cache[key] = view
    return view


def resolve_match_detail_view(view: MatchView) -> MatchView:
    """Re-predict with the full event timeline when the batch view is light."""
    if view.event_timeline is not None:
        return view
    try:
        return predict_match(view.home, view.away, forward=True)
    except Exception:
        return view


def predict_match(home: str, away: str, *, forward: bool = True) -> MatchView:
    """Single match — full detail including timeline."""
    wc = WorldCupFetcher()
    wc_ctx = wc.fixture_context(home, away)
    use_prof = _use_profiles_for(wc_ctx, forward=forward)
    view = _predict_view(home, away, wc_ctx, use_prof=use_prof, light=False)
    if view is None:
        raise RuntimeError("Prediction failed")
    return view


def load_upcoming_fixtures(forward: bool = True) -> List[MatchView]:
    """Next / upcoming WC fixtures with forward model predictions."""
    cache = st_session_cache()
    cache_key = f"upcoming|v2|{forward}"
    if cache_key in cache:
        return cache[cache_key]

    wc = WorldCupFetcher()
    fixtures = wc.upcoming_fixtures()
    refresh_injuries_for_fixtures(fixtures, force=False)

    views: List[MatchView] = []
    for fx in fixtures:
        home = fx["home_team_name_en"]
        away = fx["away_team_name_en"]
        wc_ctx = wc.fixture_context(home, away)
        view = _predict_view(home, away, wc_ctx, use_prof=_use_profiles_for(wc_ctx, forward=forward))
        if view is not None:
            views.append(view)

    cache[cache_key] = views
    return views
