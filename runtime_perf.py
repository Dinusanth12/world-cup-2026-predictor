"""Runtime performance helpers — cache warming and fast-predict mode."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict

from utils import get_config

logger = logging.getLogger(__name__)

_WARMED = False


def is_fast_predict() -> bool:
    """Fast path: skip slow network layers; core 1X2/xG unchanged."""
    if os.environ.get("FIFA_FAST", "").strip() in ("1", "true", "yes"):
        return True
    return bool(get_config("runtime.fast_predict", False))


def is_gui_mode() -> bool:
    """True when running inside the Streamlit dashboard."""
    if os.environ.get("FIFA_GUI", "").strip() in ("1", "true", "yes"):
        return True
    return bool(get_config("runtime.gui_mode", False))


def fast_cfg(key: str, default: Any) -> Any:
    return get_config(f"runtime.fast.{key}", default)


def should_include_player_props() -> bool:
    """Include player props when enabled; GUI respects include_player_props even in batch."""
    if not bool(get_config("betting.player_props.enabled", True)):
        return False
    if is_gui_mode() and bool(get_config("runtime.gui.include_player_props", True)):
        return True
    if os.environ.get("FIFA_GUI_BATCH", "").strip() in ("1", "true", "yes"):
        return False
    if is_fast_predict() and bool(fast_cfg("skip_player_props", True)):
        return False
    return True


def warm_runtime_caches(*, force: bool = False) -> Dict[str, Any]:
    """Preload heavy once-per-process data (history, Elo, squad table)."""
    global _WARMED
    if _WARMED and not force:
        return {"skipped": "already_warm"}

    out: Dict[str, Any] = {}
    try:
        from ingestion.history import HistoricalResultsFetcher

        hist = HistoricalResultsFetcher()
        rows = hist._load_rows() if hasattr(hist, "_load_rows") else []
        out["history_rows"] = len(rows)
    except Exception as e:
        logger.debug("History warm failed: %s", e)
        out["history_error"] = str(e)

    try:
        from ingestion.elo import EloRatingFetcher

        EloRatingFetcher()._load_world_rankings()
        out["elo"] = "ok"
    except Exception as e:
        logger.debug("Elo warm failed: %s", e)
        out["elo_error"] = str(e)

    try:
        from ingestion.squad_value import build_value_elo_table

        table = build_value_elo_table()
        out["squad_teams"] = len((table or {}).get("teams") or {})
    except Exception as e:
        logger.debug("Squad table warm failed: %s", e)
        out["squad_error"] = str(e)

    try:
        from ingestion.worldcup import WorldCupFetcher

        wc = WorldCupFetcher()
        out["wc_fixtures"] = len(wc.all_fixtures(finished_only=False) or [])
    except Exception as e:
        logger.debug("WC warm failed: %s", e)

    _WARMED = True
    out["warmed"] = True
    return out
