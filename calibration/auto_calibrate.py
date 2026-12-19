"""Auto-refit WC calibration when new finished games appear."""

from __future__ import annotations

import logging
from typing import Any, Dict

from utils import get_config

logger = logging.getLogger(__name__)


def _enabled() -> bool:
    return bool(get_config("runtime.auto_calibrate", True))


def maybe_auto_calibrate(*, force: bool = False) -> Dict[str, Any]:
    """Refit on finished WC games if cache missing or stale (new results)."""
    from calibration.wc_goals import CALIBRATION_PATH, fit_from_finished_games, load_calibration
    from ingestion.worldcup import WorldCupFetcher

    if not _enabled() and not force:
        return {"refit": False, "skipped": "disabled"}

    wc = WorldCupFetcher()
    wc.invalidate_cache()
    finished = wc.all_fixtures(finished_only=True) or []
    n_finished = len(finished)

    if n_finished == 0 and not CALIBRATION_PATH.exists():
        return {"refit": False, "n_games": 0, "message": "no finished games"}

    refit = force or not CALIBRATION_PATH.exists()
    if not refit:
        try:
            cached = load_calibration()
            refit = n_finished > int(cached.get("n_training_games", 0))
        except Exception:
            refit = True

    if not refit:
        return {
            "refit": False,
            "n_games": n_finished,
            "message": "calibration current",
        }

    logger.info("Auto-calibrating on %d finished WC games", n_finished)
    params = fit_from_finished_games()

    import main as main_mod

    main_mod._predictor = None

    try:
        from calibration.wc_stat_cal import wc_stat_calibration

        wc_stat_calibration.cache_clear()
    except Exception:
        pass

    return {
        "refit": True,
        "n_games": n_finished,
        "trained": int(params.get("n_training_games", n_finished)),
        "message": f"calibrated on {params.get('n_training_games', n_finished)} games",
    }
