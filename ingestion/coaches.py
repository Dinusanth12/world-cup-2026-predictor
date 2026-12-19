"""National-team coach quality signal (manual roster + intl record since appointed)."""

from __future__ import annotations

import json
import logging
import unicodedata
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Optional

from utils import get_config

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).parent.parent
_COACHES_PATH = _PROJECT_ROOT / "data" / "coaches_wc2026.json"
_COACHES: Optional[Dict[str, Dict[str, Any]]] = None

_ALIASES = {
    "usa": "united states",
    "us": "united states",
    "korea republic": "south korea",
    "cote d'ivoire": "ivory coast",
}


def _norm(name: str) -> str:
    n = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode("ascii")
    n = n.lower().strip().replace("&", "and")
    return _ALIASES.get(n, n)


def _cfg(key: str, default: Any) -> Any:
    return get_config(f"factors.coach.{key}", default)


def _load() -> Dict[str, Dict[str, Any]]:
    global _COACHES
    if _COACHES is not None:
        return _COACHES
    try:
        with open(_COACHES_PATH, encoding="utf-8") as f:
            raw = json.load(f)
        _COACHES = raw.get("teams") or {}
    except (OSError, json.JSONDecodeError) as e:
        logger.debug("Coach roster unavailable: %s", e)
        _COACHES = {}
    return _COACHES


def _resolve_team_key(team: str) -> Optional[str]:
    target = _norm(team)
    for k in _load():
        if _norm(k) == target:
            return k
    return None


def _intl_record_since(team: str, since: date, before: date, hist) -> Optional[Dict[str, float]]:
    if hist is None:
        return None
    try:
        rows = hist.recent_matches(team, before_date=before, max_matches=80)
    except Exception:
        return None
    wins = draws = played = 0
    for m in rows:
        d = datetime.strptime(m["date"], "%Y-%m-%d").date()
        if d < since:
            break
        played += 1
        gf, ga = int(m["gf"]), int(m["ga"])
        if gf > ga:
            wins += 1
        elif gf == ga:
            draws += 1
    if played < 3:
        return None
    ppg = (wins * 3 + draws) / played / 3.0
    return {"played": played, "ppg_norm": ppg, "win_rate": wins / played}


def coach_profile(team: str, match_date: Optional[date] = None, hist=None) -> Optional[Dict[str, Any]]:
    if not bool(_cfg("enabled", True)):
        return None
    key = _resolve_team_key(team)
    if key is None:
        return None
    info = _load().get(key)
    if not info:
        return None

    appointed = None
    if info.get("appointed"):
        try:
            appointed = datetime.strptime(info["appointed"], "%Y-%m-%d").date()
        except ValueError:
            appointed = None

    tenure_months = 0.0
    if appointed and match_date:
        tenure_months = max(0.0, (match_date - appointed).days / 30.44)

    intl = None
    if appointed and match_date and hist is not None:
        intl = _intl_record_since(team, appointed, match_date, hist)

    career_wr = float(info.get("career_win_rate", 0.45))
    intl_wr = float(intl["win_rate"]) if intl else career_wr
    wc_exp = min(1.0, float(info.get("wc_tournaments", 0)) / 2.0)
    tenure_norm = min(1.0, tenure_months / 24.0)

    w_intl = float(_cfg("intl_weight", 0.45))
    w_career = float(_cfg("career_weight", 0.25))
    w_tenure = float(_cfg("tenure_weight", 0.15))
    w_wc = float(_cfg("wc_exp_weight", 0.15))

    score = (
        w_intl * intl_wr
        + w_career * career_wr
        + w_tenure * tenure_norm
        + w_wc * wc_exp
    )

    return {
        "coach": info.get("coach", "?"),
        "score": score,
        "intl_win_rate": intl_wr,
        "tenure_months": round(tenure_months, 1),
        "wc_tournaments": int(info.get("wc_tournaments", 0)),
        "detail": (
            f"{info.get('coach', '?')}: "
            f"intl {intl_wr:.0%}"
            + (f" ({intl['played']}g)" if intl else "")
            + f", tenure {tenure_months:.0f}mo, WC×{int(info.get('wc_tournaments', 0))}"
        ),
    }
