"""Historical international match results (free, no API key).

Source: martj42/international_results — every men's senior international from
1872 onward, maintained on GitHub and mirrored from the well-known Kaggle
dataset.

    https://github.com/martj42/international_results
    raw CSV: .../master/results.csv

Columns: date, home_team, away_team, home_score, away_score, tournament,
city, country, neutral.

This is the source for two predictive factors that the WC-2026-only feed
(worldcup26.ir) cannot provide on its own:

  * head-to-head history between any two national teams, and
  * recent form over each team's last N internationals (not just WC games).

Future / unplayed rows have ``NA`` scores and are filtered out.  All queries
accept a ``before_date`` cutoff so the backtest stays strictly no-lookahead.
"""

from __future__ import annotations

import csv
import io
import logging
import time
import unicodedata
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from utils import get_config

logger = logging.getLogger(__name__)

RESULTS_URL = (
    "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
)
CACHE_PATH = Path(__file__).parent.parent / "cache" / "intl_results.csv"

# In-memory parsed cache (shared across instances within a process).
_ROWS_CACHE: Optional[List[Dict[str, Any]]] = None
_ROWS_CACHE_AT: float = 0.0
_MEM_TTL_SECONDS = 6 * 3600

# Map worldcup26.ir / common names onto the dataset's spelling.  Names are
# compared after ASCII-folding + lower-casing, so only genuine spelling
# differences need an entry here.
HISTORY_ALIASES = {
    "democratic republic of the congo": "dr congo",
    "congo dr": "dr congo",
    "korea republic": "south korea",
    "czechia": "czech republic",
    "turkiye": "turkey",
    "usa": "united states",
    "us": "united states",
    "holland": "netherlands",
    "curacao": "curacao",
    "curaçao": "curacao",
    "republic of ireland": "ireland",
    "northern ireland": "northern ireland",
    "bosnia and herzegovina": "bosnia-herzegovina",
    "bosnia-herzegovina": "bosnia-herzegovina",
}


def _fold(name: str) -> str:
    n = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode("ascii")
    n = n.lower().strip()
    return HISTORY_ALIASES.get(n, n)


def _parse_iso(d: str) -> Optional[date]:
    try:
        return datetime.strptime(d.strip(), "%Y-%m-%d").date()
    except (ValueError, AttributeError):
        return None


def _to_int(value: str) -> Optional[int]:
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


class HistoricalResultsFetcher:
    """All-time international results, used for H2H and long-form recent form."""

    def __init__(self):
        self.url = get_config("apis.intl_results.base_url", RESULTS_URL)
        self.timeout = get_config("apis.intl_results.timeout", 30)
        self.disk_ttl_hours = get_config("cache.ttl_hours.history", 24 * 7)

    # -- loading ------------------------------------------------------------
    def _download(self) -> str:
        headers = {"User-Agent": "fifa-prediction/1.0"}
        r = requests.get(self.url, headers=headers, timeout=self.timeout)
        r.raise_for_status()
        return r.text

    def _read_disk_cache(self) -> Optional[str]:
        if not CACHE_PATH.exists():
            return None
        age_hours = (time.time() - CACHE_PATH.stat().st_mtime) / 3600.0
        if age_hours > self.disk_ttl_hours:
            return None
        try:
            return CACHE_PATH.read_text(encoding="utf-8")
        except OSError:
            return None

    def _write_disk_cache(self, text: str) -> None:
        try:
            CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            CACHE_PATH.write_text(text, encoding="utf-8")
        except OSError as e:
            logger.debug("Could not write history cache: %s", e)

    def _load_rows(self) -> List[Dict[str, Any]]:
        global _ROWS_CACHE, _ROWS_CACHE_AT
        now = time.time()
        if _ROWS_CACHE is not None and (now - _ROWS_CACHE_AT) < _MEM_TTL_SECONDS:
            return _ROWS_CACHE

        text = self._read_disk_cache()
        if text is None:
            try:
                text = self._download()
                self._write_disk_cache(text)
            except Exception as e:  # network failure -> degrade gracefully
                logger.warning("Historical results unavailable (%s); H2H/form disabled", e)
                stale = CACHE_PATH.read_text(encoding="utf-8") if CACHE_PATH.exists() else None
                if stale is None:
                    _ROWS_CACHE = []
                    _ROWS_CACHE_AT = now
                    return _ROWS_CACHE
                text = stale

        rows: List[Dict[str, Any]] = []
        for r in csv.DictReader(io.StringIO(text)):
            d = _parse_iso(r.get("date", ""))
            hs = _to_int(r.get("home_score", ""))
            as_ = _to_int(r.get("away_score", ""))
            if d is None or hs is None or as_ is None:
                continue  # skip future / unplayed fixtures
            rows.append({
                "date": d,
                "home": r.get("home_team", ""),
                "away": r.get("away_team", ""),
                "home_fold": _fold(r.get("home_team", "")),
                "away_fold": _fold(r.get("away_team", "")),
                "home_score": hs,
                "away_score": as_,
                "tournament": r.get("tournament", ""),
                "neutral": str(r.get("neutral", "")).strip().upper() == "TRUE",
            })
        rows.sort(key=lambda x: x["date"])
        _ROWS_CACHE = rows
        _ROWS_CACHE_AT = now
        logger.info("Loaded %d historical international results", len(rows))
        return rows

    # -- queries ------------------------------------------------------------
    def head_to_head(
        self,
        team_a: str,
        team_b: str,
        before_date: Optional[date] = None,
        max_matches: int = 12,
    ) -> List[Dict[str, Any]]:
        """Meetings between two teams, oriented from ``team_a``'s perspective.

        Returns most-recent-first, capped at ``max_matches``.  Each entry has
        ``gf``/``ga`` from ``team_a``'s viewpoint plus the raw fields.
        """
        a, b = _fold(team_a), _fold(team_b)
        out: List[Dict[str, Any]] = []
        for row in reversed(self._load_rows()):
            if before_date and row["date"] >= before_date:
                continue
            h, aw = row["home_fold"], row["away_fold"]
            if {h, aw} != {a, b}:
                continue
            a_is_home = h == a
            gf = row["home_score"] if a_is_home else row["away_score"]
            ga = row["away_score"] if a_is_home else row["home_score"]
            out.append({
                "date": row["date"].isoformat(),
                "a_is_home": a_is_home,
                "gf": gf,
                "ga": ga,
                "tournament": row["tournament"],
            })
            if len(out) >= max_matches:
                break
        return out

    def recent_matches(
        self,
        team: str,
        before_date: Optional[date] = None,
        max_matches: int = 12,
    ) -> List[Dict[str, Any]]:
        """A team's most recent completed internationals (most-recent-first)."""
        t = _fold(team)
        out: List[Dict[str, Any]] = []
        for row in reversed(self._load_rows()):
            if before_date and row["date"] >= before_date:
                continue
            h, aw = row["home_fold"], row["away_fold"]
            if t not in (h, aw):
                continue
            is_home = h == t
            gf = row["home_score"] if is_home else row["away_score"]
            ga = row["away_score"] if is_home else row["home_score"]
            result = "W" if gf > ga else ("L" if gf < ga else "D")
            out.append({
                "date": row["date"].isoformat(),
                "opponent": row["away"] if is_home else row["home"],
                "is_home": is_home,
                "gf": gf,
                "ga": ga,
                "result": result,
                "tournament": row["tournament"],
            })
            if len(out) >= max_matches:
                break
        return out

    def unbeaten_streak(
        self,
        team: str,
        before_date: Optional[date] = None,
        max_scan: int = 80,
    ) -> int:
        """Consecutive internationals without a loss (W or D), most-recent-first."""
        streak = 0
        for m in self.recent_matches(team, before_date=before_date, max_matches=max_scan):
            if m["result"] in ("W", "D"):
                streak += 1
            else:
                break
        return streak

    def team_match_count(self, team: str, before_date: Optional[date] = None) -> int:
        """Total completed internationals for a team (for coverage checks)."""
        t = _fold(team)
        n = 0
        for row in self._load_rows():
            if before_date and row["date"] >= before_date:
                continue
            if t in (row["home_fold"], row["away_fold"]):
                n += 1
        return n
