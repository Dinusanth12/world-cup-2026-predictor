"""Market-implied 1X2 probabilities from The Odds API (optional anchor layer).

The Odds API (https://the-odds-api.com) provides bookmaker 1X2 (h2h) prices.
Free tier: a key by email signup, 500 credits/month; one /odds call returns all
upcoming games for the sport (= 1 credit), so caching keeps us well within free
limits. Market 1X2 is empirically the single strongest match predictor, so we
blend it as a probability-level prior:

    p_final = (1 - k) * p_model + k * p_market

This layer is FULLY OPTIONAL: with no API key (or no odds for a fixture), it
returns None and the predictor falls back to the pure model (k -> 0). The key is
read from the environment / .env (ODDS_API_KEY by default); see README.

De-vigging: the bookmaker overround is removed by normalizing the inverse-odds
to sum to 1, averaged across all available bookmakers.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from scipy.stats import poisson

from utils import get_config

logger = logging.getLogger(__name__)

_CACHE_DIR = Path(__file__).parent.parent / "cache"
_DISK_CACHE = _CACHE_DIR / "odds_wc.json"
_CACHE: Optional[List[Dict[str, Any]]] = None
_CACHE_AT: float = 0.0
_NO_KEY_LOGGED = False


def _cfg(key: str, default: Any) -> Any:
    return get_config(f"odds.{key}", default)


def _norm(name: str) -> str:
    n = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    n = n.lower().strip()
    aliases = {
        "usa": "united states",
        "us": "united states",
        "korea republic": "south korea",
        "republic of korea": "south korea",
        "czechia": "czech republic",
        "bosnia and herzegovina": "bosnia herzegovina",
        "bosnia & herzegovina": "bosnia herzegovina",
        "ivory coast": "cote divoire",
        "cote d'ivoire": "cote divoire",
        "democratic republic of the congo": "dr congo",
        "congo dr": "dr congo",
        "congo-kinshasa": "dr congo",
        "curaao": "curacao",
        "netherlands antilles": "curacao",
    }
    return aliases.get(n, n)


def _tokens(name: str) -> set:
    return {t for t in _norm(name).replace("&", " ").replace("-", " ").split() if t}


def _teams_match(our_home: str, our_away: str, ev_home: str, ev_away: str) -> bool:
    """Match fixture to odds event (handles aliases and minor naming differences)."""
    h, a = _norm(our_home), _norm(our_away)
    eh, ea = _norm(ev_home), _norm(ev_away)
    if (h, a) == (eh, ea) or (h, a) == (ea, eh):
        return True
    ht, at, eht, eat = _tokens(our_home), _tokens(our_away), _tokens(ev_home), _tokens(ev_away)
    if ht and at and ht == eht and at == eat:
        return True
    if ht and at and ht == eat and at == eht:
        return True
    # Substring fallback for long names (e.g. dr congo).
    def _loose(x: str, y: str) -> bool:
        return x in y or y in x or bool(_tokens(x) & _tokens(y))

    return _loose(h, eh) and _loose(a, ea) or _loose(h, ea) and _loose(a, eh)


def _find_event(events: List[Dict[str, Any]], home: str, away: str) -> Optional[Dict[str, Any]]:
    for event in events:
        if _teams_match(home, away, event.get("home_team", ""), event.get("away_team", "")):
            return event
    return None


def get_api_key() -> Optional[str]:
    env_var = _cfg("api_key_env", "ODDS_API_KEY")
    key = os.getenv(env_var)
    if key:
        key = key.strip()
    return key or None


def has_odds_data() -> bool:
    """True if market lines can be loaded (API key or disk cache)."""
    if not bool(_cfg("enabled", True)):
        return False
    if get_api_key():
        return True
    return _read_disk_cache(_cache_ttl_s(), allow_stale=True) is not None


def is_enabled() -> bool:
    return bool(_cfg("enabled", True)) and has_odds_data()


def _cache_ttl_s() -> float:
    ttl_h = float(_cfg("cache_ttl_hours", get_config("cache.ttl_hours.odds", 24)))
    return max(ttl_h, float(_cfg("min_fetch_hours", 24))) * 3600.0


def _read_disk_cache(ttl_s: float, *, allow_stale: bool = False) -> Optional[List[Dict[str, Any]]]:
    if not _DISK_CACHE.exists():
        return None
    age_s = time.time() - _DISK_CACHE.stat().st_mtime
    max_age = ttl_s * 7 if allow_stale else ttl_s
    if age_s > max_age:
        return None
    try:
        with open(_DISK_CACHE, encoding="utf-8") as f:
            payload = json.load(f)
        events = payload.get("events")
        if isinstance(events, list):
            return events
    except (OSError, json.JSONDecodeError) as e:
        logger.debug("Odds disk cache read failed: %s", e)
    return None


def _write_disk_cache(events: List[Dict[str, Any]]) -> None:
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(_DISK_CACHE, "w", encoding="utf-8") as f:
            json.dump({"fetched_at": time.time(), "events": events}, f)
    except OSError as e:
        logger.debug("Odds disk cache write failed: %s", e)


def _fetch_markets() -> str:
    """Markets sent to The Odds API — BTTS is derived locally, not requested."""
    raw = str(_cfg("totals_markets", "h2h,totals"))
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    allowed = {"h2h", "totals", "spreads", "outrights"}
    valid = [p for p in parts if p in allowed]
    return ",".join(valid) if valid else "h2h,totals"


def _fetch_all_odds() -> List[Dict[str, Any]]:
    """All upcoming WC games with bookmaker h2h prices (cached, 1 credit/call)."""
    global _CACHE, _CACHE_AT, _NO_KEY_LOGGED
    ttl_s = _cache_ttl_s()
    if _CACHE is not None and (time.time() - _CACHE_AT) < ttl_s:
        return _CACHE

    disk = _read_disk_cache(ttl_s)
    if disk is not None:
        _CACHE, _CACHE_AT = disk, time.time()
        logger.debug("Using disk-cached odds for %d fixtures (no API credit spent)", len(disk))
        return _CACHE

    key = get_api_key()
    if not key:
        stale = _read_disk_cache(ttl_s, allow_stale=True)
        if stale:
            _CACHE, _CACHE_AT = stale, time.time()
            if not _NO_KEY_LOGGED:
                logger.info("Using cached odds for %d fixtures (no API key)", len(stale))
                _NO_KEY_LOGGED = True
            return stale
        if not _NO_KEY_LOGGED:
            logger.info(
                "Odds unavailable: no API key and no cache (set %s in .env)",
                _cfg("api_key_env", "ODDS_API_KEY"),
            )
            _NO_KEY_LOGGED = True
        return []

    base = _cfg("base_url", "https://api.the-odds-api.com/v4").rstrip("/")
    sport = _cfg("sport_key", "soccer_fifa_world_cup")
    regions = _cfg("regions", "eu,uk")
    timeout = int(_cfg("timeout", 15))
    url = f"{base}/sports/{sport}/odds"
    params = {
        "apiKey": key, "regions": regions,
        "markets": _fetch_markets(),
        "oddsFormat": "decimal", "dateFormat": "iso",
    }
    try:
        resp = requests.get(url, params=params, timeout=timeout)
        if resp.status_code != 200:
            logger.warning("Odds API %s: %s", resp.status_code, resp.text[:200])
            stale = _read_disk_cache(ttl_s, allow_stale=True)
            if stale:
                logger.info("Using stale odds cache after API error (%d fixtures)", len(stale))
                _CACHE, _CACHE_AT = stale, time.time()
                return _CACHE
            _CACHE, _CACHE_AT = [], time.time()
            return []
        data = resp.json()
        events = data if isinstance(data, list) else []
        _CACHE, _CACHE_AT = events, time.time()
        _write_disk_cache(events)
        remaining = resp.headers.get("x-requests-remaining")
        used = resp.headers.get("x-requests-used")
        if remaining is not None:
            logger.info(
                "Fetched odds for %d fixtures (1 credit). Quota used=%s remaining=%s",
                len(events), used, remaining,
            )
        else:
            logger.info("Fetched odds for %d fixtures from The Odds API (1 credit)", len(events))
        return _CACHE
    except Exception as e:
        logger.warning("Odds API request failed: %s", e)
        stale = _read_disk_cache(ttl_s, allow_stale=True)
        if stale:
            _CACHE, _CACHE_AT = stale, time.time()
            return stale
        _CACHE, _CACHE_AT = [], time.time()
        return []


def _h2h_rows(event: Dict[str, Any], home: str, away: str) -> List[Dict[str, Any]]:
    """Per-bookmaker de-vigged 1X2 rows oriented to our home/away."""
    if not _teams_match(home, away, event.get("home_team", ""), event.get("away_team", "")):
        return []
    swap = _norm(home) != _norm(event.get("home_team", ""))
    rows: List[Dict[str, Any]] = []
    for bk in event.get("bookmakers", []):
        bk_key = bk.get("key") or bk.get("title") or "?"
        for market in bk.get("markets", []):
            if market.get("key") != "h2h":
                continue
            o_home = o_away = o_draw = None
            for oc in market.get("outcomes", []):
                name = _norm(oc.get("name", ""))
                price = oc.get("price")
                if price is None or price <= 1.0:
                    continue
                oc_home = _norm(event.get("home_team", ""))
                oc_away = _norm(event.get("away_team", ""))
                if name == "draw":
                    o_draw = float(price)
                elif name == oc_home:
                    o_home = float(price)
                elif name == oc_away:
                    o_away = float(price)
            if not (o_home and o_away and o_draw):
                continue
            ih, idr, ia = 1.0 / o_home, 1.0 / o_draw, 1.0 / o_away
            tot = ih + idr + ia
            if tot <= 0:
                continue
            if swap:
                rows.append({
                    "bookmaker": bk_key,
                    "decimal_home": o_away,
                    "decimal_draw": o_draw,
                    "decimal_away": o_home,
                    "p_home": ia / tot,
                    "p_draw": idr / tot,
                    "p_away": ih / tot,
                })
            else:
                rows.append({
                    "bookmaker": bk_key,
                    "decimal_home": o_home,
                    "decimal_draw": o_draw,
                    "decimal_away": o_away,
                    "p_home": ih / tot,
                    "p_draw": idr / tot,
                    "p_away": ia / tot,
                })
    return rows


def _totals_rows(event: Dict[str, Any], home: str, away: str, prefer_line: float = 2.5) -> List[Dict[str, Any]]:
    if not _teams_match(home, away, event.get("home_team", ""), event.get("away_team", "")):
        return []
    rows: List[Dict[str, Any]] = []
    for bk in event.get("bookmakers", []):
        bk_key = bk.get("key") or bk.get("title") or "?"
        for market in bk.get("markets", []):
            if market.get("key") != "totals":
                continue
            by_point: Dict[float, Dict[str, float]] = {}
            for oc in market.get("outcomes", []):
                point = oc.get("point")
                name = str(oc.get("name", "")).lower()
                price = oc.get("price")
                if point is None or price is None or price <= 1.0:
                    continue
                by_point.setdefault(float(point), {})[name] = float(price)
            line = prefer_line if prefer_line in by_point else (next(iter(by_point)) if by_point else None)
            if line is None:
                continue
            sides = by_point.get(float(line), {})
            over_p = sides.get("over")
            under_p = sides.get("under")
            if not (over_p and under_p):
                continue
            inv = 1.0 / over_p + 1.0 / under_p
            if inv <= 0:
                continue
            rows.append({
                "bookmaker": bk_key,
                "line": float(line),
                "decimal_over": over_p,
                "decimal_under": under_p,
                "p_over": (1.0 / over_p) / inv,
            })
    return rows


def _aggregate_h2h(rows: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not rows:
        return None
    n = len(rows)
    out = {
        "decimal_home": sum(r["decimal_home"] for r in rows) / n,
        "decimal_draw": sum(r["decimal_draw"] for r in rows) / n,
        "decimal_away": sum(r["decimal_away"] for r in rows) / n,
        "p_home": sum(r["p_home"] for r in rows) / n,
        "p_draw": sum(r["p_draw"] for r in rows) / n,
        "p_away": sum(r["p_away"] for r in rows) / n,
        "n_bookmakers_h2h": n,
    }
    for key in ("home", "draw", "away"):
        best_row = max(rows, key=lambda r: r[f"decimal_{key}"])
        out[f"best_decimal_{key}"] = best_row[f"decimal_{key}"]
        out[f"best_book_{key}"] = best_row["bookmaker"]
    return out


def _btts_rows(event: Dict[str, Any], home: str, away: str) -> List[Dict[str, Any]]:
    """Per-bookmaker BTTS prices when the API provides a btts market."""
    if not _teams_match(home, away, event.get("home_team", ""), event.get("away_team", "")):
        return []
    rows: List[Dict[str, Any]] = []
    for bk in event.get("bookmakers", []):
        bk_key = bk.get("key") or bk.get("title") or "?"
        for market in bk.get("markets", []):
            if market.get("key") != "btts":
                continue
            yes_p = no_p = None
            for oc in market.get("outcomes", []):
                name = str(oc.get("name", "")).lower()
                price = oc.get("price")
                if price is None or price <= 1.0:
                    continue
                if name in ("yes", "y"):
                    yes_p = float(price)
                elif name in ("no", "n"):
                    no_p = float(price)
            if not (yes_p and no_p):
                continue
            inv = 1.0 / yes_p + 1.0 / no_p
            if inv <= 0:
                continue
            rows.append({
                "bookmaker": bk_key,
                "decimal_btts_yes": yes_p,
                "decimal_btts_no": no_p,
                "p_btts": (1.0 / yes_p) / inv,
            })
    return rows


def _derive_btts_from_h2h_totals(h2h_row: Dict[str, Any], totals_row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Estimate BTTS yes/no from the same book's de-vigged 1X2 + O/U lines."""
    p_over = totals_row.get("p_over")
    line = totals_row.get("line")
    if p_over is None or line is None:
        return None
    lam_tot = _implied_lambda_from_over(float(p_over), float(line))
    p_h = float(h2h_row.get("p_home", 0) or 0)
    p_a = float(h2h_row.get("p_away", 0) or 0)
    denom = p_h + p_a
    share_h = p_h / denom if denom > 0 else 0.5
    lam_h = max(lam_tot * share_h, 0.05)
    lam_a = max(lam_tot * (1.0 - share_h), 0.05)
    p_h0 = float(poisson.pmf(0, lam_h))
    p_a0 = float(poisson.pmf(0, lam_a))
    p_btts = 1.0 - p_h0 - p_a0 + p_h0 * p_a0
    p_btts = float(np.clip(p_btts, 0.02, 0.98))
    dec_yes = 1.0 / p_btts
    dec_no = 1.0 / (1.0 - p_btts)
    return {
        "bookmaker": h2h_row["bookmaker"],
        "decimal_btts_yes": dec_yes,
        "decimal_btts_no": dec_no,
        "p_btts": p_btts,
        "derived": True,
    }


def _double_chance_from_h2h_row(row: Dict[str, Any]) -> Dict[str, float]:
    """Double-chance probs and fair decimals from one book's de-vigged 1X2."""
    p_h = float(row["p_home"])
    p_d = float(row["p_draw"])
    p_a = float(row["p_away"])
    combos = {
        "1x": p_h + p_d,
        "x2": p_d + p_a,
        "12": p_h + p_a,
    }
    out: Dict[str, float] = {}
    for key, prob in combos.items():
        prob = float(np.clip(prob, 0.02, 0.98))
        out[f"p_{key}"] = prob
        out[f"decimal_{key}"] = 1.0 / prob
    return out


def _aggregate_btts(rows: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not rows:
        return None
    n = len(rows)
    out = {
        "p_btts": sum(r["p_btts"] for r in rows) / n,
        "decimal_btts_yes": sum(r["decimal_btts_yes"] for r in rows) / n,
        "decimal_btts_no": sum(r["decimal_btts_no"] for r in rows) / n,
        "n_bookmakers_btts": n,
        "btts_derived": any(r.get("derived") for r in rows),
    }
    best_yes = max(rows, key=lambda r: r["decimal_btts_yes"])
    best_no = max(rows, key=lambda r: r["decimal_btts_no"])
    out["best_decimal_btts_yes"] = best_yes["decimal_btts_yes"]
    out["best_decimal_btts_no"] = best_no["decimal_btts_no"]
    out["best_book_btts_yes"] = best_yes["bookmaker"]
    out["best_book_btts_no"] = best_no["bookmaker"]
    return out


def _aggregate_double_chance(rows: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not rows:
        return None
    n = len(rows)
    out: Dict[str, Any] = {"n_bookmakers_dc": n}
    for key in ("1x", "x2", "12"):
        out[f"p_{key}"] = sum(r[f"p_{key}"] for r in rows) / n
        out[f"decimal_{key}"] = sum(r[f"decimal_{key}"] for r in rows) / n
        best = max(rows, key=lambda r: r[f"decimal_{key}"])
        out[f"best_decimal_{key}"] = best[f"decimal_{key}"]
        out[f"best_book_{key}"] = best["bookmaker"]
    return out


def _aggregate_totals(rows: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not rows:
        return None
    line = rows[0]["line"]
    p_over = sum(r["p_over"] for r in rows) / len(rows)
    lam_vals = [_implied_lambda_from_over(r["p_over"], line=r["line"]) for r in rows]
    out = {
        "line": line,
        "p_over": p_over,
        "p_under": 1.0 - p_over,
        "implied_lambda": sum(lam_vals) / len(lam_vals),
        "decimal_over": sum(r["decimal_over"] for r in rows) / len(rows),
        "decimal_under": sum(r["decimal_under"] for r in rows) / len(rows),
        "n_bookmakers_totals": len(rows),
    }
    best_over = max(rows, key=lambda r: r["decimal_over"])
    best_under = max(rows, key=lambda r: r["decimal_under"])
    out["best_decimal_over"] = best_over["decimal_over"]
    out["best_decimal_under"] = best_under["decimal_under"]
    out["best_book_over"] = best_over["bookmaker"]
    out["best_book_under"] = best_under["bookmaker"]
    return out


def bookmaker_snapshot(home: str, away: str) -> Optional[Dict[str, Any]]:
    """Per-bookmaker 1X2 and totals lines for side-by-side comparison."""
    if not bool(_cfg("enabled", True)):
        return None
    event = _find_event(_fetch_all_odds(), home, away)
    if not event:
        return None
    h2h = sorted(_h2h_rows(event, home, away), key=lambda r: r["bookmaker"])
    totals = sorted(_totals_rows(event, home, away), key=lambda r: r["bookmaker"])
    btts = sorted(_btts_rows(event, home, away), key=lambda r: r["bookmaker"])
    if not btts and bool(get_config("betting.derive_btts_from_totals", True)):
        totals_by_book = {r["bookmaker"]: r for r in totals}
        derived: List[Dict[str, Any]] = []
        for row in h2h:
            tot = totals_by_book.get(row["bookmaker"])
            if tot:
                est = _derive_btts_from_h2h_totals(row, tot)
                if est:
                    derived.append(est)
        btts = sorted(derived, key=lambda r: r["bookmaker"])
    double_chance: List[Dict[str, Any]] = []
    for row in h2h:
        dc = _double_chance_from_h2h_row(row)
        double_chance.append({"bookmaker": row["bookmaker"], **dc})
    double_chance = sorted(double_chance, key=lambda r: r["bookmaker"])
    agg = _aggregate_h2h(h2h) or {}
    return {
        "home_team": home,
        "away_team": away,
        "event_home": event.get("home_team"),
        "event_away": event.get("away_team"),
        "n_bookmakers_h2h": len(h2h),
        "n_bookmakers_totals": len(totals),
        "n_bookmakers_btts": len(btts),
        "h2h": h2h,
        "totals": totals,
        "btts": btts,
        "double_chance": double_chance,
        "aggregate": agg,
    }


def odds_coverage(fixtures: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Report which fixtures have odds and which are missing."""
    events = _fetch_all_odds()
    matched, missing = [], []
    for fx in fixtures:
        h, a = fx.get("home_team_name_en", ""), fx.get("away_team_name_en", "")
        event = _find_event(events, h, a)
        if event and _h2h_rows(event, h, a):
            matched.append({"home": h, "away": a, "n_books": len(_h2h_rows(event, h, a))})
        else:
            missing.append({"home": h, "away": a})
    return {
        "n_events_in_cache": len(events),
        "n_fixtures": len(fixtures),
        "n_with_odds": len(matched),
        "n_missing": len(missing),
        "matched": matched,
        "missing": missing,
    }


def use_best_odds() -> bool:
    return bool(get_config("betting.use_best_odds", True))


def display_decimal(
    market_lines: Dict[str, Any],
    key: str,
    *,
    use_best: Optional[bool] = None,
) -> Tuple[Optional[float], str]:
    """Single source of truth: best book price when configured, else market average."""
    if use_best is None:
        use_best = use_best_odds()
    if use_best:
        best = float(market_lines.get(f"best_decimal_{key}", 0) or 0)
        if best > 1.0:
            return best, str(market_lines.get(f"best_book_{key}", "-") or "-")
    avg = float(market_lines.get(f"decimal_{key}", 0) or 0)
    if avg > 1.0:
        return avg, "-"
    return None, "-"


def price_from_lines(
    market_lines: Optional[Dict[str, Any]],
    market: str,
    selection: str,
    *,
    home: str = "",
    away: str = "",
    fallback: float = 0.0,
) -> Tuple[float, str]:
    """Resolve displayed/bet odds from market_lines (best price when configured)."""
    if not market_lines:
        return fallback, "-"
    sel = selection.lower().strip()
    mkt = market.strip()
    if mkt == "1X2":
        key = "draw"
        if _norm(selection) == _norm(home):
            key = "home"
        elif _norm(selection) == _norm(away):
            key = "away"
        dec, book = display_decimal(market_lines, key)
        return (dec if dec else fallback), book
    if mkt.startswith("O/U") or mkt == "Total goals":
        side = "over" if sel.startswith("over") else "under"
        dec, book = display_decimal(market_lines, side)
        return (dec if dec else fallback), book
    if mkt == "BTTS":
        key = "btts_yes" if sel in ("yes", "y") else "btts_no"
        dec, book = display_decimal(market_lines, key)
        return (dec if dec else fallback), book
    if mkt == "Double chance":
        dc_key = sel.replace(" ", "").lower()
        if dc_key in ("1x", "x2", "12"):
            dec, book = display_decimal(market_lines, dc_key)
            return (dec if dec else fallback), book
    if mkt == "Correct score":
        scores = market_lines.get("correct_scores") or {}
        entry = scores.get(selection)
        if entry:
            return float(entry.get("decimal", fallback)), str(entry.get("bookmaker", "-"))
        fair = market_lines.get("fair_scores") or {}
        if selection in fair:
            return float(fair[selection]), "-"
    return fallback, "-"


def best_price_for_bet(
    home: str, away: str, market: str, selection: str,
) -> Optional[Dict[str, Any]]:
    """Find the best available decimal price for a specific bet across books."""
    snap = bookmaker_snapshot(home, away)
    if not snap:
        return None
    sel = selection.lower()
    if market == "1X2":
        key = "draw"
        if _norm(selection) == _norm(home):
            key = "home"
        elif _norm(selection) == _norm(away):
            key = "away"
        best = None
        for row in snap["h2h"]:
            price = row[f"decimal_{key}"]
            if best is None or price > best["decimal_odds"]:
                best = {"bookmaker": row["bookmaker"], "decimal_odds": price, "outcome": key}
        return best
    if market.startswith("O/U") or market == "Total goals":
        side = "over" if sel.startswith("over") else "under"
        col = f"decimal_{side}"
        best = None
        for row in snap.get("totals", []):
            price = row[col]
            if best is None or price > best["decimal_odds"]:
                best = {"bookmaker": row["bookmaker"], "decimal_odds": price, "line": row["line"]}
        return best
    if market == "BTTS":
        side = "yes" if sel in ("yes", "y") else "no"
        col = f"decimal_btts_{side}"
        best = None
        for row in snap.get("btts", []):
            price = row[col]
            if best is None or price > best["decimal_odds"]:
                best = {"bookmaker": row["bookmaker"], "decimal_odds": price}
        return best
    if market == "Double chance":
        dc_key = sel.replace(" ", "").lower()
        col = f"decimal_{dc_key}"
        best = None
        for row in snap.get("double_chance", []):
            price = row[col]
            if best is None or price > best["decimal_odds"]:
                best = {"bookmaker": row["bookmaker"], "decimal_odds": price}
        return best
    if market == "Correct score":
        ml = market_lines(home, away)
        if ml:
            entry = (ml.get("correct_scores") or {}).get(selection)
            if entry:
                return {"bookmaker": entry.get("bookmaker", "?"), "decimal_odds": entry["decimal"]}
            fair = (ml.get("fair_scores") or {}).get(selection)
            if fair:
                return {"bookmaker": "-", "decimal_odds": fair}
    return None


def _devig_event(event: Dict[str, Any], home: str, away: str) -> Optional[Dict[str, float]]:
    rows = _h2h_rows(event, home, away)
    if not rows:
        return None
    agg = _aggregate_h2h(rows)
    return {
        "p_home": agg["p_home"],
        "p_draw": agg["p_draw"],
        "p_away": agg["p_away"],
        "n_bookmakers": agg["n_bookmakers_h2h"],
    }


def _devig_h2h_decimals(event: Dict[str, Any], home: str, away: str) -> Optional[Dict[str, float]]:
    rows = _h2h_rows(event, home, away)
    if not rows:
        return None
    return _aggregate_h2h(rows)


def _devig_totals_decimals(event: Dict[str, Any], home: str, away: str) -> Optional[Dict[str, float]]:
    rows = _totals_rows(event, home, away)
    if not rows:
        return None
    return _aggregate_totals(rows)


def market_lines(home: str, away: str) -> Optional[Dict[str, Any]]:
    """Full market snapshot: de-vigged probs + avg/best decimal prices across bookmakers."""
    if not bool(_cfg("enabled", True)):
        return None
    snap = bookmaker_snapshot(home, away)
    if not snap or not snap.get("h2h"):
        return None
    h2h = _aggregate_h2h(snap["h2h"])
    if not h2h:
        return None
    out = dict(h2h)
    totals_rows = snap.get("totals") or []
    if totals_rows:
        totals = _aggregate_totals(totals_rows)
        if totals:
            out.update(totals)
            out["totals_line"] = totals.get("line")
    btts_rows = snap.get("btts") or []
    if btts_rows:
        btts = _aggregate_btts(btts_rows)
        if btts:
            out.update(btts)
    dc_rows = snap.get("double_chance") or []
    if dc_rows:
        dc = _aggregate_double_chance(dc_rows)
        if dc:
            out.update(dc)
    out["n_bookmakers"] = int(out.get("n_bookmakers_h2h", 0))
    out["event_home"] = snap.get("event_home")
    out["event_away"] = snap.get("event_away")
    return out


def market_probabilities(home: str, away: str) -> Optional[Dict[str, Any]]:
    """De-vigged market 1X2 for a fixture, or None if unavailable/disabled."""
    if not bool(_cfg("enabled", True)):
        return None
    event = _find_event(_fetch_all_odds(), home, away)
    if not event:
        return None
    return _devig_event(event, home, away)


def _implied_lambda_from_over(p_over: float, line: float = 2.5, max_goals: int = 12) -> float:
    """Invert Poisson total-goals distribution to match P(total > line)."""
    p_over = float(np.clip(p_over, 0.02, 0.98))
    threshold = int(math.floor(line))
    ks = np.arange(max_goals)

    def p_over_for(lam: float) -> float:
        pmf = poisson.pmf(ks, lam)
        return float(1.0 - pmf[: threshold + 1].sum())

    lo, hi = 0.8, 6.5
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if p_over_for(mid) < p_over:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _devig_totals(event: Dict[str, Any], home: str, away: str) -> Optional[Dict[str, float]]:
    rows = _totals_rows(event, home, away)
    if not rows:
        return None
    agg = _aggregate_totals(rows)
    return {
        "line": agg["line"],
        "p_over": agg["p_over"],
        "implied_lambda": agg["implied_lambda"],
        "n_lines": agg["n_bookmakers_totals"],
    }


def market_total_goals(home: str, away: str) -> Optional[Dict[str, Any]]:
    """De-vigged O/U totals -> implied Poisson lambda for expected match goals."""
    if not bool(_cfg("enabled", True)):
        return None
    event = _find_event(_fetch_all_odds(), home, away)
    if not event:
        return None
    return _devig_totals(event, home, away)


def blend_k() -> float:
    return float(_cfg("blend_k", 0.5))
