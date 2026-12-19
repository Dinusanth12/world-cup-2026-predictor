"""Squad / individual-player strength -> Elo-equivalent roster-quality signal.

Source: transfermarkt-datasets Cloudflare R2 CSVs (free, no key, auto-updated
daily): ``players.csv.gz`` (per-player market value, nationality) and
``appearances.csv.gz`` (per-player goals / assists / minutes). Transfermarkt
market values are editorial estimates of perceived player quality, so the
*aggregate* squad value is a useful proxy for roster/star quality — precisely
the signal that Elo lags (a roster of strong European-based players whose results
haven't yet accumulated Elo, e.g. the USA).

The squad-strength rating is built from INDIVIDUAL players (all coefficients are
FIXED PRIORS, never fit on WC games — see DATA_SOURCES_RESEARCH.md):

  MONEY (players.csv, most-recent value per player):
    * top-N (default 23) squad value      -> primary roster-quality number
    * top-11 value                         -> "starting XI" value (reported)
    * star concentration                   -> share of value in the top 3 (reported)
  ATTACKING OUTPUT (appearances.csv, per-player goals + assists per 90):
    * squad aggregate (G+A) per 90 over the top-N squad's qualifying players.
      NOTE: these are mostly CLUB appearances, so this is a proxy for player
      quality/form, NOT international production -> weighted modestly.

  Combine into ONE squad-strength composite (z-scores over the WC field):
    money_z    = z(log(top-N value))
    attack_z   = z(squad G+A per 90)               (0 when no appearance data)
    strength_z = (1 - attack_weight)*money_z + attack_weight*attack_z
    value_elo  = anchor_elo + strength_z * elo_per_sd

Then the predictor blends (capped):
    R_eff = Elo + clip(weight * (value_elo - Elo), -cap, +cap)

So squad strength only *tilts* a team relative to its Elo (and only as far as the
hard cap allows); it can never override Elo. If data is missing for a team the
blend gracefully returns the pure Elo.
"""

from __future__ import annotations

import io
import logging
import math
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from utils import get_config

logger = logging.getLogger(__name__)

_DEFAULT_URL = (
    "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/players.csv.gz"
)
_DEFAULT_APPEARANCES_URL = (
    "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/appearances.csv.gz"
)
_DEFAULT_VALUATIONS_URL = (
    "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/player_valuations.csv.gz"
)

_APPEARANCES_CACHE = Path(__file__).parent.parent / "cache" / "tm_appearances.csv.gz"
_VALUATIONS_CACHE = Path(__file__).parent.parent / "cache" / "tm_valuations.csv.gz"

# Top domestic leagues -> quality tier for squad league-strength proxy.
_TOP_LEAGUE_IDS = {
    "GB1", "ES1", "IT1", "FR1", "DE1", "NL1", "PT1", "BE1", "TR1", "RU1",
    "SA1", "MX1", "US1", "BR1", "AR1", "CO1", "CL1", "AUT1", "CH1", "GR1",
    "UKR1", "C1", "DK1", "NO1", "SE1", "PL1", "CRO1", "SER1", "TS1",
}

# WC team name (normalized) -> Transfermarkt ``country_of_citizenship`` value,
# for the cases where they differ. Everything else matches by normalized name.
_TM_COUNTRY_ALIASES = {
    "south korea": "Korea, South",
    "korea republic": "Korea, South",
    "north korea": "Korea, North",
    "czech republic": "Czech Republic",
    "czechia": "Czech Republic",
    "bosnia and herzegovina": "Bosnia-Herzegovina",
    "ivory coast": "Cote d'Ivoire",
    "cote d'ivoire": "Cote d'Ivoire",
    "united states": "United States",
    "usa": "United States",
    "iran": "Iran",
    "cape verde": "Cape Verde",
    "curacao": "Curacao",
    "dr congo": "Congo DR",
    "congo dr": "Congo DR",
}

# Module-level cache of the built table (per process).
_TABLE: Optional[Dict[str, Any]] = None
_TABLE_AT: float = 0.0
_SQUAD_PLAYER_CACHE: Dict[str, Any] = {}


def _norm(name: str) -> str:
    n = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    return n.lower().strip()


def _cfg(key: str, default: Any) -> Any:
    return get_config(f"squad_value.{key}", default)


def _acfg(key: str, default: Any) -> Any:
    return get_config(f"squad_value.attacking.{key}", default)


def _download_players() -> "Any":
    import pandas as pd

    url = _cfg("url", _DEFAULT_URL)
    timeout = int(_cfg("timeout", 60))
    headers = {"User-Agent": "Mozilla/5.0 (compatible; fifa-prediction/1.0)"}
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return pd.read_csv(io.BytesIO(resp.content), compression="gzip")


def _load_appearances_bytes() -> bytes:
    """Fetch appearances.csv.gz, disk-cached so we don't re-download every run."""
    ttl_h = float(_acfg("cache_ttl_hours", 72))
    if _APPEARANCES_CACHE.exists():
        age_h = (time.time() - _APPEARANCES_CACHE.stat().st_mtime) / 3600.0
        if age_h <= ttl_h:
            return _APPEARANCES_CACHE.read_bytes()
    url = _acfg("url", _DEFAULT_APPEARANCES_URL)
    timeout = int(_acfg("timeout", 120))
    headers = {"User-Agent": "Mozilla/5.0 (compatible; fifa-prediction/1.0)"}
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    try:
        _APPEARANCES_CACHE.parent.mkdir(parents=True, exist_ok=True)
        _APPEARANCES_CACHE.write_bytes(resp.content)
    except OSError as e:
        logger.debug("Could not cache appearances CSV: %s", e)
    return resp.content


def _vcfg(key: str, default: Any) -> Any:
    return get_config(f"squad_value.valuations.{key}", default)


def _is_attacker(position: Any, sub_position: Any) -> bool:
    pos = str(position or "").lower()
    sub = str(sub_position or "").lower()
    if pos == "attack":
        return True
    return any(k in sub for k in ("forward", "winger", "striker"))


def _league_tier(comp_id: Any) -> float:
    """Proxy for club/league quality from Transfermarkt competition id."""
    cid = str(comp_id or "").strip().upper()
    if not cid:
        return 0.75
    if cid in _TOP_LEAGUE_IDS:
        return 1.0
    if cid.endswith("2") or cid in {"ES2", "GB2", "IT2", "FR2", "DE2"}:
        return 0.88
    return 0.78


def _load_valuations_bytes() -> bytes:
    if not bool(_vcfg("enabled", True)):
        return b""
    ttl_h = float(_vcfg("cache_ttl_hours", 72))
    if _VALUATIONS_CACHE.exists():
        age_h = (time.time() - _VALUATIONS_CACHE.stat().st_mtime) / 3600.0
        if age_h <= ttl_h:
            return _VALUATIONS_CACHE.read_bytes()
    url = _vcfg("url", _DEFAULT_VALUATIONS_URL)
    timeout = int(_vcfg("timeout", 120))
    headers = {"User-Agent": "Mozilla/5.0 (compatible; fifa-prediction/1.0)"}
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    try:
        _VALUATIONS_CACHE.parent.mkdir(parents=True, exist_ok=True)
        _VALUATIONS_CACHE.write_bytes(resp.content)
    except OSError as e:
        logger.debug("Could not cache valuations CSV: %s", e)
    return resp.content


def _latest_player_values() -> Dict[int, float]:
    """Most recent Transfermarkt valuation per player_id."""
    try:
        raw = _load_valuations_bytes()
        if not raw:
            return {}
    except Exception as e:
        logger.debug("Valuations unavailable: %s", e)
        return {}
    import pandas as pd

    df = pd.read_csv(
        io.BytesIO(raw),
        compression="gzip",
        usecols=["player_id", "date", "market_value_in_eur"],
    )
    if df.empty:
        return {}
    df = df.dropna(subset=["player_id", "market_value_in_eur"])
    df = df.sort_values("date")
    latest = df.groupby("player_id").tail(1)
    return {int(r.player_id): float(r.market_value_in_eur) for r in latest.itertuples()}


def _player_attacking() -> Dict[int, Tuple[float, float, float]]:
    """{player_id: (goals, assists, minutes)} over the recent window."""
    if not bool(_acfg("enabled", True)):
        return {}
    import pandas as pd

    try:
        raw = _load_appearances_bytes()
        df = pd.read_csv(
            io.BytesIO(raw),
            compression="gzip",
            usecols=["player_id", "date", "goals", "assists", "minutes_played"],
        )
    except Exception as e:
        logger.warning("Attacking output unavailable (%s); using money only", e)
        return {}

    since = str(_acfg("since", "2023-08-01"))
    df = df[df["date"] >= since]
    if df.empty:
        return {}
    df = df.fillna({"goals": 0, "assists": 0, "minutes_played": 0})
    grp = df.groupby("player_id").agg(
        goals=("goals", "sum"),
        assists=("assists", "sum"),
        minutes=("minutes_played", "sum"),
    )
    return {
        int(pid): (float(r.goals), float(r.assists), float(r.minutes))
        for pid, r in grp.iterrows()
    }


def _wc_team_for_tm_country(tm_country: str) -> Optional[str]:
    """Map Transfermarkt country_of_citizenship -> WC team name with a squad file."""
    from ingestion.wc_squads import _team_squad_key, load_wc_squads
    from ingestion.worldcup import WorldCupFetcher

    squads = load_wc_squads()
    if not squads:
        return None
    countries = [tm_country]
    for team in WorldCupFetcher().list_teams():
        if _resolve_tm_country(team, countries) == tm_country:
            if _team_squad_key(team, squads):
                return team
    key = _team_squad_key(tm_country, squads)
    return tm_country if key else None


def _apply_wc_filter(team: str, df, *, as_of=None):
    """Filter a TM player DataFrame to official WC squad when configured."""
    if not bool(_cfg("use_wc_roster", True)):
        return df
    from ingestion.wc_squads import filter_to_wc_squad, wc_squad_players

    wc_team = _wc_team_for_tm_country(team) or team
    if wc_squad_players(wc_team, as_of=as_of) is None:
        return df
    return filter_to_wc_squad(wc_team, df, as_of=as_of)


def _build_nation_metrics() -> Dict[str, Dict[str, Any]]:
    """Per Transfermarkt country -> squad money, attacking, and goal-scoring metrics."""
    import pandas as pd

    df = _download_players()
    cutoff = int(_cfg("season_cutoff", 2024))
    top_n = int(_cfg("top_n_players", 23))
    fwd_n = int(_cfg("goal_factor.forward_top_n", 5))
    if "last_season" in df.columns:
        df = df[df["last_season"] >= cutoff]

    latest_vals = _latest_player_values()
    if latest_vals and "player_id" in df.columns:
        df = df.copy()
        df["market_value_in_eur"] = df.apply(
            lambda r: latest_vals.get(int(r["player_id"]), r["market_value_in_eur"])
            if pd.notna(r.get("player_id"))
            else r["market_value_in_eur"],
            axis=1,
        )

    cols = [
        "player_id", "country_of_citizenship", "market_value_in_eur",
        "position", "sub_position", "international_caps", "international_goals",
        "current_club_domestic_competition_id",
    ]
    use_cols = [c for c in cols if c in df.columns]
    df = df[use_cols].dropna(subset=["country_of_citizenship", "market_value_in_eur"])

    attack = _player_attacking()
    min_minutes = float(_acfg("min_minutes", 600))

    out: Dict[str, Dict[str, Any]] = {}
    for country, grp in df.groupby("country_of_citizenship"):
        grp = grp.sort_values("market_value_in_eur", ascending=False)
        grp = _apply_wc_filter(str(country), grp)
        wc_team = _wc_team_for_tm_country(str(country)) or str(country)
        from ingestion.wc_squads import wc_squad_roster_limit

        eff_n = wc_squad_roster_limit(wc_team, default=top_n)
        top = grp.head(eff_n)
        vals = top["market_value_in_eur"].tolist()
        if not vals or sum(vals) <= 0:
            continue
        top23_value = float(sum(vals))
        top11_value = float(sum(vals[:11]))
        top3_value = float(sum(vals[:3]))
        concentration = top3_value / top23_value if top23_value > 0 else 0.0

        # Top attackers by market value (forwards/wingers).
        if "position" in grp.columns:
            atk_pool = grp[grp.apply(
                lambda r: _is_attacker(r.get("position"), r.get("sub_position")), axis=1
            )]
        else:
            atk_pool = grp.iloc[0:0]
        atk_top = atk_pool.sort_values("market_value_in_eur", ascending=False).head(fwd_n)
        forward_value = float(atk_top["market_value_in_eur"].sum()) if len(atk_top) else 0.0

        # Squad G+A per 90 (all top-N) and attacker goals per 90 (finishing proxy).
        sum_ga = sum_min = 0.0
        atk_goals = atk_mins = 0.0
        n_attack = 0
        for pid in top["player_id"].tolist():
            rec = attack.get(int(pid))
            if rec is None:
                continue
            goals, assists, mins = rec
            if mins >= min_minutes:
                sum_ga += goals + assists
                sum_min += mins
                n_attack += 1
        for pid in atk_top["player_id"].tolist() if len(atk_top) else []:
            rec = attack.get(int(pid))
            if rec is None:
                continue
            goals, _, mins = rec
            if mins >= min_minutes:
                atk_goals += goals
                atk_mins += mins
        attack_per90 = (sum_ga * 90.0 / sum_min) if sum_min > 0 else None
        finisher_goals_per90 = (atk_goals * 90.0 / atk_mins) if atk_mins > 0 else None

        # International production for the top-11 by value.
        intl_goals = intl_caps = 0.0
        top11 = grp.head(11)
        if "international_goals" in top11.columns:
            for row in top11.itertuples():
                g = getattr(row, "international_goals", None)
                c = getattr(row, "international_caps", None)
                if g is not None and not (isinstance(g, float) and math.isnan(g)):
                    intl_goals += float(g)
                if c is not None and not (isinstance(c, float) and math.isnan(c)):
                    intl_caps += max(float(c), 1.0)
        intl_goal_rate = (intl_goals / intl_caps) if intl_caps > 0 else None

        # League-quality index for the top-11 (where the squad actually plays).
        tiers = []
        if "current_club_domestic_competition_id" in top11.columns:
            for comp in top11["current_club_domestic_competition_id"].tolist():
                tiers.append(_league_tier(comp))
        league_tier = sum(tiers) / len(tiers) if tiers else 0.78

        out[str(country)] = {
            "top23_value": top23_value,
            "top11_value": top11_value,
            "concentration_top3": concentration,
            "forward_value": forward_value,
            "attack_per90": attack_per90,
            "finisher_goals_per90": finisher_goals_per90,
            "intl_goal_rate": intl_goal_rate,
            "league_tier": league_tier,
            "n_attack_players": n_attack,
            "n_forwards": len(atk_top),
        }
    return out


def _resolve_tm_country(wc_team: str, tm_countries) -> Optional[str]:
    key = _norm(wc_team)
    if key in _TM_COUNTRY_ALIASES:
        alias = _TM_COUNTRY_ALIASES[key]
        if alias in tm_countries:
            return alias
    norm_map = {_norm(c): c for c in tm_countries}
    if key in norm_map:
        return norm_map[key]
    for nc, original in norm_map.items():
        if key == nc or key in nc or nc in key:
            return original
    return None


def _zscores(values):
    """Return (mean, sd, {key: z}). sd falls back to 1.0 when degenerate."""
    if not values:
        return 0.0, 1.0, {}
    xs = list(values.values())
    mean = sum(xs) / len(xs)
    var = sum((x - mean) ** 2 for x in xs) / len(xs)
    sd = math.sqrt(var) if var > 0 else 1.0
    return mean, sd, {k: (v - mean) / sd for k, v in values.items()}


def build_value_elo_table(force: bool = False) -> Dict[str, Any]:
    """Build (and cache) {team_norm -> squad-strength entry} over the WC field.

    The composite blends standardized log(squad value) with standardized squad
    attacking output (G+A per 90). Anchored to fixed priors (anchor_elo,
    elo_per_sd, attack_weight); never fit on WC games.
    """
    global _TABLE, _TABLE_AT
    ttl_s = float(_cfg("cache_ttl_hours", 24)) * 3600.0
    if not force and _TABLE is not None and (time.time() - _TABLE_AT) < ttl_s:
        return _TABLE

    from cache import get_cache

    cache = get_cache()
    cache_key = "squad_value:value_elo_table_v5"
    if not force:
        cached = cache.get(cache_key)
        if cached:
            _TABLE, _TABLE_AT = cached, time.time()
            return cached

    anchor = float(_cfg("anchor_elo", 1780.0))
    elo_per_sd = float(_cfg("elo_per_sd", 80.0))
    attack_weight = float(_acfg("attack_weight", 0.20))
    gf = get_config("squad_value.goal_factor", {}) or {}
    if not isinstance(gf, dict):
        gf = {}
    goal_w_money = float(gf.get("money_weight", 0.35))
    goal_w_forward = float(gf.get("forward_weight", 0.30))
    goal_w_finish = float(gf.get("finisher_weight", 0.25))
    goal_w_intl = float(gf.get("intl_weight", 0.10))

    from ingestion.worldcup import WorldCupFetcher

    wc_teams = WorldCupFetcher().list_teams()
    nation_metrics = _build_nation_metrics()

    # Gather raw per-team metrics for the WC field.
    rows: Dict[str, Dict[str, Any]] = {}
    for team in wc_teams:
        tm_country = _resolve_tm_country(team, nation_metrics)
        if tm_country is None:
            continue
        m = nation_metrics.get(tm_country)
        if not m or m["top23_value"] <= 0:
            continue
        rows[_norm(team)] = dict(m)

    if len(rows) < 5:
        logger.warning("Squad-value table too small (%d teams); disabling blend", len(rows))
        table = {"anchor_elo": anchor, "elo_per_sd": elo_per_sd, "teams": {}}
        cache.set(cache_key, table, ttl_hours=int(_cfg("cache_ttl_hours", 24)))
        _TABLE, _TABLE_AT = table, time.time()
        return table

    # Standardize money (log) and attacking output across the WC field.
    log_money = {k: math.log(v["top23_value"]) for k, v in rows.items()}
    m_mean, m_sd, money_z = _zscores(log_money)
    attack_raw = {k: v["attack_per90"] for k, v in rows.items() if v["attack_per90"] is not None}
    a_mean, a_sd, attack_z = _zscores(attack_raw)
    forward_raw = {
        k: math.log(v["forward_value"]) for k, v in rows.items() if v.get("forward_value", 0) > 0
    }
    _, _, forward_z = _zscores(forward_raw)
    finish_raw = {
        k: v["finisher_goals_per90"]
        for k, v in rows.items()
        if v.get("finisher_goals_per90") is not None
    }
    _, _, finish_z = _zscores(finish_raw)
    intl_raw = {
        k: v["intl_goal_rate"] for k, v in rows.items() if v.get("intl_goal_rate") is not None
    }
    _, _, intl_z = _zscores(intl_raw)

    teams: Dict[str, Dict[str, Any]] = {}
    for k, v in rows.items():
        mz = money_z.get(k, 0.0)
        az = attack_z.get(k)  # None when this team has no appearance data
        if az is None:
            strength_z = mz
            aw_eff = 0.0
        else:
            strength_z = (1.0 - attack_weight) * mz + attack_weight * az
            aw_eff = attack_weight

        # Goal-scoring composite (direct mu factor): money + forwards + finishing + intl.
        parts, weights = [], []
        if k in money_z:
            parts.append(money_z[k])
            weights.append(goal_w_money)
        if k in forward_z:
            parts.append(forward_z[k])
            weights.append(goal_w_forward)
        if k in finish_z:
            parts.append(finish_z[k])
            weights.append(goal_w_finish)
        if k in intl_z:
            parts.append(intl_z[k])
            weights.append(goal_w_intl)
        wsum = sum(weights) or 1.0
        goal_attack_z = sum(p * w for p, w in zip(parts, weights)) / wsum if parts else mz

        teams[k] = {
            "value_eur": v["top23_value"],
            "top11_eur": v["top11_value"],
            "forward_eur": v.get("forward_value"),
            "concentration_top3": round(v["concentration_top3"], 3),
            "attack_per90": (round(v["attack_per90"], 3) if v["attack_per90"] is not None else None),
            "finisher_goals_per90": (
                round(v["finisher_goals_per90"], 3) if v.get("finisher_goals_per90") is not None else None
            ),
            "intl_goal_rate": (
                round(v["intl_goal_rate"], 4) if v.get("intl_goal_rate") is not None else None
            ),
            "league_tier": round(v.get("league_tier", 0.78), 3),
            "n_attack_players": v["n_attack_players"],
            "n_forwards": v.get("n_forwards", 0),
            "money_z": round(mz, 3),
            "attack_z": (round(az, 3) if az is not None else None),
            "forward_z": round(forward_z.get(k, 0.0), 3),
            "finisher_z": round(finish_z.get(k, 0.0), 3) if k in finish_z else None,
            "goal_attack_z": round(goal_attack_z, 3),
            "strength_z": round(strength_z, 3),
            "attack_weight": aw_eff,
            "value_elo": anchor + strength_z * elo_per_sd,
        }

    table = {
        "anchor_elo": anchor,
        "elo_per_sd": elo_per_sd,
        "attack_weight": attack_weight,
        "mean_log_value": m_mean,
        "sd_log_value": m_sd,
        "mean_attack": a_mean,
        "sd_attack": a_sd,
        "n_teams": len(teams),
        "n_attack_teams": len(attack_raw),
        "teams": teams,
    }
    cache.set(cache_key, table, ttl_hours=int(_cfg("cache_ttl_hours", 24)))
    _TABLE, _TABLE_AT = table, time.time()
    logger.info(
        "Built squad-strength table for %d WC nations (%d with attacking data)",
        len(teams), len(attack_raw),
    )
    return table


def squad_strength(team: str, *, as_of=None) -> Optional[Dict[str, Any]]:
    """Full squad-strength entry for a team on ``as_of`` (match day), or None."""
    table = build_value_elo_table()
    entry = table.get("teams", {}).get(_norm(team))
    if entry is None:
        return None

    match_day = as_of
    if match_day is None:
        return entry

    try:
        dated = _top_squad_players(team, as_of=match_day)
    except Exception:
        return entry
    if dated.empty:
        return entry

    new_val = float(dated["market_value_in_eur"].sum())
    old_val = float(entry.get("value_eur") or 0)
    if old_val <= 0 or new_val <= 0:
        return entry

    import math

    meta = table
    sd_log = float(meta.get("sd_log_value") or 1.0) or 1.0
    elo_per_sd = float(meta.get("elo_per_sd", 110))
    anchor = float(meta.get("anchor_elo", 1500))
    aw = float(entry.get("attack_weight", 0.35))
    old_log = math.log(old_val)
    new_log = math.log(new_val)
    dz = (new_log - old_log) / sd_log
    new_strength_z = float(entry["strength_z"]) + (1.0 - aw) * dz
    out = dict(entry)
    out["value_eur"] = new_val
    out["strength_z"] = round(new_strength_z, 3)
    out["value_elo"] = round(anchor + new_strength_z * elo_per_sd, 1)
    if hasattr(match_day, "isoformat"):
        out["as_of"] = match_day.isoformat()
    return out


def value_elo(team: str, *, as_of=None) -> Optional[float]:
    """Elo-equivalent of a team's squad strength on ``as_of``, or None."""
    entry = squad_strength(team, as_of=as_of)
    return entry["value_elo"] if entry else None


def squad_goal_ratios(team: str, *, as_of=None) -> Optional[Dict[str, Any]]:
    """Map Transfermarkt goal-scoring profile -> attack/defense multipliers on mu.

    Uses goal_attack_z (money + forward value + finisher goals/90 + intl rate).
    Better squads score more and concede slightly less; capped and regularized.
    """
    entry = squad_strength(team, as_of=as_of)
    if entry is None or entry.get("goal_attack_z") is None:
        return None
    gf = get_config("squad_value.goal_factor", {}) or {}
    if not isinstance(gf, dict):
        gf = {}
    if not bool(gf.get("enabled", True)):
        return None

    z = float(entry["goal_attack_z"])
    w = float(gf.get("weight", 0.35))
    z_scale = float(gf.get("z_to_ratio", 0.10))  # 1 z-score ~ 10% goal-rate shift at full w
    max_atk = float(gf.get("attack_ratio_max", 1.22))
    min_atk = float(gf.get("attack_ratio_min", 0.82))
    max_def = float(gf.get("defense_ratio_max", 1.12))
    min_def = float(gf.get("defense_ratio_min", 0.88))

    attack_ratio = 1.0 + w * z * z_scale
    attack_ratio = max(min_atk, min(max_atk, attack_ratio))
    # Stronger squads tend to concede slightly less (modest, capped).
    defense_ratio = 1.0 - w * z * z_scale * 0.45
    defense_ratio = max(min_def, min(max_def, defense_ratio))

    return {
        "attack_ratio": round(attack_ratio, 4),
        "defense_ratio": round(defense_ratio, 4),
        "goal_attack_z": z,
        "forward_eur": entry.get("forward_eur"),
        "finisher_goals_per90": entry.get("finisher_goals_per90"),
        "detail": (
            f"TM goal z {z:+.2f} -> atk x{attack_ratio:.3f} def x{defense_ratio:.3f}"
        ),
    }


def effective_elo(
    team: str,
    elo: Optional[float],
    *,
    as_of=None,
) -> Tuple[Optional[float], Optional[Dict[str, Any]]]:
    """Blend a team's Elo with its squad-strength Elo-equivalent (capped).

    Returns (R_eff, info). When the blend is disabled, the team has no squad
    data, or Elo is missing, R_eff == elo and info is None (graceful fallback).
    """
    if elo is None or not _cfg("enabled", True):
        return elo, None
    try:
        entry = squad_strength(team, as_of=as_of)
    except Exception as e:  # never break a prediction on a data hiccup
        logger.debug("Squad-value lookup failed for %s: %s", team, e)
        return elo, None
    if entry is None:
        return elo, None

    v_elo = entry["value_elo"]
    weight = float(_cfg("weight", 0.15))
    cap = float(_cfg("max_elo_adjustment", 100.0))
    raw_adj = v_elo - float(elo)
    adj = max(-cap, min(cap, weight * raw_adj))
    r_eff = float(elo) + adj
    info = {
        "elo": float(elo),
        "value_elo": round(v_elo, 1),
        "adjustment": round(adj, 1),
        "r_eff": round(r_eff, 1),
        "weight": weight,
        "value_eur": entry.get("value_eur"),
        "top11_eur": entry.get("top11_eur"),
        "concentration_top3": entry.get("concentration_top3"),
        "attack_per90": entry.get("attack_per90"),
        "money_z": entry.get("money_z"),
        "attack_z": entry.get("attack_z"),
        "forward_z": entry.get("forward_z"),
        "finisher_z": entry.get("finisher_z"),
        "goal_attack_z": entry.get("goal_attack_z"),
        "strength_z": entry.get("strength_z"),
    }
    return r_eff, info


def _top_squad_players(team: str, *, as_of=None):
    """Transfermarkt rows for the WC roster active on ``as_of``, or empty DataFrame."""
    import pandas as pd

    as_of_key = as_of.isoformat() if hasattr(as_of, "isoformat") else str(as_of or "")
    key = (_norm(team), as_of_key)
    if key in _SQUAD_PLAYER_CACHE:
        return _SQUAD_PLAYER_CACHE[key]

    try:
        df = _download_players()
    except Exception as e:
        logger.debug("Squad player load failed: %s", e)
        empty = pd.DataFrame()
        _SQUAD_PLAYER_CACHE[key] = empty
        return empty

    countries = set(df["country_of_citizenship"].dropna().unique()) if "country_of_citizenship" in df.columns else set()
    tm_country = _resolve_tm_country(team, countries)
    if tm_country is None:
        empty = pd.DataFrame()
        _SQUAD_PLAYER_CACHE[key] = empty
        return empty

    cutoff = int(_cfg("season_cutoff", 2024))
    top_n = int(_cfg("top_n_players", 23))
    sub = df[df["country_of_citizenship"] == tm_country].copy()
    if "last_season" in sub.columns:
        sub = sub[sub["last_season"] >= cutoff]
    if sub.empty:
        _SQUAD_PLAYER_CACHE[key] = sub
        return sub

    latest_vals = _latest_player_values()
    if latest_vals and "player_id" in sub.columns:
        sub["market_value_in_eur"] = sub.apply(
            lambda r: latest_vals.get(int(r["player_id"]), r.get("market_value_in_eur", 0))
            if pd.notna(r.get("player_id"))
            else r.get("market_value_in_eur", 0),
            axis=1,
        )
    sub = sub.dropna(subset=["market_value_in_eur"])
    sub = _apply_wc_filter(team, sub, as_of=as_of)
    from ingestion.wc_squads import wc_squad_roster_limit

    eff_n = wc_squad_roster_limit(team, default=top_n, as_of=as_of)
    result = sub.sort_values("market_value_in_eur", ascending=False).head(eff_n)
    _SQUAD_PLAYER_CACHE[key] = result
    return result


def squad_chemistry(team: str) -> Optional[Dict[str, Any]]:
    """Club cohesion: teammates at same clubs + top-league concentration (0–1)."""
    if not _cfg("enabled", True):
        return None
    squad = _top_squad_players(team)
    if squad.empty:
        return None

    club_col = "current_club_name" if "current_club_name" in squad.columns else None
    comp_col = "current_club_domestic_competition_id"
    n = len(squad)
    club_score = 0.0
    if club_col:
        from collections import Counter

        clubs = [str(c).strip() for c in squad[club_col].tolist() if c and str(c).strip()]
        if clubs:
            counts = Counter(clubs)
            club_score = sum((c / n) ** 2 for c in counts.values())

    tiers = []
    if comp_col in squad.columns:
        for comp in squad[comp_col].tolist():
            tiers.append(_league_tier(comp))
    tier_score = sum(tiers) / len(tiers) if tiers else 0.78

    score = _clip_chem(0.55 * club_score + 0.45 * tier_score, 0.0, 1.0)
    same_club = 0
    if club_col:
        from collections import Counter

        same_club = max(Counter(str(c).strip() for c in squad[club_col].tolist() if c).values(), default=0)
    return {
        "score": score,
        "club_cohesion": round(club_score, 3),
        "league_tier": round(tier_score, 3),
        "max_clubmates": same_club,
        "detail": f"club cohesion {club_score:.2f}, league tier {tier_score:.2f}, max {same_club} at one club",
    }


def _clip_chem(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def squad_age_profile(team: str, *, as_of=None) -> Optional[Dict[str, Any]]:
    """Age structure: avg age, youth (<=23), veterans (>=32)."""
    if not _cfg("enabled", True):
        return None
    squad = _top_squad_players(team, as_of=as_of)
    if squad.empty:
        return None

    from datetime import date as _date

    today = as_of if hasattr(as_of, "year") else _date.today()
    ages: List[float] = []
    youth_val = 0.0
    total_val = 0.0
    if "date_of_birth" in squad.columns:
        for _, row in squad.iterrows():
            dob = row.get("date_of_birth")
            try:
                if dob and str(dob) != "nan":
                    y, m, d = (int(x) for x in str(dob).split("-")[:3])
                    age = today.year - y - ((today.month, today.day) < (m, d))
                    ages.append(float(age))
                    val = float(row.get("market_value_in_eur") or 0)
                    if age <= 23 and val > 0:
                        youth_val += val
                    if val > 0:
                        total_val += val
            except (ValueError, TypeError):
                pass
    if not ages:
        return None
    avg_age = sum(ages) / len(ages)
    youth_n = sum(1 for a in ages if a <= 23)
    vet_n = sum(1 for a in ages if a >= 32)
    n = len(ages)
    return {
        "avg_age": round(avg_age, 1),
        "youth_share": round(youth_n / n, 3),
        "veteran_share": round(vet_n / n, 3),
        "youth_value_share": round(youth_val / total_val, 3) if total_val > 0 else 0.0,
        "detail": f"avg {avg_age:.1f}, U23 {100*youth_n/n:.0f}%, 32+ {100*vet_n/n:.0f}%",
    }


def squad_composition_profile(team: str, *, as_of=None) -> Optional[Dict[str, Any]]:
    """WC 26-man snapshot: age structure + club/league context for display and factors."""
    age = squad_age_profile(team, as_of=as_of)
    chem = squad_chemistry(team)
    if age is None and chem is None:
        return None
    squad = _top_squad_players(team, as_of=as_of)
    top_league_n = 0
    comp_col = "current_club_domestic_competition_id"
    if not squad.empty and comp_col in squad.columns:
        for comp in squad[comp_col].tolist():
            if _league_tier(comp) >= 0.99:
                top_league_n += 1
    n = len(squad) if not squad.empty else 0
    top_league_share = round(top_league_n / n, 3) if n else 0.0
    parts = []
    if age:
        parts.append(age["detail"])
    if chem:
        parts.append(chem["detail"])
    if n:
        parts.append(f"top-5 league {100*top_league_share:.0f}%")
    return {
        "avg_age": age.get("avg_age") if age else None,
        "youth_share": age.get("youth_share") if age else None,
        "veteran_share": age.get("veteran_share") if age else None,
        "youth_value_share": age.get("youth_value_share") if age else None,
        "league_tier": chem.get("league_tier") if chem else None,
        "club_cohesion": chem.get("club_cohesion") if chem else None,
        "max_clubmates": chem.get("max_clubmates") if chem else None,
        "top_league_share": top_league_share,
        "detail": " | ".join(parts),
    }


def squad_experience(team: str) -> Optional[Dict[str, Any]]:
    """Squad experience: intl caps + age from Transfermarkt top-N."""
    if not _cfg("enabled", True):
        return None
    squad = _top_squad_players(team)
    if squad.empty:
        return None

    caps_vals = []
    if "international_caps" in squad.columns:
        for c in squad["international_caps"].tolist():
            try:
                if c is not None and not (isinstance(c, float) and math.isnan(c)):
                    caps_vals.append(float(c))
            except (TypeError, ValueError):
                pass
    avg_caps = sum(caps_vals) / len(caps_vals) if caps_vals else 25.0

    ages = []
    if "date_of_birth" in squad.columns:
        from datetime import date as _date

        today = _date.today()
        for dob in squad["date_of_birth"].tolist():
            try:
                if dob and str(dob) != "nan":
                    y, m, d = (int(x) for x in str(dob).split("-")[:3])
                    ages.append(today.year - y - ((today.month, today.day) < (m, d)))
            except (ValueError, TypeError):
                pass
    avg_age = sum(ages) / len(ages) if ages else 27.0

    caps_norm = _clip_chem(avg_caps / 80.0, 0.0, 1.0)
    age_norm = _clip_chem((avg_age - 22.0) / 10.0, 0.0, 1.0)
    score = _clip_chem(0.65 * caps_norm + 0.35 * age_norm, 0.0, 1.0)
    return {
        "score": score,
        "avg_caps": round(avg_caps, 1),
        "avg_age": round(avg_age, 1),
        "detail": f"avg {avg_caps:.0f} caps, age {avg_age:.1f}",
    }
