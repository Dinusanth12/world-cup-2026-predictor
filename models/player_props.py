"""Player prop picks from WC squad + Transfermarkt appearance data.

Uses real per-player yellow-card rates from ``appearances.csv`` when minutes
qualify. Shots, shots on target, tackles, and goalkeeper saves are estimated
from position priors scaled by goals/assists per 90, market value, and the
match-level shots forecast (``MatchStatsEstimate``).
"""

from __future__ import annotations

import io
import logging
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from utils import get_config

logger = logging.getLogger(__name__)

_APPEARANCES_CACHE: Dict[str, Any] = {}
_APPEARANCES_AT: float = 0.0

# Senior-international per-90 priors (starter ~85 min) — fixed, not fit on WC games.
_POSITION_PRIORS = {
    "Goalkeeper": {"shots": 0.0, "sot": 0.0, "tackles": 0.15, "saves": 2.8, "yellow": 0.06},
    "Defender": {"shots": 0.30, "sot": 0.10, "tackles": 2.6, "saves": 0.0, "yellow": 0.24},
    "Midfield": {"shots": 1.0, "sot": 0.32, "tackles": 2.0, "saves": 0.0, "yellow": 0.18},
    "Attack": {"shots": 2.6, "sot": 0.95, "tackles": 0.55, "saves": 0.0, "yellow": 0.13},
}

_MARKET_LABELS = {
    "shots": "Player shots",
    "sot": "Player shots on target",
    "tackles": "Player tackles",
    "saves": "Player saves",
    "yellow": "Player yellow card",
}


def _cfg(key: str, default: Any) -> Any:
    return get_config(f"betting.player_props.{key}", default)


def _position_bucket(position: Any, sub_position: Any) -> str:
    pos = str(position or "").lower()
    sub = str(sub_position or "").lower()
    if pos == "goalkeeper" or "keeper" in sub:
        return "Goalkeeper"
    if pos == "defence" or any(k in sub for k in ("back", "centre-back", "full")):
        return "Defender"
    if pos == "attack" or any(k in sub for k in ("forward", "winger", "striker")):
        return "Attack"
    return "Midfield"


def _load_appearance_totals() -> Dict[int, Tuple[float, float, float, float, float]]:
    """{player_id: (goals, assists, yellow_cards, minutes, apps)} in recent window."""
    global _APPEARANCES_CACHE, _APPEARANCES_AT
    ttl = float(_cfg("cache_ttl_hours", 72)) * 3600.0
    if _APPEARANCES_CACHE and (time.time() - _APPEARANCES_AT) < ttl:
        return _APPEARANCES_CACHE

    from ingestion.squad_value import _acfg, _load_appearances_bytes

    if not bool(_acfg("enabled", True)):
        _APPEARANCES_CACHE = {}
        _APPEARANCES_AT = time.time()
        return {}

    try:
        import pandas as pd

        raw = _load_appearances_bytes()
        df = pd.read_csv(
            io.BytesIO(raw),
            compression="gzip",
            usecols=["player_id", "date", "goals", "assists", "yellow_cards", "minutes_played"],
        )
    except Exception as e:
        logger.debug("Player appearance stats unavailable: %s", e)
        _APPEARANCES_CACHE = {}
        _APPEARANCES_AT = time.time()
        return {}

    since = str(_acfg("since", "2023-08-01"))
    df = df[df["date"] >= since]
    if df.empty:
        _APPEARANCES_CACHE = {}
        _APPEARANCES_AT = time.time()
        return {}

    df = df.fillna({"goals": 0, "assists": 0, "yellow_cards": 0, "minutes_played": 0})
    grp = df.groupby("player_id").agg(
        goals=("goals", "sum"),
        assists=("assists", "sum"),
        yellow=("yellow_cards", "sum"),
        minutes=("minutes_played", "sum"),
    )
    out = {
        int(pid): (float(r.goals), float(r.assists), float(r.yellow), float(r.minutes), 1.0)
        for pid, r in grp.iterrows()
    }
    _APPEARANCES_CACHE = out
    _APPEARANCES_AT = time.time()
    return out


@dataclass
class PlayerPropProfile:
    name: str
    team: str
    position: str
    shots: float
    sot: float
    tackles: float
    saves: float
    yellow: float
    minutes_weight: float = 1.0
    has_appearance_data: bool = False


def _player_name(rec: Dict[str, Any]) -> str:
    for col in ("name", "player_name"):
        if rec.get(col):
            return str(rec[col]).strip()
    first = str(rec.get("first_name", "") or "").strip()
    last = str(rec.get("last_name", "") or "").strip()
    return f"{first} {last}".strip() or "?"


def _norm_unavailable(names: Optional[List[str]]) -> set:
    if not names:
        return set()
    return {n.lower().strip() for n in names if n}


def squad_player_profiles(
    team: str,
    *,
    team_shots: float = 9.0,
    opponent_shots: float = 9.0,
    unavailable: Optional[List[str]] = None,
    as_of=None,
) -> List[PlayerPropProfile]:
    """Per-player expected counts for one 90-min match."""
    from ingestion.squad_value import _top_squad_players

    squad = _top_squad_players(team, as_of=as_of)
    if squad.empty:
        return []

    apps = _load_appearance_totals()
    min_minutes = float(get_config("squad_value.attacking.min_minutes", 600))
    yellow_blend = float(_cfg("yellow_blend", 0.65))
    rate_blend = float(get_config("betting.player_rates.prior_blend", 0.70))
    ga_scale = float(_cfg("attack_output_scale", 0.35))
    value_scale = float(_cfg("value_scale", 0.18))
    sot_finisher_w = float(_cfg("sot_finisher_weight", 0.25))
    tackle_def_w = float(_cfg("tackle_defender_weight", 0.20))
    save_rate = float(_cfg("gk_save_rate", 0.68))
    sot_per_shot = float(_cfg("sot_per_shot_base", 0.34))
    out_names = _norm_unavailable(unavailable)

    player_rates: Dict[str, Any] = {}
    try:
        from ingestion.player_rates import team_player_rates
        player_rates = team_player_rates(team, before_date=as_of)
    except Exception as e:
        logger.debug("Player rates unavailable for %s: %s", team, e)

    raw_rows: List[Dict[str, Any]] = []
    for rec in squad.to_dict("records"):
        name = _player_name(rec)
        if name.lower().strip() in out_names:
            continue
        pid = rec.get("player_id")
        try:
            pid_i = int(pid) if pid is not None and not (isinstance(pid, float) and math.isnan(pid)) else None
        except (TypeError, ValueError):
            pid_i = None

        bucket = _position_bucket(rec.get("position"), rec.get("sub_position"))
        prior = _POSITION_PRIORS[bucket]
        has_data = False
        g90 = a90 = y90 = 0.0
        if pid_i is not None and pid_i in apps:
            goals, assists, yellow, mins, _ = apps[pid_i]
            if mins >= min_minutes:
                has_data = True
                g90 = goals * 90.0 / mins
                a90 = assists * 90.0 / mins
                y90 = yellow * 90.0 / mins

        ga_factor = 1.0 + ga_scale * (g90 + 0.6 * a90 - 0.35)
        ga_factor = max(0.65, min(1.55, ga_factor))
        val = float(rec.get("market_value_in_eur") or 0)
        val_factor = 1.0 + value_scale * math.log1p(val / 5_000_000.0)
        val_factor = max(0.85, min(1.35, val_factor))

        rate_row = player_rates.get(name.lower().strip())
        has_rates = rate_row is not None and getattr(rate_row, "has_rates", False)

        shots = prior["shots"] * ga_factor * val_factor
        sot_rate = sot_per_shot + sot_finisher_w * min(g90, 0.8)
        sot_rate = max(0.18, min(0.62, sot_rate))
        sot = shots * sot_rate
        tackles = prior["tackles"] * (1.0 + tackle_def_w if bucket == "Defender" else 1.0)
        if bucket == "Midfield":
            tackles *= 1.0 + 0.08 * ga_factor

        if rate_row is not None:
            if rate_row.shots_pg > 0:
                shots = (1.0 - rate_blend) * shots + rate_blend * rate_row.shots_pg
            if rate_row.sot_pg > 0:
                sot = (1.0 - rate_blend) * sot + rate_blend * rate_row.sot_pg
            elif rate_row.shots_pg > 0:
                sot = shots * sot_rate
            if rate_row.tackles_pg > 0:
                tackles = (1.0 - rate_blend) * tackles + rate_blend * rate_row.tackles_pg
            if rate_row.yellow_pg > 0 and has_data:
                y90 = (1.0 - rate_blend) * y90 + rate_blend * rate_row.yellow_pg
            elif rate_row.yellow_pg > 0:
                y90 = rate_row.yellow_pg
                has_data = True

        yellow = (1.0 - yellow_blend) * prior["yellow"] + yellow_blend * y90 if has_data else prior["yellow"]
        yellow = max(0.04, min(0.55, yellow))

        mins_weight = 0.55
        if pid_i is not None and pid_i in apps:
            _, _, _, mins, _ = apps[pid_i]
            if mins >= min_minutes:
                mins_weight = max(0.55, min(1.0, 0.55 + 0.45 * (mins / 2000.0)))
        if val >= 20_000_000:
            mins_weight = min(1.0, mins_weight + 0.08)

        saves = 0.0
        if bucket == "Goalkeeper":
            opp_sot = opponent_shots * sot_per_shot
            saves = opp_sot * save_rate * val_factor

        raw_rows.append({
            "name": name,
            "bucket": bucket,
            "shots": shots,
            "sot": sot,
            "tackles": tackles,
            "saves": saves,
            "yellow": yellow,
            "has_data": has_data or has_rates,
            "minutes_weight": mins_weight,
            "g90": g90,
        })

    if not raw_rows:
        return []

    shot_sum = sum(r["shots"] for r in raw_rows if r["bucket"] != "Goalkeeper") or 1.0
    scale = max(0.5, min(2.2, team_shots / shot_sum))
    profiles: List[PlayerPropProfile] = []
    for r in raw_rows:
        if r["bucket"] == "Goalkeeper":
            sh, so = 0.0, 0.0
            tk = r["tackles"]
            sv = r["saves"]
        else:
            sh = r["shots"] * scale * r["minutes_weight"]
            so = r["sot"] * scale * r["minutes_weight"]
            tk = r["tackles"] * (0.9 + 0.1 * scale)
            sv = 0.0
        profiles.append(
            PlayerPropProfile(
                name=r["name"],
                team=team,
                position=r["bucket"],
                shots=round(sh, 3),
                sot=round(so, 3),
                tackles=round(tk, 3),
                saves=round(sv, 3),
                yellow=round(r["yellow"], 3),
                minutes_weight=r["minutes_weight"],
                has_appearance_data=r["has_data"],
            )
        )
    return profiles


def _prob_at_least_one(lam: float) -> float:
    lam = max(float(lam), 0.0)
    if lam <= 0:
        return 0.0
    return float(1.0 - np.exp(-lam))


def _pick_for_player(
    profile: PlayerPropProfile,
    stat_key: str,
    *,
    line: float,
    aligned: bool,
    alignment_note: str,
    min_prob: float = 0.0,
) -> Optional[Any]:
    from models.betting_analysis import _make_pick

    lam_map = {
        "shots": profile.shots,
        "sot": profile.sot,
        "tackles": profile.tackles,
        "saves": profile.saves,
        "yellow": profile.yellow,
    }
    lam = lam_map.get(stat_key, 0.0)
    if line == 0.5:
        prob = _prob_at_least_one(lam)
        sel_suffix = "Over 0.5"
    else:
        prob = float(1.0 - poisson_tail(lam, int(line)))
        sel_suffix = f"Over {line:g}"

    shrink = float(_cfg("prob_shrink", 0.10))
    prob = 0.5 + (prob - 0.5) * (1.0 - shrink)
    max_prob = float(_cfg("max_pick_prob", 0.72))
    prob = min(prob, max_prob)

    if prob < min_prob:
        return None

    market = _MARKET_LABELS[stat_key]
    selection = f"{profile.name} {sel_suffix}"
    return _make_pick(
        market=market,
        selection=selection,
        model_prob=prob,
        market_prob=0.0,
        decimal_odds=0.0,
        aligned=aligned,
        alignment_note=alignment_note,
    )


def poisson_tail(lam: float, threshold: int) -> float:
    """P(X <= threshold) for Poisson(lam)."""
    from scipy.stats import poisson

    lam = max(float(lam), 0.0)
    return float(poisson.cdf(threshold, lam))


def build_player_prop_picks(
    home: str,
    away: str,
    *,
    model: Any,
    match_stats: Any,
    mu_home: float = 0.0,
    mu_away: float = 0.0,
    unavailable_home: Optional[List[str]] = None,
    unavailable_away: Optional[List[str]] = None,
    match_date=None,
) -> List[Any]:
    """Model-driven player prop picks when squad data exists."""
    if not bool(_cfg("enabled", True)):
        return []

    if match_stats is None:
        return []

    line = float(_cfg("default_line", 0.5))
    max_picks = int(_cfg("max_picks", 4))
    min_prob = float(_cfg("min_pick_prob", 0.54))
    min_separation = float(_cfg("min_top_separation", 0.12))
    markets_enabled = {
        "shots": bool(_cfg("shots_enabled", True)),
        "sot": bool(_cfg("sot_enabled", True)),
        "tackles": bool(_cfg("tackles_enabled", False)),
        "saves": bool(_cfg("saves_enabled", False)),
        "yellow": bool(_cfg("yellow_enabled", False)),
    }

    h_shots = float(getattr(match_stats, "home_shots", 9.0) or 9.0)
    a_shots = float(getattr(match_stats, "away_shots", 9.0) or 9.0)

    home_profiles = squad_player_profiles(
        home, team_shots=h_shots, opponent_shots=a_shots,
        unavailable=unavailable_home, as_of=match_date,
    )
    away_profiles = squad_player_profiles(
        away, team_shots=a_shots, opponent_shots=h_shots,
        unavailable=unavailable_away, as_of=match_date,
    )
    if not home_profiles and not away_profiles:
        return []

    outcome = getattr(model, "outcome", "home")
    if mu_home + mu_away > 0:
        attack_side = "home" if mu_home >= mu_away else "away"
    else:
        attack_side = "home"
    if outcome == "away":
        attack_side = "away"
    elif outcome == "home":
        attack_side = "home"

    picks: List[Any] = []

    def _ranked(profiles: List[PlayerPropProfile], key: str, pool: Optional[List[str]] = None):
        filtered = [p for p in profiles if pool is None or p.position in pool]
        if not filtered:
            filtered = profiles
        return sorted(filtered, key=lambda p: getattr(p, key), reverse=True)

    def _clear_leader(ranked: List[PlayerPropProfile], key: str) -> bool:
        if len(ranked) < 2:
            return True
        top = getattr(ranked[0], key)
        second = getattr(ranked[1], key)
        if top <= 0:
            return False
        return (top - second) / top >= min_separation

    # SOT — primary prop: top finisher on attack side.
    atk_profiles = home_profiles if attack_side == "home" else away_profiles
    if markets_enabled["sot"]:
        ranked = _ranked(atk_profiles, "sot", pool=["Attack", "Midfield"])
        if ranked:
            top = ranked[0]
            pick = _pick_for_player(
                top, "sot", line=line, aligned=True,
                alignment_note="top SOT threat on model attack side",
                min_prob=min_prob,
            )
            if pick:
                picks.append(pick)

    # Shots — same player skipped; needs separation vs #2 to avoid duplicate noise.
    if markets_enabled["shots"]:
        ranked = _ranked(atk_profiles, "shots", pool=["Attack", "Midfield"])
        if ranked and _clear_leader(ranked, "shots"):
            top = ranked[0]
            used_names = {parse_name(p) for p in picks}
            if top.name not in used_names:
                pick = _pick_for_player(
                    top, "shots", line=line, aligned=True,
                    alignment_note="top shot volume on model attack side",
                    min_prob=min_prob,
                )
                if pick:
                    picks.append(pick)

    # Optional secondary SOT on the other side in open games (both teams attack).
    p_draw = float(getattr(model, "p_draw", 0) or 0)
    if markets_enabled["sot"] and p_draw < 0.28 and len(picks) < max_picks:
        other = away_profiles if attack_side == "home" else home_profiles
        ranked = _ranked(other, "sot", pool=["Attack", "Midfield"])
        if ranked and _clear_leader(ranked, "sot"):
            top = ranked[0]
            used_names = {parse_name(p) for p in picks}
            if top.name not in used_names:
                pick = _pick_for_player(
                    top, "sot", line=line, aligned=True,
                    alignment_note="counter SOT threat (open match)",
                    min_prob=min_prob + 0.02,
                )
                if pick:
                    picks.append(pick)

    picks.sort(key=lambda p: -p.model_prob)
    return picks[:max_picks]


def parse_name(pick: Any) -> str:
    from models.betting_analysis import parse_player_prop_selection
    name, _, _ = parse_player_prop_selection(getattr(pick, "selection", ""))
    return name


def merge_player_props_into_analysis(analysis: Any, prop_picks: List[Any]) -> None:
    """Attach player props and refresh recommended picks."""
    if not analysis or not prop_picks:
        return
    existing = {(p.market, p.selection) for p in analysis.picks}
    for p in prop_picks:
        if (p.market, p.selection) not in existing:
            analysis.picks.append(p)
    analysis.picks.sort(key=lambda x: -x.model_prob)
