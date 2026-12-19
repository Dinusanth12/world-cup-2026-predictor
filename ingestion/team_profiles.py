"""Unified team for/against betting profiles (ESPN + API-Football)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, List, Optional

from utils import get_config

logger = logging.getLogger(__name__)


@dataclass
class TeamBettingProfile:
    """Recent per-match averages — attacking and defensive tendencies."""

    team: str
    source: str = "none"
    n_matches: int = 0
    gf: float = 0.0
    ga: float = 0.0
    shots_for: float = 0.0
    shots_against: float = 0.0
    sot_for: float = 0.0
    sot_against: float = 0.0
    corners_for: float = 0.0
    corners_against: float = 0.0
    fouls_committed: float = 0.0
    fouls_won: float = 0.0
    yellow_for: float = 0.0
    yellow_against: float = 0.0
    red_for: float = 0.0
    red_against: float = 0.0
    tackles_for: float = 0.0
    tackles_against: float = 0.0

    def to_dict(self) -> dict:
        return {
            "team": self.team,
            "source": self.source,
            "n_matches": self.n_matches,
            "gf": round(self.gf, 2),
            "ga": round(self.ga, 2),
            "shots_for": round(self.shots_for, 1),
            "shots_against": round(self.shots_against, 1),
            "sot_for": round(self.sot_for, 1),
            "sot_against": round(self.sot_against, 1),
            "corners_for": round(self.corners_for, 1),
            "corners_against": round(self.corners_against, 1),
            "fouls_committed": round(self.fouls_committed, 1),
            "fouls_won": round(self.fouls_won, 1),
            "yellow_for": round(self.yellow_for, 2),
            "yellow_against": round(self.yellow_against, 2),
            "red_for": round(self.red_for, 2),
            "red_against": round(self.red_against, 2),
            "tackles_for": round(self.tackles_for, 1),
            "tackles_against": round(self.tackles_against, 1),
        }


def _cfg(key: str, default: Any) -> Any:
    return get_config(f"match_stats.team_profiles.{key}", default)


def _avg_samples(samples: List[Dict[str, float]], key: str) -> float:
    if not samples:
        return 0.0
    return sum(s.get(key, 0.0) for s in samples) / len(samples)


def _profile_from_samples(team: str, samples: List[Dict[str, float]], source: str) -> Optional[TeamBettingProfile]:
    if not samples:
        return None
    return TeamBettingProfile(
        team=team,
        source=source,
        n_matches=len(samples),
        gf=_avg_samples(samples, "gf"),
        ga=_avg_samples(samples, "ga"),
        shots_for=_avg_samples(samples, "shots_for"),
        shots_against=_avg_samples(samples, "shots_against"),
        sot_for=_avg_samples(samples, "sot_for"),
        sot_against=_avg_samples(samples, "sot_against"),
        corners_for=_avg_samples(samples, "corners_for"),
        corners_against=_avg_samples(samples, "corners_against"),
        fouls_committed=_avg_samples(samples, "fouls_committed"),
        fouls_won=_avg_samples(samples, "fouls_won"),
        yellow_for=_avg_samples(samples, "yellow_for"),
        yellow_against=_avg_samples(samples, "yellow_against"),
        red_for=_avg_samples(samples, "red_for"),
        red_against=_avg_samples(samples, "red_against"),
        tackles_for=_avg_samples(samples, "tackles_for"),
        tackles_against=_avg_samples(samples, "tackles_against"),
    )


def _blend_profiles(
    primary: Optional[TeamBettingProfile],
    secondary: Optional[TeamBettingProfile],
    weight: float,
) -> Optional[TeamBettingProfile]:
    if primary is None:
        return secondary
    if secondary is None or weight <= 0:
        return primary
    w = max(0.0, min(1.0, weight))
    src = primary.source if w >= 0.5 else secondary.source
    if primary.n_matches and secondary.n_matches:
        src = f"{primary.source}+{secondary.source}"

    def b(a: float, b_: float) -> float:
        return (1.0 - w) * a + w * b_

    n = int(round((1.0 - w) * primary.n_matches + w * secondary.n_matches))
    return TeamBettingProfile(
        team=primary.team,
        source=src,
        n_matches=max(n, 1),
        gf=b(primary.gf, secondary.gf),
        ga=b(primary.ga, secondary.ga),
        shots_for=b(primary.shots_for, secondary.shots_for),
        shots_against=b(primary.shots_against, secondary.shots_against),
        sot_for=b(primary.sot_for, secondary.sot_for),
        sot_against=b(primary.sot_against, secondary.sot_against),
        corners_for=b(primary.corners_for, secondary.corners_for),
        corners_against=b(primary.corners_against, secondary.corners_against),
        fouls_committed=b(primary.fouls_committed, secondary.fouls_committed),
        fouls_won=b(primary.fouls_won, secondary.fouls_won),
        yellow_for=b(primary.yellow_for, secondary.yellow_for),
        yellow_against=b(primary.yellow_against, secondary.yellow_against),
        red_for=b(primary.red_for, secondary.red_for),
        red_against=b(primary.red_against, secondary.red_against),
        tackles_for=b(primary.tackles_for, secondary.tackles_for),
        tackles_against=b(primary.tackles_against, secondary.tackles_against),
    )


def team_betting_profile(
    team: str,
    before_date: Optional[date] = None,
    hist=None,
) -> Optional[TeamBettingProfile]:
    """Recent for/against profile — ESPN first, API-Football fallback/blend."""
    if not bool(_cfg("enabled", True)):
        return None

    espn_prof: Optional[TeamBettingProfile] = None
    api_prof: Optional[TeamBettingProfile] = None

    try:
        from ingestion.espn_stats import team_betting_profile_espn

        espn_prof = team_betting_profile_espn(team, before_date, hist)
    except Exception as e:
        logger.debug("ESPN team profile skipped for %s: %s", team, e)

    try:
        from ingestion.match_stats import team_betting_profile_api

        api_prof = team_betting_profile_api(team, before_date)
    except Exception as e:
        logger.debug("API team profile skipped for %s: %s", team, e)

    api_w = float(_cfg("api_blend_weight", 0.40))
    if espn_prof and api_prof:
        return _blend_profiles(espn_prof, api_prof, api_w)
    return espn_prof or api_prof


def profile_pair(
    home: str,
    away: str,
    before_date: Optional[date] = None,
    hist=None,
) -> Dict[str, Optional[TeamBettingProfile]]:
    return {
        "home": team_betting_profile(home, before_date, hist),
        "away": team_betting_profile(away, before_date, hist),
    }


def betting_takeaways(
    home: str,
    away: str,
    home_prof: Optional[TeamBettingProfile],
    away_prof: Optional[TeamBettingProfile],
) -> List[str]:
    """Short comparison notes from recent for/against profiles."""
    if not home_prof and not away_prof:
        return []
    notes: List[str] = []

    def _note(team: str, prof: TeamBettingProfile, opp: str, opp_prof: Optional[TeamBettingProfile]):
        if prof.n_matches < 1:
            return
        src = f"{prof.n_matches}g via {prof.source}"
        if prof.shots_for >= 11.0:
            notes.append(f"{team} averages {prof.shots_for:.1f} shots/game ({src})")
        if prof.corners_for >= 5.5:
            notes.append(f"{team} wins {prof.corners_for:.1f} corners/game ({src})")
        if prof.fouls_committed >= 13.0:
            notes.append(f"{team} commits {prof.fouls_committed:.1f} fouls/game ({src})")
        if prof.yellow_for >= 2.0:
            notes.append(f"{team} picks up {prof.yellow_for:.1f} yellows/game ({src})")
        if opp_prof and prof.shots_for > opp_prof.shots_against + 1.5:
            notes.append(f"{team} attack ({prof.shots_for:.1f} SFG) vs {opp} defense ({opp_prof.shots_against:.1f} SAG)")

    if home_prof:
        _note(home, home_prof, away, away_prof)
    if away_prof:
        _note(away, away_prof, home, home_prof)

    return notes[:5]
