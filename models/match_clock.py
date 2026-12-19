"""WC 2026 match clock — hydration breaks and coach strategy windows.

FIFA World Cup 2026 mandates a 3-minute hydration break ~22 minutes into each
half (match clock ~22' and ~67'). Coaches use these pauses for tactical resets,
alongside the traditional halftime meeting (~45').

The displayed match minute keeps running; lost time is added to stoppage.
Timeline simulation treats break minutes as dead-ball (no goals/corners/cards).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from utils import get_config


def _cfg(key: str, default: Any) -> Any:
    return get_config(f"betting.timeline_sim.{key}", default)


def wc2026_format_enabled() -> bool:
    return bool(_cfg("wc2026_format", True))


def regulation_minutes() -> int:
    return max(1, int(_cfg("regulation_minutes", 90)))


def stoppage_minutes() -> int:
    return max(0, int(_cfg("stoppage_minutes", 5)))


def match_length() -> int:
    return regulation_minutes() + stoppage_minutes()


def hydration_minute_each_half() -> int:
    """Minutes into each half when the referee stops for hydration (~22')."""
    return max(1, int(_cfg("hydration_minute_each_half", 22)))


def hydration_break_duration() -> int:
    return max(0, int(_cfg("hydration_break_duration", 3)))


def halftime_minute() -> int:
    return max(1, int(_cfg("halftime_minute", 45)))


@dataclass(frozen=True)
class MatchBreak:
    """Scheduled stoppage on the broadcast match clock."""

    minute_start: int
    duration: int
    kind: str
    label: str

    @property
    def minute_end(self) -> int:
        return self.minute_start + max(0, self.duration) - 1

    def minutes(self) -> Set[int]:
        if self.duration <= 0:
            return set()
        return set(range(self.minute_start, self.minute_start + self.duration))


@dataclass(frozen=True)
class StrategyMeeting:
    """Coach tactical reset — hydration break or halftime."""

    minute: int
    kind: str
    label: str
    duration_min: int


def hydration_breaks() -> Tuple[MatchBreak, MatchBreak]:
    """First-half and second-half hydration windows on the match clock."""
    dur = hydration_break_duration()
    h1 = hydration_minute_each_half()
    h2 = halftime_minute() + hydration_minute_each_half()
    return (
        MatchBreak(h1, dur, "hydration", f"Hydration / tactics (~{h1}')"),
        MatchBreak(h2, dur, "hydration", f"Hydration / tactics (~{h2}')"),
    )


def strategy_meetings() -> List[StrategyMeeting]:
    """Three coach reset points: two hydration breaks + halftime."""
    h1, h2 = hydration_breaks()
    ht_dur = max(0, int(_cfg("halftime_duration_min", 15)))
    return [
        StrategyMeeting(h1.minute_start, "hydration", h1.label, h1.duration),
        StrategyMeeting(halftime_minute(), "halftime", "Halftime tactics (~45')", ht_dur),
        StrategyMeeting(h2.minute_start, "hydration", h2.label, h2.duration),
    ]


def dead_ball_minutes(*, through: Optional[int] = None) -> Set[int]:
    """Match-clock minutes with no in-play events (hydration only; HT is between 45→46)."""
    if not wc2026_format_enabled():
        return set()
    out: Set[int] = set()
    for br in hydration_breaks():
        out.update(br.minutes())
    if through is not None:
        out = {m for m in out if m <= int(through)}
    return out


def active_play_minutes(
    start: int = 1,
    end: Optional[int] = None,
) -> List[int]:
    """Minutes where goals/corners/cards may occur."""
    end = int(end if end is not None else match_length())
    lo = max(1, int(start))
    dead = dead_ball_minutes(through=end)
    return [m for m in range(lo, end + 1) if m not in dead]


def active_play_count(start: int = 1, end: Optional[int] = None) -> int:
    return len(active_play_minutes(start, end))


def segment_labels() -> List[str]:
    if wc2026_format_enabled():
        h1 = hydration_minute_each_half()
        h1_end = h1 + hydration_break_duration() - 1
        h2 = halftime_minute() + hydration_minute_each_half()
        h2_end = h2 + hydration_break_duration() - 1
        return [
            f"0-{h1 - 1}",
            f"{h1_end + 1}-45",
            f"46-{h2 - 1}",
            f"{h2_end + 1}-90",
            "90+",
        ]
    return ["0-15", "16-30", "31-45", "46-60", "61-75", "76-90", "90+"]


def segment_key(minute: int) -> str:
    """Bucket a match minute into a phase window."""
    m = int(minute)
    reg = regulation_minutes()
    if wc2026_format_enabled():
        h1 = hydration_minute_each_half()
        skip = hydration_break_duration()
        h2 = halftime_minute() + h1
        if m <= h1 - 1:
            return f"0-{h1 - 1}"
        if m <= reg // 2:
            return f"{h1 + skip}-45"
        if m <= h2 - 1:
            return f"46-{h2 - 1}"
        if m <= reg:
            return f"{h2 + skip}-90"
        return "90+"
    if m <= 15:
        return "0-15"
    if m <= 30:
        return "16-30"
    if m <= 45:
        return "31-45"
    if m <= 60:
        return "46-60"
    if m <= 75:
        return "61-75"
    if m <= reg:
        return "76-90"
    return "90+"


def format_match_minute(m: int) -> str:
    """Display clock: 0', 22' ☕, 45' HT, 67' ☕, 90+3', etc."""
    m = int(m)
    if m <= 0:
        return "0'"
    reg = regulation_minutes()
    if m <= reg:
        base = f"{m}'"
    else:
        base = f"90+{m - reg}'" if m > reg else f"{reg}'"
    if wc2026_format_enabled():
        for br in hydration_breaks():
            if m in br.minutes():
                return f"{base} (hydration)"
        if m == halftime_minute():
            return f"{base} HT"
    return base


def timeline_format_note() -> str:
    if not wc2026_format_enabled():
        return ""
    h1, h2 = hydration_breaks()
    return (
        f"WC 2026 clock: 3-min hydration at ~{h1.minute_start}' and ~{h2.minute_start}' "
        f"(three coach meetings including halftime ~{halftime_minute()}'). "
        "Break minutes are dead-ball; time is added to stoppage."
    )


def breaks_for_timeline() -> List[Dict[str, Any]]:
    """Break markers for GUI / timeline tables."""
    if not wc2026_format_enabled():
        return []
    rows: List[Dict[str, Any]] = []
    for br in hydration_breaks():
        rows.append({
            "minute": br.minute_start,
            "minute_display": format_match_minute(br.minute_start),
            "type": "break",
            "kind": br.kind,
            "team": "",
            "event": br.label,
            "duration_min": br.duration,
        })
    rows.append({
        "minute": halftime_minute(),
        "minute_display": f"{halftime_minute()}' HT",
        "type": "break",
        "kind": "halftime",
        "team": "",
        "event": "Halftime — full tactical reset",
        "duration_min": int(_cfg("halftime_duration_min", 15)),
    })
    return rows


def post_break_minute_weights(
    minutes: Sequence[int],
) -> Dict[int, float]:
    """Optional intensity bump in the ~10' after each strategy meeting."""
    if not bool(_cfg("post_break_intensity_enabled", True)):
        return {int(m): 1.0 for m in minutes}
    boost = float(_cfg("post_break_mu_mult", 1.04))
    window = max(1, int(_cfg("post_break_window_minutes", 10)))
    weights = {int(m): 1.0 for m in minutes}
    if not wc2026_format_enabled():
        return weights
    meeting_minutes = [halftime_minute()]
    for br in hydration_breaks():
        meeting_minutes.append(br.minute_start + br.duration - 1)
    for anchor in meeting_minutes:
        for m in minutes:
            if anchor < m <= anchor + window:
                weights[m] = max(weights[m], boost)
    return weights
