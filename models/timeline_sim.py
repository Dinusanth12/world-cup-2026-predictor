"""Forward-in-time match simulation — goals, corners, and cards on a timeline.

Uses pre-match Poisson goal rates (lambdas or score-matrix implied means) and
simulates each remaining minute independently. Works from kickoff (minute=0) or
in-play (e.g. 2-2 @ 84'). Corners and cards are Poisson-counted then placed
at random minutes in the remaining period.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from utils import get_config
from models.match_clock import (
    active_play_count,
    active_play_minutes,
    format_match_minute,
    match_length,
    post_break_minute_weights,
    regulation_minutes,
    segment_key,
    segment_labels,
    strategy_meetings,
    breaks_for_timeline,
    timeline_format_note,
    wc2026_format_enabled,
)


def _cfg(key: str, default: Any) -> Any:
    return get_config(f"betting.timeline_sim.{key}", default)


def implied_goal_rates(matrix: np.ndarray) -> Tuple[float, float]:
    """Expected home/away goals from a full-match score matrix."""
    probs = matrix / max(float(matrix.sum()), 1e-12)
    h_idx, a_idx = np.indices(probs.shape)
    mu_h = float((h_idx * probs).sum())
    mu_a = float((a_idx * probs).sum())
    return mu_h, mu_a


def resolve_goal_rates(
    *,
    mu_home: Optional[float] = None,
    mu_away: Optional[float] = None,
    score_matrix: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    if mu_home is not None and mu_away is not None:
        return float(mu_home), float(mu_away)
    if score_matrix is not None and score_matrix.size > 0:
        return implied_goal_rates(score_matrix)
    return 1.2, 1.0


def _regulation_minutes() -> int:
    return regulation_minutes()


def _stoppage_minutes() -> int:
    from models.match_clock import stoppage_minutes as _stop
    return _stop()


def _match_length() -> int:
    return match_length()


def _per_minute_prob(mu: float, active_minute_count: int) -> float:
    n = max(1, int(active_minute_count))
    return min(1.0, max(0.0, float(mu) / n))


def _per_minute_probs(
    mu_home: float,
    mu_away: float,
    minutes: List[int],
) -> Tuple[Dict[int, float], Dict[int, float]]:
    """Spread expected goals across active-play minutes (post-break intensity optional)."""
    if not minutes:
        return {}, {}
    full_active = max(1, active_play_count(1, minutes[-1]))
    frac = len(minutes) / float(full_active)
    mu_h = float(mu_home) * frac
    mu_a = float(mu_away) * frac
    weights = post_break_minute_weights(minutes)
    w_sum = max(sum(weights[m] for m in minutes), 1e-9)
    n = len(minutes)
    p_home: Dict[int, float] = {}
    p_away: Dict[int, float] = {}
    for m in minutes:
        w_norm = weights[m] * n / w_sum
        p_home[m] = min(1.0, max(0.0, (mu_h / n) * w_norm))
        p_away[m] = min(1.0, max(0.0, (mu_a / n) * w_norm))
    return p_home, p_away


def simulate_single_timeline(
    *,
    mu_home: float,
    mu_away: float,
    home_goals: int = 0,
    away_goals: int = 0,
    minute: int = 0,
    period_minutes: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[int, int, List[Dict[str, Any]]]:
    """One run: step through remaining active-play minutes and record goal events."""
    rng = rng or np.random.default_rng()
    end = int(period_minutes if period_minutes is not None else _match_length())
    m0 = max(0, min(int(minute), end))
    h, a = int(home_goals), int(away_goals)
    events: List[Dict[str, Any]] = []

    start = 1 if m0 <= 0 else m0 + 1
    minutes = active_play_minutes(start, end)
    p_home, p_away = _per_minute_probs(mu_home, mu_away, minutes)

    for m in minutes:
        if rng.random() < p_home.get(m, 0.0):
            h += 1
            events.append({"minute": m, "team": "home", "type": "goal", "score_after": (h, a)})
        if rng.random() < p_away.get(m, 0.0):
            a += 1
            events.append({"minute": m, "team": "away", "type": "goal", "score_after": (h, a)})

    return h, a, events


def simulate_final_scores(
    n_sims: int,
    *,
    mu_home: float,
    mu_away: float,
    home_goals: int = 0,
    away_goals: int = 0,
    minute: int = 0,
    period_minutes: int = 90,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized Monte Carlo — final (home, away) goal counts per run."""
    rng = rng or np.random.default_rng()
    end = int(period_minutes)
    m0 = max(0, min(int(minute), end))
    start = 1 if m0 <= 0 else m0 + 1
    remaining_mins = active_play_minutes(start, end)
    remaining = len(remaining_mins)

    if remaining == 0 or n_sims <= 0:
        hh = np.full(max(n_sims, 0), int(home_goals), dtype=int)
        aa = np.full(max(n_sims, 0), int(away_goals), dtype=int)
        return hh, aa

    full_active = max(1, active_play_count(1, end))
    mu_h_rem = float(mu_home) * (remaining / full_active)
    mu_a_rem = float(mu_away) * (remaining / full_active)
    p_h = _per_minute_prob(mu_h_rem, remaining)
    p_a = _per_minute_prob(mu_a_rem, remaining)
    home_adds = rng.random((n_sims, remaining)) < p_h
    away_adds = rng.random((n_sims, remaining)) < p_a
    hh = int(home_goals) + home_adds.sum(axis=1).astype(int)
    aa = int(away_goals) + away_adds.sum(axis=1).astype(int)
    return hh, aa


def format_timeline_sample(
    *,
    home: str,
    away: str,
    home_goals: int,
    away_goals: int,
    minute: int,
    events: List[Dict[str, Any]],
    final_home: int,
    final_away: int,
) -> str:
    """Human-readable one-run timeline, e.g. 84' 2-2 → 87' NED goal → FT 3-2."""
    parts = [f"{minute}' {home_goals}-{away_goals}"]
    h, a = int(home_goals), int(away_goals)
    for ev in events:
        m = int(ev["minute"])
        if ev["team"] == "home":
            h += 1
            parts.append(f"{m}' {home} goal ({h}-{a})")
        else:
            a += 1
            parts.append(f"{m}' {away} goal ({h}-{a})")
    parts.append(f"FT {final_home}-{final_away}")
    return " -> ".join(parts)


def aggregate_timeline_sim(
    *,
    home: str = "",
    away: str = "",
    mu_home: Optional[float] = None,
    mu_away: Optional[float] = None,
    score_matrix: Optional[np.ndarray] = None,
    home_goals: int = 0,
    away_goals: int = 0,
    minute: int = 0,
    period_minutes: int = 90,
    n_sims: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    """Monte Carlo over remaining time; win/draw/loss and score distribution."""
    n_sims = int(n_sims if n_sims is not None else _cfg("n_sims", 10_000))
    mu_h, mu_a = resolve_goal_rates(mu_home=mu_home, mu_away=mu_away, score_matrix=score_matrix)
    rng = rng or np.random.default_rng()

    fh, fa, sample_events = simulate_single_timeline(
        mu_home=mu_h,
        mu_away=mu_a,
        home_goals=home_goals,
        away_goals=away_goals,
        minute=minute,
        period_minutes=period_minutes,
        rng=rng,
    )
    hh, aa = simulate_final_scores(
        n_sims,
        mu_home=mu_h,
        mu_away=mu_a,
        home_goals=home_goals,
        away_goals=away_goals,
        minute=minute,
        period_minutes=period_minutes,
        rng=rng,
    )

    p_home = float((hh > aa).mean())
    p_draw = float((hh == aa).mean())
    p_away = float((hh < aa).mean())
    exp_h = float(hh.mean())
    exp_a = float(aa.mean())

    score_ctr: Counter = Counter(zip(hh.tolist(), aa.tolist()))
    top_scores = [
        (f"{h}-{a}", round(c / n_sims, 4))
        for (h, a), c in score_ctr.most_common(8)
    ]

    from ingestion.live_scores import format_score_line

    score_line = format_score_line(home, away, int(home_goals), int(away_goals))
    timeline_text = format_timeline_sample(
        home=home,
        away=away,
        home_goals=home_goals,
        away_goals=away_goals,
        minute=minute,
        events=sample_events,
        final_home=fh,
        final_away=fa,
    )

    remaining = active_play_count(max(0, min(int(minute), int(period_minutes))) + 1, int(period_minutes))
    return {
        "minute": int(minute),
        "score": f"{home_goals}-{away_goals}",
        "score_line": score_line,
        "p_home_win": round(p_home, 4),
        "p_draw": round(p_draw, 4),
        "p_away_win": round(p_away, 4),
        "exp_final_home": round(exp_h, 2),
        "exp_final_away": round(exp_a, 2),
        "top_final_scores": top_scores[:5],
        "mu_home": round(mu_h, 3),
        "mu_away": round(mu_a, 3),
        "remaining_minutes": remaining,
        "n_sims": n_sims,
        "method": "timeline_monte_carlo",
        "sample_timeline": sample_events,
        "sample_final_score": f"{fh}-{fa}",
        "timeline_text": timeline_text,
        "note": (
            f"Live {score_line} at {minute}' — "
            f"{n_sims:,} timeline sims (mu {mu_h:.2f}-{mu_a:.2f}, {remaining}' left)"
        ),
    }


_EVENT_LABELS = {
    "goal": "Goal",
    "corner": "Corner",
    "yellow": "Yellow card",
    "red": "Red card",
}

_EVENT_ORDER = {"goal": 0, "corner": 1, "yellow": 2, "red": 3}


def _remaining_scale(minute: int, period_minutes: Optional[int] = None) -> float:
    end = int(period_minutes if period_minutes is not None else _match_length())
    m0 = max(0, min(int(minute), end))
    full = max(1, active_play_count(1, end))
    rem = active_play_count(m0 + 1, end)
    return max(0.0, rem / full)


def _poisson_events(
    rng: np.random.Generator,
    rate: float,
    team: str,
    event_type: str,
    minute_start: int,
    period_minutes: Optional[int] = None,
) -> List[Dict[str, Any]]:
    if rate <= 0:
        return []
    n = int(rng.poisson(rate))
    if n <= 0:
        return []
    end = int(period_minutes if period_minutes is not None else _match_length())
    lo = max(1, int(minute_start) + 1)
    active = active_play_minutes(lo, end)
    if not active:
        return []
    replace = n > len(active)
    picks = rng.choice(active, size=n, replace=replace)
    return [{"minute": int(m), "team": team, "type": event_type} for m in picks]


def simulate_full_timeline_single(
    *,
    mu_home: float,
    mu_away: float,
    home_corners: float = 0.0,
    away_corners: float = 0.0,
    home_yellow: float = 0.0,
    away_yellow: float = 0.0,
    home_red: float = 0.0,
    away_red: float = 0.0,
    home_goals: int = 0,
    away_goals: int = 0,
    minute: int = 0,
    period_minutes: Optional[int] = None,
    goals_only: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[int, int, List[Dict[str, Any]]]:
    """One run: goals minute-by-minute; corners/cards only when not goals_only."""
    rng = rng or np.random.default_rng()
    end = int(period_minutes if period_minutes is not None else _match_length())
    m0 = max(0, min(int(minute), end))
    scale = _remaining_scale(m0, end)

    fh, fa, events = simulate_single_timeline(
        mu_home=mu_home,
        mu_away=mu_away,
        home_goals=home_goals,
        away_goals=away_goals,
        minute=minute,
        period_minutes=end,
        rng=rng,
    )

    if not goals_only:
        for team, rate, etype in (
            ("home", home_corners * scale, "corner"),
            ("away", away_corners * scale, "corner"),
            ("home", home_yellow * scale, "yellow"),
            ("away", away_yellow * scale, "yellow"),
        ):
            events.extend(_poisson_events(rng, rate, team, etype, m0, end))

        for team, rate in (("home", home_red * scale), ("away", away_red * scale)):
            if rate > 0 and rng.random() < min(1.0, rate):
                lo = max(1, m0 + 1)
                active = active_play_minutes(lo, end)
                if active:
                    events.append({
                        "minute": int(rng.choice(active)),
                        "team": team,
                        "type": "red",
                    })

    events.sort(key=lambda e: (int(e["minute"]), _EVENT_ORDER.get(e["type"], 9)))
    return fh, fa, events


def _event_label(home: str, away: str, ev: Dict[str, Any]) -> str:
    team_name = home if ev.get("team") == "home" else away
    kind = _EVENT_LABELS.get(str(ev.get("type", "")), str(ev.get("type", "Event")))
    return f"{team_name} {kind.lower()}"


def _format_full_timeline(
    *,
    home: str,
    away: str,
    home_goals: int,
    away_goals: int,
    minute: int,
    events: List[Dict[str, Any]],
    final_home: int,
    final_away: int,
) -> str:
    if minute > 0:
        parts = [f"{format_match_minute(minute)} {home_goals}-{away_goals}"]
    else:
        parts = [f"0' 0-0" if home_goals == 0 and away_goals == 0 else f"0' {home_goals}-{away_goals}"]
    h, a = int(home_goals), int(away_goals)
    for ev in events:
        m = int(ev["minute"])
        clock = format_match_minute(m)
        if ev.get("type") == "goal":
            if ev.get("team") == "home":
                h += 1
            else:
                a += 1
            parts.append(f"{clock} {home if ev.get('team') == 'home' else away} goal ({h}-{a})")
        else:
            parts.append(f"{clock} {_event_label(home, away, ev)}")
    parts.append(f"FT {final_home}-{final_away}")
    return " -> ".join(parts)


def _window_counts(events: List[Dict[str, Any]], period_minutes: Optional[int] = None) -> Dict[str, Dict[str, int]]:
    labels = segment_labels()
    buckets = {k: {"goal": 0, "corner": 0, "yellow": 0, "red": 0} for k in labels}
    for ev in events:
        key = segment_key(int(ev["minute"]))
        if key not in buckets:
            buckets[key] = {"goal": 0, "corner": 0, "yellow": 0, "red": 0}
        et = str(ev.get("type", ""))
        if et in buckets[key]:
            buckets[key][et] += 1
    return buckets


def _outcome_key(home_goals: int, away_goals: int) -> str:
    if home_goals > away_goals:
        return "home"
    if home_goals < away_goals:
        return "away"
    return "draw"


def _synthetic_goal_events(
    *,
    target_home: int,
    target_away: int,
    home_goals: int,
    away_goals: int,
    minute: int,
    period_minutes: int,
    rng: np.random.Generator,
) -> List[Dict[str, Any]]:
    """Build goal events that land on the headline predicted scoreline."""
    need_h = max(0, int(target_home) - int(home_goals))
    need_a = max(0, int(target_away) - int(away_goals))
    end = int(period_minutes)
    start = max(1, int(minute) + 1)
    if start > end or (need_h == 0 and need_a == 0):
        return []

    slots = active_play_minutes(start, end)
    if not slots:
        return []
    rng.shuffle(slots)
    events: List[Dict[str, Any]] = []
    order: List[str] = ["home"] * need_h + ["away"] * need_a
    rng.shuffle(order)
    for i, team in enumerate(order):
        if i >= len(slots):
            break
        events.append({"minute": int(slots[i]), "team": team, "type": "goal"})
    events.sort(key=lambda e: int(e["minute"]))
    return events


def build_event_timeline(
    *,
    home: str,
    away: str,
    mu_home: Optional[float] = None,
    mu_away: Optional[float] = None,
    score_matrix: Optional[np.ndarray] = None,
    match_stats: Optional[Any] = None,
    home_goals: int = 0,
    away_goals: int = 0,
    minute: int = 0,
    period_minutes: Optional[int] = None,
    card_multiplier: float = 1.0,
    goals_only: bool = False,
    n_sims: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
    target_home: Optional[int] = None,
    target_away: Optional[int] = None,
    pick_outcome: Optional[str] = None,
) -> Dict[str, Any]:
    """Representative goal/corner/card timeline from model rates."""
    mu_h, mu_a = resolve_goal_rates(mu_home=mu_home, mu_away=mu_away, score_matrix=score_matrix)
    rng = rng or np.random.default_rng()
    end = int(period_minutes if period_minutes is not None else _match_length())

    hc = ac = hy = ay = hr = ar = 0.0
    if match_stats is not None and not goals_only:
        hc = float(getattr(match_stats, "home_corners", 0) or 0)
        ac = float(getattr(match_stats, "away_corners", 0) or 0)
        hy = float(getattr(match_stats, "home_yellow", 0) or 0) * float(card_multiplier)
        ay = float(getattr(match_stats, "away_yellow", 0) or 0) * float(card_multiplier)
        hr = float(getattr(match_stats, "home_red", 0) or 0) * float(card_multiplier)
        ar = float(getattr(match_stats, "away_red", 0) or 0) * float(card_multiplier)

    n_pool = int(n_sims if n_sims is not None else min(int(_cfg("n_sims", 10_000)), 500))
    try:
        from runtime_perf import is_fast_predict, fast_cfg
        if is_fast_predict():
            cap = int(fast_cfg("timeline_n_sims_cap", 200))
            n_pool = min(n_pool, max(50, cap))
    except Exception:
        pass
    n_pool = max(50, min(n_pool, 500))

    exp_goals = mu_h + mu_a
    exp_corners = hc + ac if not goals_only else 0.0
    exp_cards = (hy + ay + hr + ar) if not goals_only else 0.0

    best: Optional[Tuple[float, int, int, List[Dict[str, Any]]]] = None
    best_exact: Optional[Tuple[float, int, int, List[Dict[str, Any]]]] = None
    for _ in range(n_pool):
        fh, fa, evs = simulate_full_timeline_single(
            mu_home=mu_h,
            mu_away=mu_a,
            home_corners=hc,
            away_corners=ac,
            home_yellow=hy,
            away_yellow=ay,
            home_red=hr,
            away_red=ar,
            home_goals=home_goals,
            away_goals=away_goals,
            minute=minute,
            period_minutes=end,
            goals_only=goals_only,
            rng=rng,
        )
        if pick_outcome and _outcome_key(fh, fa) != pick_outcome:
            continue
        if target_home is not None and target_away is not None:
            if fh != int(target_home) or fa != int(target_away):
                continue
        n_goals = sum(1 for e in evs if e.get("type") == "goal")
        if goals_only:
            dist = abs(n_goals - exp_goals) + 0.2 * abs(
                fh + fa - home_goals - away_goals - exp_goals * _remaining_scale(minute, end)
            )
        else:
            n_corners = sum(1 for e in evs if e.get("type") == "corner")
            n_cards = sum(1 for e in evs if e.get("type") in ("yellow", "red"))
            dist = (
                abs(n_goals - exp_goals)
                + 0.35 * abs(n_corners - exp_corners)
                + 0.5 * abs(n_cards - exp_cards)
                + 0.15 * abs(fh + fa - home_goals - away_goals - exp_goals * _remaining_scale(minute, end))
            )
        row = (dist, fh, fa, evs)
        if target_home is not None and fh == int(target_home) and fa == int(target_away):
            if best_exact is None or dist < best_exact[0]:
                best_exact = row
        if best is None or dist < best[0]:
            best = row

    if best_exact is not None:
        best = best_exact
    elif target_home is not None and target_away is not None and minute == 0:
        # Synthesize a timeline that matches the headline scoreline exactly.
        goal_evs = _synthetic_goal_events(
            target_home=int(target_home),
            target_away=int(target_away),
            home_goals=home_goals,
            away_goals=away_goals,
            minute=minute,
            period_minutes=end,
            rng=rng,
        )
        fh, fa = int(target_home), int(target_away)
        if goals_only:
            events = goal_evs
        else:
            _, _, base_evs = simulate_full_timeline_single(
                mu_home=mu_h, mu_away=mu_a,
                home_corners=hc, away_corners=ac,
                home_yellow=hy, away_yellow=ay,
                home_red=hr, away_red=ar,
                home_goals=home_goals, away_goals=away_goals,
                minute=minute, period_minutes=end,
                goals_only=False, rng=rng,
            )
            non_goals = [e for e in base_evs if e.get("type") != "goal"]
            events = goal_evs + non_goals
            events.sort(key=lambda e: (int(e["minute"]), _EVENT_ORDER.get(e["type"], 9)))
        best = (0.0, fh, fa, events)
    elif best is None:
        # Fallback: single unconstrained sim.
        fh, fa, events = simulate_full_timeline_single(
            mu_home=mu_h, mu_away=mu_a,
            home_corners=hc, away_corners=ac,
            home_yellow=hy, away_yellow=ay,
            home_red=hr, away_red=ar,
            home_goals=home_goals, away_goals=away_goals,
            minute=minute, period_minutes=end,
            goals_only=goals_only, rng=rng,
        )
        best = (0.0, fh, fa, events)

    assert best is not None
    _, fh, fa, events = best

    rows = [
        {
            "minute": int(ev["minute"]),
            "minute_display": format_match_minute(int(ev["minute"])),
            "type": str(ev.get("type", "")),
            "team": home if ev.get("team") == "home" else away,
            "event": _event_label(home, away, ev),
        }
        for ev in events
    ]

    timeline_text = _format_full_timeline(
        home=home,
        away=away,
        home_goals=home_goals,
        away_goals=away_goals,
        minute=minute,
        events=events,
        final_home=fh,
        final_away=fa,
    )

    note = (
        "Pre-match goal timeline — aligned to headline predicted scoreline."
        if goals_only and target_home is not None
        else (
            "Pre-match goal timeline — illustrative minutes from model xG."
            if goals_only
            else "Representative simulation from model rates — aligned to headline score when set."
        )
    )
    fmt_note = timeline_format_note()
    if fmt_note:
        note = f"{note} {fmt_note}"

    meetings = [
        {
            "minute": sm.minute,
            "minute_display": format_match_minute(sm.minute),
            "kind": sm.kind,
            "label": sm.label,
            "duration_min": sm.duration_min,
        }
        for sm in strategy_meetings()
    ]

    return {
        "minute": int(minute),
        "starting_score": f"{home_goals}-{away_goals}",
        "sample_final_score": f"{fh}-{fa}",
        "events": rows,
        "windows": _window_counts(events, end),
        "goals_only": goals_only,
        "match_length": end,
        "wc2026_format": wc2026_format_enabled(),
        "strategy_meetings": meetings,
        "scheduled_breaks": breaks_for_timeline(),
        "active_play_minutes": active_play_count(1, end),
        "expected_totals": {
            "goals": round(exp_goals, 2),
            "corners": round(exp_corners, 1) if not goals_only else None,
            "yellow_cards": round(hy + ay, 2) if not goals_only else None,
            "red_cards": round(hr + ar, 2) if not goals_only else None,
        },
        "timeline_text": timeline_text,
        "method": "event_timeline_mc",
        "n_sims": n_pool,
        "note": note,
    }
