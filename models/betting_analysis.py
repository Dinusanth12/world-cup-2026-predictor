"""Model-driven betting analysis — picks aligned to headline prediction."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from utils import get_config


@dataclass
class BettingPick:
    market: str
    selection: str
    model_prob: float
    market_prob: float
    decimal_odds: float
    edge_pct: float
    ev_per_unit: float
    rating: str = ""
    aligned: bool = True
    alignment_note: str = ""

    def to_dict(self) -> dict:
        return {
            "market": self.market,
            "selection": self.selection,
            "model_prob": round(self.model_prob, 4),
            "market_prob": round(self.market_prob, 4),
            "decimal_odds": round(self.decimal_odds, 3),
            "edge_pct": round(self.edge_pct, 2),
            "ev_per_unit": round(self.ev_per_unit, 4),
            "rating": self.rating,
            "aligned": self.aligned,
            "alignment_note": self.alignment_note,
        }


@dataclass
class ParlayBet:
    legs: List[Dict[str, Any]]
    combined_odds: float
    model_prob: float
    edge_pct: float
    n_legs: int

    def to_dict(self) -> dict:
        return {
            "legs": self.legs,
            "combined_odds": round(self.combined_odds, 2),
            "model_prob": round(self.model_prob, 4),
            "edge_pct": round(self.edge_pct, 2),
            "n_legs": self.n_legs,
        }


@dataclass
class ModelPrediction:
    """Headline model direction used for aligned picks."""
    outcome: str  # home | draw | away
    pred_home: int
    pred_away: int
    label: str = ""
    supports_text: str = ""

    @property
    def pred_total(self) -> int:
        return self.pred_home + self.pred_away

    @property
    def btts_yes(self) -> bool:
        return self.pred_home >= 1 and self.pred_away >= 1


@dataclass
class BettingAnalysis:
    picks: List[BettingPick] = field(default_factory=list)
    recommended: List[BettingPick] = field(default_factory=list)
    contrarian: List[BettingPick] = field(default_factory=list)
    model_probs: Dict[str, float] = field(default_factory=dict)
    market_probs: Dict[str, float] = field(default_factory=dict)
    market_decimals: Dict[str, float] = field(default_factory=dict)
    totals_line: Optional[float] = None
    model_prediction: Optional[ModelPrediction] = None
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "picks": [p.to_dict() for p in self.picks],
            "recommended": [p.to_dict() for p in self.recommended],
            "contrarian": [p.to_dict() for p in self.contrarian],
            "model_probs": self.model_probs,
            "market_probs": self.market_probs,
            "market_decimals": self.market_decimals,
            "totals_line": self.totals_line,
            "model_prediction": {
                "outcome": self.model_prediction.outcome,
                "pred_home": self.model_prediction.pred_home,
                "pred_away": self.model_prediction.pred_away,
                "label": self.model_prediction.label,
                "supports_text": self.model_prediction.supports_text,
            } if self.model_prediction else None,
            "note": self.note,
        }


def _cfg(key: str, default: Any) -> Any:
    return get_config(f"betting.{key}", default)


def _parlay_cfg(key: str, default: Any) -> Any:
    return _cfg(f"parlay.{key}", default)


def _market_decimal(market_lines: Dict[str, Any], key: str) -> float:
    """Best available price across books when configured, else market average."""
    try:
        from ingestion.odds import display_decimal

        dec, _ = display_decimal(market_lines, key)
        if dec and dec > 1.0:
            return float(dec)
    except Exception:
        pass
    if bool(_cfg("use_best_odds", True)):
        best = float(market_lines.get(f"best_decimal_{key}", 0) or 0)
        if best > 1.0:
            return best
    return float(market_lines.get(f"decimal_{key}", 0) or 0)


def fair_odds(model_prob: float) -> float:
    """Model-implied decimal price (1 / win probability)."""
    if model_prob <= 0:
        return 0.0
    return min(50.0, 1.0 / model_prob)


def _confidence_rating(model_prob: float) -> str:
    high = float(_cfg("tier_high_min", 0.68))
    good = float(_cfg("tier_good_min", 0.58))
    lean = float(_cfg("tier_lean_min", 0.50))
    if model_prob >= high:
        return "High"
    if model_prob >= good:
        return "Good"
    if model_prob >= lean:
        return "Lean"
    return ""


def _recommended_tier_only() -> bool:
    return bool(_cfg("recommended_high_tier_only", True))


_STAT_RECOMMENDED_BUCKETS = frozenset({
    "Corners", "Shots", "SOT", "Cards", "Tackles", "Saves", "Goals", "Player props",
})


def _recommended_stat_min_prob() -> float:
    return float(get_config("betting.stat_markets.recommended_min_prob", 0.60))


def _passes_recommended_tier(pick: BettingPick) -> bool:
    """1X2-style markets need High tier; stat/prop markets use a softer floor."""
    if not _recommended_tier_only():
        return True
    bucket = _market_bucket(pick.market)
    if bucket in _STAT_RECOMMENDED_BUCKETS:
        return pick.model_prob >= _recommended_stat_min_prob()
    return _confidence_rating(pick.model_prob) == "High"


def _min_model_prob() -> float:
    return float(_cfg("min_model_prob", 0.62))


def _market_threshold(market: str) -> float:
    """Per-market confidence floor for recommended picks."""
    thresholds = get_config("betting.thresholds", {}) or {}
    bucket = _market_bucket(market)
    if bucket in thresholds:
        return float(thresholds[bucket])
    if market == "1X2":
        return float(thresholds.get("1X2", _min_model_prob()))
    return _min_model_prob()


def _1x2_elo_dr_floor() -> float:
    thresholds = get_config("betting.thresholds", {}) or {}
    return float(thresholds.get("1X2_min_elo_dr", 0.55))


def _1x2_strong_prob() -> float:
    thresholds = get_config("betting.thresholds", {}) or {}
    return float(thresholds.get("1X2_strong_prob", 0.62))


def _passes_threshold(
    pick: BettingPick,
    *,
    toss_up: bool = False,
    elo_dr: Optional[float] = None,
) -> bool:
    if pick.model_prob < _market_threshold(pick.market):
        return False
    if pick.market != "1X2":
        return True
    if toss_up:
        return False
    dr = float(elo_dr) if elo_dr is not None else 0.0
    if dr >= _1x2_elo_dr_floor():
        return True
    return pick.model_prob >= _1x2_strong_prob()


def model_implied_totals_line(mu_home: float, mu_away: float) -> float:
    """Standard O/U line nearest the model expected total goals."""
    total = float(mu_home) + float(mu_away)
    candidates = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    return min(candidates, key=lambda line: abs(total - line))


def headline_aligned_totals(pred_home: int, pred_away: int) -> Tuple[float, str]:
    """O/U line and direction that match the headline predicted scoreline.

    Examples: 1-1 -> Over 1.5; 2-0 -> Over 1.5; 0-0 -> Under 0.5; 3-1 -> Over 2.5.
    """
    candidates = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    total = int(pred_home) + int(pred_away)
    if total == 0:
        return 0.5, "under"
    below = [ln for ln in candidates if total > ln]
    if below:
        return max(below), "over"
    return 5.5, "over"


def _expected_goals_from_matrix(matrix: np.ndarray) -> Tuple[float, float]:
    h_idx, a_idx = np.indices(matrix.shape)
    mu_h = float((h_idx * matrix).sum())
    mu_a = float((a_idx * matrix).sum())
    return mu_h, mu_a


def roi_at_fair_odds(model_prob: float) -> float:
    """Long-run ROI staking at fair decimal odds (break-even by definition)."""
    if model_prob <= 0:
        return 0.0
    return model_prob * fair_odds(model_prob) - 1.0


def win_return_at_fair(model_prob: float) -> float:
    """Profit per unit staked when the bet wins at fair odds."""
    if model_prob <= 0:
        return 0.0
    return fair_odds(model_prob) - 1.0


def kelly_at_odds(model_prob: float, decimal_odds: float) -> float:
    """Full Kelly fraction for a decimal price (0 if non-positive edge)."""
    if decimal_odds <= 1.0 or model_prob <= 0:
        return 0.0
    b = decimal_odds - 1.0
    q = 1.0 - model_prob
    k = (b * model_prob - q) / b
    return max(0.0, min(1.0, k))


def _make_pick(
    *,
    market: str,
    selection: str,
    model_prob: float,
    market_prob: float,
    decimal_odds: float,
    aligned: bool = True,
    alignment_note: str = "",
) -> Optional[BettingPick]:
    """Build a model pick; uses fair odds when books are missing (no value required)."""
    if model_prob < _market_threshold(market):
        return None
    if market_prob <= 0:
        market_prob = model_prob
    if decimal_odds <= 1.0:
        if not bool(_cfg("allow_model_only_picks", True)) or model_prob <= 0:
            return None
        decimal_odds = min(50.0, 1.0 / model_prob)
    ev = model_prob * decimal_odds - 1.0
    return BettingPick(
        market=market,
        selection=selection,
        model_prob=model_prob,
        market_prob=market_prob,
        decimal_odds=decimal_odds,
        edge_pct=ev * 100.0,
        ev_per_unit=ev,
        rating=_confidence_rating(model_prob),
        aligned=aligned,
        alignment_note=alignment_note,
    )


def _market_tier(market: str) -> int:
    """Market priority — lower tier = more specific / preferred when picks overlap."""
    if market == "1X2":
        return 0
    if market == "Double chance":
        return 1
    if market.startswith("O/U") or (market.endswith("O/U") and market != "O/U"):
        return 2
    if market in ("Corners O/U",) or "Corners" in market:
        return 2
    if "Shots" in market or "SOT" in market or "Cards" in market or "Tackles" in market or "Saves" in market:
        return 2
    if market == "BTTS":
        return 3
    if market == "Correct score":
        return 4
    if market.startswith("Player "):
        return 6
    return 5


def _dc_code(selection: str) -> str:
    return selection.upper().replace(" ", "")


def _parse_ou(selection: str, market: str) -> Tuple[Optional[str], Optional[float]]:
    sel = selection.strip()
    if sel.startswith("Over"):
        direction = "over"
        try:
            line = float(sel.replace("Over", "").strip())
        except ValueError:
            line = None
    elif sel.startswith("Under"):
        direction = "under"
        try:
            line = float(sel.replace("Under", "").strip())
        except ValueError:
            line = None
    else:
        return None, None
    if line is None:
        try:
            line = float(market.replace("O/U", "").strip())
        except ValueError:
            pass
    return direction, line


def _parse_score(selection: str) -> Optional[Tuple[int, int]]:
    try:
        h, a = (int(x) for x in selection.split("-"))
        return h, a
    except ValueError:
        return None


def _pick_implies(
    specific: BettingPick,
    general: BettingPick,
    *,
    home: str,
    away: str,
) -> bool:
    """True when a specific-pick win necessarily wins the general pick too."""
    s_mkt, g_mkt = specific.market, general.market
    s_sel, g_sel = specific.selection, general.selection

    if s_mkt == "1X2" and g_mkt == "Double chance":
        dc = _dc_code(g_sel)
        if s_sel == home:
            return dc in {"1X", "12"}
        if s_sel == away:
            return dc in {"X2", "12"}
        if s_sel == "Draw":
            return dc in {"1X", "X2"}
        return False

    if s_mkt == "Correct score" and g_mkt == "1X2":
        score = _parse_score(s_sel)
        if not score:
            return False
        h, a = score
        if g_sel == home:
            return h > a
        if g_sel == away:
            return h < a
        if g_sel == "Draw":
            return h == a
        return False

    if s_mkt == "Correct score" and g_mkt == "Double chance":
        score = _parse_score(s_sel)
        if not score:
            return False
        h, a = score
        dc = _dc_code(g_sel)
        if dc == "1X":
            return h >= a
        if dc == "X2":
            return a >= h
        if dc == "12":
            return h != a
        return False

    if s_mkt == "Correct score" and (g_mkt.startswith("O/U") or "O/U" in g_mkt):
        score = _parse_score(s_sel)
        if not score:
            return False
        total = score[0] + score[1]
        direction, line = _parse_ou(g_sel, g_mkt)
        if direction is None or line is None:
            return False
        if float(line).is_integer():
            return total > line if direction == "over" else total < line
        threshold = int(np.floor(line))
        return total > threshold if direction == "over" else total <= threshold

    if s_mkt == "Correct score" and g_mkt == "BTTS":
        score = _parse_score(s_sel)
        if not score:
            return False
        both = score[0] >= 1 and score[1] >= 1
        return both if g_sel.lower() in ("yes", "y") else not both

    if (s_mkt.startswith("O/U") or "O/U" in s_mkt) and g_mkt == "BTTS":
        direction, line = _parse_ou(s_sel, s_mkt)
        if direction is None or line is None:
            return False
        if g_sel.lower() in ("yes", "y"):
            return direction == "over" and line <= 1.5
        return direction == "under" and line >= 0.5

    return False


def filter_dominated_picks(
    picks: List[BettingPick],
    *,
    home: str,
    away: str,
) -> List[BettingPick]:
    """Drop broader/redundant picks when a higher-priority aligned pick covers them.

    Hierarchy: 1X2 > Double Chance > O/U > BTTS > Correct score. A general pick
    is removed when a strictly higher-priority pick implies it, or when the
    higher-priority pick has a strictly higher model probability for the same
    outcome family (e.g. home 1X2 > DC 1X when probs are inconsistent).
    """
    if len(picks) <= 1:
        return list(picks)

    kept: List[BettingPick] = []
    for weak in picks:
        drop = False
        for strong in picks:
            if strong is weak:
                continue
            if _market_tier(strong.market) >= _market_tier(weak.market):
                continue
            if _pick_implies(strong, weak, home=home, away=away):
                drop = True
                break
            if _pick_implies(weak, strong, home=home, away=away):
                drop = True
                break
            if strong.model_prob > weak.model_prob and (
                _pick_implies(strong, weak, home=home, away=away)
                or _pick_implies(weak, strong, home=home, away=away)
            ):
                drop = True
                break
        if not drop:
            kept.append(weak)
    kept.sort(key=lambda p: -p.model_prob)
    return kept


def filter_recommended(
    picks: List[BettingPick],
    *,
    home: str = "",
    away: str = "",
    toss_up: bool = False,
    elo_dr: Optional[float] = None,
) -> List[BettingPick]:
    """Model picks above per-market confidence threshold, ranked by model probability."""
    out = [
        p for p in picks
        if _passes_threshold(p, toss_up=toss_up, elo_dr=elo_dr) and p.aligned
    ]
    if _recommended_tier_only():
        out = [p for p in out if _confidence_rating(p.model_prob) == "High"]
    if home and away:
        out = filter_dominated_picks(out, home=home, away=away)
    out.sort(key=lambda p: -p.model_prob)
    return out


def _outcome_from_score(home_goals: int, away_goals: int) -> str:
    if home_goals > away_goals:
        return "home"
    if home_goals < away_goals:
        return "away"
    return "draw"


def determine_model_prediction(
    home: str,
    away: str,
    *,
    pred_score_home: Optional[int] = None,
    pred_score_away: Optional[int] = None,
    p_home_model: float = 0.0,
    p_draw_model: float = 0.0,
    p_away_model: float = 0.0,
) -> ModelPrediction:
    """Headline pick from predicted scoreline, else modal 1X2."""
    if pred_score_home is not None and pred_score_away is not None:
        ph, pa = int(pred_score_home), int(pred_score_away)
        outcome = _outcome_from_score(ph, pa)
    else:
        ph, pa = 0, 0
        probs = {"home": p_home_model, "draw": p_draw_model, "away": p_away_model}
        outcome = max(probs, key=probs.get)

    if outcome == "home":
        label = f"{home} to win {ph}-{pa}"
    elif outcome == "away":
        label = f"{away} to win {ph}-{pa}"
    else:
        label = f"Draw {ph}-{pa}"

    return ModelPrediction(
        outcome=outcome,
        pred_home=ph,
        pred_away=pa,
        label=label,
        supports_text=f"Model pick: {label}",
    )


def _totals_direction(pred_total: int, line: float) -> str:
    """Whether the model leans Over or Under vs the market line."""
    line = float(line)
    if line == int(line):
        return "over" if pred_total > line else "under"
    threshold = int(np.floor(line))
    return "over" if pred_total > threshold else "under"


def pick_aligns_with_prediction(
    pick: BettingPick,
    *,
    home: str,
    away: str,
    model: ModelPrediction,
    totals_line: Optional[float] = None,
) -> Tuple[bool, str]:
    """Return (aligned, short reason) for a pick vs headline model."""
    sel = pick.selection
    mkt = pick.market
    outcome = model.outcome

    if mkt == "1X2":
        if outcome == "home" and sel == home:
            return True, "matches model winner"
        if outcome == "draw" and sel == "Draw":
            return True, "matches model draw"
        if outcome == "away" and sel == away:
            return True, "matches model winner"
        return False, "opposes model 1X2"

    if mkt == "Double chance":
        dc = sel.upper().replace(" ", "")
        includes = {
            "home": {"1X", "12"},
            "draw": {"1X", "X2"},
            "away": {"X2", "12"},
        }[outcome]
        if dc in includes:
            return True, "covers model outcome"
        return False, "excludes model outcome"

    if mkt.startswith("O/U ") or mkt == "O/U":
        line = totals_line
        if line is None:
            try:
                line = float(mkt.replace("O/U", "").strip())
            except ValueError:
                return False, "unknown totals line"
        direction = _totals_direction(model.pred_total, float(line))
        if sel.startswith("Over") and direction == "over":
            return True, "matches model goal total"
        if sel.startswith("Under") and direction == "under":
            return True, "matches model goal total"
        return False, "opposes model goal total"

    if mkt == "BTTS":
        want_yes = model.btts_yes
        is_yes = sel.lower() in ("yes", "y")
        if want_yes == is_yes:
            return True, "matches predicted scoring"
        return False, "opposes predicted scoring"

    if mkt == "Correct score":
        try:
            h, a = (int(x) for x in sel.split("-"))
        except ValueError:
            return False, "invalid scoreline"
        if h == model.pred_home and a == model.pred_away:
            return True, "exact predicted score"
        if _outcome_from_score(h, a) == outcome:
            return True, "same result as model"
        return False, "different result than model"

    if mkt.startswith("Player "):
        return bool(getattr(pick, "aligned", True)), getattr(pick, "alignment_note", "") or "player prop"

    if any(k in mkt for k in ("Corners", "Shots", "SOT", "Cards", "Tackles", "Saves")):
        return True, getattr(pick, "alignment_note", "") or "aligned to stat forecast"

    return True, ""


def _market_bucket(market: str) -> str:
    if market == "1X2":
        return "1X2"
    if market.startswith("O/U") and not any(
        k in market for k in ("Corners", "Shots", "SOT", "Cards", "Tackles", "Saves", "goals")
    ):
        return "O/U"
    if "goals O/U" in market:
        return "Goals"
    if "Corners" in market:
        return "Corners"
    if "Shots" in market and "SOT" not in market:
        return "Shots"
    if "SOT" in market:
        return "SOT"
    if "Cards" in market:
        return "Cards"
    if "Tackles" in market:
        return "Tackles"
    if "Saves" in market:
        return "Saves"
    if market.startswith("Player "):
        return "Player props"
    return market


def _is_btts_no(pick: BettingPick) -> bool:
    return pick.market == "BTTS" and pick.selection.strip().lower() in ("no", "n")


def _parlay_eligible(pick: BettingPick) -> bool:
    """Parlay legs: aligned model picks; BTTS No excluded by default."""
    if pick.market.startswith("Player "):
        return False
    if not pick.aligned or pick.model_prob < _min_model_prob():
        return False
    if bool(_parlay_cfg("exclude_btts", False)) and pick.market == "BTTS":
        return False
    if bool(_parlay_cfg("exclude_btts_no", True)) and _is_btts_no(pick):
        return False
    return True


def _same_game_parlay_eligible(pick: BettingPick) -> bool:
    """Same-game parlay legs — match markets + optional player props."""
    if pick.market.startswith("Player "):
        if not bool(_parlay_cfg("same_game_include_player_props", True)):
            return False
        return pick.aligned and pick.model_prob >= _min_model_prob()
    return _parlay_eligible(pick)


def _parlay_from_combo(
    combo: List[Tuple[str, str, BettingPick]],
    *,
    diverse: bool,
) -> Optional[ParlayBet]:
    combined_odds = 1.0
    model_prob = 1.0
    leg_rows = []
    for home, away, pick in combo:
        dec = pick.decimal_odds if pick.decimal_odds > 1 else fair_odds(pick.model_prob)
        combined_odds *= dec
        model_prob *= pick.model_prob
        detail = describe_pick(home, away, pick)
        leg_rows.append({
            "match": detail["match"],
            "bet": detail["bet"],
            "type": detail["type"],
            "selection": pick.selection,
            "market": pick.market,
            "odds": round(dec, 2),
            "fair_odds": round(fair_odds(pick.model_prob), 2),
            "model_prob": round(pick.model_prob, 3),
        })
    if diverse and not _parlay_buckets_diverse(leg_rows):
        return None
    return ParlayBet(
        legs=leg_rows,
        combined_odds=combined_odds,
        model_prob=model_prob,
        edge_pct=0.0,
        n_legs=len(combo),
    )


def select_diverse_aligned_picks(
    picks: List[BettingPick],
    *,
    home: str = "",
    away: str = "",
    max_picks: Optional[int] = None,
    per_market: Optional[int] = None,
    toss_up: bool = False,
    elo_dr: Optional[float] = None,
) -> List[BettingPick]:
    """Up to N aligned picks with coverage across market types, ranked by model prob."""
    max_picks = int(max_picks if max_picks is not None else _cfg("max_picks", 6))
    per_market = int(per_market if per_market is not None else _cfg("max_picks_per_market", 2))
    if not picks:
        return []
    if home and away:
        picks = filter_dominated_picks(picks, home=home, away=away)
    if not picks:
        return []

    by_bucket: Dict[str, List[BettingPick]] = {}
    picks = [p for p in picks if _passes_threshold(p, toss_up=toss_up, elo_dr=elo_dr)]
    picks = [p for p in picks if _passes_recommended_tier(p)]
    for p in picks:
        by_bucket.setdefault(_market_bucket(p.market), []).append(p)
    for bucket in by_bucket.values():
        bucket.sort(key=lambda p: -p.model_prob)

    order = [
        "1X2", "Double chance", "O/U", "Goals", "BTTS",
        "Corners", "Shots", "SOT", "Cards", "Player props",
        "Tackles", "Saves", "Correct score",
    ]
    selected: List[BettingPick] = []
    seen: set = set()

    for _ in range(per_market):
        for key in order:
            pool = by_bucket.get(key, [])
            taken = sum(1 for s in selected if _market_bucket(s.market) == key)
            if taken >= len(pool):
                continue
            candidate = pool[taken]
            cid = (candidate.market, candidate.selection)
            if cid in seen:
                continue
            selected.append(candidate)
            seen.add(cid)
            if len(selected) >= max_picks:
                return selected

    rest = [p for p in picks if (p.market, p.selection) not in seen]
    rest.sort(key=lambda p: -p.model_prob)
    for p in rest:
        if len(selected) >= max_picks:
            break
        key = _market_bucket(p.market)
        if sum(1 for s in selected if _market_bucket(s.market) == key) >= per_market:
            continue
        selected.append(p)
    return selected


def align_picks_with_prediction(
    picks: List[BettingPick],
    *,
    home: str,
    away: str,
    model: ModelPrediction,
    totals_line: Optional[float] = None,
    in_band_only: bool = True,
    toss_up: bool = False,
    elo_dr: Optional[float] = None,
) -> Tuple[List[BettingPick], List[BettingPick]]:
    """Split picks into aligned vs contrarian; stamp alignment on each pick."""
    pool = (
        filter_recommended(
            picks, home=home, away=away, toss_up=toss_up, elo_dr=elo_dr,
        )
        if in_band_only
        else filter_dominated_picks(picks, home=home, away=away)
    )
    aligned: List[BettingPick] = []
    contrarian: List[BettingPick] = []

    for p in pool:
        ok, note = pick_aligns_with_prediction(
            p, home=home, away=away, model=model, totals_line=totals_line,
        )
        tagged = BettingPick(
            market=p.market,
            selection=p.selection,
            model_prob=p.model_prob,
            market_prob=p.market_prob,
            decimal_odds=p.decimal_odds,
            edge_pct=p.edge_pct,
            ev_per_unit=p.ev_per_unit,
            rating=p.rating,
            aligned=ok,
            alignment_note=note if ok else f"contrarian — {note}",
        )
        if ok:
            aligned.append(tagged)
        else:
            contrarian.append(tagged)

    aligned.sort(key=lambda p: -p.model_prob)
    contrarian.sort(key=lambda p: -p.model_prob)
    return aligned, contrarian


_PLAYER_PROP_STAT_LABELS = {
    "Player shots": "Shots",
    "Player shots on target": "Shots on target",
    "Player tackles": "Tackles",
    "Player saves": "Saves (GK)",
    "Player yellow card": "Yellow card",
}

_PLAYER_PROP_LINE_HINT = {
    0.5: "1+ in match",
    1.5: "2+ in match",
    2.5: "3+ in match",
}


def player_prop_stat_label(market: str) -> str:
    return _PLAYER_PROP_STAT_LABELS.get(market, market.replace("Player ", "").strip())


def parse_player_prop_selection(selection: str) -> Tuple[str, str, str]:
    """Return (player_name, line_label, line_hint) e.g. ('Mitoma', 'Over 0.5', '1+ in match')."""
    sel = str(selection or "").strip()
    if " Over " in sel:
        name, rest = sel.rsplit(" Over ", 1)
        name = name.strip()
        try:
            line_val = float(rest.strip())
            hint = _PLAYER_PROP_LINE_HINT.get(line_val, "")
            return name, f"Over {line_val:g}", hint
        except ValueError:
            return name, f"Over {rest.strip()}", ""
    return sel, "", ""


def describe_player_prop(pick: BettingPick) -> Dict[str, str]:
    """Structured labels for player prop picks."""
    stat = player_prop_stat_label(pick.market)
    player, line, hint = parse_player_prop_selection(pick.selection)
    line_display = f"{line} ({hint})" if hint else line
    return {
        "player": player,
        "stat": stat,
        "line": line,
        "line_hint": hint,
        "line_display": line_display,
        "bet": f"{player} · {stat} · {line_display}" if line_display else f"{player} · {stat}",
        "type": f"Player prop · {stat}",
    }


def describe_pick(home: str, away: str, pick: BettingPick) -> Dict[str, str]:
    """Plain-English labels for model picks and parlay legs."""
    sel = pick.selection
    mkt = pick.market
    match = f"{home} vs {away}"

    if mkt == "1X2":
        bet_type = "Match result"
        if sel == "Draw":
            bet = "Draw (90 min)"
        elif sel == home:
            bet = f"{home} to win (90 min)"
        elif sel == away:
            bet = f"{away} to win (90 min)"
        else:
            bet = sel
    elif any(k in mkt for k in ("Corners", "Shots", "SOT", "Cards", "Tackles", "Saves", "goals O/U")):
        stat_name = mkt.replace(" O/U", "").strip()
        bet_type = stat_name
        if sel.startswith("Over"):
            line = sel.replace("Over", "").strip()
            bet = f"Over {line} {stat_name.lower()} in the match"
        elif sel.startswith("Under"):
            line = sel.replace("Under", "").strip()
            bet = f"Under {line} {stat_name.lower()} in the match"
        else:
            bet = f"{stat_name}: {sel}"
    elif mkt.startswith("O/U ") or mkt == "O/U":
        bet_type = "Total goals"
        if sel.startswith("Over"):
            line = sel.replace("Over", "").strip()
            bet = f"Over {line} goals in the match"
        elif sel.startswith("Under"):
            line = sel.replace("Under", "").strip()
            bet = f"Under {line} goals in the match"
        else:
            bet = sel
    elif mkt == "BTTS":
        bet_type = "Both teams score"
        if sel.lower() in ("yes", "y"):
            bet = "Both teams to score — Yes"
        elif sel.lower() in ("no", "n"):
            bet = "Both teams to score — No"
        else:
            bet = f"Both teams to score — {sel}"
    elif mkt == "Double chance":
        bet_type = "Double chance"
        labels = {
            "1X": f"{home} or Draw (90 min)",
            "X2": f"Draw or {away} (90 min)",
            "12": f"{home} or {away} to win (90 min)",
        }
        bet = labels.get(sel.upper().replace(" ", ""), sel)
    elif mkt == "Correct score":
        bet_type = "Correct score"
        bet = f"Exact score {sel} (90 min)"
    elif mkt.startswith("Player "):
        pp = describe_player_prop(pick)
        bet_type = pp["type"]
        bet = pp["bet"]
    else:
        bet_type = mkt
        bet = sel

    align_tag = "aligned" if getattr(pick, "aligned", True) else "contrarian"
    note = getattr(pick, "alignment_note", "") or ""

    return {
        "match": match,
        "bet": bet,
        "type": bet_type,
        "aligned": align_tag,
        "alignment_note": note,
        **({"player": pp["player"], "stat": pp["stat"], "line": pp["line"], "line_display": pp["line_display"]}
           if mkt.startswith("Player ") else {}),
    }


def best_pick_per_match(
    entries: List[Tuple[str, str, BettingPick]],
) -> List[Tuple[str, str, BettingPick]]:
    """One model leg per fixture — highest model confidence, diverse market buckets."""
    return best_model_leg_per_match(entries)


def best_model_leg_per_match(
    entries: List[Tuple[str, str, BettingPick]],
) -> List[Tuple[str, str, BettingPick]]:
    """One parlay leg per match — highest model win % among eligible markets."""
    by_match: Dict[str, List[Tuple[str, str, BettingPick]]] = {}
    for home, away, pick in entries:
        if not _parlay_eligible(pick):
            continue
        by_match.setdefault(f"{home}|{away}", []).append((home, away, pick))

    for key, pool in list(by_match.items()):
        home, away = key.split("|", 1)
        picks = [p for _, _, p in pool]
        filtered = filter_dominated_picks(picks, home=home, away=away)
        keep = {(p.market, p.selection) for p in filtered}
        by_match[key] = [(h, a, p) for h, a, p in pool if (p.market, p.selection) in keep]

    bucket_usage: Counter = Counter()
    legs: List[Tuple[str, str, BettingPick]] = []
    diversify = bool(_parlay_cfg("diverse_markets", _parlay_cfg("diversify_markets", True)))
    tie_pct = float(_parlay_cfg("prob_tie_pct", 3.0)) / 100.0

    for key in sorted(by_match.keys()):
        pool = sorted(by_match[key], key=lambda x: -x[2].model_prob)
        if not pool:
            continue
        chosen = pool[0]
        if diversify and len(pool) > 1:
            best_prob = chosen[2].model_prob
            for candidate in pool:
                if best_prob - candidate[2].model_prob > tie_pct:
                    break
                bucket = _market_bucket(candidate[2].market)
                cur_bucket = _market_bucket(chosen[2].market)
                if bucket_usage[bucket] < bucket_usage[cur_bucket]:
                    chosen = candidate
                elif (
                    bucket_usage[bucket] == bucket_usage[cur_bucket]
                    and candidate[2].model_prob > chosen[2].model_prob
                ):
                    chosen = candidate
        legs.append(chosen)
        bucket_usage[_market_bucket(chosen[2].market)] += 1

    legs.sort(key=lambda x: -x[2].model_prob)
    return legs


def _parlay_buckets_diverse(legs: List[Dict[str, Any]]) -> bool:
    """Require distinct market buckets when parlay has 2+ legs."""
    buckets = [_market_bucket(leg["market"]) for leg in legs]
    if len(buckets) < 2:
        return True
    return len(set(buckets)) >= 2


def explain_parlay_btts_skew(
    pool: List[Tuple[str, str, BettingPick]],
) -> str:
    """Plain-English note when BTTS legs dominate the parlay pool."""
    if not pool or not bool(_parlay_cfg("show_btts_skew_note", True)):
        return ""
    btts = sum(1 for _, _, p in pool if p.market == "BTTS")
    n = len(pool)
    if btts * 2 < n:
        return ""
    pct = 100.0 * btts / n
    return (
        f"Parlays use one model-aligned pick per match. {btts} of {n} legs ({pct:.0f}%) are "
        f"Both teams to score — often No when the model expects a low-scoring scoreline. "
        f"Legs rotate across 1X2 / totals / double chance for diversity."
    )


def select_parlay_leg_per_match(
    entries: List[Tuple[str, str, BettingPick]],
) -> List[Tuple[str, str, BettingPick]]:
    """One leg per fixture for parlays (diverse markets; optional BTTS de-prioritization)."""
    return best_model_leg_per_match(entries)


def build_parlays(
    entries: List[Tuple[str, str, BettingPick]],
) -> List[ParlayBet]:
    """Model-aligned parlays from diverse legs (one per match)."""
    if not bool(_cfg("parlay.enabled", True)):
        return []
    min_legs = int(_cfg("parlay.min_legs", 2))
    max_legs = int(_cfg("parlay.max_legs", 3))
    max_out = int(_cfg("parlay.max_parlays", 5))
    diverse = bool(_parlay_cfg("diverse_markets", _parlay_cfg("diversify_markets", True)))
    max_btts_per = int(_parlay_cfg("max_btts_legs_per_parlay", 0))

    legs = best_model_leg_per_match(entries)
    return _build_parlays_from_legs(
        legs,
        min_legs=min_legs,
        max_legs=max_legs,
        max_out=max_out,
        diverse=diverse,
        max_btts_per=max_btts_per,
    )


def _build_parlays_from_legs(
    legs: List[Tuple[str, str, BettingPick]],
    *,
    min_legs: int,
    max_legs: int,
    max_out: int,
    diverse: bool,
    max_btts_per: int,
    max_player_legs: int = 0,
) -> List[ParlayBet]:
    if len(legs) < min_legs:
        return []

    from itertools import combinations

    parlays: List[ParlayBet] = []
    for n in range(min_legs, min(max_legs, len(legs)) + 1):
        for combo in combinations(legs, n):
            if max_btts_per > 0:
                n_btts = sum(1 for _, _, p in combo if p.market == "BTTS")
                if n_btts > max_btts_per:
                    continue
            if max_player_legs >= 0:
                n_player = sum(1 for _, _, p in combo if p.market.startswith("Player "))
                if n_player > max_player_legs:
                    continue
            pl = _parlay_from_combo(list(combo), diverse=diverse)
            if pl:
                parlays.append(pl)

    parlays.sort(key=lambda p: (-p.model_prob, -p.combined_odds))
    return parlays[:max_out]


def _same_game_min_leg_prob() -> float:
    return float(_parlay_cfg("same_game_min_leg_prob", 0.52))


def build_same_game_parlays(
    home: str,
    away: str,
    picks: List[BettingPick],
    *,
    score_matrix: Optional[np.ndarray] = None,
    mu_home: Optional[float] = None,
    mu_away: Optional[float] = None,
    home_goals: int = 0,
    away_goals: int = 0,
    minute: int = 0,
) -> List[ParlayBet]:
    """Same-fixture parlays (3–4 legs) ranked by Monte Carlo sweet-spot simulation."""
    if not bool(_cfg("parlay.enabled", True)):
        return []
    if not bool(_parlay_cfg("same_game_enabled", True)):
        return []

    min_legs = int(_parlay_cfg("same_game_min_legs", 3))
    max_legs = int(_parlay_cfg("same_game_max_legs", 4))
    min_leg_p = _same_game_min_leg_prob()
    floor_p = float(_parlay_cfg("same_game_min_leg_prob_floor", 0.45))

    def _collect(threshold: float) -> List[BettingPick]:
        raw = [p for p in picks if _same_game_parlay_eligible(p) and p.model_prob >= threshold]
        by_bucket: Dict[str, BettingPick] = {}
        for p in sorted(raw, key=lambda x: -x.model_prob):
            bucket = _market_bucket(p.market)
            if bucket not in by_bucket:
                by_bucket[bucket] = p
        return list(by_bucket.values())

    match_picks = _collect(min_leg_p)
    if len(match_picks) < min_legs:
        match_picks = _collect(floor_p)
    if len(match_picks) < min_legs:
        return []

    seen = set()
    unique: List[BettingPick] = []
    for p in sorted(match_picks, key=lambda x: -x.model_prob):
        key = (p.market, p.selection)
        if key in seen:
            continue
        seen.add(key)
        unique.append(p)

    legs = [(home, away, p) for p in unique]
    max_out = int(_parlay_cfg("same_game_max_parlays", 4))
    diverse = bool(_parlay_cfg("diverse_markets", _parlay_cfg("diversify_markets", True)))
    max_btts = int(_parlay_cfg("max_btts_legs_per_parlay", 0))
    max_player = int(_parlay_cfg("same_game_max_player_legs", 1))

    candidates = _build_parlays_from_legs(
        legs,
        min_legs=min_legs,
        max_legs=max_legs,
        max_out=max_out * 4,
        diverse=diverse,
        max_btts_per=max_btts,
        max_player_legs=max_player,
    )
    if not candidates:
        return []

    if not bool(_parlay_cfg("same_game_sim_enabled", True)) or score_matrix is None:
        return candidates[:max_out]

    from models.sgp_sim import annotate_parlay_sim, score_parlay_for_sgp, simulate_same_game_parlay

    picks_map = {(p.market, p.selection): p for p in unique}
    scored: List[Tuple[float, ParlayBet, float]] = []
    n_sims = int(_parlay_cfg("same_game_sim_n", 8000))
    for pl in candidates:
        leg_picks: List[Tuple[str, str, BettingPick]] = []
        for lg in pl.legs:
            pk = picks_map.get((lg.get("market"), lg.get("selection")))
            if pk is None:
                pk = BettingPick(
                    market=lg.get("market", ""),
                    selection=lg.get("selection", ""),
                    model_prob=float(lg.get("model_prob", 0.5)),
                    market_prob=0.0,
                    decimal_odds=float(lg.get("odds", 2)),
                    edge_pct=0.0,
                    ev_per_unit=0.0,
                )
            leg_picks.append((home, away, pk))
        sim_p = simulate_same_game_parlay(
            leg_picks,
            score_matrix=score_matrix,
            n_sims=n_sims,
            mu_home=mu_home,
            mu_away=mu_away,
            home_goals=home_goals,
            away_goals=away_goals,
            minute=minute,
        )
        sc = score_parlay_for_sgp(sim_p, pl.n_legs, model_prob=pl.model_prob)
        scored.append((sc, pl, sim_p))

    scored.sort(key=lambda x: (-x[0], -x[2]))
    out: List[ParlayBet] = []
    for sc, pl, sim_p in scored:
        if sc < 0 and len(out) >= 1:
            continue
        pl.sim_prob = sim_p  # type: ignore[attr-defined]
        out.append(pl)
        if len(out) >= max_out:
            break
    if not out:
        out = [pl for _, pl, _ in scored[:max_out]]
    return out


def build_parlays_per_game(
    entries: List[Tuple[str, str, BettingPick]],
) -> List[Dict[str, Any]]:
    """Same-game parlay bundles keyed by fixture."""
    by_match: Dict[str, List[BettingPick]] = {}
    homes: Dict[str, str] = {}
    aways: Dict[str, str] = {}
    for home, away, pick in entries:
        key = f"{home}|{away}"
        homes[key] = home
        aways[key] = away
        by_match.setdefault(key, []).append(pick)

    out: List[Dict[str, Any]] = []
    for key, picks in sorted(by_match.items()):
        home, away = homes[key], aways[key]
        parlays = build_same_game_parlays(home, away, picks)
        if not parlays:
            continue
        out.append({
            "home": home,
            "away": away,
            "match": f"{home} vs {away}",
            "parlays": [
                {
                    "n_legs": p.n_legs,
                    "combined_odds": p.combined_odds,
                    "model_prob": p.model_prob,
                    "edge_pct": p.edge_pct,
                    "legs": p.legs,
                    "same_game": True,
                }
                for p in parlays
            ],
        })
    return out


def _prob_over_line(matrix: np.ndarray, line: float) -> float:
    h_idx, a_idx = np.indices(matrix.shape)
    total = h_idx + a_idx
    if float(line).is_integer():
        return float(matrix[total > line].sum())
    return float(matrix[total > int(np.floor(line))].sum())


def _prob_btts(matrix: np.ndarray) -> float:
    h_idx, a_idx = np.indices(matrix.shape)
    return float(matrix[(h_idx >= 1) & (a_idx >= 1)].sum())


def _prob_score(matrix: np.ndarray, home_goals: int, away_goals: int) -> float:
    if home_goals >= matrix.shape[0] or away_goals >= matrix.shape[1]:
        return 0.0
    return float(matrix[home_goals, away_goals])


def build_model_aligned_picks(
    home: str,
    away: str,
    *,
    model: ModelPrediction,
    p_home_model: float,
    p_draw_model: float,
    p_away_model: float,
    market_lines: Dict[str, Any],
    score_matrix: Optional[np.ndarray] = None,
    totals_line: Optional[float] = None,
) -> List[BettingPick]:
    """Derive aligned picks directly from the headline model prediction."""
    labels = {"home": home, "draw": "Draw", "away": away}
    model_probs = {"home": p_home_model, "draw": p_draw_model, "away": p_away_model}
    picks: List[BettingPick] = []

    outcome = model.outcome
    key_1x2 = outcome
    dec = _market_decimal(market_lines, key_1x2)
    mkt_p = float(market_lines.get(f"p_{key_1x2}", 0) or 0)
    pick = _make_pick(
        market="1X2",
        selection=labels[key_1x2],
        model_prob=model_probs[key_1x2],
        market_prob=mkt_p,
        decimal_odds=dec,
        alignment_note="headline 1X2",
    )
    if pick:
        picks.append(pick)

    if totals_line is not None and score_matrix is not None:
        line, direction = headline_aligned_totals(model.pred_home, model.pred_away)
        p_over = _prob_over_line(score_matrix, line)
        p_under = 1.0 - p_over
        if direction == "over":
            sel, prob = f"Over {line:g}", p_over
            mkt_key, dec_key = "over", "over"
        else:
            sel, prob = f"Under {line:g}", p_under
            mkt_key, dec_key = "under", "under"
        dec_ou = _market_decimal(market_lines, dec_key)
        p_mkt = float(market_lines.get(f"p_{mkt_key}", 0) or 0)
        ou_pick = _make_pick(
            market=f"O/U {line:g}",
            selection=sel,
            model_prob=prob,
            market_prob=p_mkt,
            decimal_odds=dec_ou,
            alignment_note=f"aligned to predicted {model.pred_home}-{model.pred_away}",
        )
        if ou_pick:
            picks.append(ou_pick)

    if score_matrix is not None and bool(_cfg("btts_enabled", True)):
        p_btts = _prob_btts(score_matrix)
        sel = "Yes" if model.btts_yes else "No"
        prob = p_btts if model.btts_yes else 1.0 - p_btts
        if model.btts_yes:
            floor = float(_cfg("btts_headline_floor", 0.58))
            prob = max(prob, floor)
        dec_key = "btts_yes" if model.btts_yes else "btts_no"
        dec_btts = _market_decimal(market_lines, dec_key)
        p_btts_mkt = market_lines.get("p_btts")
        p_mkt = float(p_btts_mkt) if p_btts_mkt is not None and model.btts_yes else (
            1.0 - float(p_btts_mkt) if p_btts_mkt is not None else prob
        )
        btts_pick = _make_pick(
            market="BTTS",
            selection=sel,
            model_prob=prob,
            market_prob=p_mkt,
            decimal_odds=dec_btts,
            alignment_note="matches predicted scoring",
        )
        if btts_pick:
            picks.append(btts_pick)

    if bool(_cfg("double_chance_enabled", True)):
        dc_sel = {"home": "1X", "draw": "1X", "away": "X2"}[outcome]
        if outcome == "draw":
            dc_sel = "1X" if p_home_model >= p_away_model else "X2"
        dc_model = {
            "1X": p_home_model + p_draw_model,
            "X2": p_draw_model + p_away_model,
            "12": p_home_model + p_away_model,
        }
        key = dc_sel.lower()
        p_mkt = float(market_lines.get(f"p_{key}", 0) or 0)
        dec = _market_decimal(market_lines, key)
        dc_pick = _make_pick(
            market="Double chance",
            selection=dc_sel,
            model_prob=dc_model[dc_sel],
            market_prob=p_mkt,
            decimal_odds=dec,
            alignment_note="covers model outcome",
        )
        if dc_pick:
            picks.append(dc_pick)

    if score_matrix is not None and bool(_cfg("correct_score_enabled", True)):
        ph, pa = model.pred_home, model.pred_away
        prob = _prob_score(score_matrix, ph, pa)
        market_cs = market_lines.get("correct_scores") or {}
        sel = f"{ph}-{pa}"
        entry = market_cs.get(sel)
        dec = float(entry.get("best_decimal") or entry.get("decimal") or 0) if entry else 0.0
        p_mkt = float(entry.get("p", 0) or 0) if entry else prob
        cs_pick = _make_pick(
            market="Correct score",
            selection=sel,
            model_prob=prob,
            market_prob=p_mkt,
            decimal_odds=dec,
            alignment_note="exact predicted score",
        )
        if cs_pick:
            picks.append(cs_pick)

    picks.sort(key=lambda p: -p.model_prob)
    return picks


def refresh_analysis_recommended(
    analysis: BettingAnalysis,
    *,
    home: str,
    away: str,
    toss_up: bool = False,
    elo_dr: Optional[float] = None,
) -> None:
    """Re-rank recommended picks after stat or player-prop legs are merged."""
    if not analysis or not analysis.picks:
        return
    analysis.recommended = select_diverse_aligned_picks(
        analysis.picks, home=home, away=away, toss_up=toss_up, elo_dr=elo_dr,
    )
    max_picks = int(_cfg("max_picks", 8))
    analysis.picks = sorted(analysis.picks, key=lambda p: -p.model_prob)[: max_picks * 2]


def analyze_betting(
    home: str,
    away: str,
    *,
    p_home_model: float,
    p_draw_model: float,
    p_away_model: float,
    market_lines: Optional[Dict[str, Any]] = None,
    score_matrix: Optional[np.ndarray] = None,
    pred_score_home: Optional[int] = None,
    pred_score_away: Optional[int] = None,
    match_stats: Optional[Any] = None,
    toss_up: bool = False,
    elo_dr: Optional[float] = None,
) -> Optional[BettingAnalysis]:
    """Build model-aligned picks ranked by confidence (odds optional)."""
    if not bool(_cfg("enabled", True)):
        return None

    lines: Dict[str, Any] = dict(market_lines or {})
    mkt_p = {
        "home": float(lines.get("p_home", 0) or 0),
        "draw": float(lines.get("p_draw", 0) or 0),
        "away": float(lines.get("p_away", 0) or 0),
    }
    dec = {
        "home": _market_decimal(lines, "home"),
        "draw": _market_decimal(lines, "draw"),
        "away": _market_decimal(lines, "away"),
    }

    line = lines.get("totals_line")
    if pred_score_home is not None and pred_score_away is not None:
        line, _ = headline_aligned_totals(int(pred_score_home), int(pred_score_away))
        lines["totals_line"] = line
    elif line is None and score_matrix is not None:
        mu_h, mu_a = _expected_goals_from_matrix(score_matrix)
        line = model_implied_totals_line(mu_h, mu_a)
        lines["totals_line"] = line

    model_pred = determine_model_prediction(
        home,
        away,
        pred_score_home=pred_score_home,
        pred_score_away=pred_score_away,
        p_home_model=p_home_model,
        p_draw_model=p_draw_model,
        p_away_model=p_away_model,
    )

    picks = build_model_aligned_picks(
        home,
        away,
        model=model_pred,
        p_home_model=p_home_model,
        p_draw_model=p_draw_model,
        p_away_model=p_away_model,
        market_lines=lines,
        score_matrix=score_matrix,
        totals_line=float(line) if line is not None else None,
    )

    if match_stats is not None:
        from models.stat_markets import build_stat_market_picks

        stat_picks = build_stat_market_picks(match_stats, model_pred)
        existing = {(p.market, p.selection) for p in picks}
        for sp in stat_picks:
            if (sp.market, sp.selection) not in existing:
                picks.append(sp)
        picks.sort(key=lambda p: -p.model_prob)

    recommended = select_diverse_aligned_picks(
        picks, home=home, away=away, toss_up=toss_up, elo_dr=elo_dr,
    )
    recommended.sort(key=lambda p: -p.model_prob)

    max_picks = int(_cfg("max_picks", 8))
    note = ""
    if not recommended and not picks:
        note = "No model picks above confidence threshold for this match."
    elif not recommended and picks:
        note = "Model picks found but none above confidence threshold."
    elif recommended:
        note = model_pred.supports_text

    return BettingAnalysis(
        picks=picks[: max_picks * 3],
        recommended=recommended,
        contrarian=[],
        model_probs={"home": p_home_model, "draw": p_draw_model, "away": p_away_model},
        market_probs=mkt_p,
        market_decimals=dec,
        totals_line=float(line) if line is not None else None,
        model_prediction=model_pred,
        note=note,
    )


def value_adjusted_probs(
    p_home: float,
    p_draw: float,
    p_away: float,
    market_lines: Optional[Dict[str, Any]],
) -> tuple:
    """Model-only — returns raw model probabilities (value blend removed)."""
    return p_home, p_draw, p_away


def pick_outcome_with_value(
    p_home: float,
    p_draw: float,
    p_away: float,
    market_lines: Optional[Dict[str, Any]],
) -> tuple:
    """Model-only — returns modal model outcome."""
    probs = {"home": p_home, "draw": p_draw, "away": p_away}
    return max(probs, key=probs.get), "model"


def best_model_pick(picks: List[BettingPick]) -> Optional[BettingPick]:
    """Highest model-confidence pick."""
    if not picks:
        return None
    return max(picks, key=lambda p: p.model_prob)


def best_value_pick(picks: List[BettingPick]) -> Optional[BettingPick]:
    return best_model_pick(picks)
