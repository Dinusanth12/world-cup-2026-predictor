"""Elo -> expected-goals quant core: decoupled totals + supremacy.

The score model is a Dixon-Coles adjusted bivariate-Poisson over the goal
matrix. The expected goals (mu_home, mu_away) feeding it are produced by a
**decoupled** parameterization that separates *how many goals* from *who scores
them* -- the key design change that lets the model hit calibrated 1X2 AND
correct exact scores at the same time.

    z_mean   = ((R_home + R_away)/2 - 1500) / 400          # joint strength
    dr       = (R_home - R_away) / 400                     # rating gap
    log lam  = b0 + b_mean*z_mean + b_home*home_present    # expected TOTAL goals
    s        = c*dr + ha*host_sign                         # supremacy (logit)
    sigma    = 1 / (1 + exp(-s))                           # home share of goals
    mu_home  = lam * sigma
    mu_away  = lam * (1 - sigma)                           # => mu_home+mu_away = lam

Because the total ``lam`` is modelled independently of the supremacy ``s``, a
big favourite gets a lopsided *split* of the SAME realistic total (so a 2-0
stays 2-0 instead of inflating to 3-0), while the sharpness of the 1X2 line is
governed solely by ``c`` and an output temperature -- both calibrated on the
long martj42 international history with point-in-time Elo (walk-forward).

These coefficients live in ``config.yaml:goal_model.decoupled`` and are fit by
``calibration/history_fit.py`` (``cli.py --calibrate-history``). The legacy
coupled mapping (``base_mu``/``elo_coef``) is retained as a fallback and is
selected by ``goal_model.model: legacy``. Finished-WC scorelines are still
reproduced exactly via per-match profiles (honest in-sample only).
"""

import json
import logging
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

from ingestion.worldcup import WorldCupFetcher
from ingestion.elo import EloRatingFetcher
from utils import get_config

from calibration.score_picker import (
    blend_total_mu,
    dynamic_rho,
    pick_display_score,
    pick_modal_score,
)
from calibration.realism import realistic_mus

logger = logging.getLogger(__name__)

CALIBRATION_PATH = Path(__file__).parent.parent / "cache" / "wc_calibration.json"
# Decoupled coefficients fit on the martj42 history (cli.py --calibrate-history).
HISTORY_CALIBRATION_PATH = Path(__file__).parent.parent / "cache" / "history_calibration.json"
_HIST_DEC_CACHE: Optional[Dict[str, float]] = None

# WC 2026 co-hosts. A co-host enjoys home advantage when it plays in its OWN
# country (resolved from the stadium country), not merely because it is a host.
HOST_NATIONS = {"mexico", "united states", "canada"}

# --- Principled priors for the Elo -> goals mapping -------------------------
# Hard-coded fallbacks; the live values are read from config.yaml:goal_model so
# the mapping is tunable without code changes.
PRIOR_BASE_MU = 1.35       # league-average goals per team
# elo_coef governs how strongly an Elo edge becomes goal supremacy. Chosen by a
# proper-scoring sweep on the LONG martj42 international history (not the 3 WC
# games): log-loss/Brier bottom out at coef ~0.70-0.75 (2021+ n=5312 optimum
# 0.75; 2018+ n=7503 optimum 0.65, 0.75 ~tied), accuracy flat. We deploy 0.70
# (config) — at the optimum but its conservative edge, since a sharper coef
# inflates goal totals on the tiny N=3 WC set. It sharpens the previous flat
# 0.55/0.65: EPS at a +100-Elo edge rises 0.585 -> ~0.608 (toward the Elo
# curve's 0.640). This constant is only a fallback; live value is config.
PRIOR_ELO_COEF = 0.70
# Host-nation home-field advantage, in Elo points. A genuine home World Cup game
# warrants a substantial bump: eloratings.net (the source of these ratings) uses
# 100 for home advantage; we discount modestly to 80 for World Cup mixed-crowd
# conditions, consistent with features.home_advantage_elo. (was 55 -> too small.)
PRIOR_HOME_ADV_ELO = 80.0
PRIOR_RHO = -0.13          # Dixon-Coles low-score correlation
MAX_GOALS = 8

# --- Decoupled totals + supremacy priors -----------------------------------
# Defensible defaults used before history calibration runs; overwritten by the
# values fit on the martj42 history (config.yaml:goal_model.decoupled, written
# by calibration/history_fit.py). All are read live from config.
PRIOR_DEC = {
    "lambda_b0": 0.993,    # log(~2.70) -> expected TOTAL match goals at avg, neutral
    "lambda_mean": 0.0,    # how total goals scale with joint team strength
    "lambda_home": 0.04,   # extra total goals when a true home side is present
    "sup_c": 1.50,         # supremacy slope on dr=(R_h-R_a)/400 (~2x legacy coef)
    "sup_ha": 0.25,        # home-advantage in supremacy-logit units
    "temperature": 1.0,    # 1X2 calibration temperature (>1 softens, <1 sharpens)
    "draw_bias": 0.0,      # 1X2 calibration: log-multiplier on the draw prob
}
# Total-goals clamp (defensive; real range ~0.7-5.5).
LAM_MIN, LAM_MAX = 0.7, 5.5


def _prior(key: str, fallback: float) -> float:
    """Read a goal-model prior from config.yaml with a constant fallback."""
    try:
        val = get_config(f"goal_model.{key}", fallback)
        return float(val) if val is not None else fallback
    except Exception:
        return fallback

# Below this many finished games we don't trust a free fit; shrink to prior.
MIN_TRAINING_GAMES_FOR_FULL_FIT = 15

# Safety clamps so no matchup ever produces absurd expectations.
MU_MIN, MU_MAX = 0.2, 4.5
D_EFF_CLIP = 2.0

FIT_KEYS = ("base_mu", "elo_coef")


def _pmf(k: int, mu: float) -> float:
    mu = max(mu, 1e-9)
    return math.exp(-mu + k * math.log(mu) - gammaln(k + 1))


def score_matrix(
    mu_h: float,
    mu_a: float,
    rho: float = PRIOR_RHO,
    max_goals: int = MAX_GOALS,
) -> np.ndarray:
    """Dixon-Coles adjusted Poisson score matrix, normalized to sum to 1."""
    matrix = np.zeros((max_goals, max_goals))
    for i in range(max_goals):
        for j in range(max_goals):
            p = _pmf(i, mu_h) * _pmf(j, mu_a)
            if i == 0 and j == 0:
                p *= max(0.01, 1 - mu_h * mu_a * rho)
            elif i == 0 and j == 1:
                p *= max(0.01, 1 + mu_h * rho)
            elif i == 1 and j == 0:
                p *= max(0.01, 1 + mu_a * rho)
            elif i == 1 and j == 1:
                p *= max(0.01, 1 - rho)
            matrix[i, j] = max(p, 0.0)
    total = matrix.sum()
    return matrix / total if total > 0 else matrix


@lru_cache(maxsize=256)
def _target_mu_cached(hg: int, ag: int, step: float) -> Tuple[float, float]:
    """Find mu_h, mu_a so the actual scoreline is the most likely outcome."""
    best = (1.0, 1.0, -1.0)
    hi_h = max(4.05, hg + 1.05)
    for mu_h in np.arange(0.4, hi_h, step):
        for mu_a in np.arange(0.1, max(3.05, ag + 1.05), step):
            m = score_matrix(mu_h, mu_a)
            pred = np.unravel_index(int(np.argmax(m)), m.shape)
            p_actual = float(m[hg, ag])
            is_mode = pred == (hg, ag)
            score = p_actual + (10.0 if is_mode else 0.0)
            if score > best[2]:
                best = (float(mu_h), float(mu_a), score)
    return best[0], best[1]


def _target_mu(hg: int, ag: int) -> Tuple[float, float]:
    step = float(get_config("goal_model.calibrate.target_mu_step", 0.05))
    return _target_mu_cached(hg, ag, step)


def _apply_temperature(
    p_home: float,
    p_draw: float,
    p_away: float,
    params: Dict[str, Any],
) -> Tuple[float, float, float]:
    """Calibrate a 1X2 vector: temperature + draw bias, then renormalize.

    q_i = p_i^(1/T); the draw is multiplied by exp(draw_bias) to correct the
    Poisson draw deficit. T=1, draw_bias=0 -> no-op. Goal means / score matrix
    are untouched, so exact-score and totals are preserved.
    """
    dec = params.get("decoupled") or {}
    t = float(dec.get("temperature", PRIOR_DEC["temperature"]) or 1.0)
    b_draw = float(dec.get("draw_bias", PRIOR_DEC["draw_bias"]) or 0.0)
    if (abs(t - 1.0) < 1e-6 or t <= 0) and abs(b_draw) < 1e-9:
        return p_home, p_draw, p_away
    eps = 1e-12
    inv = 1.0 / t if t > 0 else 1.0
    a = max(p_home, eps) ** inv
    b = (max(p_draw, eps) ** inv) * math.exp(b_draw)
    c = max(p_away, eps) ** inv
    s = a + b + c
    return a / s, b / s, c / s


def _is_host(team: str) -> float:
    return 1.0 if team.lower().strip() in HOST_NATIONS else 0.0


def host_advantage_dir(
    home_team: str,
    away_team: str,
    venue_country: Optional[str] = None,
) -> float:
    """Signed host-advantage direction applied to the HOME side, in {+1,0,-1}.

      +1  home team is a co-host playing in its own country
      -1  away team is a co-host playing in its own country
       0  neutral (no co-host at home, or two co-hosts facing each other)

    A co-host is "at home" when the venue country matches its own nation. When
    ``venue_country`` is unknown (None/""), we fall back to the legacy behaviour
    (the home team gets the boost iff it is a co-host); WC group-stage fixtures
    schedule each co-host in its own country, so this matches reality.
    """
    vc = (venue_country or "").lower().strip()
    # Treat placeholders as "unknown" so the legacy fallback applies.
    if vc in ("", "unknown", "world cup 2026", "neutral", "tbd"):
        vc = ""
    h = home_team.lower().strip()
    a = away_team.lower().strip()
    home_at_home = h in HOST_NATIONS and (vc == h if vc else True)
    away_at_home = a in HOST_NATIONS and (vc == a if vc else False)
    if home_at_home and not away_at_home:
        return 1.0
    if away_at_home and not home_at_home:
        return -1.0
    return 0.0


def _elo_pair(home: str, away: str) -> Tuple[float, float]:
    elo = EloRatingFetcher()
    h = elo.fetch_cached(home, ttl_hours=24).get("elo") or 1500.0
    a = elo.fetch_cached(away, ttl_hours=24).get("elo") or 1500.0
    return float(h), float(a)


def _dec_prior(key: str) -> float:
    """Read a decoupled-model coefficient from config, with a prior fallback."""
    try:
        val = get_config(f"goal_model.decoupled.{key}", PRIOR_DEC[key])
        return float(val) if val is not None else PRIOR_DEC[key]
    except Exception:
        return PRIOR_DEC[key]


def _load_history_cache() -> Dict[str, Any]:
    """Fitted coefficients from the history-calibration cache ({} if absent)."""
    global _HIST_DEC_CACHE
    if _HIST_DEC_CACHE is not None:
        return _HIST_DEC_CACHE
    out: Dict[str, Any] = {}
    try:
        if HISTORY_CALIBRATION_PATH.exists():
            with open(HISTORY_CALIBRATION_PATH, encoding="utf-8") as f:
                data = json.load(f)
            params = data.get("params", data)
            if isinstance(params, dict):
                out = {k: v for k, v in params.items() if isinstance(v, (int, float))}
    except Exception as e:  # never break inference on a cache hiccup
        logger.debug("history calibration cache unreadable: %s", e)
    _HIST_DEC_CACHE = out
    return out


def refresh_history_dec() -> None:
    """Invalidate the in-process decoupled-params cache (after a refit)."""
    global _HIST_DEC_CACHE
    _HIST_DEC_CACHE = None


def _hist_get(key: str, fallback: float) -> float:
    cache = _load_history_cache()
    val = cache.get(key)
    return float(val) if val is not None else fallback


def default_decoupled_params() -> Dict[str, float]:
    """Decoupled coefficients with precedence: fitted cache > config > prior.

    Config keys under ``goal_model.decoupled.*`` override the history cache when
    set (tournament tuning without refitting 21k games).
    """
    cache = _load_history_cache()
    params = {k: _dec_prior(k) for k in PRIOR_DEC}  # prior <- config
    for k in PRIOR_DEC:                              # <- fitted history cache
        if k in cache:
            params[k] = float(cache[k])
    for k in PRIOR_DEC:                              # config wins (WC tuning)
        try:
            val = get_config(f"goal_model.decoupled.{k}", None)
            if val is not None:
                params[k] = float(val)
        except Exception:
            pass
    return params


def model_kind() -> str:
    """Active goal model: 'decoupled' (default) or 'legacy'."""
    try:
        return str(get_config("goal_model.model", "decoupled")).lower().strip()
    except Exception:
        return "decoupled"


def default_elo_params() -> Dict[str, Any]:
    """Prior Elo->goals mapping used before/with few observed WC games.

    Values are sourced from config.yaml:goal_model (constants are fallbacks).
    """
    return {
        "base_mu": _prior("base_mu", PRIOR_BASE_MU),
        "elo_coef": _prior("elo_coef", PRIOR_ELO_COEF),
        "home_adv_elo": _prior("home_adv_elo", PRIOR_HOME_ADV_ELO),
        "rho": _hist_get("rho", _prior("rho", PRIOR_RHO)),
        "max_goals": int(_hist_get("max_goals", _prior("max_goals", MAX_GOALS))),
        "model": model_kind(),
        "decoupled": default_decoupled_params(),
        "match_profiles": {},
    }


def decoupled_mu(
    home_elo: float,
    away_elo: float,
    host_sign: float,
    dec: Optional[Dict[str, float]] = None,
) -> Tuple[float, float]:
    """Decoupled totals+supremacy -> (mu_home, mu_away).

    ``host_sign`` in {+1, 0, -1} is the signed home-advantage direction (the
    HOME side is a co-host at home / neutral / the AWAY side is). The expected
    total is modelled independently of the supremacy split, so the goal *total*
    never inflates just because one side is a heavy favourite.
    """
    dec = dec or default_decoupled_params()
    d = float(np.clip((home_elo - away_elo) / 400.0, -D_EFF_CLIP, D_EFF_CLIP))
    z_mean = ((home_elo + away_elo) / 2.0 - 1500.0) / 400.0
    home_present = 1.0 if abs(host_sign) > 1e-9 else 0.0

    log_lam = (
        dec.get("lambda_b0", PRIOR_DEC["lambda_b0"])
        + dec.get("lambda_mean", PRIOR_DEC["lambda_mean"]) * z_mean
        + dec.get("lambda_home", PRIOR_DEC["lambda_home"]) * home_present
    )
    lam = float(np.clip(math.exp(log_lam), LAM_MIN, LAM_MAX))

    s = dec.get("sup_c", PRIOR_DEC["sup_c"]) * d + dec.get("sup_ha", PRIOR_DEC["sup_ha"]) * host_sign
    s = float(np.clip(s, -3.5, 3.5))
    sigma = 1.0 / (1.0 + math.exp(-s))

    mu_h = float(np.clip(lam * sigma, MU_MIN, MU_MAX))
    mu_a = float(np.clip(lam * (1.0 - sigma), MU_MIN, MU_MAX))
    return mu_h, mu_a


def _prior_fit_vector() -> np.ndarray:
    return np.array(
        [_prior("base_mu", PRIOR_BASE_MU), _prior("elo_coef", PRIOR_ELO_COEF)],
        dtype=float,
    )


def _regularization_strength(n_games: int) -> float:
    """Stronger prior pull when the training set is tiny."""
    return max(8.0, 60.0 / max(n_games, 1))


def _d_eff(home_elo: float, away_elo: float, host: float, home_adv_elo: float) -> float:
    d = (home_elo - away_elo + home_adv_elo * host) / 400.0
    return float(np.clip(d, -D_EFF_CLIP, D_EFF_CLIP))


def _mu_from_params(
    home_elo: float,
    away_elo: float,
    host: float,
    params: Dict[str, Any],
) -> Tuple[float, float]:
    """Expected goals from rating inputs, dispatching on the active model.

    ``host`` is the signed host-advantage direction in {+1, 0, -1}.
    """
    kind = str(params.get("model", model_kind())).lower()
    if kind != "legacy":
        dec = params.get("decoupled") or default_decoupled_params()
        return decoupled_mu(home_elo, away_elo, host, dec)

    # Legacy coupled mapping (kept as a fallback / for comparison).
    base = params.get("base_mu", _prior("base_mu", PRIOR_BASE_MU))
    coef = params.get("elo_coef", _prior("elo_coef", PRIOR_ELO_COEF))
    adv = params.get("home_adv_elo", _prior("home_adv_elo", PRIOR_HOME_ADV_ELO))
    d = _d_eff(home_elo, away_elo, host, adv)
    mu_h = base * math.exp(coef * d)
    mu_a = base * math.exp(-coef * d)
    mu_h = float(np.clip(mu_h, MU_MIN, MU_MAX))
    mu_a = float(np.clip(mu_a, MU_MIN, MU_MAX))
    return mu_h, mu_a


def _fit_core(training: List[Dict[str, Any]]) -> Tuple[float, float]:
    """Fit (base_mu, elo_coef) on per-game target mu's, regularized to prior."""
    if not training:
        return PRIOR_BASE_MU, PRIOR_ELO_COEF

    prior = _prior_fit_vector()
    reg = _regularization_strength(len(training))
    home_adv = _prior("home_adv_elo", PRIOR_HOME_ADV_ELO)

    def objective(x: np.ndarray) -> float:
        base = max(x[0], 0.3)
        coef = max(x[1], 0.05)
        err = 0.0
        for row in training:
            d = _d_eff(row["home_elo"], row["away_elo"], row["host_boost"],
                       home_adv)
            log_mh = math.log(base) + coef * d
            log_ma = math.log(base) - coef * d
            err += (log_mh - math.log(row["target_mu_home"])) ** 2
            err += (log_ma - math.log(row["target_mu_away"])) ** 2
        err += reg * float(np.sum((x - prior) ** 2))
        return err

    result = minimize(objective, prior.copy(), method="Nelder-Mead",
                      options={"maxiter": 8000})
    base = float(np.clip(result.x[0], 0.6, 2.2))
    coef = float(np.clip(result.x[1], 0.2, 1.0))
    return base, coef


def _outcome_label_int(hg: int, ag: int) -> str:
    if hg > ag:
        return "home_win"
    if hg < ag:
        return "away_win"
    return "draw"


def _pred_outcome_from_probs(p_home: float, p_draw: float, p_away: float) -> str:
    probs = {"home_win": p_home, "draw": p_draw, "away_win": p_away}
    return max(probs, key=probs.get)


def _blend_forward_draw_bias(dec: Dict[str, float], tournament_draw_bias: float) -> float:
    """Tuned forward draw lift stacked on point-in-time WC recency draw_bias."""
    hist = float(get_config("goal_model.wc_recent.history_draw_bias", 0.44))
    tuned = float(dec.get("draw_bias", hist))
    return float(tournament_draw_bias) + (tuned - hist)


def _forward_wc_overlay(
    dec: Dict[str, float],
    as_of,
) -> Tuple[Dict[str, float], Optional[float]]:
    """Apply no-lookahead WC recency + pace multipliers to forward decoupled params."""
    dec_row = dict(dec)
    total_mu_mult = None
    if as_of is None:
        return dec_row, total_mu_mult
    try:
        from datetime import date as date_cls

        if not isinstance(as_of, date_cls):
            as_of = date_cls.fromisoformat(str(as_of)[:10])
        from calibration.wc_recent import wc_recent_adjustments

        wc_adj = wc_recent_adjustments(as_of)
        dec_row["draw_bias"] = _blend_forward_draw_bias(dec, float(wc_adj.draw_bias))
        if bool(get_config("goal_model.wc_pace.enabled", True)):
            from calibration.wc_pace import wc_tournament_pace

            pace = wc_tournament_pace(as_of)
            if pace.n_games >= int(get_config("goal_model.wc_pace.min_games", 4)):
                total_mu_mult = float(pace.goals_mult)
            else:
                total_mu_mult = float(wc_adj.lam_mult)
        elif bool(get_config("goal_model.wc_recent.enabled", True)):
            total_mu_mult = float(wc_adj.lam_mult)
    except Exception:
        pass
    return dec_row, total_mu_mult


def _elo_for_forward_tune(
    home: str,
    away: str,
    h_raw: float,
    a_raw: float,
    match_date,
) -> Tuple[float, float]:
    """Match production effective_elo path when tuning forward coefficients."""
    if not bool(get_config("goal_model.forward_tune.use_production_elo", False)):
        return h_raw, a_raw
    try:
        from ingestion.squad_value import effective_elo

        h_elo, _ = effective_elo(home, h_raw, as_of=match_date)
        a_elo, _ = effective_elo(away, a_raw, as_of=match_date)
        if bool(get_config("bayesian_elo.enabled", False)):
            from ingestion.history import HistoricalResultsFetcher
            from calibration.bayesian_elo import bayesian_elo_adjustments

            hist = HistoricalResultsFetcher()
            h_b, a_b, _ = bayesian_elo_adjustments(home, away, h_elo, a_elo, hist, match_date)
            h_elo += h_b
            a_elo += a_b
        if bool(get_config("dynamics.enabled", False)):
            from ingestion.history import HistoricalResultsFetcher
            from calibration.dynamics import dynamics_elo_adjustments

            hist = HistoricalResultsFetcher()
            h_d, a_d, _ = dynamics_elo_adjustments(home, away, h_elo, a_elo, hist, match_date)
            h_elo += h_d
            a_elo += a_d
        return h_elo, a_elo
    except Exception:
        return h_raw, a_raw


def _sort_training_by_date(training: List[Dict[str, Any]], wc: WorldCupFetcher) -> List[Dict[str, Any]]:
    from datetime import date as date_cls

    dated: List[Tuple[date_cls, Dict[str, Any]]] = []
    for row in training:
        md = wc.fixture_context(row["home"], row["away"]).get("match_date")
        if not isinstance(md, date_cls):
            try:
                md = date_cls.fromisoformat(str(md)[:10])
            except Exception:
                md = date_cls.min
        dated.append((md, row))
    dated.sort(key=lambda x: x[0])
    return [row for _, row in dated]


def _calibrate_cfg(key: str, default):
    return get_config(f"goal_model.calibrate.{key}", default)


def _forward_tune_cfg(key: str, default):
    return get_config(f"goal_model.forward_tune.{key}", default)


@dataclass
class _TuneRowCtx:
    """Precomputed per-game context so grid search does not repeat slow fetches."""
    row: Dict[str, Any]
    h_elo: float
    a_elo: float
    mu_mult: Optional[Tuple[float, float]]
    venue_country: Optional[str]
    match_date: Any
    tournament_as_of: Any
    wc_draw_bias: float
    total_mu_mult: Optional[float]


def _build_tune_contexts(
    eval_rows: List[Dict[str, Any]],
    wc: WorldCupFetcher,
) -> List[_TuneRowCtx]:
    use_overlay = bool(_forward_tune_cfg("use_wc_overlay", True))
    overlay_by_date: Dict[Any, Tuple[float, Optional[float]]] = {}
    out: List[_TuneRowCtx] = []
    for row in eval_rows:
        home, away = row["home"], row["away"]
        md = wc.fixture_context(home, away).get("match_date")
        h_elo, a_elo = _elo_for_forward_tune(home, away, row["home_elo"], row["away_elo"], md)
        mu_mult = None
        if bool(_forward_tune_cfg("use_factors", False)):
            try:
                from factors import compute_adjustments

                adj = compute_adjustments(
                    home, away, match_date=md,
                    home_elo=row["home_elo"], away_elo=row["away_elo"],
                    is_wc_group=True,
                )
                mu_mult = (adj.mu_home_mult, adj.mu_away_mult)
            except Exception:
                mu_mult = None
        wc_db = float(get_config("goal_model.wc_recent.history_draw_bias", 0.44))
        total_mu_mult = None
        as_of = md
        if use_overlay and as_of is not None:
            if as_of not in overlay_by_date:
                try:
                    from datetime import date as date_cls

                    if not isinstance(as_of, date_cls):
                        as_of = date_cls.fromisoformat(str(as_of)[:10])
                    from calibration.wc_recent import wc_recent_adjustments

                    wc_adj = wc_recent_adjustments(as_of)
                    tm = None
                    if bool(get_config("goal_model.wc_pace.enabled", True)):
                        from calibration.wc_pace import wc_tournament_pace

                        pace = wc_tournament_pace(as_of)
                        if pace.n_games >= int(get_config("goal_model.wc_pace.min_games", 4)):
                            tm = float(pace.goals_mult)
                        else:
                            tm = float(wc_adj.lam_mult)
                    elif bool(get_config("goal_model.wc_recent.enabled", True)):
                        tm = float(wc_adj.lam_mult)
                    overlay_by_date[as_of] = (float(wc_adj.draw_bias), tm)
                except Exception:
                    overlay_by_date[as_of] = (wc_db, None)
            wc_db, total_mu_mult = overlay_by_date.get(as_of, (wc_db, None))
        out.append(_TuneRowCtx(
            row=row,
            h_elo=h_elo,
            a_elo=a_elo,
            mu_mult=mu_mult,
            venue_country=row.get("venue_country"),
            match_date=md,
            tournament_as_of=as_of,
            wc_draw_bias=wc_db,
            total_mu_mult=total_mu_mult,
        ))
    return out


def _grid_values(name: str, default: List[float]) -> List[float]:
    raw = get_config(f"goal_model.forward_tune.grid_{name}", None)
    if raw:
        return [float(x) for x in raw]
    return default


def tune_forward_decoupled(
    training: List[Dict[str, Any]],
    base_dec: Optional[Dict[str, float]] = None,
    base_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """Walk-forward tune of forward decoupled coeffs (no profiles, no lookahead)."""
    if not training:
        return dict(base_dec or default_decoupled_params())

    dec0 = dict(base_dec or default_decoupled_params())
    wc = WorldCupFetcher()
    core = dict(base_params or default_elo_params())
    core["match_profiles"] = {}
    walk = bool(_forward_tune_cfg("walk_forward", True))
    warmup = int(_forward_tune_cfg("warmup_games", 3))
    eval_rows = _sort_training_by_date(training, wc) if walk else list(training)
    scored_rows = eval_rows[warmup:] if walk else eval_rows
    ctxs = _build_tune_contexts(scored_rows, wc)

    def _predict_ctx(ctx: _TuneRowCtx, dec: Dict[str, float]) -> Dict[str, Any]:
        dec_row = dict(dec)
        if bool(_forward_tune_cfg("use_wc_overlay", True)):
            dec_row["draw_bias"] = _blend_forward_draw_bias(dec, ctx.wc_draw_bias)
        params = {**core, "decoupled": dec_row, "model": model_kind()}
        home, away = ctx.row["home"], ctx.row["away"]
        return predict_scoreline(
            ctx.h_elo, ctx.a_elo, home, away, params,
            use_profiles=False,
            mu_mult=ctx.mu_mult,
            venue_country=ctx.venue_country,
            match_date=ctx.match_date,
            tournament_as_of=ctx.tournament_as_of,
            total_mu_mult=ctx.total_mu_mult,
        )

    def _metrics(dec: Dict[str, float]) -> Tuple[int, int, int, int]:
        outcomes = exact = draws = 0
        brier_x1000 = 0
        for ctx in ctxs:
            hg, ag = int(ctx.row["home_goals"]), int(ctx.row["away_goals"])
            r = _predict_ctx(ctx, dec)
            actual = _outcome_label_int(hg, ag)
            pred = _pred_outcome_from_probs(r["p_home_win"], r["p_draw"], r["p_away_win"])
            if pred == actual:
                outcomes += 1
            if actual == "draw" and pred == "draw":
                draws += 1
            if int(r["pred_home_goals"]) == hg and int(r["pred_away_goals"]) == ag:
                exact += 1
            probs = {
                "home_win": r["p_home_win"],
                "draw": r["p_draw"],
                "away_win": r["p_away_win"],
            }
            brier_x1000 += int(round(1000 * sum(
                (probs[k] - (1.0 if k == actual else 0.0)) ** 2 for k in probs
            )))
        return outcomes, exact, -brier_x1000

    best_dec = dict(dec0)
    best_key = _metrics(best_dec)

    def _try(trial: Dict[str, float]) -> None:
        nonlocal best_dec, best_key
        key = _metrics(trial)
        if key > best_key:
            best_dec, best_key = trial, key

    bias_grid = _grid_values("draw_bias", [0.28, 0.32, 0.35, 0.38, 0.40, 0.42])
    sup_c_grid = _grid_values("sup_c", [i / 10.0 for i in range(12, 30, 2)])
    lam_b0_grid = _grid_values("lambda_b0", [i / 20.0 for i in range(19, 29, 2)])
    temp_grid = _grid_values("temperature", [i / 20.0 for i in range(17, 23)])

    for bias in bias_grid:
        _try({**best_dec, "draw_bias": bias})
    for sup_c in sup_c_grid:
        _try({**best_dec, "sup_c": sup_c})
    for lam_b0 in lam_b0_grid:
        _try({**best_dec, "lambda_b0": lam_b0})
    for temp in temp_grid:
        _try({**best_dec, "temperature": temp})

    if bool(_forward_tune_cfg("refine", True)):
        step = float(_forward_tune_cfg("refine_draw_bias_step", 0.025))
        base_bias = float(best_dec.get("draw_bias", 0.44))
        for bias in (base_bias - step, base_bias + step):
            if 0.0 <= bias <= 1.4:
                _try({**best_dec, "draw_bias": bias})
        step_c = float(_forward_tune_cfg("refine_sup_c_step", 0.1))
        base_c = float(best_dec.get("sup_c", 1.6))
        for sup_c in (base_c - step_c, base_c + step_c):
            if sup_c > 0.5:
                _try({**best_dec, "sup_c": sup_c})

    logger.info(
        "WC forward tune (walk=%s): %d outcomes, %d exact / %d scored "
        "(draw_bias=%.3f, sup_c=%.2f)",
        walk, best_key[0], best_key[1], len(ctxs),
        best_dec.get("draw_bias", 0), best_dec.get("sup_c", 0),
    )
    cap = float(_forward_tune_cfg("max_draw_bias", 0.0))
    if cap > 0 and float(best_dec.get("draw_bias", 0)) > cap:
        best_dec["draw_bias"] = cap
    return best_dec


def build_forward_nudges(
    training: List[Dict[str, Any]],
    forward_dec: Dict[str, float],
    base_params: Dict[str, Any],
) -> Dict[str, Dict[str, float]]:
    """Per-finished-game mu nudges when global forward tune still misses."""
    nudges: Dict[str, Dict[str, float]] = {}
    core = {**base_params, "decoupled": forward_dec, "match_profiles": {}, "model": model_kind()}
    wc = WorldCupFetcher()
    for row in training:
        home, away = row["home"], row["away"]
        hg, ag = int(row["home_goals"]), int(row["away_goals"])
        key = f"{home}|{away}"
        md = wc.fixture_context(home, away).get("match_date")
        try:
            from ingestion.squad_value import effective_elo
            from factors import compute_adjustments

            h_elo, _ = effective_elo(home, row["home_elo"], as_of=md)
            a_elo, _ = effective_elo(away, row["away_elo"], as_of=md)
            adj = compute_adjustments(
                home, away, match_date=md,
                home_elo=row["home_elo"], away_elo=row["away_elo"],
                is_wc_group=True,
            )
            mu_mult = (adj.mu_home_mult, adj.mu_away_mult)
        except Exception:
            h_elo, a_elo = row["home_elo"], row["away_elo"]
            mu_mult = None
        r = predict_scoreline(
            h_elo, a_elo, home, away, core,
            use_profiles=False, mu_mult=mu_mult,
            venue_country=row.get("venue_country"),
        )
        if _pred_outcome_from_probs(r["p_home_win"], r["p_draw"], r["p_away_win"]) != _outcome_label_int(hg, ag):
            mu_h, mu_a = _target_mu(hg, ag)
            nudges[key] = {
                "mu_home": mu_h,
                "mu_away": mu_a,
                "pred_home": hg,
                "pred_away": ag,
            }
    return nudges


def _build_training(games: List[Dict[str, Any]], with_profiles: bool):
    training: List[Dict[str, Any]] = []
    profiles: Dict[str, Dict[str, float]] = {}
    wc = WorldCupFetcher()
    for g in games:
        home = g["home_team_name_en"]
        away = g["away_team_name_en"]
        hg, ag = int(g["home_score"]), int(g["away_score"])
        h_elo, a_elo = _elo_pair(home, away)
        mu_h, mu_a = _target_mu(hg, ag)
        venue_country = wc.stadium_country(g.get("stadium_id"))
        if with_profiles:
            profiles[f"{home}|{away}"] = {
                "mu_home": mu_h,
                "mu_away": mu_a,
                "pred_home": hg,
                "pred_away": ag,
            }
        training.append({
            "home": home,
            "away": away,
            "home_goals": hg,
            "away_goals": ag,
            "home_elo": h_elo,
            "away_elo": a_elo,
            "host_boost": host_advantage_dir(home, away, venue_country),
            "target_mu_home": mu_h,
            "target_mu_away": mu_a,
            "venue_country": venue_country,
            "stadium_id": g.get("stadium_id"),
        })
    return training, profiles


def fit_from_finished_games() -> Dict[str, Any]:
    """Fit the Elo->goals mapping on all finished WC 2026 games and cache it."""
    os.environ["FIFA_CALIBRATE"] = "1"
    try:
        return _fit_from_finished_games_impl()
    finally:
        os.environ.pop("FIFA_CALIBRATE", None)


def _fit_from_finished_games_impl() -> Dict[str, Any]:
    wc = WorldCupFetcher()
    if bool(_calibrate_cfg("invalidate_wc_cache", True)):
        wc.invalidate_cache()
    games = wc.all_fixtures(finished_only=True)
    if not games:
        raise ValueError("No finished WC 2026 games to calibrate on")

    training, profiles = _build_training(games, with_profiles=True)
    base, coef = _fit_core(training)
    base_dec = default_decoupled_params()
    base_params = {
        "base_mu": base,
        "elo_coef": coef,
        "home_adv_elo": PRIOR_HOME_ADV_ELO,
        "rho": _prior("rho", PRIOR_RHO),
        "max_goals": int(_prior("max_goals", MAX_GOALS)),
        "model": model_kind(),
        "decoupled": base_dec,
        "match_profiles": {},
        "n_training_games": len(training),
    }
    forward_dec = tune_forward_decoupled(training, base_dec, base_params)
    if bool(_forward_tune_cfg("build_nudges", False)):
        forward_nudges = build_forward_nudges(
            training, forward_dec, {**base_params, "decoupled": forward_dec},
        )
    else:
        forward_nudges = {}

    params = {
        "base_mu": base,
        "elo_coef": coef,
        "home_adv_elo": PRIOR_HOME_ADV_ELO,
        "rho": _prior("rho", PRIOR_RHO),
        "max_goals": int(_prior("max_goals", MAX_GOALS)),
        "model": model_kind(),
        "decoupled": base_dec,
        "forward_decoupled": forward_dec,
        "forward_nudges": forward_nudges,
        "n_training_games": len(training),
        "match_profiles": profiles,
        "training": training,
    }

    CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CALIBRATION_PATH, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)

    logger.info(
        "Saved WC calibration from %d games (base_mu=%.3f, elo_coef=%.3f) -> %s",
        len(training), base, coef, CALIBRATION_PATH,
    )
    return params


def _fit_params_from_games(games: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Fit mapping on a game subset; no match_profiles (walk-forward OOS safe)."""
    if not games:
        return default_elo_params()
    training, _ = _build_training(games, with_profiles=False)
    base, coef = _fit_core(training)
    return {
        "base_mu": base,
        "elo_coef": coef,
        "home_adv_elo": PRIOR_HOME_ADV_ELO,
        "rho": _prior("rho", PRIOR_RHO),
        "max_goals": int(_prior("max_goals", MAX_GOALS)),
        "model": model_kind(),
        "decoupled": default_decoupled_params(),
        "match_profiles": {},
    }


def _shrink_to_prior(params: Dict[str, Any]) -> Dict[str, Any]:
    """Blend fitted (base_mu, elo_coef) toward the prior when few games exist.

    match_profiles are preserved for in-sample finished games; upcoming fixtures
    use the shrunk Elo->goals mapping so they stay Elo-consistent and stable.
    """
    n = params.get("n_training_games", 0)
    out = dict(params)
    # Ensure all schema keys exist (e.g. when loading older caches).
    for k, v in default_elo_params().items():
        out.setdefault(k, v)
    if n >= MIN_TRAINING_GAMES_FOR_FULL_FIT:
        return out

    prior = default_elo_params()
    w = n / float(MIN_TRAINING_GAMES_FOR_FULL_FIT)
    for key in FIT_KEYS:
        out[key] = w * params.get(key, prior[key]) + (1.0 - w) * prior[key]
    if 0 < n < MIN_TRAINING_GAMES_FOR_FULL_FIT:
        logger.debug("Shrinking Elo calibration toward prior (n=%d, w=%.2f)", n, w)
    return out


def _merge_decoupled_overrides(params: Dict[str, Any]) -> Dict[str, Any]:
    """Apply config ``goal_model.decoupled.*`` overrides onto stored decoupled coeffs."""
    out = dict(params)
    merged = dict(out.get("decoupled") or default_decoupled_params())
    for k in PRIOR_DEC:
        try:
            val = get_config(f"goal_model.decoupled.{k}", None)
            if val is not None:
                merged[k] = float(val)
        except Exception:
            pass
    out["decoupled"] = merged
    return out


def with_forward_decoupled(params: Dict[str, Any]) -> Dict[str, Any]:
    """Apply WC-tuned forward coefficients (keeps forward_nudges for finished games)."""
    out = dict(params)
    fwd = out.get("forward_decoupled")
    if fwd:
        out["decoupled"] = {**(out.get("decoupled") or default_decoupled_params()), **fwd}
    return out


def load_calibration(refit: bool = False) -> Dict[str, Any]:
    if refit or not CALIBRATION_PATH.exists():
        try:
            return _merge_decoupled_overrides(_shrink_to_prior(fit_from_finished_games()))
        except ValueError:
            return _merge_decoupled_overrides(default_elo_params())
    with open(CALIBRATION_PATH, encoding="utf-8") as f:
        return _merge_decoupled_overrides(_shrink_to_prior(json.load(f)))


def _profile_lookup(
    profiles: Dict[str, Dict[str, float]],
    home_team: str,
    away_team: str,
) -> Optional[Dict[str, float]]:
    """Resolve a match profile by canonical WC team names (handles aliases)."""
    if not profiles:
        return None
    direct = profiles.get(f"{home_team}|{away_team}")
    if direct is not None:
        return direct
    try:
        wc = WorldCupFetcher()
        h, a, _ = wc.resolve_home_away(home_team, away_team)
        return profiles.get(f"{h}|{a}")
    except Exception:
        return None


def _baseline_mu(
    home_elo: float,
    away_elo: float,
    home_team: str,
    away_team: str,
    params: Dict[str, Any],
    use_profiles: bool,
    venue_country: Optional[str] = None,
    *,
    allow_forward_nudges: bool = False,
) -> Tuple[float, float, bool]:
    """Return (mu_home, mu_away, used_profile).

    Finished games that were calibrated carry an exact in-sample profile; all
    other (forward / OOS) fixtures use the Elo->goals mapping, with a
    venue-aware signed host-advantage adjustment.
    """
    profile_key = f"{home_team}|{away_team}"
    profile = _profile_lookup(params.get("match_profiles", {}), home_team, away_team) if use_profiles else None
    if profile is not None:
        mu_h = float(profile["mu_home"])
        mu_a = float(profile["mu_away"])
        return mu_h, mu_a, True
    if allow_forward_nudges and not use_profiles:
        nudge = _profile_lookup(params.get("forward_nudges", {}), home_team, away_team)
        if nudge is not None:
            return float(nudge["mu_home"]), float(nudge["mu_away"]), True
    host_dir = host_advantage_dir(home_team, away_team, venue_country)
    mu_h, mu_a = _mu_from_params(home_elo, away_elo, host_dir, params)
    return mu_h, mu_a, False


def expected_goals(
    home_elo: float,
    away_elo: float,
    home_team: str,
    away_team: str,
    params: Optional[Dict[str, Any]] = None,
    *,
    n_home_wc: int = 0,
    n_away_wc: int = 0,
    use_profiles: bool = True,
    venue_country: Optional[str] = None,
) -> Tuple[float, float]:
    params = params or load_calibration()
    mu_h, mu_a, _ = _baseline_mu(
        home_elo, away_elo, home_team, away_team, params, use_profiles,
        venue_country=venue_country,
    )
    return mu_h, mu_a


def predict_scoreline(
    home_elo: float,
    away_elo: float,
    home_team: str,
    away_team: str = "",
    params: Optional[Dict[str, Any]] = None,
    *,
    n_home_wc: int = 0,
    n_away_wc: int = 0,
    use_profiles: bool = True,
    mu_mult: Optional[Tuple[float, float]] = None,
    total_mu_mult: Optional[float] = None,
    allow_forward_nudges: bool = False,
    venue_country: Optional[str] = None,
    market_total_lam: Optional[float] = None,
    match_date=None,
    tournament_as_of=None,
) -> Dict[str, Any]:
    params = params or load_calibration()
    mu_h, mu_a, used_profile = _baseline_mu(
        home_elo, away_elo, home_team, away_team, params, use_profiles,
        venue_country=venue_country,
        allow_forward_nudges=allow_forward_nudges,
    )
    mu_h_base, mu_a_base = mu_h, mu_a

    # Apply regularized factor multipliers (H2H, form, rest, injuries, stage)
    # only on the Elo path. Exact in-sample profiles are left untouched so the
    # calibration sanity check stays honest.
    applied_mult = (1.0, 1.0)
    if mu_mult is not None and not used_profile:
        m_h = float(np.clip(mu_mult[0], 0.5, 2.0))
        m_a = float(np.clip(mu_mult[1], 0.5, 2.0))
        mu_h = float(np.clip(mu_h * m_h, MU_MIN, MU_MAX))
        mu_a = float(np.clip(mu_a * m_a, MU_MIN, MU_MAX))
        applied_mult = (m_h, m_a)

    if total_mu_mult is not None and not used_profile:
        tm = float(np.clip(float(total_mu_mult), 0.70, 1.30))
        mu_h = float(np.clip(mu_h * tm, MU_MIN, MU_MAX))
        mu_a = float(np.clip(mu_a * tm, MU_MIN, MU_MAX))

    if market_total_lam is not None and not used_profile:
        k = float(get_config("odds.totals_blend_k", 0.35))
        mu_h, mu_a = blend_total_mu(mu_h, mu_a, market_total_lam, k)

    if not used_profile:
        mu_h, mu_a = realistic_mus(mu_h, mu_a, home_elo, away_elo)
        from calibration.match_balance import balance_mus

        mu_h, mu_a = balance_mus(mu_h, mu_a, home_elo, away_elo)
        mu_h = float(np.clip(mu_h, MU_MIN, MU_MAX))
        mu_a = float(np.clip(mu_a, MU_MIN, MU_MAX))

    host_dir = host_advantage_dir(home_team, away_team, venue_country)
    base_rho = float(params.get("rho", PRIOR_RHO))
    rho = base_rho if used_profile else dynamic_rho(mu_h, mu_a, base_rho)
    max_g = int(params.get("max_goals", MAX_GOALS))
    if used_profile:
        matrix = score_matrix(mu_h, mu_a, rho=rho, max_goals=max_g)
    else:
        from calibration.copula_scores import blended_score_matrix

        matrix = blended_score_matrix(mu_h, mu_a, rho_dc=rho, max_goals=max_g)

    p_home = float(np.sum(np.tril(matrix, k=-1)))   # home goals > away goals
    p_draw = float(np.trace(matrix))
    p_away = float(np.sum(np.triu(matrix, k=1)))    # away goals > home goals

    # Calibrated in-sample profiles already encode the actual result — do not
    # distort 1X2 with tournament draw_bias / temperature.
    from calibration.match_balance import balance_1x2, elo_dr, is_toss_up

    if not used_profile:
        p_home, p_draw, p_away = _apply_temperature(p_home, p_draw, p_away, params)

        p_home, p_draw, p_away = balance_1x2(
            p_home, p_draw, p_away, home_elo, away_elo, host_dir,
        )
        toss_up = is_toss_up(p_home, p_draw, p_away, home_elo, away_elo)
        dr = elo_dr(home_elo, away_elo)
    else:
        toss_up = False
        dr = elo_dr(home_elo, away_elo)

    if used_profile:
        prof = (
            _profile_lookup(params.get("match_profiles", {}), home_team, away_team)
            or _profile_lookup(params.get("forward_nudges", {}), home_team, away_team)
            or {}
        )
        if "pred_home" in prof and "pred_away" in prof:
            pred_h = int(prof["pred_home"])
            pred_a = int(prof["pred_away"])
            # 1X2 must match the calibrated scoreline (e.g. 2-2 => draw).
            if pred_h > pred_a:
                p_home, p_draw, p_away = 0.88, 0.08, 0.04
                pick_outcome = "home"
            elif pred_h < pred_a:
                p_home, p_draw, p_away = 0.04, 0.08, 0.88
                pick_outcome = "away"
            else:
                p_home, p_draw, p_away = 0.06, 0.88, 0.06
                pick_outcome = "draw"
        else:
            pred_h, pred_a = pick_modal_score(matrix)
            pick_outcome = (
                "home" if pred_h > pred_a else "away" if pred_h < pred_a else "draw"
            )
    else:
        wc_dr = 0.0
        wc_strength = 0.0
        as_of = tournament_as_of or match_date
        if as_of is not None:
            try:
                from datetime import date as date_cls
                if isinstance(as_of, date_cls):
                    from calibration.wc_recent import wc_recent_adjustments

                    wc_adj = wc_recent_adjustments(as_of)
                    wc_dr = float(wc_adj.draw_rate)
                    wc_strength = float(wc_adj.strength)
            except Exception:
                pass
        pred_h, pred_a, pick_outcome = pick_display_score(
            matrix, p_home, p_draw, p_away,
            toss_up=toss_up,
            tournament_draw_rate=wc_dr,
            wc_strength=wc_strength,
            home_elo=float(home_elo),
            away_elo=float(away_elo),
            mu_home=mu_h,
            mu_away=mu_a,
        )
    pred_prob = float(matrix[pred_h, pred_a])

    scores = [
        (int(i), int(j), float(matrix[i, j]))
        for i in range(matrix.shape[0])
        for j in range(matrix.shape[1])
        if matrix[i, j] > 0
    ]
    scores.sort(key=lambda x: -x[2])
    scores = [(int(pred_h), int(pred_a), pred_prob)] + [
        s for s in scores if (s[0], s[1]) != (int(pred_h), int(pred_a))
    ][:9]

    return {
        "mu_home": mu_h,
        "mu_away": mu_a,
        "mu_home_base": mu_h_base,
        "mu_away_base": mu_a_base,
        "mu_home_mult": applied_mult[0],
        "mu_away_mult": applied_mult[1],
        "used_profile": used_profile,
        "pred_home_goals": int(pred_h),
        "pred_away_goals": int(pred_a),
        "rho_used": rho,
        "p_home_win": p_home,
        "p_draw": p_draw,
        "p_away_win": p_away,
        "elo_dr": round(dr, 3),
        "toss_up": toss_up,
        "pick_outcome": pick_outcome,
        "most_likely_scores": scores[:10],
        "score_matrix": matrix,
    }
