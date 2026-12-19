"""History calibration + walk-forward validation (the source of truth).

This module is the rigorous backbone the user asked for. It:

1. Reconstructs point-in-time Elo for every martj42 international
   (:mod:`calibration.elo_engine`) so every prediction is strict walk-forward
   (no lookahead -- the rating used was knowable before kickoff).
2. Fits the **decoupled** goal model by maximum likelihood, which -- thanks to
   the parameterization mu_home = lam*sigma, mu_away = lam*(1-sigma) -- factors
   into two independent GLMs:
      * a Poisson regression for the expected TOTAL goals ``lam`` (drives
        exact-score / total-goals accuracy), and
      * a binomial/logistic regression for the home goal-share ``sigma``
        (drives 1X2 supremacy / sharpness).
   It then fits the Dixon-Coles ``rho`` (low-score dependence) and an output
   ``temperature`` that calibrates the 1X2 vector.
3. Validates with an expanding-window walk-forward (refit on the past, score
   the next block, roll forward) and reports RPS, log-loss, Brier, accuracy,
   exact-score and goal MAE/RMSE -- comparing the OLD coupled model vs the NEW
   decoupled+calibrated model on identical out-of-sample games.

CLI:  ``python -m calibration.history_fit``        (validate, prints report)
      ``cli.py --calibrate-history``                (fit on all history, save)
      ``cli.py --validate-history``                 (walk-forward report)
"""

from __future__ import annotations

import json
import logging
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson

from calibration.elo_engine import HistoryEloEngine
from calibration.wc_goals import (
    HISTORY_CALIBRATION_PATH,
    LAM_MAX,
    LAM_MIN,
    MU_MAX,
    MU_MIN,
    PRIOR_DEC,
    D_EFF_CLIP,
)
from utils import get_config

logger = logging.getLogger(__name__)

# Default calibration window: ratings are fully converged and the scoring
# environment is modern. Configurable via goal_model.history.*
DEFAULT_START = date(2004, 1, 1)
DEFAULT_HALF_LIFE_YEARS = 6.0


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def build_dataset(start: Optional[date] = None) -> Dict[str, np.ndarray]:
    """Walk-forward feature arrays from point-in-time Elo.

    host_sign here is +1 when a real home side exists (non-neutral) else 0,
    matching how host advantage enters the live model.
    """
    start = start or DEFAULT_START
    rows = HistoryEloEngine().calibration_rows(start=start)
    eh = np.array([r["elo_home_pre"] for r in rows], dtype=float)
    ea = np.array([r["elo_away_pre"] for r in rows], dtype=float)
    hg = np.array([r["home_score"] for r in rows], dtype=float)
    ag = np.array([r["away_score"] for r in rows], dtype=float)
    host = np.array([0.0 if r["neutral"] else 1.0 for r in rows], dtype=float)
    years = np.array([r["date"].year + (r["date"].month - 1) / 12.0 for r in rows], dtype=float)
    return {
        "elo_home": eh, "elo_away": ea, "home_goals": hg, "away_goals": ag,
        "host_sign": host, "year": years,
    }


def _features(ds: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    dr = np.clip((ds["elo_home"] - ds["elo_away"]) / 400.0, -D_EFF_CLIP, D_EFF_CLIP)
    z_mean = ((ds["elo_home"] + ds["elo_away"]) / 2.0 - 1500.0) / 400.0
    return {"dr": dr, "z_mean": z_mean, "host": ds["host_sign"]}


def _time_weights(years: np.ndarray, ref_year: float, half_life: float) -> np.ndarray:
    age = np.maximum(ref_year - years, 0.0)
    return 0.5 ** (age / max(half_life, 1e-6))


# ---------------------------------------------------------------------------
# Fitters (separable MLE)
# ---------------------------------------------------------------------------
def fit_totals(ds, feat, w) -> Tuple[float, float, float]:
    """Poisson MLE for log(lam) = b0 + b_mean*z_mean + b_home*host."""
    tot = ds["home_goals"] + ds["away_goals"]
    z, host = feat["z_mean"], feat["host"]

    def nll(x):
        log_lam = x[0] + x[1] * z + x[2] * host
        log_lam = np.clip(log_lam, np.log(LAM_MIN), np.log(LAM_MAX))
        lam = np.exp(log_lam)
        return -np.sum(w * (tot * log_lam - lam))

    x0 = np.array([PRIOR_DEC["lambda_b0"], 0.0, PRIOR_DEC["lambda_home"]])
    res = minimize(nll, x0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-6})
    return float(res.x[0]), float(res.x[1]), float(res.x[2])


def fit_supremacy(ds, feat, w) -> Tuple[float, float]:
    """Binomial MLE for logit(sigma) = c*dr + ha*host (home goal-share)."""
    hg, ag = ds["home_goals"], ds["away_goals"]
    dr, host = feat["dr"], feat["host"]

    def nll(x):
        s = np.clip(x[0] * dr + x[1] * host, -6.0, 6.0)
        # log sigma and log(1-sigma) via softplus for stability
        log_sig = -np.logaddexp(0.0, -s)
        log_1m = -np.logaddexp(0.0, s)
        return -np.sum(w * (hg * log_sig + ag * log_1m))

    x0 = np.array([PRIOR_DEC["sup_c"], PRIOR_DEC["sup_ha"]])
    res = minimize(nll, x0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-6})
    return float(res.x[0]), float(res.x[1])


def _mu_arrays(feat, dec) -> Tuple[np.ndarray, np.ndarray]:
    log_lam = dec["lambda_b0"] + dec["lambda_mean"] * feat["z_mean"] + dec["lambda_home"] * feat["host"]
    lam = np.clip(np.exp(np.clip(log_lam, np.log(LAM_MIN), np.log(LAM_MAX))), LAM_MIN, LAM_MAX)
    s = np.clip(dec["sup_c"] * feat["dr"] + dec["sup_ha"] * feat["host"], -3.5, 3.5)
    sigma = 1.0 / (1.0 + np.exp(-s))
    mu_h = np.clip(lam * sigma, MU_MIN, MU_MAX)
    mu_a = np.clip(lam * (1.0 - sigma), MU_MIN, MU_MAX)
    return mu_h, mu_a


def _legacy_mu_arrays(feat, base_mu, elo_coef, home_adv_elo) -> Tuple[np.ndarray, np.ndarray]:
    d = np.clip(feat["dr"] + (home_adv_elo / 400.0) * feat["host"], -D_EFF_CLIP, D_EFF_CLIP)
    mu_h = np.clip(base_mu * np.exp(elo_coef * d), MU_MIN, MU_MAX)
    mu_a = np.clip(base_mu * np.exp(-elo_coef * d), MU_MIN, MU_MAX)
    return mu_h, mu_a


def fit_rho(ds, mu_h, mu_a, w) -> float:
    """Dixon-Coles low-score dependence via the tau pseudo-likelihood.

    tau != 1 only on the (0,0),(0,1),(1,0),(1,1) cells; maximize the weighted
    sum of log(tau(actual)) over rho (the Poisson part is rho-independent).
    """
    hg = ds["home_goals"].astype(int)
    ag = ds["away_goals"].astype(int)
    m00 = (hg == 0) & (ag == 0)
    m01 = (hg == 0) & (ag == 1)
    m10 = (hg == 1) & (ag == 0)
    m11 = (hg == 1) & (ag == 1)

    def nll(rho):
        rho = rho[0]
        tau = np.ones_like(mu_h)
        tau[m00] = 1.0 - mu_h[m00] * mu_a[m00] * rho
        tau[m01] = 1.0 + mu_h[m01] * rho
        tau[m10] = 1.0 + mu_a[m10] * rho
        tau[m11] = 1.0 - rho
        tau = np.clip(tau, 1e-6, None)
        return -np.sum(w * np.log(tau))

    res = minimize(nll, np.array([PRIOR_DEC.get("rho", -0.13) if "rho" in PRIOR_DEC else -0.1]),
                   method="Nelder-Mead", options={"maxiter": 2000})
    return float(np.clip(res.x[0], -0.25, 0.05))


# ---------------------------------------------------------------------------
# Outcome probabilities (vectorized DC) + temperature
# ---------------------------------------------------------------------------
def outcome_probs(mu_h, mu_a, rho, max_goals=10):
    """Vectorized Dixon-Coles 1X2 probabilities + modal scoreline.

    Returns (p_home, p_draw, p_away, mode_h, mode_a), all length-N arrays.
    """
    ks = np.arange(max_goals)
    ph = poisson.pmf(ks[None, :], mu_h[:, None])  # (N, K)
    pa = poisson.pmf(ks[None, :], mu_a[:, None])
    M = ph[:, :, None] * pa[:, None, :]           # (N, K, K) -> [home, away]
    # DC tau correction on the four low-score cells
    M[:, 0, 0] *= np.maximum(0.01, 1.0 - mu_h * mu_a * rho)
    M[:, 0, 1] *= np.maximum(0.01, 1.0 + mu_h * rho)
    M[:, 1, 0] *= np.maximum(0.01, 1.0 + mu_a * rho)
    M[:, 1, 1] *= np.maximum(0.01, 1.0 - rho)
    tot = M.sum(axis=(1, 2), keepdims=True)
    M = M / tot
    idx = np.arange(max_goals)
    home_gt = idx[:, None] > idx[None, :]
    away_gt = idx[:, None] < idx[None, :]
    diag = idx[:, None] == idx[None, :]
    p_home = (M * home_gt[None]).sum(axis=(1, 2))
    p_draw = (M * diag[None]).sum(axis=(1, 2))
    p_away = (M * away_gt[None]).sum(axis=(1, 2))
    flat = M.reshape(M.shape[0], -1).argmax(axis=1)
    mode_h, mode_a = np.divmod(flat, max_goals)
    return p_home, p_draw, p_away, mode_h, mode_a


def apply_calibration(p_h, p_d, p_a, t, draw_bias=0.0):
    """Temperature + draw-bias calibration of a 1X2 vector (vectorized)."""
    if (abs(t - 1.0) < 1e-6 or t <= 0) and abs(draw_bias) < 1e-9:
        return p_h, p_d, p_a
    inv = 1.0 / t if t > 0 else 1.0
    a = np.maximum(p_h, 1e-12) ** inv
    b = (np.maximum(p_d, 1e-12) ** inv) * np.exp(draw_bias)
    c = np.maximum(p_a, 1e-12) ** inv
    s = a + b + c
    return a / s, b / s, c / s


def apply_temperature(p_h, p_d, p_a, t):  # backwards-compatible shim
    return apply_calibration(p_h, p_d, p_a, t, 0.0)


def fit_calibration(p_h, p_d, p_a, outcome, w) -> Tuple[float, float]:
    """Fit (temperature, draw_bias) minimizing weighted log-loss of the 1X2.

    The draw bias corrects the Poisson draw deficit; the temperature corrects
    over/under-confidence. Both are proper post-hoc probability calibration.
    """
    def nll(x):
        t, b_draw = x[0], x[1]
        a, b, c = apply_calibration(p_h, p_d, p_a, t, b_draw)
        pick = np.where(outcome == 0, a, np.where(outcome == 1, b, c))
        return -np.sum(w * np.log(np.clip(pick, 1e-12, 1.0)))

    res = minimize(nll, np.array([1.0, 0.0]), method="Nelder-Mead",
                   options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-7})
    t = float(np.clip(res.x[0], 0.5, 2.5))
    b_draw = float(np.clip(res.x[1], -0.6, 0.6))
    return t, b_draw


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _outcomes(ds) -> np.ndarray:
    hg, ag = ds["home_goals"], ds["away_goals"]
    return np.where(hg > ag, 0, np.where(hg == ag, 1, 2))


def rps(p_h, p_d, p_a, outcome) -> float:
    """Ranked Probability Score for ordered 1X2 (home, draw, away)."""
    o_h = (outcome == 0).astype(float)
    o_d = (outcome == 1).astype(float)
    cp1 = p_h
    cp2 = p_h + p_d
    co1 = o_h
    co2 = o_h + o_d
    return float(np.mean(0.5 * ((cp1 - co1) ** 2 + (cp2 - co2) ** 2)))


def metrics(p_h, p_d, p_a, mode_h, mode_a, ds, mu_h, mu_a) -> Dict[str, float]:
    outcome = _outcomes(ds)
    pick = np.where(outcome == 0, p_h, np.where(outcome == 1, p_d, p_a))
    logloss = float(np.mean(-np.log(np.clip(pick, 1e-12, 1.0))))
    o = np.stack([(outcome == 0), (outcome == 1), (outcome == 2)], axis=1).astype(float)
    P = np.stack([p_h, p_d, p_a], axis=1)
    brier = float(np.mean(np.sum((P - o) ** 2, axis=1)))
    pred = np.argmax(P, axis=1)
    acc = float(np.mean(pred == outcome))
    hg, ag = ds["home_goals"], ds["away_goals"]
    exact = float(np.mean((mode_h == hg) & (mode_a == ag)))
    tot_pred = mu_h + mu_a
    tot_act = hg + ag
    mae_tot = float(np.mean(np.abs(tot_pred - tot_act)))
    rmse_tot = float(np.sqrt(np.mean((tot_pred - tot_act) ** 2)))
    mae_home = float(np.mean(np.abs(mu_h - hg)))
    mae_away = float(np.mean(np.abs(mu_a - ag)))
    return {
        "n": int(len(p_h)),
        "rps": rps(p_h, p_d, p_a, outcome),
        "log_loss": logloss,
        "brier": brier,
        "accuracy": acc,
        "exact_score": exact,
        "mae_total": mae_tot,
        "rmse_total": rmse_tot,
        "mae_home": mae_home,
        "mae_away": mae_away,
    }


def reliability(p_h, p_d, p_a, outcome, n_bins=10) -> List[Dict[str, float]]:
    """Calibration of the model's max-probability call vs realized accuracy."""
    P = np.stack([p_h, p_d, p_a], axis=1)
    conf = P.max(axis=1)
    pred = P.argmax(axis=1)
    correct = (pred == outcome).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        sel = (conf >= lo) & ((conf < hi) | (i == n_bins - 1))
        if sel.sum() == 0:
            continue
        out.append({
            "bin": round((lo + hi) / 2, 3),
            "n": int(sel.sum()),
            "mean_conf": round(float(conf[sel].mean()), 3),
            "accuracy": round(float(correct[sel].mean()), 3),
        })
    return out


# ---------------------------------------------------------------------------
# Fit on a (weighted) training slice -> decoupled params
# ---------------------------------------------------------------------------
def fit_params(ds, feat, w, fit_temp_split: bool = True) -> Dict[str, float]:
    b0, bmean, bhome = fit_totals(ds, feat, w)
    c, ha = fit_supremacy(ds, feat, w)
    dec = {"lambda_b0": b0, "lambda_mean": bmean, "lambda_home": bhome,
           "sup_c": c, "sup_ha": ha, "temperature": 1.0}
    mu_h, mu_a = _mu_arrays(feat, dec)
    rho = fit_rho(ds, mu_h, mu_a, w)
    p_h, p_d, p_a, _, _ = outcome_probs(mu_h, mu_a, rho)
    outcome = _outcomes(ds)
    t, draw_bias = fit_calibration(p_h, p_d, p_a, outcome, w)
    dec["temperature"] = t
    dec["draw_bias"] = draw_bias
    dec["rho"] = rho
    return dec


# ---------------------------------------------------------------------------
# Public: calibrate (save) and validate (walk-forward)
# ---------------------------------------------------------------------------
def calibrate_and_save(start: Optional[date] = None, half_life: Optional[float] = None) -> Dict[str, Any]:
    """Fit the decoupled model on ALL history (time-decayed) and cache it."""
    start = start or _cfg_start()
    half_life = half_life or _cfg_half_life()
    ds = build_dataset(start)
    feat = _features(ds)
    ref = float(ds["year"].max())
    w = _time_weights(ds["year"], ref, half_life)
    dec = fit_params(ds, feat, w)

    payload = {
        "params": {
            "lambda_b0": dec["lambda_b0"],
            "lambda_mean": dec["lambda_mean"],
            "lambda_home": dec["lambda_home"],
            "sup_c": dec["sup_c"],
            "sup_ha": dec["sup_ha"],
            "temperature": dec["temperature"],
            "draw_bias": dec["draw_bias"],
            "rho": dec["rho"],
            "max_goals": int(get_config("goal_model.max_goals", 8)),
        },
        "meta": {
            "n_games": int(ds["year"].shape[0]),
            "start": str(start),
            "half_life_years": half_life,
            "ref_year": ref,
            "source": "martj42 history + internal point-in-time Elo",
        },
    }
    HISTORY_CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(HISTORY_CALIBRATION_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    from calibration.wc_goals import refresh_history_dec
    refresh_history_dec()
    logger.info("Saved history calibration (%d games) -> %s", payload["meta"]["n_games"], HISTORY_CALIBRATION_PATH)
    return payload


def _cfg_start() -> date:
    s = get_config("goal_model.history.start_year", 2004)
    try:
        return date(int(s), 1, 1)
    except Exception:
        return DEFAULT_START


def _cfg_half_life() -> float:
    return float(get_config("goal_model.history.half_life_years", DEFAULT_HALF_LIFE_YEARS))


def _slice(ds, mask) -> Dict[str, np.ndarray]:
    return {k: v[mask] for k, v in ds.items()}


def walk_forward(start: Optional[date] = None,
                 test_blocks=((2014, 2016), (2017, 2019), (2020, 2022), (2023, 2100)),
                 half_life: Optional[float] = None) -> Dict[str, Any]:
    """Expanding-window walk-forward: refit on the past, score the next block.

    Returns aggregated OOS metrics for the NEW decoupled model and the OLD
    coupled (legacy config) model on the SAME out-of-sample games.
    """
    start = start or _cfg_start()
    half_life = half_life or _cfg_half_life()
    ds = build_dataset(start)
    feat_all = _features(ds)
    years = ds["year"]

    # Legacy config params (the BEFORE model).
    base_mu = float(get_config("goal_model.base_mu", 1.35))
    elo_coef = float(get_config("goal_model.elo_coef", 0.70))
    home_adv = float(get_config("goal_model.home_adv_elo", 80.0))
    legacy_rho = float(get_config("goal_model.rho", -0.13))
    max_goals = int(get_config("goal_model.max_goals", 8))

    new_acc: Dict[str, List[np.ndarray]] = {k: [] for k in
        ("p_h", "p_d", "p_a", "mode_h", "mode_a", "mu_h", "mu_a")}
    old_acc = {k: [] for k in new_acc}
    test_ds_parts: List[Dict[str, np.ndarray]] = []

    for (lo, hi) in test_blocks:
        test_mask = (years >= lo) & (years < hi + 1)
        train_mask = years < lo
        if test_mask.sum() == 0 or train_mask.sum() < 500:
            continue
        ds_tr, ds_te = _slice(ds, train_mask), _slice(ds, test_mask)
        feat_tr = {k: v[train_mask] for k, v in feat_all.items()}
        feat_te = {k: v[test_mask] for k, v in feat_all.items()}
        ref = float(ds_tr["year"].max())
        w_tr = _time_weights(ds_tr["year"], ref, half_life)

        dec = fit_params(ds_tr, feat_tr, w_tr)

        # NEW model on test
        mu_h, mu_a = _mu_arrays(feat_te, dec)
        p_h, p_d, p_a, m_h, m_a = outcome_probs(mu_h, mu_a, dec["rho"], max_goals)
        p_h, p_d, p_a = apply_calibration(
            p_h, p_d, p_a, dec["temperature"], dec.get("draw_bias", 0.0)
        )
        for key, arr in (("p_h", p_h), ("p_d", p_d), ("p_a", p_a),
                         ("mode_h", m_h), ("mode_a", m_a), ("mu_h", mu_h), ("mu_a", mu_a)):
            new_acc[key].append(arr)

        # OLD legacy model on test
        omu_h, omu_a = _legacy_mu_arrays(feat_te, base_mu, elo_coef, home_adv)
        op_h, op_d, op_a, om_h, om_a = outcome_probs(omu_h, omu_a, legacy_rho, max_goals)
        for key, arr in (("p_h", op_h), ("p_d", op_d), ("p_a", op_a),
                         ("mode_h", om_h), ("mode_a", om_a), ("mu_h", omu_h), ("mu_a", omu_a)):
            old_acc[key].append(arr)

        test_ds_parts.append(ds_te)

    if not test_ds_parts:
        raise RuntimeError("walk_forward produced no test games")

    ds_te_all = {k: np.concatenate([p[k] for p in test_ds_parts]) for k in ds}
    cat = lambda acc, k: np.concatenate(acc[k])
    new_m = metrics(cat(new_acc, "p_h"), cat(new_acc, "p_d"), cat(new_acc, "p_a"),
                    cat(new_acc, "mode_h"), cat(new_acc, "mode_a"), ds_te_all,
                    cat(new_acc, "mu_h"), cat(new_acc, "mu_a"))
    old_m = metrics(cat(old_acc, "p_h"), cat(old_acc, "p_d"), cat(old_acc, "p_a"),
                    cat(old_acc, "mode_h"), cat(old_acc, "mode_a"), ds_te_all,
                    cat(old_acc, "mu_h"), cat(old_acc, "mu_a"))
    outcome = _outcomes(ds_te_all)
    rel_new = reliability(cat(new_acc, "p_h"), cat(new_acc, "p_d"), cat(new_acc, "p_a"), outcome)
    return {"new": new_m, "old": old_m, "reliability_new": rel_new,
            "n_test": int(len(outcome))}


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
_METRIC_ORDER = ["n", "rps", "log_loss", "brier", "accuracy", "exact_score",
                 "mae_total", "rmse_total", "mae_home", "mae_away"]
_LOWER_BETTER = {"rps", "log_loss", "brier", "mae_total", "rmse_total", "mae_home", "mae_away"}


def print_walk_forward(report: Dict[str, Any]) -> None:
    old, new = report["old"], report["new"]
    print(f"\n{'='*72}")
    print("HISTORY WALK-FORWARD VALIDATION (point-in-time Elo, no lookahead)")
    print(f"Out-of-sample internationals scored: {report['n_test']}")
    print(f"{'='*72}")
    print(f"{'metric':<14}{'OLD (coupled)':>16}{'NEW (decoupled)':>18}{'delta':>12}")
    for k in _METRIC_ORDER:
        if k == "n":
            continue
        ov, nv = old[k], new[k]
        d = nv - ov
        better = (d < 0) if k in _LOWER_BETTER else (d > 0)
        mark = "  better" if (better and abs(d) > 1e-9) else ("  worse" if abs(d) > 1e-9 else "")
        print(f"{k:<14}{ov:>16.4f}{nv:>18.4f}{d:>+12.4f}{mark}")
    print("\nReliability (NEW model: predicted-confidence vs realized accuracy):")
    print(f"  {'conf bin':>9}{'n':>8}{'mean_conf':>11}{'accuracy':>10}")
    for b in report["reliability_new"]:
        print(f"  {b['bin']:>9}{b['n']:>8}{b['mean_conf']:>11}{b['accuracy']:>10}")


def main():
    logging.disable(logging.INFO)
    report = walk_forward()
    print_walk_forward(report)


if __name__ == "__main__":
    main()
