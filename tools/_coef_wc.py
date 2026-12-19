"""Trade-off check: elo_coef vs WC-3 walk-forward backtest + history log-loss.

Finds the sharpest elo_coef that fixes 1X2 flatness WITHOUT regressing the
(tiny, N=3) WC walk-forward exact-score / Brier, cross-referenced with the
large-sample history log-loss optimum.
"""
from __future__ import annotations

import math
import numpy as np

import utils
from backtest.wc_backtest import run_walk_forward_backtest


def _elo_curve(d):
    return 1.0 / (1.0 + 10 ** (-d / 400.0))


def eps_at_100(coef):
    from calibration.wc_goals import _mu_from_params, score_matrix, default_elo_params
    p = default_elo_params()
    p["elo_coef"] = coef
    mu_h, mu_a = _mu_from_params(1600 + 100, 1600, 0.0, p)
    m = score_matrix(mu_h, mu_a, rho=p["rho"], max_goals=p["max_goals"])
    pw = float(np.sum(np.tril(m, k=-1)))
    pd = float(np.trace(m))
    return pw + 0.5 * pd


def main():
    cfg = utils.load_config()
    print(f"{'coef':>5} | {'EPS@100':>7} | {'OOSacc':>6} {'OOSexact':>8} {'Brier':>6} {'LogL':>6} {'MAEg':>6}")
    print(f"(Elo curve EPS@100 = {_elo_curve(100):.3f})")
    for coef in [0.55, 0.62, 0.65, 0.68, 0.70, 0.72, 0.75]:
        cfg["goal_model"]["elo_coef"] = coef
        rep = run_walk_forward_backtest()
        print(f"{coef:>5.2f} | {eps_at_100(coef):>7.3f} | "
              f"{rep.outcome_accuracy:>6.0%} {rep.exact_score_accuracy:>8.0%} "
              f"{rep.brier_score:>6.3f} {rep.log_loss:>6.3f} {rep.mae_total_goals:>6.3f}")


if __name__ == "__main__":
    main()
