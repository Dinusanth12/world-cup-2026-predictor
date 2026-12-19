"""Diagnostic: compare the model's Elo->1X2 mapping to the canonical Elo
expected-score curve at neutral venue. Tells us objectively whether the
supremacy mapping (elo_coef) is too flat or too sharp.
"""
import math
from calibration.wc_goals import score_matrix, _mu_from_params, default_elo_params


def elo_expected_score(d_elo: float) -> float:
    """Canonical Elo expected points share for the higher-rated side."""
    return 1.0 / (1.0 + 10 ** (-d_elo / 400.0))


def model_1x2(d_elo: float, params, host=0.0):
    # home is the favorite by d_elo
    mu_h, mu_a = _mu_from_params(1500 + d_elo, 1500.0, host, params)
    m = score_matrix(mu_h, mu_a, rho=params.get("rho", -0.13),
                     max_goals=params.get("max_goals", 8))
    import numpy as np
    p_home = float(np.sum(np.tril(m, k=-1)))
    p_draw = float(np.trace(m))
    p_away = float(np.sum(np.triu(m, k=1)))
    return p_home, p_draw, p_away, mu_h, mu_a


def report(elo_coef, base_mu=1.35, rho=-0.13):
    params = default_elo_params()
    params["elo_coef"] = elo_coef
    params["base_mu"] = base_mu
    params["rho"] = rho
    print(f"\n=== elo_coef={elo_coef}, base_mu={base_mu}, rho={rho} ===")
    print(f"{'dElo':>5} {'EloE':>6} | {'pWin':>6} {'pDr':>6} {'pLos':>6} "
          f"{'modelE':>7} {'mu_h':>5} {'mu_a':>5}")
    for d in [0, 50, 100, 150, 200, 300, 400]:
        pw, pd, pl, mh, ma = model_1x2(d, params)
        modelE = pw + 0.5 * pd
        elo_e = elo_expected_score(d)
        print(f"{d:>5} {elo_e:>6.3f} | {pw:>6.3f} {pd:>6.3f} {pl:>6.3f} "
              f"{modelE:>7.3f} {mh:>5.2f} {ma:>5.2f}")


def fit_coef():
    """Find elo_coef minimizing squared error between modelE and EloE over a
    realistic, frequency-weighted Elo-gap range."""
    params = default_elo_params()
    # Weight gaps by rough frequency in international football (most games are
    # within ~150 Elo; blowout mismatches are rarer).
    gaps = [(0, 3), (25, 3), (50, 3), (75, 2.5), (100, 2), (125, 1.5),
            (150, 1.2), (200, 0.8), (250, 0.5), (300, 0.3), (400, 0.15)]
    best = (None, 1e9)
    for c in [x / 100 for x in range(40, 121, 1)]:
        params["elo_coef"] = c
        params["base_mu"] = 1.35
        err = 0.0
        for d, w in gaps:
            pw, pd, pl, _, _ = model_1x2(d, params)
            modelE = pw + 0.5 * pd
            err += w * (modelE - elo_expected_score(d)) ** 2
        if err < best[1]:
            best = (c, err)
    print(f"\nBest-fit elo_coef (modelE ~ EloE): {best[0]:.2f} (sse={best[1]:.5f})")
    return best[0]


if __name__ == "__main__":
    for coef in [0.55, 0.70, 0.85, 1.00]:
        report(coef)
    fit_coef()
