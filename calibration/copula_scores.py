"""Gaussian copula score dependence (extends Dixon–Coles).

Dixon–Coles adjusts only the four low-score cells (0-0, 0-1, 1-0, 1-1).
A **Gaussian copula** ties the full discrete score grid via Sklar's theorem:

    P(H=i, A=j) = C(F_H(i), F_A(j)) - C(F_H(i-1), F_A(j))
                  - C(F_H(i), F_A(j-1)) + C(F_H(i-1), F_A(j-1))

where F are Poisson CDFs and C is the bivariate normal copula. Negative copula
correlation increases low-score mass (draw-friendly) in a smoother way than
the DC patch. Production blends copula + Dixon–Coles matrices for stability.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.stats import multivariate_normal, norm, poisson

from utils import get_config


def _ccfg(key: str, default: float) -> float:
    return float(get_config(f"goal_model.copula.{key}", default))


def _ccfg_bool(key: str, default: bool) -> bool:
    return bool(get_config(f"goal_model.copula.{key}", default))


def _copula_cdf_batch(u: np.ndarray, v: np.ndarray, rho: float) -> np.ndarray:
    """Vectorized bivariate normal copula CDF."""
    u = np.clip(u, 1e-9, 1.0 - 1e-9)
    v = np.clip(v, 1e-9, 1.0 - 1e-9)
    x, y = norm.ppf(u), norm.ppf(v)
    pts = np.column_stack([x.ravel(), y.ravel()])
    cdf = multivariate_normal.cdf(pts, cov=[[1.0, rho], [rho, 1.0]])
    return np.asarray(cdf, dtype=float).reshape(u.shape)


def _copula_cdf(u: float, v: float, rho: float) -> float:
    u = float(np.clip(u, 1e-9, 1.0 - 1e-9))
    v = float(np.clip(v, 1e-9, 1.0 - 1e-9))
    x, y = norm.ppf(u), norm.ppf(v)
    return float(multivariate_normal.cdf([x, y], cov=[[1.0, rho], [rho, 1.0]]))


def gaussian_copula_score_matrix(
    mu_h: float,
    mu_a: float,
    rho: float = -0.08,
    max_goals: int = 8,
) -> np.ndarray:
    """Discrete score matrix from a Gaussian copula + Poisson marginals."""
    goals = np.arange(max_goals)
    fh = poisson.cdf(goals, mu_h)
    fh_m1 = np.concatenate([[0.0], fh[:-1]])
    fa = poisson.cdf(goals, mu_a)
    fa_m1 = np.concatenate([[0.0], fa[:-1]])

    fi, fj = np.meshgrid(fh, fa, indexing="ij")
    fim1, _ = np.meshgrid(fh_m1, fa, indexing="ij")
    _, fam1 = np.meshgrid(fh, fa_m1, indexing="ij")
    fim1m1, _ = np.meshgrid(fh_m1, fa_m1, indexing="ij")

    c_ij = _copula_cdf_batch(fi, fj, rho)
    c_im1_j = _copula_cdf_batch(fim1, fj, rho)
    c_i_jm1 = _copula_cdf_batch(fi, fam1, rho)
    c_im1_jm1 = _copula_cdf_batch(fim1m1, fam1, rho)

    matrix = np.maximum(c_ij - c_im1_j - c_i_jm1 + c_im1_jm1, 0.0)
    total = matrix.sum()
    return matrix / total if total > 0 else matrix


def dynamic_copula_rho(mu_h: float, mu_a: float, base_rho: float) -> float:
    """Weaker low-score coupling when expected total goals is high."""
    if not _ccfg_bool("dynamic", True):
        return base_rho
    total = float(mu_h) + float(mu_a)
    hi = _ccfg("high_total", 3.0)
    lo = _ccfg("low_total", 2.4)
    rho_hi = _ccfg("rho_high", -0.02)
    if total >= hi:
        return rho_hi
    if total <= lo:
        return base_rho
    t = (total - lo) / max(hi - lo, 1e-6)
    return base_rho + t * (rho_hi - base_rho)


def blended_score_matrix(
    mu_h: float,
    mu_a: float,
    rho_dc: float,
    *,
    max_goals: int = 8,
    dc_matrix_fn=None,
) -> np.ndarray:
    """Blend Dixon–Coles and Gaussian copula score matrices."""
    if dc_matrix_fn is None:
        from calibration.wc_goals import score_matrix as dc_matrix_fn

    if not _ccfg_bool("enabled", True):
        return dc_matrix_fn(mu_h, mu_a, rho=rho_dc, max_goals=max_goals)

    w = _ccfg("weight", 0.35)
    w = max(0.0, min(1.0, w))
    rho_c = dynamic_copula_rho(mu_h, mu_a, _ccfg("rho", -0.08))

    m_dc = dc_matrix_fn(mu_h, mu_a, rho=rho_dc, max_goals=max_goals)
    m_co = gaussian_copula_score_matrix(mu_h, mu_a, rho=rho_c, max_goals=max_goals)
    blend = (1.0 - w) * m_dc + w * m_co
    total = blend.sum()
    return blend / total if total > 0 else blend
