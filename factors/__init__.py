"""Regularized, configurable predictive-factor adjustments on top of the
Elo->goals baseline (head-to-head, recent form, rest, manual injuries, stage).
"""

from .adjustments import Adjustments, FactorBreakdown, compute_adjustments

__all__ = ["Adjustments", "FactorBreakdown", "compute_adjustments"]
