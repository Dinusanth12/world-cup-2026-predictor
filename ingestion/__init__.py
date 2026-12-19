"""Ingestion module package."""

from .base import DataFetcher
from .results import RecentResultsFetcher
from .elo import EloRatingFetcher

__all__ = [
    "DataFetcher",
    "RecentResultsFetcher",
    "EloRatingFetcher",
]
