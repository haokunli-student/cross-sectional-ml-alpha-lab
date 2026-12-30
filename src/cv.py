"""Purged and embargoed walk-forward cross-validation over rebalance dates."""

from dataclasses import dataclass
from typing import Iterator
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WalkForwardFold:
    fold_id: int
    train_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex


class PurgedWalkForwardSplit:
    """Expanding-window walk-forward splitter with explicit purge and embargo gaps.

    Parameters
    ----------
    min_train_periods : int
        Minimum number of unique decision dates in the initial training window.
    test_periods : int
        Number of unique decision dates per OOS test fold.
    purge_periods : int
        Gap removed from the end of training to prevent label overlap with test.
    embargo_periods : int
        Additional safety buffer between purged train end and test start.
    """

    def __init__(
        self,
        min_train_periods: int = 104,
        test_periods: int = 26,
        purge_periods: int = 1,
        embargo_periods: int = 1,
    ) -> None:
        if min_train_periods < 10 or test_periods < 1:
            raise ValueError("Invalid min_train_periods or test_periods.")
        if purge_periods < 0 or embargo_periods < 0:
            raise ValueError("purge_periods and embargo_periods must be non-negative.")
        self.min_train_periods = min_train_periods
        self.test_periods = test_periods
        self.purge_periods = purge_periods
        self.embargo_periods = embargo_periods

    def split(self, dates: pd.DatetimeIndex) -> Iterator[WalkForwardFold]:
        unique_dates = pd.DatetimeIndex(np.sort(pd.Index(dates).unique()))
        n = len(unique_dates)
        gap = self.purge_periods + self.embargo_periods
        train_end = self.min_train_periods
        fold_id = 0

        while train_end + gap < n:
            test_start = train_end + gap
            test_end = min(test_start + self.test_periods, n)
            yield WalkForwardFold(
                fold_id=fold_id,
                train_dates=unique_dates[:train_end],
                test_dates=unique_dates[test_start:test_end],
            )
            train_end = test_end - gap
            if train_end <= self.min_train_periods + fold_id:
                train_end = test_start
            fold_id += 1
