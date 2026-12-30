"""Unit tests enforcing feature causality, purge/embargo separation, and portfolio neutrality."""

import numpy as np
import pandas as pd

from src.cv import PurgedWalkForwardSplit
from src.data import generate_synthetic_prices
from src.evaluation import predictions_to_neutral_weights
from src.features import build_feature_panel


def test_feature_panel_strict_causality() -> None:
    prices = generate_synthetic_prices(n_days=600, seed=13)
    X_orig, _, _ = build_feature_panel(prices)

    # Mutate the last 20 business days dramatically
    prices_mut = prices.copy()
    prices_mut.iloc[-20:] *= 3.5
    X_mut, _, _ = build_feature_panel(prices_mut)

    cutoff = prices.index[-25]
    orig_prefix = X_orig.loc[X_orig.index.get_level_values(0) <= cutoff]
    mut_prefix = X_mut.loc[X_mut.index.get_level_values(0) <= cutoff]
    assert orig_prefix.index.equals(mut_prefix.index)
    assert np.allclose(orig_prefix.to_numpy(), mut_prefix.to_numpy(), atol=1e-12)


def test_purged_walk_forward_no_overlap() -> None:
    dates = pd.date_range("2015-01-02", periods=300, freq="W-FRI")
    splitter = PurgedWalkForwardSplit(
        min_train_periods=104,
        test_periods=26,
        purge_periods=2,
        embargo_periods=1,
    )
    folds = list(splitter.split(dates))
    assert len(folds) >= 4
    date_to_pos = {d: i for i, d in enumerate(dates)}
    for fold in folds:
        max_tr = max(date_to_pos[d] for d in fold.train_dates)
        min_te = min(date_to_pos[d] for d in fold.test_dates)
        assert min_te - max_tr > 3  # Strictly enforces purge (2) + embargo (1) gap
        assert len(set(fold.train_dates).intersection(set(fold.test_dates))) == 0


def test_neutral_weights_invariants() -> None:
    idx = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-05", periods=5, freq="W-FRI"), ["A", "B", "C", "D", "E", "F"]],
        names=["date", "ticker"],
    )
    rng = np.random.default_rng(7)
    preds = pd.Series(rng.normal(size=len(idx)), index=idx)
    w = predictions_to_neutral_weights(preds)
    assert np.allclose(w.sum(axis=1).to_numpy(), 0.0, atol=1e-12)
    assert np.allclose(w.abs().sum(axis=1).to_numpy(), 1.0, atol=1e-12)
