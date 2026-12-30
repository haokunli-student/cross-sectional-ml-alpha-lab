"""Unit tests enforcing feature causality, purge/embargo separation, and portfolio neutrality."""

import numpy as np
import pandas as pd

from src.cv import PurgedWalkForwardSplit
from src.data import generate_synthetic_prices
from src.evaluation import (
    backtest_predictions,
    compute_ex_best_year_metrics,
    compute_ic_decay,
    predictions_to_neutral_weights,
    smooth_predictions_ema,
)
from src.features import build_feature_panel, build_forward_returns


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


def test_dynamic_cross_section_late_listing() -> None:
    prices = generate_synthetic_prices(
        tickers=["SPY", "QQQ", "IWM", "TLT", "GLD", "LATE"],
        n_days=750,
        seed=21,
    )
    # Simulate LATE ETF listing halfway through the sample
    prices.loc[prices.index[:350], "LATE"] = np.nan
    X, y, _ = build_feature_panel(prices, min_cross_section=4)
    dates = X.index.get_level_values(0)
    # Early dates remain available with 5 ETFs rather than being dropped entirely
    early_cutoff = prices.index[350]
    early_dates = dates[dates < early_cutoff]
    assert len(early_dates) > 10
    assert "LATE" not in X.loc[dates < early_cutoff].index.get_level_values(1)
    # After listing + 252-day lookback, LATE enters the cross-section
    assert "LATE" in X.index.get_level_values(1)
    assert X.isna().sum().sum() == 0
    assert y.isna().sum() == 0


def test_ic_decay_horizons_and_signal_sign() -> None:
    prices = generate_synthetic_prices(n_days=500, seed=5)
    fwd_map = build_forward_returns(prices, horizons=(1, 2, 4, 8))
    assert list(fwd_map.keys()) == [1, 2, 4, 8]
    # Perfect predictor at 1w horizon must yield RankIC == 1.0 at h=1
    perfect = fwd_map[1].copy().rename("perfect")
    decay = compute_ic_decay(perfect, fwd_map)
    assert list(decay.index) == [1, 2, 4, 8]
    assert np.isclose(decay.loc[1, "mean_rank_ic"], 1.0, atol=1e-12)
    assert np.isclose(decay.loc[1, "rank_ic_hit_rate"], 1.0, atol=1e-12)
    assert decay.loc[1, "mean_rank_ic"] > decay.loc[8, "mean_rank_ic"]


def test_ema_smoothing_causality_and_turnover_reduction() -> None:
    dates = pd.date_range("2022-01-07", periods=60, freq="W-FRI")
    tickers = ["A", "B", "C", "D", "E", "F", "G", "H"]
    idx = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    rng = np.random.default_rng(99)
    raw = pd.Series(rng.normal(size=len(idx)), index=idx, name="raw")
    fwd = pd.Series(rng.normal(0.0, 0.02, size=len(idx)), index=idx, name="fwd")

    smooth_orig = smooth_predictions_ema(raw, span=4)
    raw_mut = raw.copy()
    raw_mut.loc[raw_mut.index.get_level_values(0) > dates[30]] *= -10.0
    smooth_mut = smooth_predictions_ema(raw_mut, span=4)

    mask = smooth_orig.index.get_level_values(0) <= dates[30]
    assert np.allclose(smooth_orig.loc[mask].to_numpy(), smooth_mut.loc[mask].to_numpy(), atol=1e-12)

    m_raw = backtest_predictions(raw, fwd)
    m_smooth = backtest_predictions(smooth_orig, fwd)
    assert m_smooth["ann_turnover"] < m_raw["ann_turnover"]


def test_ex_best_year_metrics_excludes_top_year() -> None:
    dates = pd.date_range("2021-01-01", periods=156, freq="W-FRI")
    # 2021 moderate negative, 2022 huge positive (best year), 2023 flat positive
    vals = np.where(
        dates.year == 2022,
        0.02,
        np.where(dates.year == 2021, -0.005, 0.001),
    )
    rets = pd.Series(vals, index=dates)
    res = compute_ex_best_year_metrics(rets)
    assert res["best_year"] == 2022
    assert res["ann_return"] < 0.0
