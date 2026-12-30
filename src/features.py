"""Strictly causal cross-sectional feature engineering and forward-return targets."""

import numpy as np
import pandas as pd


def _cross_sectional_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Map each row cross-sectionally into [-1, 1] without using future timestamps."""
    ranks = df.rank(axis=1, pct=True)
    return 2.0 * ranks - 1.0


def build_forward_returns(
    prices: pd.DataFrame,
    horizons: list[int] | tuple[int, ...] = (1, 2, 4, 8),
    rebalance_freq: str = "W-FRI",
) -> dict[int, pd.Series]:
    """Compute MultiIndex (date, ticker) forward returns for multiple rebalance horizons.

    Missing prices are never forward-filled or zero-filled; unavailable assets stay NaN.
    """
    rebal_prices = prices.resample(rebalance_freq).last().dropna(how="all")
    out: dict[int, pd.Series] = {}
    for h in horizons:
        if h < 1:
            raise ValueError(f"Horizon must be >= 1, got {h}")
        fwd = rebal_prices.pct_change(h, fill_method=None).shift(-h)
        out[int(h)] = fwd.stack(future_stack=True).dropna().rename(f"fwd_ret_{h}w")
    return out


def build_feature_panel(
    prices: pd.DataFrame,
    rebalance_freq: str = "W-FRI",
    horizon_periods: int = 1,
    benchmark_col: str = "SPY",
    min_cross_section: int = 4,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Build a MultiIndex (date, ticker) causal feature table and forward-return target.

    All features at decision date t strictly use prices <= t.
    Handles dynamic available cross-sections (e.g., ETFs listing after start date):
    missing assets are never filled with zero, and early dates are kept whenever
    at least ``min_cross_section`` assets have complete features and targets.
    """
    daily_ret = prices.pct_change(fill_method=None)
    mkt_ret = daily_ret[benchmark_col] if benchmark_col in daily_ret.columns else daily_ret.mean(axis=1)

    # Strictly causal daily features (using only information <= t, no implicit fill)
    f_mom_5 = prices.pct_change(5, fill_method=None)
    f_mom_21 = prices.pct_change(21, fill_method=None)
    f_mom_63 = prices.pct_change(63, fill_method=None)
    f_mom_126 = prices.pct_change(126, fill_method=None)
    f_mom_252_21 = prices.shift(21) / prices.shift(252) - 1.0
    f_vol_21 = daily_ret.rolling(21).std() * np.sqrt(252.0)
    f_vol_63 = daily_ret.rolling(63).std() * np.sqrt(252.0)
    f_vol_ratio = f_vol_21 / f_vol_63.replace(0.0, np.nan)
    f_dd_63 = prices / prices.rolling(63).max() - 1.0
    f_rev_5 = -f_mom_5

    # Trailing 63-day market beta
    mkt_var = mkt_ret.rolling(63).var().replace(0.0, np.nan)
    f_beta_63 = daily_ret.rolling(63).cov(mkt_ret).div(mkt_var, axis=0)

    raw_features = {
        "mom_5": f_mom_5,
        "mom_21": f_mom_21,
        "mom_63": f_mom_63,
        "mom_126": f_mom_126,
        "mom_252_21": f_mom_252_21,
        "vol_21": f_vol_21,
        "vol_63": f_vol_63,
        "vol_ratio": f_vol_ratio,
        "dd_63": f_dd_63,
        "rev_5": f_rev_5,
        "beta_63": f_beta_63,
    }

    # Resample to decision dates (last available price on or before rebalance date)
    rebal_prices = prices.resample(rebalance_freq).last().dropna(how="all")
    rebal_dates = rebal_prices.index
    active_mask = rebal_prices.notna()
    fwd_ret = rebal_prices.pct_change(horizon_periods, fill_method=None).shift(-horizon_periods)

    # Restrict cross-sectional ranking strictly to assets with valid price & complete features
    sampled_raw: dict[str, pd.DataFrame] = {}
    complete_mask = active_mask.copy()
    for name, feat_df in raw_features.items():
        sampled = feat_df.reindex(rebal_dates, method="ffill", limit=5).where(active_mask)
        sampled_raw[name] = sampled
        complete_mask &= sampled.notna()

    stacked_features = {}
    for name, sampled in sampled_raw.items():
        normed = _cross_sectional_rank(sampled.where(complete_mask))
        stacked_features[name] = normed.stack(future_stack=True)

    X = pd.DataFrame(stacked_features)
    y = fwd_ret.stack(future_stack=True).rename("fwd_return")
    panel = X.join(y, how="inner").dropna()

    # Keep all dates with a usable cross-section without dropping early dates unnecessarily
    date_counts = panel.groupby(level=0).size()
    valid_dates = date_counts[date_counts >= min_cross_section].index
    panel = panel.loc[panel.index.get_level_values(0).isin(valid_dates)].sort_index()

    feature_cols = list(raw_features.keys())
    return panel[feature_cols], panel["fwd_return"], feature_cols
