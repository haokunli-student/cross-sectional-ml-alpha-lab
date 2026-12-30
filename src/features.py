"""Strictly causal cross-sectional feature engineering and forward-return targets."""

import numpy as np
import pandas as pd


def _cross_sectional_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Map each row cross-sectionally into [-1, 1] without using future timestamps."""
    ranks = df.rank(axis=1, pct=True)
    return 2.0 * ranks - 1.0


def build_feature_panel(
    prices: pd.DataFrame,
    rebalance_freq: str = "W-FRI",
    horizon_periods: int = 1,
    benchmark_col: str = "SPY",
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Build a MultiIndex (date, ticker) causal feature table and forward-return target.

    All features at decision date t strictly use prices <= t.
    Target y_t is the forward return from t to t + horizon_periods, normalized cross-sectionally.
    """
    daily_ret = prices.pct_change()
    mkt_ret = daily_ret[benchmark_col] if benchmark_col in daily_ret.columns else daily_ret.mean(axis=1)

    # Strictly causal daily features (using only information <= t)
    f_mom_5 = prices.pct_change(5)
    f_mom_21 = prices.pct_change(21)
    f_mom_63 = prices.pct_change(63)
    f_mom_126 = prices.pct_change(126)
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
    fwd_ret = rebal_prices.pct_change(horizon_periods).shift(-horizon_periods)

    stacked_features = {}
    for name, feat_df in raw_features.items():
        sampled = feat_df.reindex(rebal_dates, method="ffill")
        normed = _cross_sectional_rank(sampled)
        stacked_features[name] = normed.stack(future_stack=True)

    X = pd.DataFrame(stacked_features)
    y = fwd_ret.stack(future_stack=True).rename("fwd_return")
    panel = X.join(y, how="inner").dropna()
    feature_cols = list(raw_features.keys())
    return panel[feature_cols], panel["fwd_return"], feature_cols
