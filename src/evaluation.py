"""Cross-sectional IC/RankIC metrics, rank-weighted dollar-neutral backtest, and cost audit."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def compute_ic_series(preds: pd.Series, targets: pd.Series) -> pd.DataFrame:
    """Compute per-date Pearson IC and Spearman RankIC across the cross-section."""
    df = pd.concat([preds.rename("pred"), targets.rename("y")], axis=1).dropna()
    rows = []
    for dt, grp in df.groupby(level=0):
        if len(grp) < 4 or grp["pred"].std() == 0 or grp["y"].std() == 0:
            continue
        ic = float(grp["pred"].corr(grp["y"]))
        rank_ic = float(spearmanr(grp["pred"], grp["y"]).statistic)
        rows.append({"date": dt, "ic": ic, "rank_ic": rank_ic})
    return pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame(columns=["ic", "rank_ic"])


def predictions_to_neutral_weights(preds: pd.Series) -> pd.DataFrame:
    """Convert MultiIndex (date, ticker) predictions into dollar-neutral unit-gross weights."""
    wide = preds.unstack(level=1)
    ranks = wide.rank(axis=1, pct=True)
    centered = ranks.sub(ranks.mean(axis=1), axis=0)
    gross = centered.abs().sum(axis=1).replace(0.0, np.nan)
    return centered.div(gross, axis=0).fillna(0.0)


def compute_ic_decay(
    preds: pd.Series,
    fwd_returns_by_horizon: dict[int, pd.Series],
    periods_per_year: int = 52,
) -> pd.DataFrame:
    """Evaluate cross-sectional IC / RankIC across multiple forward horizons.

    To avoid inflating ICIR on overlapping multi-period targets (h > 1), annualization
    uses effective non-overlapping frequency ``sqrt(periods_per_year / h)``.
    """
    rows = []
    for horizon in sorted(fwd_returns_by_horizon):
        if horizon < 1:
            raise ValueError(f"Horizon must be >= 1, got {horizon}")
        ic_df = compute_ic_series(preds, fwd_returns_by_horizon[horizon])
        if ic_df.empty:
            rows.append(
                {
                    "horizon_weeks": int(horizon),
                    "n_dates": 0,
                    "mean_ic": float("nan"),
                    "mean_rank_ic": float("nan"),
                    "rank_ic_std": float("nan"),
                    "rank_icir": float("nan"),
                    "rank_ic_hit_rate": float("nan"),
                }
            )
            continue
        r_ic = ic_df["rank_ic"].dropna()
        std_r = float(r_ic.std(ddof=1)) if len(r_ic) > 1 else 0.0
        eff_scale = np.sqrt(periods_per_year / float(horizon))
        icir = float(r_ic.mean() / std_r * eff_scale) if std_r > 0 else 0.0
        rows.append(
            {
                "horizon_weeks": int(horizon),
                "n_dates": int(len(r_ic)),
                "mean_ic": float(ic_df["ic"].mean()),
                "mean_rank_ic": float(r_ic.mean()),
                "rank_ic_std": std_r,
                "rank_icir": icir,
                "rank_ic_hit_rate": float((r_ic > 0.0).mean()),
            }
        )
    return pd.DataFrame(rows).set_index("horizon_weeks")


def smooth_predictions_ema(
    preds: pd.Series,
    span: int = 4,
    rank_normalize: bool = True,
) -> pd.Series:
    """Apply strictly causal per-ticker EMA smoothing to cross-sectional predictions.

    Optionally cross-sectionally rank-normalizes each date into [-0.5, 0.5] before
    smoothing so shifts in model prediction scale do not dominate the EMA filter.
    Unavailable (NaN) ticker-dates remain excluded from the output.
    """
    if span < 1:
        raise ValueError(f"EMA span must be >= 1, got {span}")
    wide = preds.unstack(level=1).sort_index()
    active = wide.notna()
    signal = (wide.rank(axis=1, pct=True) - 0.5) if rank_normalize else wide
    smoothed = signal.ewm(span=span, adjust=False, min_periods=1).mean()
    smoothed = smoothed.where(active)
    base_name = preds.name or "pred"
    return smoothed.stack(future_stack=True).dropna().sort_index().rename(f"{base_name}_ema{span}")


def compute_ex_best_year_metrics(
    net_returns: pd.Series,
    periods_per_year: int = 52,
) -> dict[str, object]:
    """Compute robustness metrics after removing the single best calendar year."""
    if net_returns.empty:
        return {
            "best_year": None,
            "best_year_return": float("nan"),
            "n_periods": 0,
            "ann_return": float("nan"),
            "ann_vol": float("nan"),
            "sharpe": float("nan"),
            "max_drawdown": float("nan"),
        }
    yearly = (1.0 + net_returns).groupby(net_returns.index.year).prod() - 1.0
    best_year = int(yearly.idxmax())
    best_year_ret = float(yearly.loc[best_year])
    ex = net_returns[net_returns.index.year != best_year]
    if ex.empty:
        return {
            "best_year": best_year,
            "best_year_return": best_year_ret,
            "n_periods": 0,
            "ann_return": float("nan"),
            "ann_vol": float("nan"),
            "sharpe": float("nan"),
            "max_drawdown": float("nan"),
        }
    ann_ret = float((1.0 + ex.mean()) ** periods_per_year - 1.0)
    ann_vol = float(ex.std(ddof=1) * np.sqrt(periods_per_year)) if len(ex) > 1 else 0.0
    sharpe = float(ann_ret / ann_vol) if ann_vol > 0 else 0.0
    eq = (1.0 + ex).cumprod()
    max_dd = float((eq / eq.cummax() - 1.0).min())
    return {
        "best_year": best_year,
        "best_year_return": best_year_ret,
        "n_periods": int(len(ex)),
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
    }


def _compute_portfolio_streams(
    preds: pd.Series,
    fwd_returns: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Return aligned (gross_return, drift_adjusted_one_way_turnover) weekly series."""
    weights = predictions_to_neutral_weights(preds)
    rets_wide = fwd_returns.unstack(level=1).reindex_like(weights).fillna(0.0)
    gross_ret = (weights * rets_wide).sum(axis=1)

    prev_w = weights.shift(1).fillna(0.0)
    prev_r = rets_wide.shift(1).fillna(0.0)
    drifted = prev_w * (1.0 + prev_r)
    denom = 1.0 + (prev_w * prev_r).sum(axis=1)
    drifted = drifted.div(denom.replace(0.0, np.nan), axis=0).fillna(0.0)
    one_way_to = 0.5 * (weights - drifted).abs().sum(axis=1)
    one_way_to.iloc[0] = 0.5 * weights.iloc[0].abs().sum()
    return gross_ret, one_way_to


def backtest_predictions(
    preds: pd.Series,
    fwd_returns: pd.Series,
    cost_bps_list: list[float] | None = None,
    periods_per_year: int = 52,
) -> dict[str, object]:
    """Run drift-adjusted turnover and transaction-cost backtest for OOS predictions."""
    cost_bps_list = cost_bps_list or [0.0, 5.0, 10.0, 20.0]
    gross_ret, one_way_to = _compute_portfolio_streams(preds, fwd_returns)

    ic_df = compute_ic_series(preds, fwd_returns)
    mean_ic = float(ic_df["ic"].mean()) if not ic_df.empty else float("nan")
    mean_rank_ic = float(ic_df["rank_ic"].mean()) if not ic_df.empty else float("nan")
    icir = (
        float(ic_df["rank_ic"].mean() / ic_df["rank_ic"].std(ddof=1) * np.sqrt(periods_per_year))
        if len(ic_df) > 1 and ic_df["rank_ic"].std(ddof=1) > 0
        else 0.0
    )

    cost_results = {}
    for bps in cost_bps_list:
        net = gross_ret - 2.0 * one_way_to * (bps / 10000.0)
        ann_ret = float((1.0 + net.mean()) ** periods_per_year - 1.0)
        ann_vol = float(net.std(ddof=1) * np.sqrt(periods_per_year))
        sharpe = float(ann_ret / ann_vol) if ann_vol > 0 else 0.0
        eq = (1.0 + net).cumprod()
        max_dd = float((eq / eq.cummax() - 1.0).min())
        ex_best = compute_ex_best_year_metrics(net, periods_per_year=periods_per_year)
        cost_results[f"{bps:g}bps"] = {
            "ann_return": ann_ret,
            "ann_vol": ann_vol,
            "sharpe": sharpe,
            "max_drawdown": max_dd,
            "ex_best_year": ex_best,
        }

    return {
        "n_periods": int(len(gross_ret)),
        "mean_ic": mean_ic,
        "mean_rank_ic": mean_rank_ic,
        "rank_icir": icir,
        "ann_turnover": float(one_way_to.mean() * periods_per_year),
        "cost_grid": cost_results,
    }
