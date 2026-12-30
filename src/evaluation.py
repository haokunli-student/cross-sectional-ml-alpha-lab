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


def backtest_predictions(
    preds: pd.Series,
    fwd_returns: pd.Series,
    cost_bps_list: list[float] | None = None,
    periods_per_year: int = 52,
) -> dict[str, object]:
    """Run drift-adjusted turnover and transaction-cost backtest for OOS predictions."""
    cost_bps_list = cost_bps_list or [0.0, 5.0, 10.0, 20.0]
    weights = predictions_to_neutral_weights(preds)
    rets_wide = fwd_returns.unstack(level=1).reindex_like(weights).fillna(0.0)

    gross_ret = (weights * rets_wide).sum(axis=1)

    # Drift-adjusted one-way turnover
    prev_w = weights.shift(1).fillna(0.0)
    prev_r = rets_wide.shift(1).fillna(0.0)
    drifted = prev_w * (1.0 + prev_r)
    denom = 1.0 + (prev_w * prev_r).sum(axis=1)
    drifted = drifted.div(denom.replace(0.0, np.nan), axis=0).fillna(0.0)
    one_way_to = 0.5 * (weights - drifted).abs().sum(axis=1)
    one_way_to.iloc[0] = 0.5 * weights.iloc[0].abs().sum()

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
        cost_results[f"{bps:g}bps"] = {
            "ann_return": ann_ret,
            "ann_vol": ann_vol,
            "sharpe": sharpe,
            "max_drawdown": max_dd,
        }

    return {
        "n_periods": int(len(gross_ret)),
        "mean_ic": mean_ic,
        "mean_rank_ic": mean_rank_ic,
        "rank_icir": icir,
        "ann_turnover": float(one_way_to.mean() * periods_per_year),
        "cost_grid": cost_results,
    }
