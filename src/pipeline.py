"""CLI runner for purged/embargoed walk-forward cross-sectional ML alpha audit."""

import argparse
import json
from pathlib import Path
import pandas as pd

from src.cv import PurgedWalkForwardSplit
from src.data import fetch_etf_prices, generate_synthetic_prices
from src.evaluation import (
    backtest_predictions,
    compute_ic_decay,
    smooth_predictions_ema,
)
from src.features import build_feature_panel, build_forward_returns
from src.models import build_model, extract_feature_importance, rank_average_predictions


def run_walk_forward(
    X: pd.DataFrame,
    y: pd.Series,
    model_names: list[str],
    min_train_periods: int = 104,
    test_periods: int = 26,
    purge_periods: int = 1,
    embargo_periods: int = 1,
    feature_importances_out: dict[str, pd.DataFrame] | None = None,
) -> dict[str, pd.Series]:
    """Fit models strictly within expanding purged/embargoed folds and collect OOS predictions."""
    dates = X.index.get_level_values(0)
    splitter = PurgedWalkForwardSplit(
        min_train_periods=min_train_periods,
        test_periods=test_periods,
        purge_periods=purge_periods,
        embargo_periods=embargo_periods,
    )

    oof_chunks: dict[str, list[pd.Series]] = {m: [] for m in model_names}
    imp_chunks: dict[str, list[pd.Series]] = {m: [] for m in model_names}
    feature_cols = list(X.columns)

    for fold in splitter.split(dates):
        train_mask = dates.isin(fold.train_dates)
        test_mask = dates.isin(fold.test_dates)
        X_train, y_train = X.loc[train_mask], y.loc[train_mask]
        X_test = X.loc[test_mask]
        if X_train.empty or X_test.empty:
            continue

        # Cross-sectionally rank-normalize training target to stabilize tree/linear fits
        y_train_rank = y_train.groupby(level=0).rank(pct=True) - 0.5
        for name in model_names:
            model = build_model(name)
            model.fit(X_train, y_train_rank)
            preds = pd.Series(model.predict(X_test), index=X_test.index, name=name)
            oof_chunks[name].append(preds)
            imp = extract_feature_importance(model, feature_cols)
            if not imp.empty:
                imp_chunks[name].append(imp.rename(fold.fold_id))

    if feature_importances_out is not None:
        for name, chunks in imp_chunks.items():
            if chunks:
                feature_importances_out[name] = pd.concat(chunks, axis=1).T

    oos_preds = {name: pd.concat(chunks).sort_index() for name, chunks in oof_chunks.items() if chunks}
    if len(oos_preds) > 1:
        oos_preds["ensemble"] = rank_average_predictions(oos_preds)
    return oos_preds


def _format_summary_line(name: str, metrics: dict[str, object]) -> str:
    grid = metrics["cost_grid"]
    s0 = grid["0bps"]["sharpe"]
    s5 = grid.get("5bps", {}).get("sharpe", float("nan"))
    s10 = grid.get("10bps", {}).get("sharpe", float("nan"))
    s20 = grid.get("20bps", {}).get("sharpe", float("nan"))
    ex0 = grid["0bps"]["ex_best_year"]["sharpe"]
    return (
        f"{name:18s} | RankIC={metrics['mean_rank_ic']:+.4f} | ICIR={metrics['rank_icir']:+.2f} "
        f"| AnnTO={metrics['ann_turnover']:.1%} | S0={s0:+.2f} | S5={s5:+.2f} "
        f"| S10={s10:+.2f} | S20={s20:+.2f} | ExBest0={ex0:+.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cross-Sectional ML Alpha Walk-Forward Audit.")
    parser.add_argument("--synthetic", action="store_true", help="Use offline synthetic price panel.")
    parser.add_argument("--models", nargs="+", default=["ridge", "lightgbm", "xgboost"])
    parser.add_argument("--cost-bps", nargs="+", type=float, default=[0.0, 5.0, 10.0, 20.0])
    parser.add_argument("--ema-span", type=int, default=4, help="EMA span (weeks) for Smoothed Ensemble.")
    parser.add_argument("--horizons", nargs="+", type=int, default=[1, 2, 4, 8], help="Forward IC decay horizons (weeks).")
    parser.add_argument("--out", type=Path, default=Path("reports/metrics.json"))
    parser.add_argument("--generate-report", action="store_true", help="Generate assets/*.png and reports/audit_report.md.")
    args = parser.parse_args()

    prices = generate_synthetic_prices() if args.synthetic else fetch_etf_prices()
    X, y, feature_cols = build_feature_panel(prices)
    fwd_by_horizon = build_forward_returns(prices, horizons=args.horizons)

    imp_by_model: dict[str, pd.DataFrame] = {}
    oos_preds = run_walk_forward(
        X,
        y,
        model_names=args.models,
        feature_importances_out=imp_by_model,
    )

    if "ensemble" in oos_preds and args.ema_span > 1:
        oos_preds[f"smoothed_ensemble"] = smooth_predictions_ema(
            oos_preds["ensemble"], span=args.ema_span
        )

    results: dict[str, object] = {
        "data_mode": "synthetic" if args.synthetic else "yfinance",
        "price_start": str(prices.index.min().date()),
        "price_end": str(prices.index.max().date()),
        "n_assets": int(prices.shape[1]),
        "oos_start": str(next(iter(oos_preds.values())).index.get_level_values(0).min().date()),
        "oos_end": str(next(iter(oos_preds.values())).index.get_level_values(0).max().date()),
        "n_features": len(feature_cols),
        "ema_span": int(args.ema_span),
        "horizons_weeks": [int(h) for h in args.horizons],
        "models": {},
        "ic_decay": {},
        "ema_tradeoff": [],
        "feature_importance": {},
    }

    for name, pred_series in oos_preds.items():
        metrics = backtest_predictions(pred_series, y.reindex(pred_series.index), cost_bps_list=args.cost_bps)
        results["models"][name] = metrics
        decay_df = compute_ic_decay(pred_series, fwd_by_horizon)
        results["ic_decay"][name] = decay_df.reset_index().to_dict(orient="records")
        print(_format_summary_line(name, metrics))

    if "ensemble" in oos_preds:
        for span in [1, 2, 3, 4, 6, 8]:
            sig = (
                oos_preds["ensemble"]
                if span == 1
                else smooth_predictions_ema(oos_preds["ensemble"], span=span)
            )
            m = backtest_predictions(sig, y.reindex(sig.index), cost_bps_list=args.cost_bps)
            results["ema_tradeoff"].append(
                {
                    "ema_span": span,
                    "mean_rank_ic": m["mean_rank_ic"],
                    "rank_icir": m["rank_icir"],
                    "ann_turnover": m["ann_turnover"],
                    "sharpe_0bps": m["cost_grid"]["0bps"]["sharpe"],
                    "sharpe_5bps": m["cost_grid"].get("5bps", {}).get("sharpe"),
                    "sharpe_10bps": m["cost_grid"].get("10bps", {}).get("sharpe"),
                    "sharpe_20bps": m["cost_grid"].get("20bps", {}).get("sharpe"),
                }
            )

    for name, imp_df in imp_by_model.items():
        mean_imp = imp_df.mean(axis=0).sort_values(ascending=False)
        results["feature_importance"][name] = {k: float(v) for k, v in mean_imp.items()}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if args.generate_report:
        from src.reporting import generate_charts_and_audit_report

        generate_charts_and_audit_report(
            results=results,
            oos_preds=oos_preds,
            y=y,
            fwd_by_horizon=fwd_by_horizon,
            cost_bps_list=args.cost_bps,
            ema_span=args.ema_span,
        )


if __name__ == "__main__":
    main()
