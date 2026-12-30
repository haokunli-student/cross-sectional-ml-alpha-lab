"""CLI runner for purged/embargoed walk-forward cross-sectional ML alpha audit."""

import argparse
import json
from pathlib import Path
import pandas as pd

from src.cv import PurgedWalkForwardSplit
from src.data import fetch_etf_prices, generate_synthetic_prices
from src.evaluation import backtest_predictions
from src.features import build_feature_panel
from src.models import build_model, rank_average_predictions


def run_walk_forward(
    X: pd.DataFrame,
    y: pd.Series,
    model_names: list[str],
    min_train_periods: int = 104,
    test_periods: int = 26,
    purge_periods: int = 1,
    embargo_periods: int = 1,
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

    oos_preds = {name: pd.concat(chunks).sort_index() for name, chunks in oof_chunks.items() if chunks}
    if len(oos_preds) > 1:
        oos_preds["ensemble"] = rank_average_predictions(oos_preds)
    return oos_preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cross-Sectional ML Alpha Walk-Forward Audit.")
    parser.add_argument("--synthetic", action="store_true", help="Use offline synthetic price panel.")
    parser.add_argument("--models", nargs="+", default=["ridge", "lightgbm", "xgboost"])
    parser.add_argument("--cost-bps", nargs="+", type=float, default=[0.0, 5.0, 10.0, 20.0])
    parser.add_argument("--out", type=Path, default=Path("reports/metrics.json"))
    args = parser.parse_args()

    prices = generate_synthetic_prices() if args.synthetic else fetch_etf_prices()
    X, y, feature_cols = build_feature_panel(prices)
    oos_preds = run_walk_forward(X, y, model_names=args.models)

    results = {
        "data_mode": "synthetic" if args.synthetic else "yfinance",
        "n_features": len(feature_cols),
        "models": {},
    }
    for name, pred_series in oos_preds.items():
        metrics = backtest_predictions(pred_series, y.reindex(pred_series.index), cost_bps_list=args.cost_bps)
        results["models"][name] = metrics
        s0 = metrics["cost_grid"]["0bps"]["sharpe"]
        s10 = metrics["cost_grid"].get("10bps", {}).get("sharpe", float("nan"))
        print(
            f"{name:10s} | RankIC={metrics['mean_rank_ic']:+.4f} | ICIR={metrics['rank_icir']:+.2f} "
            f"| AnnTO={metrics['ann_turnover']:.1%} | Sharpe(0bps)={s0:+.2f} | Sharpe(10bps)={s10:+.2f}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
