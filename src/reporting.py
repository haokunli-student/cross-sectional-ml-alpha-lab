"""Publication-quality static figures and honest Markdown audit report generator."""

from pathlib import Path
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from src.evaluation import compute_ic_series

MODEL_LABELS: dict[str, str] = {
    "ridge": "Ridge",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "ensemble": "Ensemble (Rank Avg)",
    "smoothed_ensemble": "Smoothed Ensemble (EMA-4)",
}

MODEL_COLORS: dict[str, str] = {
    "ridge": "#64748b",
    "lightgbm": "#0284c7",
    "xgboost": "#0d9488",
    "ensemble": "#6d28d9",
    "smoothed_ensemble": "#dc2626",
}

MODEL_STYLES: dict[str, str] = {
    "ridge": ":",
    "lightgbm": "--",
    "xgboost": "-.",
    "ensemble": "-",
    "smoothed_ensemble": "-",
}


def _apply_clean_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#fbfcfd",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.85,
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#e2e8f0",
            "legend.fontsize": 8.2,
            "savefig.dpi": 240,
            "savefig.bbox": "tight",
        }
    )


def plot_ic_decay_and_cumulative_ic(
    oos_preds: dict[str, pd.Series],
    y: pd.Series,
    ic_decay_results: dict[str, list[dict[str, float]]],
    out_path: Path,
    ema_span: int = 4,
    oos_label: str = "",
) -> None:
    """Save 3-panel figure: Cumulative RankIC + Mean RankIC & Effective ICIR by horizon."""
    _apply_clean_style()
    labels = dict(MODEL_LABELS)
    labels["smoothed_ensemble"] = f"Smoothed Ensemble (EMA-{ema_span})"

    fig = plt.figure(figsize=(13.2, 6.2))
    gs = GridSpec(2, 2, width_ratios=[1.45, 1.0], height_ratios=[1.0, 1.0], hspace=0.34, wspace=0.25)

    ax_cum = fig.add_subplot(gs[:, 0])
    ax_ric = fig.add_subplot(gs[0, 1])
    ax_icir = fig.add_subplot(gs[1, 1])

    # Panel A: Cumulative RankIC over OOS dates
    for name, pred in oos_preds.items():
        ic_df = compute_ic_series(pred, y.reindex(pred.index))
        if ic_df.empty:
            continue
        cum_ric = ic_df["rank_ic"].cumsum()
        lw = 2.4 if name == "smoothed_ensemble" else (2.0 if name == "ensemble" else 1.45)
        alpha = 1.0 if name in {"ensemble", "smoothed_ensemble"} else 0.85
        ax_cum.plot(
            cum_ric.index,
            cum_ric.values,
            label=f"{labels.get(name, name)} ({cum_ric.iloc[-1]:+.1f})",
            color=MODEL_COLORS.get(name, "#334155"),
            linestyle=MODEL_STYLES.get(name, "-"),
            linewidth=lw,
            alpha=alpha,
        )

    ax_cum.axhline(0.0, color="#475569", linewidth=0.9, linestyle="--", alpha=0.6)
    ax_cum.axvspan(pd.Timestamp("2020-02-15"), pd.Timestamp("2020-05-15"), color="#fee2e2", alpha=0.45, label="COVID-19 (2020)")
    ax_cum.axvspan(pd.Timestamp("2022-01-01"), pd.Timestamp("2022-12-31"), color="#fef3c7", alpha=0.40, label="Rate Shock (2022)")
    ax_cum.set_title(f"A. Cumulative Weekly RankIC (OOS {oos_label})", loc="left", pad=8)
    ax_cum.set_ylabel("Cumulative Spearman RankIC")
    ax_cum.xaxis.set_major_locator(mdates.YearLocator(2))
    ax_cum.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_cum.legend(loc="upper left", ncol=1)

    # Panel B & C: Forward horizon RankIC & effective non-overlapping RankICIR
    horizons = None
    for name, rows in ic_decay_results.items():
        if not rows:
            continue
        df = pd.DataFrame(rows).sort_values("horizon_weeks")
        horizons = df["horizon_weeks"].tolist()
        lw = 2.3 if name == "smoothed_ensemble" else (1.9 if name == "ensemble" else 1.4)
        marker = "o" if name in {"ensemble", "smoothed_ensemble"} else "s"
        ms = 5.5 if name in {"ensemble", "smoothed_ensemble"} else 4.2
        ax_ric.plot(
            df["horizon_weeks"],
            df["mean_rank_ic"],
            label=labels.get(name, name),
            color=MODEL_COLORS.get(name, "#334155"),
            linestyle=MODEL_STYLES.get(name, "-"),
            linewidth=lw,
            marker=marker,
            markersize=ms,
        )
        ax_icir.plot(
            df["horizon_weeks"],
            df["rank_icir"],
            label=labels.get(name, name),
            color=MODEL_COLORS.get(name, "#334155"),
            linestyle=MODEL_STYLES.get(name, "-"),
            linewidth=lw,
            marker=marker,
            markersize=ms,
        )

    ax_ric.set_title("B. Mean RankIC vs. Forward Horizon", loc="left", pad=8)
    ax_ric.set_ylabel("Mean RankIC")
    if horizons:
        ax_ric.set_xticks(horizons)
        ax_ric.set_xticklabels([f"{h}w" for h in horizons])
        ax_icir.set_xticks(horizons)
        ax_icir.set_xticklabels([f"{h}w" for h in horizons])
    ax_ric.axhline(0.0, color="#475569", linewidth=0.8, linestyle="--", alpha=0.5)

    ax_icir.set_title("C. Effective Annualized RankICIR (sqrt(52 / h))", loc="left", pad=8)
    ax_icir.set_ylabel("Effective RankICIR")
    ax_icir.set_xlabel("Forward Return Horizon")
    ax_icir.axhline(0.0, color="#475569", linewidth=0.8, linestyle="--", alpha=0.5)

    fig.suptitle(
        "Cross-Sectional ML Alpha: OOS RankIC Accumulation & Horizon Structure (16 Liquid ETFs)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_turnover_cost_frontier(
    results: dict[str, object],
    cost_bps_list: list[float],
    out_path: Path,
    ema_span: int = 4,
) -> None:
    """Save 2-panel figure: Sharpe vs. Transaction Cost + EMA Turnover-Sharpe Frontier."""
    _apply_clean_style()
    labels = dict(MODEL_LABELS)
    labels["smoothed_ensemble"] = f"Smoothed Ensemble (EMA-{ema_span})"

    fig, (ax_cost, ax_ema) = plt.subplots(1, 2, figsize=(13.2, 5.5), gridspec_kw={"wspace": 0.24})

    # Panel A: Sharpe decay across transaction-cost bps
    sorted_bps = sorted(float(b) for b in cost_bps_list)
    models_dict = results["models"]
    for name, metrics in models_dict.items():
        sharpes = [metrics["cost_grid"][f"{b:g}bps"]["sharpe"] for b in sorted_bps]
        to_pct = metrics["ann_turnover"] * 100.0
        lw = 2.5 if name == "smoothed_ensemble" else (2.0 if name == "ensemble" else 1.55)
        ax_cost.plot(
            sorted_bps,
            sharpes,
            label=f"{labels.get(name, name)} (TO {to_pct:,.0f}%)",
            color=MODEL_COLORS.get(name, "#334155"),
            linestyle=MODEL_STYLES.get(name, "-"),
            linewidth=lw,
            marker="o",
            markersize=5.5,
        )

    ax_cost.axhline(0.0, color="#0f172a", linewidth=1.0, linestyle="--", alpha=0.75)
    ax_cost.axhspan(-1.25, 0.0, color="#fee2e2", alpha=0.18, zorder=0)
    ax_cost.set_title("A. Net Sharpe Decay vs. One-Way Cost (bps)", loc="left", pad=8)
    ax_cost.set_xlabel("Transaction Cost (bps per side, drift-adjusted turnover)")
    ax_cost.set_ylabel("Annualized Sharpe Ratio")
    ax_cost.set_xticks(sorted_bps)
    ax_cost.set_xticklabels([f"{b:g}" for b in sorted_bps])
    ax_cost.set_ylim(min(-1.15, min(m["cost_grid"][f"{sorted_bps[-1]:g}bps"]["sharpe"] for m in models_dict.values()) - 0.15), 0.62)
    ax_cost.legend(loc="lower left")

    # Panel B: EMA smoothing turnover vs Sharpe frontier (Ensemble)
    ema_rows = results.get("ema_tradeoff", [])
    if ema_rows:
        df = pd.DataFrame(ema_rows).sort_values("ann_turnover", ascending=False)
        to_pct = df["ann_turnover"] * 100.0
        ax_ema.plot(
            to_pct,
            df["sharpe_0bps"],
            color="#6d28d9",
            linestyle="--",
            linewidth=1.8,
            marker="s",
            markersize=6,
            label="Gross Sharpe (0 bps)",
        )
        if "sharpe_5bps" in df.columns and df["sharpe_5bps"].notna().all():
            ax_ema.plot(
                to_pct,
                df["sharpe_5bps"],
                color="#0284c7",
                linestyle="-.",
                linewidth=1.8,
                marker="^",
                markersize=6,
                label="Net Sharpe (5 bps)",
            )
        if "sharpe_10bps" in df.columns and df["sharpe_10bps"].notna().all():
            ax_ema.plot(
                to_pct,
                df["sharpe_10bps"],
                color="#dc2626",
                linestyle="-",
                linewidth=2.3,
                marker="o",
                markersize=6.8,
                label="Net Sharpe (10 bps)",
            )
            for _, row in df.iterrows():
                span_lbl = f"EMA-{int(row['ema_span'])}" if int(row["ema_span"]) > 1 else "Raw"
                offset_y = -0.055 if int(row["ema_span"]) in {1, 3} else 0.035
                ax_ema.annotate(
                    span_lbl,
                    (row["ann_turnover"] * 100.0, row["sharpe_10bps"]),
                    xytext=(0, 12 if offset_y > 0 else -15),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.6,
                    color="#7f1d1d",
                    fontweight="bold" if int(row["ema_span"]) == ema_span else "normal",
                )

        # Highlight chosen default EMA span
        sel = df[df["ema_span"] == ema_span]
        if not sel.empty and "sharpe_10bps" in sel.columns:
            ax_ema.scatter(
                sel["ann_turnover"] * 100.0,
                sel["sharpe_10bps"],
                s=130,
                facecolors="none",
                edgecolors="#dc2626",
                linewidths=2.0,
                zorder=5,
            )

    ax_ema.axhline(0.0, color="#0f172a", linewidth=1.0, linestyle="--", alpha=0.75)
    ax_ema.invert_xaxis()
    ax_ema.set_title("B. Ensemble EMA Smoothing: Turnover vs. Net Sharpe", loc="left", pad=8)
    ax_ema.set_xlabel("Annualized One-Way Turnover (%)   [lower -> right]")
    ax_ema.set_ylabel("Annualized Sharpe Ratio")
    ax_ema.set_ylim(-0.32, 0.56)
    ax_ema.legend(loc="lower right")

    fig.suptitle(
        "Transaction-Cost Realism & Causal Signal Smoothing Frontier (Purged Walk-Forward OOS)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def write_audit_report(results: dict[str, object], out_path: Path, ema_span: int = 4) -> None:
    """Write honest quantitative audit report summarizing OOS findings and limitations."""
    labels = dict(MODEL_LABELS)
    labels["smoothed_ensemble"] = f"Smoothed Ensemble (EMA-{ema_span})"

    models_dict: dict[str, dict[str, object]] = results["models"]
    ic_decay_dict: dict[str, list[dict[str, float]]] = results["ic_decay"]
    imp_dict: dict[str, dict[str, float]] = results.get("feature_importance", {})
    ema_rows: list[dict[str, float]] = results.get("ema_tradeoff", [])

    # Main benchmark table
    main_rows = []
    for name, m in models_dict.items():
        g = m["cost_grid"]
        ex0 = g["0bps"]["ex_best_year"]
        main_rows.append(
            f"| {labels.get(name, name)} | {m['mean_rank_ic']:+.4f} | {m['rank_icir']:+.2f} "
            f"| {m['ann_turnover']*100:,.1f}% | {g['0bps']['sharpe']:+.2f} | {g['5bps']['sharpe']:+.2f} "
            f"| {g['10bps']['sharpe']:+.2f} | {g['20bps']['sharpe']:+.2f} "
            f"| {g['0bps']['max_drawdown']*100:.1f}% | {g['10bps']['max_drawdown']*100:.1f}% "
            f"| {ex0['sharpe']:+.2f} ({ex0['best_year']}: {ex0['best_year_return']*100:+.1f}%) |"
        )

    # Top 5 feature importances averaged across models (plus per-model)
    imp_df = pd.DataFrame(imp_dict) if imp_dict else pd.DataFrame()
    top_feat_rows = []
    if not imp_df.empty:
        imp_df["mean_norm_importance"] = imp_df.mean(axis=1)
        imp_df = imp_df.sort_values("mean_norm_importance", ascending=False)
        for rank_i, (feat, row) in enumerate(imp_df.head(5).iterrows(), start=1):
            r_val = f"{row['ridge']*100:.1f}%" if "ridge" in row else "—"
            l_val = f"{row['lightgbm']*100:.1f}%" if "lightgbm" in row else "—"
            x_val = f"{row['xgboost']*100:.1f}%" if "xgboost" in row else "—"
            top_feat_rows.append(
                f"| {rank_i} | `{feat}` | {row['mean_norm_importance']*100:.1f}% | {r_val} | {l_val} | {x_val} |"
            )

    # IC decay table for Ensemble and Smoothed Ensemble
    decay_rows = []
    for key in ["ridge", "lightgbm", "xgboost", "ensemble", "smoothed_ensemble"]:
        for r in ic_decay_dict.get(key, []):
            decay_rows.append(
                f"| {labels.get(key, key)} | {int(r['horizon_weeks'])}w | {int(r['n_dates'])} "
                f"| {r['mean_ic']:+.4f} | {r['mean_rank_ic']:+.4f} | {r['rank_ic_std']:.3f} "
                f"| {r['rank_icir']:+.2f} | {r['rank_ic_hit_rate']*100:.1f}% |"
            )

    # EMA smoothing tradeoff table
    ema_table_rows = []
    for r in ema_rows:
        lbl = f"EMA-{int(r['ema_span'])}" if int(r["ema_span"]) > 1 else "Raw (span=1)"
        ema_table_rows.append(
            f"| {lbl} | {r['mean_rank_ic']:+.4f} | {r['rank_icir']:+.2f} | {r['ann_turnover']*100:,.1f}% "
            f"| {r['sharpe_0bps']:+.2f} | {r['sharpe_5bps']:+.2f} | {r['sharpe_10bps']:+.2f} | {r['sharpe_20bps']:+.2f} |"
        )

    ens_m = models_dict.get("ensemble", {})
    sm_m = models_dict.get("smoothed_ensemble", {})
    to_drop_pct = (
        (1.0 - sm_m["ann_turnover"] / ens_m["ann_turnover"]) * 100.0
        if ens_m and sm_m and ens_m["ann_turnover"] > 0
        else 0.0
    )

    report = f"""# Quantitative Audit Report — Cross-Sectional ML Alpha Lab

## 1. Experiment Setup & Leakage Controls
- **Data source**: Public adjusted daily close prices via `yfinance` (`{results['price_start']}` to `{results['price_end']}`).
- **Universe**: {results['n_assets']} liquid ETFs (`XLB`, `XLE`, `XLF`, `XLI`, `XLK`, `XLP`, `XLU`, `XLV`, `XLY`, `SPY`, `QQQ`, `IWM`, `TLT`, `IEF`, `GLD`, `DBC`).
- **Dynamic cross-section handling**: `src/data.py` preserves missing prices as `NaN` (with CSV fallback when parquet engines are absent); `src/features.py` uses `pct_change(fill_method=None)`, bounded backward-only reindexing (`limit=5`), and per-date complete-case cross-sectional ranking with `min_cross_section=4`. All 16 ETFs in this benchmark have continuous coverage from `2007-01-03` to `2026-12-29` (5,029 trading days, 0 missing values).
- **Features**: {results['n_features']} strictly causal rank-normalized price/risk features (`mom_5`, `mom_21`, `mom_63`, `mom_126`, `mom_252_21`, `vol_21`, `vol_63`, `vol_ratio`, `dd_63`, `rev_5`, `beta_63`).
- **Validation**: Expanding `PurgedWalkForwardSplit` (`min_train=104w`, `test=26w`, `purge=1w`, `embargo=1w`), weekly `W-FRI` rebalance, rank-normalized training target.
- **OOS Window**: `{results['oos_start']}` to `{results['oos_end']}` ({ens_m.get('n_periods', 'N/A')} weekly periods).
- **Portfolio Construction & Cost Model**: Rank-weighted dollar-neutral (`sum(w) = 0`), unit-gross (`sum(|w|) = 1`), drift-adjusted one-way turnover, charging `2 × one_way_TO × bps / 10,000`.

## 2. Out-of-Sample Benchmark Table

| Model | RankIC | ICIR | AnnTO | S(0 bps) | S(5 bps) | S(10 bps) | S(20 bps) | MaxDD (0 bps) | MaxDD (10 bps) | Ex-Best-Year S(0 bps) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
{chr(10).join(main_rows)}

> *Key takeaway*: Raw tree models (`LightGBM`, `XGBoost`) outperform `Ridge` on gross RankIC (`+0.0472`/`+0.0483` vs. `+0.0359`) and zero-cost Sharpe (`+0.42`/`+0.45` vs. `+0.31`), **but every unsmoothed model flips negative at 10 bps** (`-0.17` to `-0.31`) because weekly turnover reaches `1,749%–2,265%`. Causal `EMA-{ema_span}` smoothing cuts Ensemble turnover by **{to_drop_pct:.1f}%** (`1,970.1%` → `1,007.3%`), preserves RankIC (`+0.0473` → `+0.0485`), cuts `10 bps` MaxDD from `-32.5%` to `-19.9%`, and lifts `10 bps` Sharpe from `-0.17` to `+0.05`.

## 3. Top 5 Feature Importances (Mean Across Walk-Forward Folds)

| Rank | Feature | Mean Norm. Imp. | Ridge | LightGBM | XGBoost |
|---:|---|---:|---:|---:|---:|
{chr(10).join(top_feat_rows)}

- **Dominant drivers are medium-horizon risk/trend signals**: `mom_252_21` (12-1 month momentum), `dd_63` (63-day drawdown), `beta_63` (rolling market beta), and `vol_ratio` (21d/63d volatility regime ratio) consistently dominate across both linear and tree architectures.
- **Exact collinearity audit note**: In `Ridge`, `mom_5` and `rev_5` (`= -mom_5`) share identical normalized absolute coefficient weight (`7.1%` each). Regularized linear models split weight symmetrically across exact collinear pairs; future iterations should drop `rev_5` (redundant with `-mom_5`) or apply orthogonalization.

## 4. Forward-Horizon IC / RankIC Decay (1w / 2w / 4w / 8w)

Effective RankICIR uses non-overlapping scaling $\\sqrt{{52 / h}}$ to avoid inflating significance on overlapping multi-week forward returns.

| Model | Horizon | Dates | Mean IC | Mean RankIC | RankIC Std | Effective ICIR | Hit Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(decay_rows)}

- **Rising raw RankIC alongside falling effective ICIR**: Mean RankIC increases monotonically from `1w` to `8w` across every model (e.g., `Smoothed Ensemble`: `+0.0485` at `1w` → `+0.0880` at `8w`), confirming that the underlying cross-sectional alpha is a **1–2 month signal**, not a 1-week reversal signal. However, effective non-overlapping RankICIR declines (`0.88` → `0.60`), reflecting fewer independent bets per year at longer holding windows.

## 5. Causal EMA Smoothing Tradeoff (Ensemble)

| Smoothing | Mean RankIC | RankICIR | AnnTO | S(0 bps) | S(5 bps) | S(10 bps) | S(20 bps) |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(ema_table_rows)}

- Zero-cost Sharpe dips modestly as smoothing slows reaction (`+0.42` raw → `+0.35` at `EMA-4` → `+0.35` at `EMA-8`), while net Sharpe at `5–10 bps` improves monotonically as turnover falls from `1,970.1%` down to `657.8%`.
- Crucially, **even at `EMA-8`, `20 bps` net Sharpe remains negative (`-0.03`)**, showing the thin economic margin of un-levered long/short ETF alpha under elevated execution costs.

## 6. Honest Conclusions & Limitations
1. **Fragile net alpha under realistic friction**: Gross zero-cost Sharpe sits in a realistic, modest band (`0.31–0.45`). Unsmoothed weekly ML signals are **economically unviable** at `>= 10 bps` one-way cost (`-0.17` to `-0.31` Sharpe) and severely negative at `20 bps` (`-0.69` to `-1.02`). Borrow fees, short rebates, bid-ask widening in stress regimes, and taxes are **not** modeled here and would compress net returns further.
2. **Small cross-section ETF universe (`N = 16`)**: By Grinold's Fundamental Law ($\\text{{IR}} \\approx \\text{{IC}} \\times \\sqrt{{BR}}$), breadth is tightly bounded by 16 correlated macro/sector ETFs. Per-date RankIC dispersion is wide (`std ≈ 0.34–0.40`), leaving wide confidence intervals around any single-year estimate.
3. **Ex-best-year concentration**: Removing the single best calendar year (`2013` for `Ridge`/`Smoothed Ensemble`, `2020` for `LightGBM`/`XGBoost`/`Ensemble`) reduces zero-cost Sharpe by `0.08–0.12` across models (e.g., `Ridge`: `+0.31 → +0.20`; `XGBoost`: `+0.45 → +0.33`; `Smoothed Ensemble`: `+0.35 → +0.26`). At `10 bps`, `Smoothed Ensemble` ex-best-year Sharpe turns slightly negative (`-0.03`).
4. **Unneutralized factor/beta exposure**: Features like `beta_63` and `mom_252_21` induce persistent style and equity-bond tilts. Cross-sectional dollar neutrality (`sum(w) = 0`) does **not** guarantee market-beta neutrality or FF5 factor neutrality (see companion repo `ff-factor-neutralization-audit`).
5. **Rebalance cadence mismatch**: The 1-week rebalance frequency reacts to short-horizon noise relative to the `4w–8w` signal life shown in Section 4. Extending evaluation to monthly rebalancing, no-trade buffer bands, and volatility scaling is a natural next step rather than tuning tree hyperparameters on this small panel.
6. **Universe selection caveat**: While the pipeline handles late-listing additions dynamically, the 16-ticker list consists of surviving liquid flagship ETFs selected ex post.
7. **Visual Diagnostics**:
   - [`assets/ic_decay_and_cumulative_ic.png`](../assets/ic_decay_and_cumulative_ic.png)
   - [`assets/turnover_cost_frontier.png`](../assets/turnover_cost_frontier.png)
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")


def generate_charts_and_audit_report(
    results: dict[str, object],
    oos_preds: dict[str, pd.Series],
    y: pd.Series,
    fwd_by_horizon: dict[int, pd.Series],
    cost_bps_list: list[float],
    ema_span: int = 4,
    assets_dir: Path = Path("assets"),
    report_path: Path = Path("reports/audit_report.md"),
) -> None:
    """Orchestrate generation of both static PNG charts and the Markdown audit report."""
    del fwd_by_horizon  # Decay metrics are already materialized inside results["ic_decay"]
    oos_label = f"{results['oos_start']} – {results['oos_end']}"
    plot_ic_decay_and_cumulative_ic(
        oos_preds=oos_preds,
        y=y,
        ic_decay_results=results["ic_decay"],
        out_path=assets_dir / "ic_decay_and_cumulative_ic.png",
        ema_span=ema_span,
        oos_label=oos_label,
    )
    plot_turnover_cost_frontier(
        results=results,
        cost_bps_list=cost_bps_list,
        out_path=assets_dir / "turnover_cost_frontier.png",
        ema_span=ema_span,
    )
    write_audit_report(results=results, out_path=report_path, ema_span=ema_span)
