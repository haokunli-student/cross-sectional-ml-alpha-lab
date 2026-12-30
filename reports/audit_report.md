# Quantitative Audit Report — Cross-Sectional ML Alpha Lab

## 1. Experiment Setup & Leakage Controls
- **Data source**: Public adjusted daily close prices via `yfinance` (`2007-01-03` to `2026-12-29`).
- **Universe**: 16 liquid ETFs (`XLB`, `XLE`, `XLF`, `XLI`, `XLK`, `XLP`, `XLU`, `XLV`, `XLY`, `SPY`, `QQQ`, `IWM`, `TLT`, `IEF`, `GLD`, `DBC`).
- **Dynamic cross-section handling**: `src/data.py` preserves missing prices as `NaN` (with CSV fallback when parquet engines are absent); `src/features.py` uses `pct_change(fill_method=None)`, bounded backward-only reindexing (`limit=5`), and per-date complete-case cross-sectional ranking with `min_cross_section=4`. All 16 ETFs in this benchmark have continuous coverage from `2007-01-03` to `2026-12-29` (5,029 trading days, 0 missing values).
- **Features**: 11 strictly causal rank-normalized price/risk features (`mom_5`, `mom_21`, `mom_63`, `mom_126`, `mom_252_21`, `vol_21`, `vol_63`, `vol_ratio`, `dd_63`, `rev_5`, `beta_63`).
- **Validation**: Expanding `PurgedWalkForwardSplit` (`min_train=104w`, `test=26w`, `purge=1w`, `embargo=1w`), weekly `W-FRI` rebalance, rank-normalized training target.
- **OOS Window**: `2010-01-15` to `2026-12-25` (885 weekly periods).
- **Portfolio Construction & Cost Model**: Rank-weighted dollar-neutral (`sum(w) = 0`), unit-gross (`sum(|w|) = 1`), drift-adjusted one-way turnover, charging `2 × one_way_TO × bps / 10,000`.

## 2. Out-of-Sample Benchmark Table

| Model | RankIC | ICIR | AnnTO | S(0 bps) | S(5 bps) | S(10 bps) | S(20 bps) | MaxDD (0 bps) | MaxDD (10 bps) | Ex-Best-Year S(0 bps) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Ridge | +0.0359 | +0.64 | 1,749.3% | +0.31 | +0.05 | -0.20 | -0.69 | -21.5% | -36.8% | +0.20 (2013: +15.1%) |
| LightGBM | +0.0472 | +0.99 | 2,264.7% | +0.42 | +0.05 | -0.31 | -1.02 | -14.6% | -36.9% | +0.33 (2020: +14.6%) |
| XGBoost | +0.0483 | +0.96 | 2,007.1% | +0.45 | +0.13 | -0.18 | -0.80 | -15.4% | -28.4% | +0.33 (2020: +17.9%) |
| Ensemble (Rank Avg) | +0.0473 | +0.90 | 1,970.1% | +0.42 | +0.12 | -0.17 | -0.75 | -16.6% | -32.5% | +0.34 (2020: +13.9%) |
| Smoothed Ensemble (EMA-4) | +0.0485 | +0.88 | 1,007.3% | +0.35 | +0.20 | +0.05 | -0.24 | -12.8% | -19.9% | +0.26 (2013: +12.5%) |

> *Key takeaway*: Raw tree models (`LightGBM`, `XGBoost`) outperform `Ridge` on gross RankIC (`+0.0472`/`+0.0483` vs. `+0.0359`) and zero-cost Sharpe (`+0.42`/`+0.45` vs. `+0.31`), **but every unsmoothed model flips negative at 10 bps** (`-0.17` to `-0.31`) because weekly turnover reaches `1,749%–2,265%`. Causal `EMA-4` smoothing cuts Ensemble turnover by **48.9%** (`1,970.1%` → `1,007.3%`), preserves RankIC (`+0.0473` → `+0.0485`), cuts `10 bps` MaxDD from `-32.5%` to `-19.9%`, and lifts `10 bps` Sharpe from `-0.17` to `+0.05`.

## 3. Top 5 Feature Importances (Mean Across Walk-Forward Folds)

| Rank | Feature | Mean Norm. Imp. | Ridge | LightGBM | XGBoost |
|---:|---|---:|---:|---:|---:|
| 1 | `dd_63` | 13.2% | 19.1% | 11.6% | 8.9% |
| 2 | `mom_252_21` | 12.8% | 17.5% | 11.0% | 9.9% |
| 3 | `beta_63` | 11.6% | 13.9% | 10.1% | 10.8% |
| 4 | `vol_ratio` | 10.1% | 10.4% | 10.8% | 9.1% |
| 5 | `mom_5` | 9.1% | 7.1% | 11.1% | 9.0% |

- **Dominant drivers are medium-horizon risk/trend signals**: `mom_252_21` (12-1 month momentum), `dd_63` (63-day drawdown), `beta_63` (rolling market beta), and `vol_ratio` (21d/63d volatility regime ratio) consistently dominate across both linear and tree architectures.
- **Exact collinearity audit note**: In `Ridge`, `mom_5` and `rev_5` (`= -mom_5`) share identical normalized absolute coefficient weight (`7.1%` each). Regularized linear models split weight symmetrically across exact collinear pairs; future iterations should drop `rev_5` (redundant with `-mom_5`) or apply orthogonalization.

## 4. Forward-Horizon IC / RankIC Decay (1w / 2w / 4w / 8w)

Effective RankICIR uses non-overlapping scaling $\sqrt{52 / h}$ to avoid inflating significance on overlapping multi-week forward returns.

| Model | Horizon | Dates | Mean IC | Mean RankIC | RankIC Std | Effective ICIR | Hit Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ridge | 1w | 885 | +0.0423 | +0.0359 | 0.402 | +0.64 | 52.3% |
| Ridge | 2w | 884 | +0.0516 | +0.0486 | 0.409 | +0.61 | 54.9% |
| Ridge | 4w | 882 | +0.0630 | +0.0520 | 0.396 | +0.47 | 55.0% |
| Ridge | 8w | 878 | +0.0775 | +0.0706 | 0.389 | +0.46 | 57.1% |
| LightGBM | 1w | 885 | +0.0423 | +0.0472 | 0.343 | +0.99 | 56.5% |
| LightGBM | 2w | 884 | +0.0470 | +0.0496 | 0.337 | +0.75 | 56.2% |
| LightGBM | 4w | 882 | +0.0499 | +0.0532 | 0.334 | +0.57 | 56.6% |
| LightGBM | 8w | 878 | +0.0584 | +0.0654 | 0.324 | +0.51 | 57.2% |
| XGBoost | 1w | 885 | +0.0457 | +0.0483 | 0.362 | +0.96 | 56.7% |
| XGBoost | 2w | 884 | +0.0522 | +0.0535 | 0.357 | +0.76 | 56.4% |
| XGBoost | 4w | 882 | +0.0577 | +0.0594 | 0.359 | +0.60 | 55.9% |
| XGBoost | 8w | 878 | +0.0669 | +0.0745 | 0.342 | +0.56 | 57.7% |
| Ensemble (Rank Avg) | 1w | 885 | +0.0444 | +0.0473 | 0.379 | +0.90 | 55.8% |
| Ensemble (Rank Avg) | 2w | 884 | +0.0511 | +0.0546 | 0.379 | +0.74 | 56.6% |
| Ensemble (Rank Avg) | 4w | 882 | +0.0597 | +0.0585 | 0.373 | +0.57 | 56.8% |
| Ensemble (Rank Avg) | 8w | 878 | +0.0705 | +0.0765 | 0.360 | +0.54 | 57.6% |
| Smoothed Ensemble (EMA-4) | 1w | 885 | +0.0464 | +0.0485 | 0.396 | +0.88 | 55.9% |
| Smoothed Ensemble (EMA-4) | 2w | 884 | +0.0575 | +0.0632 | 0.392 | +0.82 | 57.7% |
| Smoothed Ensemble (EMA-4) | 4w | 882 | +0.0716 | +0.0686 | 0.387 | +0.64 | 58.4% |
| Smoothed Ensemble (EMA-4) | 8w | 878 | +0.0837 | +0.0880 | 0.374 | +0.60 | 59.6% |

- **Rising raw RankIC alongside falling effective ICIR**: Mean RankIC increases monotonically from `1w` to `8w` across every model (e.g., `Smoothed Ensemble`: `+0.0485` at `1w` → `+0.0880` at `8w`), confirming that the underlying cross-sectional alpha is a **1–2 month signal**, not a 1-week reversal signal. However, effective non-overlapping RankICIR declines (`0.88` → `0.60`), reflecting fewer independent bets per year at longer holding windows.

## 5. Causal EMA Smoothing Tradeoff (Ensemble)

| Smoothing | Mean RankIC | RankICIR | AnnTO | S(0 bps) | S(5 bps) | S(10 bps) | S(20 bps) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw (span=1) | +0.0473 | +0.90 | 1,970.1% | +0.42 | +0.12 | -0.17 | -0.75 |
| EMA-2 | +0.0480 | +0.90 | 1,510.8% | +0.38 | +0.14 | -0.08 | -0.53 |
| EMA-3 | +0.0502 | +0.93 | 1,199.3% | +0.37 | +0.19 | +0.01 | -0.34 |
| EMA-4 | +0.0485 | +0.88 | 1,007.3% | +0.35 | +0.20 | +0.05 | -0.24 |
| EMA-6 | +0.0476 | +0.85 | 789.1% | +0.33 | +0.22 | +0.10 | -0.13 |
| EMA-8 | +0.0485 | +0.86 | 657.8% | +0.35 | +0.25 | +0.16 | -0.03 |

- Zero-cost Sharpe dips modestly as smoothing slows reaction (`+0.42` raw → `+0.35` at `EMA-4` → `+0.35` at `EMA-8`), while net Sharpe at `5–10 bps` improves monotonically as turnover falls from `1,970.1%` down to `657.8%`.
- Crucially, **even at `EMA-8`, `20 bps` net Sharpe remains negative (`-0.03`)**, showing the thin economic margin of un-levered long/short ETF alpha under elevated execution costs.

## 6. Honest Conclusions & Limitations
1. **Fragile net alpha under realistic friction**: Gross zero-cost Sharpe sits in a realistic, modest band (`0.31–0.45`). Unsmoothed weekly ML signals are **economically unviable** at `>= 10 bps` one-way cost (`-0.17` to `-0.31` Sharpe) and severely negative at `20 bps` (`-0.69` to `-1.02`). Borrow fees, short rebates, bid-ask widening in stress regimes, and taxes are **not** modeled here and would compress net returns further.
2. **Small cross-section ETF universe (`N = 16`)**: By Grinold's Fundamental Law ($\text{IR} \approx \text{IC} \times \sqrt{BR}$), breadth is tightly bounded by 16 correlated macro/sector ETFs. Per-date RankIC dispersion is wide (`std ≈ 0.34–0.40`), leaving wide confidence intervals around any single-year estimate.
3. **Ex-best-year concentration**: Removing the single best calendar year (`2013` for `Ridge`/`Smoothed Ensemble`, `2020` for `LightGBM`/`XGBoost`/`Ensemble`) reduces zero-cost Sharpe by `0.08–0.12` across models (e.g., `Ridge`: `+0.31 → +0.20`; `XGBoost`: `+0.45 → +0.33`; `Smoothed Ensemble`: `+0.35 → +0.26`). At `10 bps`, `Smoothed Ensemble` ex-best-year Sharpe turns slightly negative (`-0.03`).
4. **Unneutralized factor/beta exposure**: Features like `beta_63` and `mom_252_21` induce persistent style and equity-bond tilts. Cross-sectional dollar neutrality (`sum(w) = 0`) does **not** guarantee market-beta neutrality or FF5 factor neutrality (see companion repo `ff-factor-neutralization-audit`).
5. **Rebalance cadence mismatch**: The 1-week rebalance frequency reacts to short-horizon noise relative to the `4w–8w` signal life shown in Section 4. Extending evaluation to monthly rebalancing, no-trade buffer bands, and volatility scaling is a natural next step rather than tuning tree hyperparameters on this small panel.
6. **Universe selection caveat**: While the pipeline handles late-listing additions dynamically, the 16-ticker list consists of surviving liquid flagship ETFs selected ex post.
7. **Visual Diagnostics**:
   - [`assets/ic_decay_and_cumulative_ic.png`](../assets/ic_decay_and_cumulative_ic.png)
   - [`assets/turnover_cost_frontier.png`](../assets/turnover_cost_frontier.png)
