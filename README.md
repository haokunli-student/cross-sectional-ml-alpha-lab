# Cross-Sectional ML Alpha Lab

[![CI](https://github.com/haokunli-student/cross-sectional-ml-alpha-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/haokunli-student/cross-sectional-ml-alpha-lab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A transparent, reproducible cross-sectional machine learning alpha research framework on liquid public ETFs, built with strict **Purged & Embargoed Walk-Forward CV**, **Ridge / LightGBM / XGBoost** benchmarking, **IC / RankIC horizon decay diagnostics**, **causal EMA signal smoothing**, and **turnover-aware transaction-cost auditing**.

## Out-of-Sample Results (2010–2026, 16 Liquid ETFs)
Walk-forward OOS (`2010-01-15` to `2026-12-25`, 885 weekly `W-FRI` periods; `min_train=104w`, `test=26w`, `purge=1w`, `embargo=1w`; full daily sample `2007-01-03` to `2026-12-29`). Full honest commentary, feature importances, IC decay, and EMA tradeoff tables live in **[`reports/audit_report.md`](reports/audit_report.md)**.

| Model | RankIC | ICIR | AnnTO | S(0 bps) | S(5 bps) | S(10 bps) | S(20 bps) | MaxDD (0 bps) | MaxDD (10 bps) | Ex-Best-Year S(0 bps) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Ridge | +0.0359 | +0.64 | 1,749.3% | +0.31 | +0.05 | -0.20 | -0.69 | -21.5% | -36.8% | +0.20 (2013: +15.1%) |
| LightGBM | +0.0472 | +0.99 | 2,264.7% | +0.42 | +0.05 | -0.31 | -1.02 | -14.6% | -36.9% | +0.33 (2020: +14.6%) |
| XGBoost | +0.0483 | +0.96 | 2,007.1% | +0.45 | +0.13 | -0.18 | -0.80 | -15.4% | -28.4% | +0.33 (2020: +17.9%) |
| Ensemble (Rank Avg) | +0.0473 | +0.90 | 1,970.1% | +0.42 | +0.12 | -0.17 | -0.75 | -16.6% | -32.5% | +0.34 (2020: +13.9%) |
| Smoothed Ensemble (EMA-4) | +0.0485 | +0.88 | 1,007.3% | +0.35 | +0.20 | +0.05 | -0.24 | -12.8% | -19.9% | +0.26 (2013: +12.5%) |

> **Honest headline:** Raw tree models slightly beat `Ridge` on gross RankIC (`+0.0472`/`+0.0483` vs. `+0.0359`), yet every unsmoothed model turns **negative at 10 bps** (`-0.17` to `-0.31` Sharpe) under `1,749%–2,265%` annual turnover. Causal `EMA-4` smoothing cuts Ensemble turnover by **48.9%** (`1,970.1%` → `1,007.3%`), preserves RankIC (`+0.0485`), and recovers marginally positive `10 bps` Sharpe (`+0.05`), though `20 bps` remains negative (`-0.24`).

### RankIC Accumulation & Forward-Horizon Structure (`1w / 2w / 4w / 8w`)
![Cumulative RankIC and IC decay curves](assets/ic_decay_and_cumulative_ic.png)

### Transaction-Cost Decay & EMA Turnover-Sharpe Frontier
![Turnover and transaction-cost frontier](assets/turnover_cost_frontier.png)

## Portfolio Suite Context
This repository serves as the **upstream ML alpha research** layer alongside:
1. **`cross-sectional-ml-alpha-lab`** (this repo) — Feature engineering, purged walk-forward ML forecasting, IC/RankIC decay & signal churn.
2. [`ff-factor-neutralization-audit`](https://github.com/haokunli-student/ff-factor-neutralization-audit) — FF5 factor beta neutralization, 54-fold rolling OOS, and volatility-targeting cost realism.
3. [`multi-asset-risk-studio`](https://github.com/haokunli-student/multi-asset-risk-studio) — Causal 2-state Gaussian HMM regime detection, VaR/CVaR calibration, and historical crisis stress-testing.

## Architecture
- `src/data.py`: Public liquid ETF universe (`XLB`, `XLE`, `XLF`, `XLI`, `XLK`, `XLP`, `XLU`, `XLV`, `XLY`, `SPY`, `QQQ`, `IWM`, `TLT`, `IEF`, `GLD`, `DBC`) with parquet/CSV caching, NaN-preserving dynamic cross-section loading, and deterministic synthetic fallback.
- `src/features.py`: Strictly causal multi-horizon momentum, realized volatility, drawdown, mean-reversion, and market-beta features (`fill_method=None`, bounded backward-only sampling, dynamic complete-case cross-sectional rank normalization) + multi-horizon forward return builder.
- `src/cv.py`: `PurgedWalkForwardSplit` enforcing explicit `purge_periods` and `embargo_periods` between train and OOS test windows.
- `src/models.py`: Linear baseline (`Ridge`), gradient-boosted trees (`LightGBM`, `XGBoost`), rank-averaged ensemble, and normalized feature importance extractor.
- `src/evaluation.py`: Cross-sectional Pearson IC, Spearman RankIC, ICIR, forward-horizon IC decay (`sqrt(52 / h)` effective scaling), causal per-ticker EMA signal smoothing, ex-best-year robustness, drift-adjusted turnover, and `0 / 5 / 10 / 20 bps` cost sensitivity.
- `src/reporting.py`: Generates high-resolution static figures (`assets/*.png`) and `reports/audit_report.md`.
- `src/pipeline.py`: End-to-end walk-forward OOS CLI runner exporting `reports/metrics.json` (and optional charts/report via `--generate-report`).
- `tests/test_invariants.py`: Unit tests covering strict feature causality, purge/embargo separation, portfolio neutrality, dynamic late-listing cross-sections, IC decay monotonicity, EMA smoothing causality/turnover reduction, and ex-best-year metrics.

## Quickstart
```bash
git clone https://github.com/haokunli-student/cross-sectional-ml-alpha-lab.git
cd cross-sectional-ml-alpha-lab
python -m venv .venv
# Windows: .\.venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Run anti-leakage and mathematical invariant tests
pytest -q

# Run offline synthetic smoke test
python -m src.pipeline --synthetic

# Run full walk-forward OOS audit on public ETFs and regenerate charts/report
python -m src.pipeline --cost-bps 0 5 10 20 --generate-report
```

## Disclaimer
For quantitative research and educational demonstration only. Not investment advice.
