# Cross-Sectional ML Alpha Lab

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A transparent, reproducible cross-sectional machine learning alpha research framework on liquid public ETFs, built with strict **Purged & Embargoed Walk-Forward CV**, **Ridge / LightGBM / XGBoost** benchmarking, **IC / RankIC decay diagnostics**, and **turnover-aware transaction-cost auditing**.

## Portfolio Suite Context
This repository serves as the **upstream ML alpha research** layer alongside:
1. **`cross-sectional-ml-alpha-lab`** (this repo) — Feature engineering, purged walk-forward ML forecasting, IC/RankIC decay & signal churn.
2. [`ff-factor-neutralization-audit`](https://github.com/haokunli-student/ff-factor-neutralization-audit) — FF5 factor beta neutralization, 54-fold rolling OOS, and volatility-targeting cost realism.
3. [`multi-asset-risk-studio`](https://github.com/haokunli-student/multi-asset-risk-studio) — Causal 2-state Gaussian HMM regime detection, VaR/CVaR calibration, and historical crisis stress-testing.

## Architecture
- `src/data.py`: Public liquid ETF universe (`XLB`, `XLE`, `XLF`, `XLI`, `XLK`, `XLP`, `XLU`, `XLV`, `XLY`, `SPY`, `QQQ`, `IWM`, `TLT`, `IEF`, `GLD`, `DBC`) + deterministic synthetic panel fallback for offline/CI runs.
- `src/features.py`: Strictly causal multi-horizon momentum, realized volatility, drawdown, mean-reversion, and market-beta features with cross-sectional rank normalization and forward-return targets.
- `src/cv.py`: `PurgedWalkForwardSplit` enforcing explicit `purge_periods` (for multi-period label overlap) and `embargo_periods` between train and OOS test windows.
- `src/models.py`: Linear baseline (`Ridge`), gradient-boosted trees (`LightGBM`, `XGBoost`), and rank-averaged ensemble.
- `src/evaluation.py`: Cross-sectional Pearson IC, Spearman RankIC, ICIR, rank-weighted dollar-neutral backtest, drift-adjusted turnover, and `0 / 5 / 10 / 20 bps` cost sensitivity.
- `src/pipeline.py`: End-to-end walk-forward OOS CLI runner exporting `reports/metrics.json`.
- `tests/test_invariants.py`: Unit tests enforcing feature causality, zero purge/embargo overlap, and portfolio neutrality invariants.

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

# Run full walk-forward OOS audit on public ETFs
python -m src.pipeline --cost-bps 0 5 10 20
```

## Disclaimer
For quantitative research and educational demonstration only. Not investment advice.
