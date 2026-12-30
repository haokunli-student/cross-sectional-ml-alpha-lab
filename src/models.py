"""Model factory for Ridge, LightGBM, XGBoost, and rank-averaged ensembles."""

from typing import Any
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


def build_model(model_name: str, seed: int = 42) -> Any:
    """Instantiate a cross-sectional forecasting model by name."""
    name = model_name.lower()
    if name == "ridge":
        return Ridge(alpha=10.0)
    if name == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=150,
            learning_rate=0.03,
            num_leaves=15,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=20,
            random_state=seed,
            verbosity=-1,
        )
    if name == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=150,
            learning_rate=0.03,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=seed,
            verbosity=0,
        )
    raise ValueError(f"Unknown model_name: {model_name}")


def rank_average_predictions(pred_dict: dict[str, pd.Series]) -> pd.Series:
    """Cross-sectionally rank-normalize each model's predictions per date and average."""
    ranked = []
    for name, s in pred_dict.items():
        r = s.groupby(level=0).rank(pct=True)
        ranked.append(r.rename(name))
    combined = pd.concat(ranked, axis=1).mean(axis=1)
    return combined.rename("ensemble_rank_avg")


def extract_feature_importance(model: Any, feature_cols: list[str]) -> pd.Series:
    """Return normalized non-negative feature importance from linear or tree models."""
    if hasattr(model, "feature_importances_"):
        raw = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        raw = np.abs(np.asarray(model.coef_, dtype=float).ravel())
    else:
        return pd.Series(dtype=float)
    total = float(raw.sum())
    weights = raw / total if total > 0 else np.zeros_like(raw)
    return pd.Series(weights, index=feature_cols, dtype=float)
