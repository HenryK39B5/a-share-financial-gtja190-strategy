from __future__ import annotations

import pandas as pd
from sklearn.linear_model import Lasso, Ridge
from sklearn.preprocessing import StandardScaler


def fit_factor_selector(
    panel: pd.DataFrame,
    *,
    feature_columns: list[str],
    method: str = "lasso",
) -> dict[str, object]:
    frame = panel.dropna(subset=["next_month_return", *feature_columns]).copy()
    X = frame[feature_columns].astype(float)
    y = frame["next_month_return"].astype(float)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    if method.lower() == "lasso":
        model = Lasso(alpha=0.001, max_iter=10000)
    elif method.lower() == "ridge":
        model = Ridge(alpha=1.0)
    else:
        raise ValueError(f"unsupported selector method: {method}")

    model.fit(X_scaled, y)
    return {
        "feature_columns": feature_columns,
        "coefficients": model.coef_.tolist(),
        "intercept": float(model.intercept_),
        "n_obs": int(len(frame)),
        "method": method.lower(),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
    }
