"""Train ML models for predicting log(1 + view_count)."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

BASE_FEATURES = [
    "duration_sec", "log_duration",
    "title_length", "title_word_count", "title_upper_ratio",
    "has_tags", "tag_count",
    "publish_hour", "publish_dayofweek",
]
API_FEATURES = ["log_subscribers", "log_channel_videos", "log_channel_total_views"]


def prepare_model_data(df: pd.DataFrame):
    """Build X/y without data leakage from likes/comments/views-derived rates."""
    df = df.copy()
    df["log_views"] = np.log1p(df["view_count"])
    df_model = pd.get_dummies(df, columns=["category"], drop_first=False)
    cat_features = [c for c in df_model.columns if c.startswith("category_")]
    features = [f for f in BASE_FEATURES + API_FEATURES + cat_features if f in df_model.columns]
    X = df_model[features].replace([np.inf, -np.inf], np.nan).fillna(0)
    y = df_model["log_views"]
    return X, y, features


def evaluate_model(name, model, X_train, y_train, X_test, y_test, cv, use_scaler=False):
    scaler = StandardScaler() if use_scaler else None
    if scaler is not None:
        X_train_fit = scaler.fit_transform(X_train)
        X_test_fit = scaler.transform(X_test)
    else:
        X_train_fit = X_train
        X_test_fit = X_test

    cv_neg_mse = cross_val_score(model, X_train_fit, y_train, cv=cv, scoring="neg_mean_squared_error")
    cv_rmse = float(np.sqrt(-cv_neg_mse).mean())
    cv_r2 = float(cross_val_score(model, X_train_fit, y_train, cv=cv, scoring="r2").mean())
    model.fit(X_train_fit, y_train)
    pred = model.predict(X_test_fit)
    return {
        "name": name,
        "model": model,
        "scaler": scaler,
        "uses_scaler": use_scaler,
        "cv_rmse_log": cv_rmse,
        "cv_r2": cv_r2,
        "test_mae_log": float(mean_absolute_error(y_test, pred)),
        "test_rmse_log": float(mean_squared_error(y_test, pred) ** 0.5),
        "test_r2": float(r2_score(y_test, pred)),
    }


def main() -> None:
    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    df = pd.read_parquet("data/features.parquet")
    X, y, features = prepare_model_data(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    candidates = [
        evaluate_model("Ridge", Ridge(alpha=1.0), X_train, y_train, X_test, y_test, cv, use_scaler=True),
        evaluate_model("RandomForest", RandomForestRegressor(n_estimators=200, random_state=42, min_samples_leaf=2), X_train, y_train, X_test, y_test, cv),
        evaluate_model("GradientBoosting", GradientBoostingRegressor(n_estimators=150, random_state=42), X_train, y_train, X_test, y_test, cv),
    ]

    # Optional grid search for the ensemble model. Kept compact so it runs quickly.
    param_grid = {
        "n_estimators": [100],
        "max_depth": [None, 8],
        "max_features": ["sqrt", 0.7],
        "min_samples_leaf": [1, 2],
    }
    grid = GridSearchCV(
        RandomForestRegressor(random_state=42),
        param_grid=param_grid,
        cv=cv,
        scoring="r2",
        n_jobs=1,
    )
    grid.fit(X_train, y_train)
    best_rf = grid.best_estimator_
    pred_grid = best_rf.predict(X_test)
    candidates.append({
        "name": "RandomForest GridSearch",
        "model": best_rf,
        "scaler": None,
        "uses_scaler": False,
        "cv_rmse_log": None,
        "cv_r2": float(grid.best_score_),
        "test_mae_log": float(mean_absolute_error(y_test, pred_grid)),
        "test_rmse_log": float(mean_squared_error(y_test, pred_grid) ** 0.5),
        "test_r2": float(r2_score(y_test, pred_grid)),
        "best_params": grid.best_params_,
    })

    # For a small dataset, prefer the best cross-validated R2. Break ties by test R2.
    best = sorted(candidates, key=lambda r: (r["cv_r2"], r["test_r2"]), reverse=True)[0]
    metrics = []
    for r in candidates:
        metrics.append({k: v for k, v in r.items() if k not in {"model", "scaler"}})
    pd.DataFrame(metrics).to_csv("results/model_metrics.csv", index=False)

    joblib.dump(best["model"], "models/model.joblib")
    # Save a fitted scaler for the Ridge baseline and for assignment requirements.
    ridge_scaler = next((r["scaler"] for r in candidates if r["name"] == "Ridge"), StandardScaler().fit(X_train))
    joblib.dump(ridge_scaler, "models/scaler.joblib")
    joblib.dump(features, "models/features.joblib")
    metadata = {
        "target": "log1p(view_count)",
        "problem_type": "regression",
        "best_model": best["name"],
        "uses_scaler": best["uses_scaler"],
        "features": features,
        "data_leakage_control": "like_count, comment_count, engagement_rate and comment_rate are excluded from predictors",
        "metrics": metrics,
    }
    joblib.dump(metadata, "models/metadata.joblib")
    Path("models/metrics.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Features:", features)
    print(pd.DataFrame(metrics).round(4))
    print(f"Saved best model: {best['name']}")


if __name__ == "__main__":
    main()
