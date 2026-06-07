"""Baseline classifiers for the paper-style window panel."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .schema import PAPER_FEATURES


def _get_xgb_classifier(random_state: int):
    try:
        from xgboost import XGBClassifier
    except ImportError:
        return None
    return XGBClassifier(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.05,
        reg_alpha=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=2,
    )


def _winsorize_train_bounds(train: pd.DataFrame, features: list[str]) -> tuple[pd.Series, pd.Series]:
    lower = train[features].quantile(0.01)
    upper = train[features].quantile(0.99)
    return lower, upper


def _apply_bounds(df: pd.DataFrame, features: list[str], lower: pd.Series, upper: pd.Series) -> pd.DataFrame:
    out = df.copy()
    out[features] = out[features].clip(lower=lower, upper=upper, axis=1)
    return out


def run_baselines(panel: pd.DataFrame, root: Path, random_state: int = 7) -> pd.DataFrame:
    if panel.empty:
        raise ValueError("Window panel is empty; run preprocessing first.")

    train = panel[panel["split"] == "train"].copy()
    test = panel[panel["split"] == "test"].copy()
    if train.empty or test.empty:
        raise ValueError("Need both train and test rows in the panel.")

    lower, upper = _winsorize_train_bounds(train, PAPER_FEATURES)
    train = _apply_bounds(train, PAPER_FEATURES, lower, upper)
    test = _apply_bounds(test, PAPER_FEATURES, lower, upper)

    x_train = train[PAPER_FEATURES]
    y_train = train["default"].astype(int)
    x_test = test[PAPER_FEATURES]
    y_test = test["default"].astype(int)

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                PAPER_FEATURES,
            )
        ],
        remainder="drop",
    )

    models: dict[str, object] = {
        "logistic_regression": LogisticRegression(
            solver="lbfgs",
            class_weight="balanced",
            max_iter=2000,
            random_state=random_state,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=8,
            min_samples_leaf=20,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=2,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=31,
            l2_regularization=0.1,
            random_state=random_state,
        ),
    }
    xgb = _get_xgb_classifier(random_state)
    if xgb is not None:
        models["xgboost"] = xgb

    records: list[dict[str, object]] = []
    probabilities = pd.DataFrame(
        {
            "id_loan": test["id_loan"].to_numpy(),
            "window_id": test["window_id"].to_numpy(),
            "default": y_test.to_numpy(),
        }
    )

    for name, estimator in models.items():
        pipeline = Pipeline(steps=[("preprocess", preprocessor), ("model", estimator)])
        pipeline.fit(x_train, y_train)
        proba = pipeline.predict_proba(x_test)[:, 1]
        threshold = 0.5
        pred = (proba >= threshold).astype(int)

        probabilities[f"{name}_probability"] = proba
        probabilities[f"{name}_prediction"] = pred
        records.append(_metrics_record(name, y_test.to_numpy(), proba, pred, threshold))

    metrics = pd.DataFrame.from_records(records)
    results_dir = root / "results"
    metrics.to_csv(results_dir / "baseline_metrics.csv", index=False)
    probabilities.to_csv(results_dir / "baseline_probabilities.csv", index=False)
    (results_dir / "baseline_feature_columns.json").write_text(
        json.dumps({"features": PAPER_FEATURES, "winsorization": "1st/99th percentiles fitted on train only"}, indent=2),
        encoding="utf-8",
    )
    return metrics


def _metrics_record(name: str, y_true: np.ndarray, proba: np.ndarray, pred: np.ndarray, threshold: float) -> dict[str, object]:
    return {
        "model": name,
        "threshold": threshold,
        "auc": roc_auc_score(y_true, proba) if len(np.unique(y_true)) > 1 else np.nan,
        "average_precision": average_precision_score(y_true, proba) if len(np.unique(y_true)) > 1 else np.nan,
        "f1_binary": f1_score(y_true, pred, zero_division=0),
        "f1_weighted": f1_score(y_true, pred, average="weighted", zero_division=0),
        "precision_binary": precision_score(y_true, pred, zero_division=0),
        "recall_binary": recall_score(y_true, pred, zero_division=0),
        "positive_rate_predicted": float(np.mean(pred)),
        "positive_rate_actual": float(np.mean(y_true)),
    }
