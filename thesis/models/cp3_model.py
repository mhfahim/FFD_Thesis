from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# LightGBM is optional until CP-3
try:
    import lightgbm as lgb
except Exception:  # pragma: no cover
    lgb = None


@dataclass
class CP3Result:
    metrics: Dict[str, Any]
    artifacts: Dict[str, str]


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _read_csv_fast(csv_path: str, max_rows: Optional[int]) -> pd.DataFrame:
    # max_rows: None means full file
    if max_rows is None:
        return pd.read_csv(csv_path)
    return pd.read_csv(csv_path, nrows=int(max_rows))


def run_cp3_train_model(
    csv_path: str,
    target_col: str,
    run_dir: Path,
    seed: int,
    test_size: float = 0.2,
    drop_cols: Optional[List[str]] = None,
    categorical_max_unique: int = 200,
    max_rows: Optional[int] = 200000,
    class_weight: str | Dict[int, float] | None = "balanced",
    model: str = "lgbm",
    lgbm_params: Optional[Dict[str, Any]] = None,
) -> CP3Result:
    """
    CP-3: Stronger model baseline (LightGBM) with simple preprocessing:
    - drop specified columns
    - auto-detect categorical columns by dtype/object + low cardinality
    - one-hot encode categoricals
    - train LightGBM classifier (binary)
    - report accuracy, f1, roc_auc, pr_auc

    Returns CP3Result(metrics, artifacts)
    """
    drop_cols = drop_cols or []
    lgbm_params = lgbm_params or {}

    _ensure_dir(run_dir)

    df = _read_csv_fast(csv_path, max_rows=max_rows)

    if target_col not in df.columns:
        raise KeyError(f"target_col '{target_col}' not found. Columns: {list(df.columns)}")

    # Drop cols if present
    for c in drop_cols:
        if c in df.columns:
            df = df.drop(columns=[c])

    # Separate X/y
    y = df[target_col].astype(int).values
    X = df.drop(columns=[target_col])

    # Basic cleanup: convert obvious numeric columns that may be read as object
    # (leave categoricals as object)
    for col in X.columns:
        if X[col].dtype == "object":
            # if mostly numeric-like, coerce
            coerced = pd.to_numeric(X[col], errors="coerce")
            # if coercion yields a lot of non-nans, treat as numeric
            if coerced.notna().mean() > 0.9:
                X[col] = coerced

    # Detect categorical columns
    cat_cols: List[str] = []
    num_cols: List[str] = []
    for col in X.columns:
        s = X[col]
        if s.dtype == "object":
            # object => categorical
            nunique = s.nunique(dropna=True)
            if nunique <= categorical_max_unique:
                cat_cols.append(col)
            else:
                # very high-cardinality text-like column: drop it (usually IDs)
                # safer than exploding one-hot size
                pass
        else:
            num_cols.append(col)

    # Keep only chosen columns
    keep_cols = num_cols + cat_cols
    X = X[keep_cols].copy()

    # Train/test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=float(test_size), random_state=int(seed), stratify=y
    )

    # Preprocess: one-hot categoricals, passthrough numerics
    pre = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), cat_cols),
        ],
        remainder="drop",
    )

    if model.lower() != "lgbm":
        raise ValueError("CP-3 currently supports model='lgbm' only.")

    if lgb is None:
        raise ImportError(
            "lightgbm is not installed. Run: python -m pip install -U lightgbm"
        )

    # Reasonable defaults + config overrides
    params = {
        "n_estimators": int(lgbm_params.get("n_estimators", 400)),
        "learning_rate": float(lgbm_params.get("learning_rate", 0.05)),
        "num_leaves": int(lgbm_params.get("num_leaves", 64)),
        "max_depth": int(lgbm_params.get("max_depth", -1)),
        "min_child_samples": int(lgbm_params.get("min_child_samples", 50)),
        "subsample": float(lgbm_params.get("subsample", 0.8)),
        "colsample_bytree": float(lgbm_params.get("colsample_bytree", 0.8)),
        "reg_alpha": float(lgbm_params.get("reg_alpha", 0.0)),
        "reg_lambda": float(lgbm_params.get("reg_lambda", 0.0)),
        "random_state": int(seed),
        "n_jobs": -1,
    }

    clf = lgb.LGBMClassifier(**params)

    pipe = Pipeline(steps=[("pre", pre), ("clf", clf)])
    pipe.fit(X_train, y_train)

    pred = pipe.predict(X_test)
    # proba for aucs
    proba = pipe.predict_proba(X_test)[:, 1]

    metrics = {
        "cp_stage": "cp3",
        "model": "lgbm",
        "rows_used": int(len(df)),
        "test_size": float(test_size),
        "seed": int(seed),
        "accuracy": float(accuracy_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "pr_auc": float(average_precision_score(y_test, proba)),
        "num_features_raw": int(X.shape[1]),
        "num_cols": int(len(num_cols)),
        "cat_cols": int(len(cat_cols)),
    }

    # Save artifacts
    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(pd.Series(metrics).to_json(indent=2), encoding="utf-8")

    # Save a small preview of used columns
    (run_dir / "columns_used.txt").write_text("\n".join(keep_cols), encoding="utf-8")

    # Save predictions
    preds_df = pd.DataFrame({"y_true": y_test.astype(int), "y_pred": pred.astype(int), "p": proba})
    preds_path = run_dir / "predictions.csv"
    preds_df.to_csv(preds_path, index=False)

    return CP3Result(
        metrics=metrics,
        artifacts={
            "metrics_json": str(metrics_path),
            "predictions_csv": str(preds_path),
            "columns_used": str(run_dir / "columns_used.txt"),
        },
    )
