from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class CP2Result:
    metrics: dict
    feature_manifest: dict


def _read_csv_fast(path: str, max_rows: Optional[int]) -> pd.DataFrame:
    # low_memory=False reduces dtype guessing weirdness
    if max_rows is None:
        return pd.read_csv(path, low_memory=False)
    return pd.read_csv(path, nrows=int(max_rows), low_memory=False)


def run_cp2_train_baseline(
    csv_path: str,
    target_col: str,
    run_dir: Path,
    seed: int = 123,
    test_size: float = 0.2,
    id_col: Optional[str] = None,
    drop_cols: Optional[Sequence[str]] = None,
    categorical_max_unique: int = 100,
    max_rows: Optional[int] = 200000,
) -> CP2Result:
    drop_cols = list(drop_cols or [])
    run_dir.mkdir(parents=True, exist_ok=True)

    df = _read_csv_fast(csv_path, max_rows=max_rows)

    if target_col not in df.columns:
        raise ValueError(f"target_col='{target_col}' not found. Columns: {list(df.columns)[:50]} ...")

    # Create a stable id if none exists
    if not id_col or id_col not in df.columns:
        df["_row_id"] = np.arange(len(df), dtype=np.int64)
        id_col = "_row_id"

    # Clean target into 0/1
    y_raw = df[target_col]
    if y_raw.dtype == "bool":
        y = y_raw.astype(int).to_numpy()
    else:
        # handles '0/1', 'True/False', 'yes/no' loosely
        y = pd.Series(y_raw).astype(str).str.lower().map(
            {"1": 1, "0": 0, "true": 1, "false": 0, "yes": 1, "no": 0}
        )
        if y.isna().any():
            # fall back to numeric
            y = pd.to_numeric(y_raw, errors="coerce")
        y = y.fillna(0).astype(int).to_numpy()

    # Build X
    drop_set = set(drop_cols + [target_col])
    keep_cols = [c for c in df.columns if c not in drop_set]

    X = df[keep_cols].copy()

    # Identify categorical vs numeric
    cat_cols = []
    num_cols = []
    for c in X.columns:
        if X[c].dtype == "object":
            # limit high-cardinality junk
            nunique = X[c].nunique(dropna=True)
            if nunique <= categorical_max_unique:
                cat_cols.append(c)
            else:
                # drop extremely high-card string columns (IDs etc.)
                X.drop(columns=[c], inplace=True)
        else:
            num_cols.append(c)

    feature_manifest = {
        "csv_path": str(csv_path),
        "target_col": target_col,
        "id_col": id_col,
        "rows_used": int(len(X)),
        "num_features": num_cols,
        "cat_features": cat_cols,
        "dropped_cols": list(drop_cols),
    }

    # Split deterministic
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=float(test_size),
        random_state=int(seed),
        stratify=y if len(np.unique(y)) > 1 else None,
    )

    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=[
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler(with_mean=False)),
            ]), num_cols),
            ("cat", Pipeline(steps=[
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("oh", OneHotEncoder(handle_unknown="ignore")),
            ]), cat_cols),
        ],
        remainder="drop",
    )

    clf = LogisticRegression(
        max_iter=1000,
        random_state=int(seed),
        n_jobs=1,
        class_weight="balanced",
    )

    pipe = Pipeline(steps=[("pre", pre), ("clf", clf)])
    pipe.fit(X_train, y_train)

    proba = pipe.predict_proba(X_test)[:, 1] if len(np.unique(y_train)) > 1 else np.zeros_like(y_test, dtype=float)
    pred = (proba >= 0.5).astype(int)

    metrics = {
        "cp_stage": "cp2",
        "model": "logreg_onehot",
        "rows_used": int(len(X)),
        "test_size": float(test_size),
        "seed": int(seed),
        "accuracy": float(accuracy_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
    }

    # Only compute these if labels are not single-class
    if len(np.unique(y_test)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_test, proba))
        metrics["pr_auc"] = float(average_precision_score(y_test, proba))

    # Save artifacts
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (run_dir / "feature_manifest.json").write_text(json.dumps(feature_manifest, indent=2), encoding="utf-8")
    dump(pipe, run_dir / "model.joblib")

    return CP2Result(metrics=metrics, feature_manifest=feature_manifest)
