from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import json
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.model_selection import train_test_split

try:
    import lightgbm as lgb
except Exception:
    lgb = None


@dataclass
class CP4Result:
    metrics: Dict[str, Any]
    chosen_threshold: float
    threshold_table: pd.DataFrame
    pr_curve: pd.DataFrame
    confusion: np.ndarray


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _save_json(path: Path, obj: Dict[str, Any]) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _load_csv(csv_path: str, max_rows: Optional[int]) -> pd.DataFrame:
    """
    Memory-safe loader:
    - CSV: pandas (with low_memory)
    - Parquet: DuckDB -> pandas (optionally limited by max_rows)
    """
    p = Path(csv_path)
    suf = p.suffix.lower()

    if suf == ".parquet":
        try:
            import duckdb
        except ImportError as e:
            raise ImportError("duckdb not installed. Run: python -m pip install -U duckdb") from e

        con = duckdb.connect()
        limit_sql = ""
        if max_rows is not None:
            limit_sql = f" LIMIT {int(max_rows)}"

        # DuckDB reads parquet efficiently; LIMIT prevents huge RAM use
        query = f"SELECT * FROM read_parquet('{p.as_posix()}'){limit_sql}"
        return con.execute(query).fetch_df()

    # CSV fallback
    if max_rows is None:
        return pd.read_csv(csv_path, low_memory=True)
    return pd.read_csv(csv_path, nrows=int(max_rows), low_memory=True)



def _split_features(
    df: pd.DataFrame,
    target_col: str,
    id_col: Optional[str],
    drop_cols: List[str],
    categorical_max_unique: int,
) -> Tuple[pd.DataFrame, pd.Series, List[str], List[str]]:
    if target_col not in df.columns:
        raise ValueError(f"target_col '{target_col}' not found.")

    y = df[target_col].astype(int)
    X = df.drop(columns=[target_col])

    cols_to_drop: List[str] = []
    if id_col and id_col in X.columns:
        cols_to_drop.append(id_col)
    for c in drop_cols:
        if c in X.columns:
            cols_to_drop.append(c)

    if cols_to_drop:
        X = X.drop(columns=cols_to_drop)

    cat_cols: List[str] = []
    num_cols: List[str] = []

    for c in X.columns:
        s = X[c]
        if s.dtype == "object":
            cat_cols.append(c)
        else:
            nun = s.nunique(dropna=True)
            if nun <= categorical_max_unique:
                cat_cols.append(c)
            else:
                num_cols.append(c)

    for c in num_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce")

    return X, y, num_cols, cat_cols


def _prepare_for_lgbm(X: pd.DataFrame, num_cols: List[str], cat_cols: List[str]) -> pd.DataFrame:
    X2 = X.copy()

    for c in num_cols:
        X2[c] = pd.to_numeric(X2[c], errors="coerce").astype("float32")

    for c in cat_cols:
        X2[c] = X2[c].astype("category")

    return X2


def _build_lgbm(
    seed: int,
    class_weight: Optional[str],
    lgbm_params: Dict[str, Any],
) -> "lgb.LGBMClassifier":
    if lgb is None:
        raise ImportError("lightgbm not installed")

    return lgb.LGBMClassifier(
        random_state=seed,
        class_weight=class_weight,
        **lgbm_params,
    )


def _pick_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: str,
    grid_points: int,
    min_precision: float,
    min_recall: float,
) -> Tuple[float, pd.DataFrame]:
    thresholds = np.linspace(0.0, 1.0, int(grid_points))
    rows = []

    best_t = 0.5
    best_score = -1.0

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        p = precision_score(y_true, y_pred, zero_division=0)
        r = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        if p < min_precision or r < min_recall:
            score = -1.0
        else:
            if metric == "f1":
                score = f1
            elif metric == "precision":
                score = p
            elif metric == "recall":
                score = r
            elif metric == "youdens_j":
                tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
                score = (tp / (tp + fn)) - (fp / (fp + tn))
            else:
                raise ValueError(metric)

        rows.append(
            {
                "threshold": float(t),
                "precision": float(p),
                "recall": float(r),
                "f1": float(f1),
                "score": float(score),
            }
        )

        if score > best_score:
            best_score = score
            best_t = float(t)

    return best_t, pd.DataFrame(rows)


def run_cp4_thresholding(
    csv_path: str,
    target_col: str,
    run_dir: Path,
    seed: int,
    test_size: float,
    id_col: Optional[str],
    drop_cols: List[str],
    categorical_max_unique: int,
    max_rows: Optional[int],
    model: str,
    class_weight: Optional[str],
    lgbm_params: Dict[str, Any],
    threshold_metric: str,
    threshold_grid_points: int,
    min_precision: float,
    min_recall: float,
) -> CP4Result:
    _ensure_dir(run_dir)
    tables_dir = run_dir / "tables"
    _ensure_dir(tables_dir)

    df = _load_csv(csv_path, max_rows=max_rows)

    X, y, num_cols, cat_cols = _split_features(
        df, target_col, id_col, drop_cols, categorical_max_unique
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    X_train2 = _prepare_for_lgbm(X_train, num_cols, cat_cols)
    X_test2 = _prepare_for_lgbm(X_test, num_cols, cat_cols)

    clf = _build_lgbm(seed, class_weight, lgbm_params)
    clf.fit(X_train2, y_train, categorical_feature=cat_cols)

    y_prob = clf.predict_proba(X_test2)[:, 1].astype(float)

    # 🔑 REQUIRED FOR CP-5
    np.save(tables_dir / "y_true.npy", y_test.to_numpy())
    np.save(tables_dir / "y_prob.npy", y_prob)

    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)

    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    pr_curve_df = pd.DataFrame({"precision": prec, "recall": rec})
    pr_curve_df.to_csv(tables_dir / "pr_curve.csv", index=False)

    best_t, thresh_table = _pick_threshold(
        y_test.to_numpy(),
        y_prob,
        threshold_metric,
        threshold_grid_points,
        float(min_precision),
        float(min_recall),
    )
    thresh_table.to_csv(tables_dir / "thresholds.csv", index=False)

    y_pred = (y_prob >= best_t).astype(int)
    cm = confusion_matrix(y_test, y_pred)

    metrics = {
        "cp_stage": "cp4",
        "chosen_threshold": float(best_t),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "confusion_matrix": cm.tolist(),
        "seed": int(seed),
        "rows_used": int(len(df)),
        "test_size": float(test_size),
        "model": str(model),
        "class_weight": class_weight,
        "num_cols": int(len(num_cols)),
        "cat_cols": int(len(cat_cols)),
    }

    _save_json(run_dir / "metrics.json", metrics)

    pd.DataFrame(
        [{"threshold": float(best_t), "roc_auc": float(roc_auc), "pr_auc": float(pr_auc)}]
    ).to_csv(tables_dir / "summary.csv", index=False)

    return CP4Result(
        metrics=metrics,
        chosen_threshold=float(best_t),
        threshold_table=thresh_table,
        pr_curve=pr_curve_df,
        confusion=cm,
    )
