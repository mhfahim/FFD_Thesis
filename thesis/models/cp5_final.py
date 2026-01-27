from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, List
import json
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def _save_json(path: Path, obj: Dict[str, Any]) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")

@dataclass
class CP5Result:
    metrics: Dict[str, Any]

def run_cp5_final(
    cfg: Dict[str, Any],
    run_dir: Path,
    **kwargs, 
) -> CP5Result:

    # --- LOAD CP-4 OUTPUTS ---
    cp4_run_dir = Path(cfg["cp4_run_dir"])
    threshold = float(cfg["chosen_threshold"])

    metrics_cp4 = json.loads((cp4_run_dir / "metrics.json").read_text())
    y_true = np.load(cp4_run_dir / "tables" / "y_true.npy")
    y_prob = np.load(cp4_run_dir / "tables" / "y_prob.npy")

    _ensure_dir(run_dir)

    # --- APPLY BUSINESS THRESHOLD ---
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "cp_stage": "cp5",
        "threshold": threshold,
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }

    _save_json(run_dir / "metrics.json", metrics)

    return CP5Result(metrics=metrics)

