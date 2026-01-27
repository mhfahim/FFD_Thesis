from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from thesis.utils.env import write_env_snapshot
from thesis.utils.logging import make_logger
from thesis.utils.paths import make_run_dir
from thesis.utils.seed import set_global_seed


def get_git_sha() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        return sha
    except Exception:
        return "nogit"


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()

    cfg = load_config(args.config)

    run_name = cfg["run"]["name"]
    seed = int(cfg["run"]["seed"])
    deterministic = bool(cfg["run"].get("deterministic", True))
    output_root = cfg["run"].get("output_root", "outputs")

    git_sha = get_git_sha()
    run_paths = make_run_dir(output_root=output_root, run_name=run_name, seed=seed, git_sha=git_sha)

    # Logger
    logger = make_logger(run_paths.run_dir / "logs.txt")
    logger.info(f"Run dir: {run_paths.run_dir}")
    logger.info(f"Config: {args.config}")
    logger.info(f"Git SHA: {git_sha}")

    # Save git + config snapshot
    save_json(run_paths.run_dir / "git.json", {"sha": git_sha})
    (run_paths.run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    # Environment snapshot
    write_env_snapshot(run_paths.run_dir)

    # Determinism
    set_global_seed(seed=seed, deterministic=deterministic)

    # --- CP-0 smoke pipeline (synthetic, deterministic) ---
    # We do NOT depend on real data yet; CP-0 must always run.
    rng = np.random.default_rng(seed)
    n = 5000
    d = 12

    X = rng.normal(size=(n, d))
    true_w = rng.normal(size=(d,))
    logits = X @ true_w
    probs = 1 / (1 + np.exp(-logits))
    y = (probs > 0.5).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y
    )

    clf = LogisticRegression(max_iter=500, random_state=seed)
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred)),
        "seed": seed,
        "run_name": run_name,
    }

    save_json(run_paths.run_dir / "metrics.json", metrics)

    # Save predictions (minimal)
    preds_path = run_paths.tables_dir / "predictions.csv"
    np.savetxt(preds_path, pred.astype(int), delimiter=",", fmt="%d")

    logger.info(f"Saved metrics: {metrics}")
    logger.info("CP-0 smoke run complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
