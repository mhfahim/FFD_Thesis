from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from thesis.data.cp1_ingest import run_cp1_ingest_and_audit
from thesis.utils.env import write_env_snapshot
from thesis.utils.logging import make_logger
from thesis.utils.paths import make_run_dir
from thesis.utils.seed import set_global_seed


def get_git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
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
    (run_paths.run_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
    )

    # Environment snapshot
    write_env_snapshot(run_paths.run_dir)

    # Determinism
    set_global_seed(seed=seed, deterministic=deterministic)

    # ---- CP-1: Full dataset ingestion + audit ----
    # If config contains "cp1", run CP-1 and exit.
    if "cp1" in cfg and cfg["cp1"] is not None:
        audit_dir = run_paths.run_dir / cfg["cp1"].get("output_audit_subdir", "audit")
        res = run_cp1_ingest_and_audit(
            raw_extracted_dir=cfg["cp1"]["raw_extracted_dir"],
            interim_dir=cfg["cp1"]["interim_dir"],
            audit_dir=audit_dir,
            max_files=cfg["cp1"].get("max_files", None),
            sample_rows_per_file=int(cfg["cp1"].get("sample_rows_per_file", 0)),
            chunk_rows=int(cfg["cp1"].get("chunk_rows", 500000)),
            write_interim_parquet=bool(cfg["cp1"].get("write_interim_parquet", True)),
        )
        logger.info("CP-1 audit complete.")
        metrics = {
            "cp_stage": "cp1",
            "files_found": res.manifest["files_found"],
            "global_rows_counted": res.manifest["global_rows_counted"],
            "num_duplicate_groups": res.duplicates["num_duplicate_groups"],
            "seed": seed,
            "run_name": run_name,
        }
        save_json(run_paths.run_dir / "metrics.json", metrics)
        return 0

    # ---- CP-2: Classical baseline ----
    if "cp2" in cfg and cfg["cp2"] is not None:
        from thesis.models.cp2_baseline import run_cp2_train_baseline

        res = run_cp2_train_baseline(
            csv_path=cfg["cp2"]["csv_path"],
            target_col=cfg["cp2"]["target_col"],
            run_dir=run_paths.run_dir / cfg["cp2"].get("output_subdir", "cp2"),
            seed=seed,
            test_size=float(cfg["cp2"].get("test_size", 0.2)),
            id_col=cfg["cp2"].get("id_col", None),
            drop_cols=cfg["cp2"].get("drop_cols", []),
            categorical_max_unique=int(cfg["cp2"].get("categorical_max_unique", 100)),
            max_rows=cfg["cp2"].get("max_rows", 200000),
        )
        logger.info(f"CP-2 metrics: {res.metrics}")
        # Optional: also persist a top-level metrics.json for easy checking
        try:
            out_metrics = {"cp_stage": "cp2", **dict(res.metrics), "seed": seed, "run_name": run_name}
            save_json(run_paths.run_dir / "metrics.json", out_metrics)
        except Exception:
            pass
        return 0

    # ---- CP-0 smoke pipeline (synthetic, deterministic) ----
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
        "cp_stage": "cp0",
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
