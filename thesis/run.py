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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if "run" not in cfg:
        raise KeyError("Config missing top-level 'run' section.")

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

    # -----------------------
    # Stage selector: CP-1 -> CP-2 -> CP-3 -> CP-4 -> CP-5, else CP-0 fallback
    # -----------------------

    # ---- CP-1: Full dataset ingestion + audit ----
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
            "files_found": res.manifest.get("files_found"),
            "global_rows_counted": res.manifest.get("global_rows_counted"),
            "num_duplicate_groups": res.duplicates.get("num_duplicate_groups"),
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
        # Persist a top-level metrics.json for easy checking
        out_metrics = {"cp_stage": "cp2", **dict(res.metrics), "seed": seed, "run_name": run_name}
        save_json(run_paths.run_dir / "metrics.json", out_metrics)
        return 0

    # ---- CP-3: Stronger model (LightGBM) ----
    if "cp3" in cfg and cfg["cp3"] is not None:
        from thesis.models.cp3_model import run_cp3_train_model

        res = run_cp3_train_model(
            csv_path=cfg["cp3"]["csv_path"],
            target_col=cfg["cp3"]["target_col"],
            run_dir=run_paths.run_dir / cfg["cp3"].get("output_subdir", "cp3"),
            seed=seed,
            test_size=float(cfg["cp3"].get("test_size", 0.2)),
            drop_cols=cfg["cp3"].get("drop_cols", []),
            categorical_max_unique=int(cfg["cp3"].get("categorical_max_unique", 200)),
            max_rows=cfg["cp3"].get("max_rows", 200000),
            class_weight=cfg["cp3"].get("class_weight", "balanced"),
            model=cfg["cp3"].get("model", "lgbm"),
            lgbm_params=cfg["cp3"].get("lgbm", {}),
        )
        logger.info(f"CP-3 metrics: {res.metrics}")
        out_metrics = {"cp_stage": "cp3", **dict(res.metrics), "seed": seed, "run_name": run_name}
        save_json(run_paths.run_dir / "metrics.json", out_metrics)
        return 0

    # ---- CP-4: Threshold tuning + evaluation artifacts ----
    if "cp4" in cfg and cfg["cp4"] is not None:
        from thesis.models.cp4_threshold import run_cp4_thresholding

        res = run_cp4_thresholding(
            csv_path=cfg["cp4"]["csv_path"],
            target_col=cfg["cp4"]["target_col"],
            run_dir=run_paths.run_dir / cfg["cp4"].get("output_subdir", "cp4"),
            seed=seed,
            test_size=float(cfg["cp4"].get("test_size", 0.2)),
            id_col=cfg["cp4"].get("id_col", None),
            drop_cols=cfg["cp4"].get("drop_cols", []),
            categorical_max_unique=int(cfg["cp4"].get("categorical_max_unique", 200)),
            max_rows=cfg["cp4"].get("max_rows", 200000),
            model=str(cfg["cp4"].get("model", "lgbm")),
            class_weight=cfg["cp4"].get("class_weight", "balanced"),
            lgbm_params=dict(cfg["cp4"].get("lgbm", {})),
            threshold_metric=str(cfg["cp4"].get("threshold_metric", "f1")),
            threshold_grid_points=int(cfg["cp4"].get("threshold_grid_points", 101)),
            min_precision=float(cfg["cp4"].get("min_precision", 0.0)),
            min_recall=float(cfg["cp4"].get("min_recall", 0.0)),
        )
        logger.info(f"CP-4 metrics: {res.metrics}")
        try:
            out_metrics = {"cp_stage": "cp4", **dict(res.metrics), "seed": seed, "run_name": run_name}
            save_json(run_paths.run_dir / "metrics.json", out_metrics)
        except Exception:
            pass
        return 0

    # ---- CP-5: Final frozen model ----
    if "cp5" in cfg and cfg["cp5"] is not None:
        from thesis.models.cp5_final import run_cp5_final

        res = run_cp5_final(
            cfg=cfg["cp5"],
            run_dir=run_paths.run_dir / cfg["cp5"].get("output_subdir", "cp5"),
            seed=seed,
        )
        logger.info(f"CP-5 metrics: {res.metrics}")
        save_json(run_paths.run_dir / "metrics.json", {"cp_stage": "cp5", **dict(res.metrics), "seed": seed, "run_name": run_name})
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