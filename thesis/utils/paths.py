from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class RunPaths:
    run_dir: Path
    tables_dir: Path
    plots_dir: Path


def make_run_dir(output_root: str, run_name: str, seed: int, git_sha: str) -> RunPaths:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    safe_name = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in run_name)
    folder = f"{ts}__{safe_name}__seed{seed}__{git_sha[:8]}"
    run_dir = Path(output_root) / folder

    tables_dir = run_dir / "tables"
    plots_dir = run_dir / "plots"

    run_dir.mkdir(parents=True, exist_ok=False)
    tables_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    return RunPaths(run_dir=run_dir, tables_dir=tables_dir, plots_dir=plots_dir)
