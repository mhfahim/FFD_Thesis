from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path


def _run_cmd(cmd: list[str]) -> str:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True)
        return out.strip()
    except Exception as e:
        return f"ERROR: {e}"


def write_env_snapshot(run_dir: Path) -> None:
    env = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }

    # pip freeze snapshot
    pip_freeze = _run_cmd([sys.executable, "-m", "pip", "freeze"])
    (run_dir / "pip_freeze.txt").write_text(pip_freeze + "\n", encoding="utf-8")

    (run_dir / "env.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
