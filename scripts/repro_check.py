from __future__ import annotations

import glob
import json
import subprocess
import sys
from pathlib import Path


def latest_two_runs(output_root: str) -> list[Path]:
    runs = sorted(Path(output_root).glob("*"), key=lambda p: p.name)
    runs = [p for p in runs if p.is_dir()]
    return runs[-2:]


def load_metrics(run_dir: Path) -> dict:
    path = run_dir / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    cfg = "configs/dev_small.yaml"

    subprocess.check_call([sys.executable, "-m", "thesis.run", "--config", cfg])
    subprocess.check_call([sys.executable, "-m", "thesis.run", "--config", cfg])

    output_root = "outputs"
    last_two = latest_two_runs(output_root)
    if len(last_two) < 2:
        print("ERROR: Not enough runs found in outputs/")
        return 2

    m1 = load_metrics(last_two[0])
    m2 = load_metrics(last_two[1])

    keys = ["accuracy", "f1", "seed", "run_name"]
    diffs = []
    for k in keys:
        if m1.get(k) != m2.get(k):
            diffs.append((k, m1.get(k), m2.get(k)))

    if diffs:
        print("REPRO CHECK FAILED. Differences:")
        for k, a, b in diffs:
            print(f"  {k}: {a} != {b}")
        print(f"Run dirs:\n  {last_two[0]}\n  {last_two[1]}")
        return 1

    print("REPRO CHECK PASSED.")
    print(f"Run dirs:\n  {last_two[0]}\n  {last_two[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
