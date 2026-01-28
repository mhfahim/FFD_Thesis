from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd

def csv_to_parquet(csv_path: Path, out_path: Path, chunksize: int = 500_000) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Read in chunks; force strings to avoid pandas dtype inference surprises on huge files.
    reader = pd.read_csv(csv_path, chunksize=chunksize, low_memory=True, dtype=str)

    first = True
    for chunk in reader:
        # Write parquet; append by writing multiple row-groups (pyarrow handles this)
        chunk.to_parquet(
            out_path,
            engine="pyarrow",
            compression="snappy",
            index=False,
            append=not first,
        )
        first = False

    print(f"OK: {csv_path} -> {out_path}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python scripts/csv_to_parquet_chunked.py <input.csv> <output.parquet>")
        raise SystemExit(1)

    csv_to_parquet(Path(sys.argv[1]), Path(sys.argv[2]))
