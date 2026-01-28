import duckdb
from pathlib import Path

src = Path(r"data\raw\kaggle_extracted\HI-Large_Trans.csv")
dst = Path(r"data\raw\kaggle_extracted\HI-Large_Trans.parquet")

if not src.exists():
    raise FileNotFoundError(src)

con = duckdb.connect()
con.execute(f"""
COPY (
  SELECT * FROM read_csv_auto('{src.as_posix()}', header=True)
) TO '{dst.as_posix()}' (FORMAT PARQUET);
""")
print("Wrote:", dst, "bytes:", dst.stat().st_size)
