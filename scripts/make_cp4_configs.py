from pathlib import Path

configs = Path("configs")
configs.mkdir(exist_ok=True)

template = """run:
  name: {run_name}
  seed: 123
  deterministic: true
  output_root: outputs

cp4:
  csv_path: {csv_path}
  target_col: "Is Laundering"

  max_rows: null
  test_size: 0.2

  drop_cols:
    - "Timestamp"

  categorical_max_unique: 200

  model: lgbm
  class_weight: balanced
  lgbm:
    n_estimators: 800
    learning_rate: 0.05
    num_leaves: 64
    max_depth: -1
    min_child_samples: 100
    subsample: 0.8
    colsample_bytree: 0.8
    reg_alpha: 0.0
    reg_lambda: 0.0

  threshold_metric: "recall"
  threshold_grid_points: 101
  min_precision: 0.10
  min_recall: 0.0

  output_subdir: cp4
"""

datasets = [
    ("HI-Small",  "data/raw/kaggle_extracted/HI-Small_Trans.csv"),
    ("HI-Medium", "data/raw/kaggle_extracted/HI-Medium_Trans.csv"),
    ("HI-Large",  "data/raw/kaggle_extracted/HI-Large_Trans.csv"),
    ("LI-Small",  "data/raw/kaggle_extracted/LI-Small_Trans.csv"),
    ("LI-Medium", "data/raw/kaggle_extracted/LI-Medium_Trans.csv"),
    ("LI-Large",  "data/raw/kaggle_extracted/LI-Large_Trans.csv"),
]

for tag, path in datasets:
    yml = configs / f"cp4_{tag.lower()}_full.yaml"
    run_name = f"cp4_{tag.lower()}_full"
    yml.write_text(template.format(run_name=run_name, csv_path=path), encoding="utf-8")
    print("Wrote:", yml.as_posix())

print("All CP-4 configs created.")
