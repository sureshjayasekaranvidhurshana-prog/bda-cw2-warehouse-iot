"""Phase 4.1, part 1 - split the original Kaggle rows by time for AutoML.

Input : data/raw/warehouse_iot_dataset.csv (the unmodified Kaggle file)
Output: data/automl/{train,validation,test}/ with a CSV and an MLTable file in each
Run   : python phase4_mlops/prepare_automl_data.py
"""
import sys
from pathlib import Path

import pandas as pd

RAW_CSV = "data/raw/warehouse_iot_dataset.csv"
OUT_DIR = Path("data/automl")
TARGET = "Target"
MAX_ROWS = 10_000  # limit set by the coursework brief

# The ten original features named in the brief. Row IDs, Timestamp and Target are left out.
FEATURES = ["Warehouse_ID", "Section_ID", "Current_Stock_Level", "Stock_Capacity",
            "Temperature_C", "Humidity_%", "Order_Quantity", "Order_Fulfillment_Time_sec",
            "Transport_Delay_sec", "Actual_Demand"]

MLTABLE = """type: mltable
paths:
  - file: ./data.csv
transformations:
  - read_delimited:
      delimiter: ','
      encoding: utf8
      header: all_files_same_headers
"""


def split_by_time(df):
    """Oldest 70% trains, next 15% validates, newest 15% tests.

    Cutting on timestamps keeps rows with the same timestamp in one part, so
    the model is always judged on readings later than the ones it learned from.
    """
    times = pd.to_datetime(df["Timestamp"])
    ordered = times.sort_values()
    first_cut = ordered.iloc[int(len(df) * 0.70)]
    second_cut = ordered.iloc[int(len(df) * 0.85)]
    return {"train": df[times < first_cut],
            "validation": df[(times >= first_cut) & (times < second_cut)],
            "test": df[times >= second_cut]}


def single_feature_auc(values, target):
    """ROC-AUC of one numeric column used alone. 0.5 = no signal, 1.0 = gives the label away."""
    ranks = values.rank()
    positives = int(target.sum())
    negatives = len(target) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    auc = (ranks[target == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives)
    return max(auc, 1 - auc)


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else RAW_CSV)
    if not path.exists():
        sys.exit(f"{path} not found. Run this from the BDA CW folder, "
                 "or add the CSV's path after the command.")
    df = pd.read_csv(path)
    missing = [c for c in FEATURES + [TARGET, "Timestamp"] if c not in df.columns]
    if missing:
        sys.exit(f"Missing columns: {missing}")
    print(f"original rows={len(df)}  empty values in used columns="
          f"{int(df[FEATURES + [TARGET]].isna().sum().sum())}")
    df = df.sort_values("Timestamp").head(MAX_ROWS)

    print(f"\n{'part':<12}{'rows':>6}{'Target=0':>10}{'Target=1':>10}{'at risk':>9}  dates")
    for name, part in split_by_time(df).items():
        folder = OUT_DIR / name
        folder.mkdir(parents=True, exist_ok=True)
        part[FEATURES + [TARGET]].to_csv(folder / "data.csv", index=False)
        (folder / "MLTable").write_text(MLTABLE, encoding="utf-8")
        ones = int(part[TARGET].sum())
        print(f"{name:<12}{len(part):>6}{len(part) - ones:>10}{ones:>10}{ones / len(part):>9.1%}"
              f"  {part['Timestamp'].min()} to {part['Timestamp'].max()}")

    print("\nLeakage check: how well does each numeric column predict Target alone?")
    checks = df[FEATURES].select_dtypes("number").copy()
    checks["(stock / capacity)"] = df["Current_Stock_Level"] / df["Stock_Capacity"].where(
        df["Stock_Capacity"] > 0)
    checks["(stock - demand)"] = df["Current_Stock_Level"] - df["Actual_Demand"]
    scores = {c: single_feature_auc(checks[c].dropna(), df.loc[checks[c].notna(), TARGET])
              for c in checks}
    for name, score in sorted(scores.items(), key=lambda item: -item[1]):
        print(f"  {name:<30}{score:.3f}")
    print("Rows in brackets are checks only. They are not given to AutoML.")


if __name__ == "__main__":
    main()
