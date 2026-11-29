
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "tourism_project" /"data" /"tourism.csv"

EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "DurationOfPitch", "Occupation", "Gender", "NumberOfPersonVisiting",
    "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
]


def main() -> None:
    if not DATA_PATH.exists():
        sys.exit(f"Dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if missing:
        sys.exit(f"Validation FAILED - missing columns: {missing}")
    if extra:
        print(f"Note: extra columns present (handled in prep.py): {extra}")

    print("Validation passed: all expected columns are present.\n")
    print(f"Registered dataset: {DATA_PATH.relative_to(ROOT)}")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n")
    print("Column types:")
    print(df.dtypes.to_string(), "\n")
    print("Missing values per column (only columns with gaps):")
    nulls = df.isna().sum()
    print(nulls[nulls > 0].to_string() if nulls.any() else "none", "\n")
    print("Target distribution (ProdTaken):")
    print(df["ProdTaken"].value_counts(normalize=True).round(3).to_string())


if __name__ == "__main__":
    main()
