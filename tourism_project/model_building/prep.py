"""Data preparation: load from repo, clean, split, and save train/test CSVs."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "tourism_project" / "data" / "tourism.csv"
TARGET = "ProdTaken"

df = pd.read_csv(DATA_PATH)
print("Loaded:", df.shape)

# --- Cleaning -------------------------------------------------------------
# Drop identifier / index columns that carry no predictive signal
drop_cols = ["CustomerID"] + [c for c in df.columns if c.lower().startswith("unnamed")]
df = df.drop(columns=[c for c in drop_cols if c in df.columns])

# Tidy text columns (stray whitespace) and fix known label typos
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()
if "Gender" in df.columns:
    df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})

df = df.drop_duplicates()
df = df.dropna(subset=[TARGET])
print("After cleaning:", df.shape)

# --- Split (missing values are imputed inside the model pipeline, after the split) ---
X = df.drop(columns=[TARGET])
y = df[TARGET]
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Saved in the repo root so the workflow can upload them as an artifact
Xtrain.to_csv(ROOT / "Xtrain.csv", index=False)
Xtest.to_csv(ROOT / "Xtest.csv", index=False)
ytrain.to_csv(ROOT / "ytrain.csv", index=False)
ytest.to_csv(ROOT / "ytest.csv", index=False)
print(f"Saved splits -> train: {Xtrain.shape}, test: {Xtest.shape}")
