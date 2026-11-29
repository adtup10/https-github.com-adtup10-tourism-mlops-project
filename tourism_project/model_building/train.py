"""Model training with MLflow experiment tracking. Saves the best model for deployment."""
import os
import urllib.request
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "tourism_project" / "deployment" / "best_tourism_model_v1.joblib"
THRESHOLD = 0.45  # keep identical to the threshold used in deployment/app.py

# --- MLflow: use the server started by the workflow; fall back to a local folder ---
tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
try:
    urllib.request.urlopen(tracking_uri, timeout=3)
except Exception:
    tracking_uri = f"file:{ROOT / 'mlruns'}"
    print("MLflow server not reachable - logging to", tracking_uri)
mlflow.set_tracking_uri(tracking_uri)
mlflow.set_experiment("tourism-wellness-package")

# --- Load the splits produced by the data-prep job ---
Xtrain = pd.read_csv(ROOT / "Xtrain.csv")
Xtest = pd.read_csv(ROOT / "Xtest.csv")
ytrain = pd.read_csv(ROOT / "ytrain.csv").squeeze("columns")
ytest = pd.read_csv(ROOT / "ytest.csv").squeeze("columns")

numeric_features = [
    "Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting", "NumberOfFollowups",
    "PreferredPropertyStar", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "MonthlyIncome",
]
categorical_features = [
    "TypeofContact", "Occupation", "Gender", "ProductPitched", "MaritalStatus", "Designation",
]

preprocessor = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), numeric_features),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_features),
])

# Class imbalance: weight the minority (buyers) class
class_weight = float(ytrain.value_counts()[0] / ytrain.value_counts()[1])
model = Pipeline([
    ("preprocess", preprocessor),
    ("xgb", xgb.XGBClassifier(scale_pos_weight=class_weight, random_state=42,
                              eval_metric="logloss", n_jobs=-1)),
])

param_grid = {
    "xgb__n_estimators": [100, 200],
    "xgb__max_depth": [3, 5],
    "xgb__learning_rate": [0.05, 0.1],
    "xgb__colsample_bytree": [0.6, 0.8],
    "xgb__reg_lambda": [1, 5],
}

with mlflow.start_run(run_name="xgboost-gridsearch"):
    grid = GridSearchCV(model, param_grid, cv=5, scoring="f1", n_jobs=-1)
    grid.fit(Xtrain, ytrain)

    # Log every tuned parameter combination as a nested run
    results = grid.cv_results_
    for i, params in enumerate(results["params"]):
        with mlflow.start_run(run_name=f"trial-{i}", nested=True):
            mlflow.log_params(params)
            mlflow.log_metric("mean_cv_f1", results["mean_test_score"][i])
            mlflow.log_metric("std_cv_f1", results["std_test_score"][i])

    best_model = grid.best_estimator_
    mlflow.log_params({f"best_{k}": v for k, v in grid.best_params_.items()})
    mlflow.log_param("classification_threshold", THRESHOLD)

    # Evaluate the best model on train and test using the chosen threshold
    for split, X, y in [("train", Xtrain, ytrain), ("test", Xtest, ytest)]:
        pred = (best_model.predict_proba(X)[:, 1] >= THRESHOLD).astype(int)
        report = classification_report(y, pred, output_dict=True)
        print(f"\n{split.upper()} report\n", classification_report(y, pred))
        mlflow.log_metrics({
            f"{split}_accuracy": report["accuracy"],
            f"{split}_precision": report["1"]["precision"],
            f"{split}_recall": report["1"]["recall"],
            f"{split}_f1": report["1"]["f1-score"],
        })

    # Save for deployment (the workflow commits this file back to the repo)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    mlflow.log_artifact(str(MODEL_PATH))
    print("Best params:", grid.best_params_)
    print("Saved model to", MODEL_PATH.relative_to(ROOT))
