"""Train v1 once: python -m src.electricity.train (from the repository root)."""

import hashlib
import json
import re
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .cleaning import clean_training_data


NUMERIC_FEATURES = [
    "rooms", "members", "ac_hours_per_day", "avg_temp_c",
    "house_area_sqft", "solar_kw",
]
CATEGORICAL_FEATURES = ["connection", "feeder"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_pipeline(alpha):
    """Learn medians, scaling and category encoding only from fitting data."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    preprocessing = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         CATEGORICAL_FEATURES),
    ])
    return Pipeline([("preprocessing", preprocessing), ("regressor", Ridge(alpha=alpha))])


def update_tracking(values):
    """Replace only existing tracking values, preserving all other text/comments."""
    path = Path("reports/findings.yaml")
    original = path.read_text(encoding="utf-8")
    before = yaml.safe_load(original)
    section = re.search(r"(?ms)^tracking:\n.*?(?=^\S|\Z)", original)
    if section is None:
        raise ValueError("Missing tracking section in findings.yaml")
    updated = section.group()
    for key, value in values.items():
        updated, count = re.subn(
            rf"(?m)^(  {key}:[ \t]*)[^#\n]*?([ \t]+#[^\n]*)?$",
            lambda match: match[1] + json.dumps(value) + (match[2] or ""), updated,
        )
        if count != 1:
            raise ValueError(f"Expected one existing tracking field: {key}")
    result = original[:section.start()] + updated + original[section.end():]
    after = yaml.safe_load(result)
    assert {k: v for k, v in before.items() if k != "tracking"} == {
        k: v for k, v in after.items() if k != "tracking"
    }
    path.write_text(result, encoding="utf-8")


def main():
    with open("params.yaml", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    settings = config["training"]
    name = settings["registered_model_name"]
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    client = MlflowClient()

    # v2 belongs to the retraining stage. A repeat command must not register it.
    if client.search_model_versions(f"name='{name}'"):
        print(f"{name} already has registered versions; v1 training skipped. "
              "Existing database, champion and saved model preserved.")
        return
    model_path = Path("models/model.joblib")
    if model_path.exists():
        raise FileExistsError("models/model.joblib already exists; refusing to overwrite it")

    train_path = Path(config["data"]["train"])
    data_sha256 = hashlib.sha256(train_path.read_bytes()).hexdigest()
    cleaned = clean_training_data(pd.read_csv(train_path))
    dates = pd.to_datetime(cleaned["date"], errors="raise")
    unique_dates = dates.sort_values().unique()
    fraction = settings["validation_fraction"]
    if not 0 < fraction < 1 or len(unique_dates) < 2:
        raise ValueError("Need a validation fraction between 0 and 1 and multiple dates")
    split_index = max(1, min(len(unique_dates) - 1, int(len(unique_dates) * (1 - fraction))))
    cutoff = pd.Timestamp(unique_dates[split_index])
    training_rows = dates < cutoff
    X_train = cleaned.loc[training_rows, FEATURES]
    X_valid = cleaned.loc[~training_rows, FEATURES]
    y_train = cleaned.loc[training_rows, config["target"]]
    y_valid = cleaned.loc[~training_rows, config["target"]]
    alphas = settings["ridge_alphas"]
    if len(set(alphas)) < 3:
        raise ValueError("Configure at least three distinct ridge alphas")

    mlflow.set_experiment(settings["experiment_name"])
    best = None
    for alpha in alphas:
        with mlflow.start_run(run_name=f"v1-ridge-alpha-{alpha}") as run:
            pipeline = build_pipeline(alpha)
            pipeline.fit(X_train, y_train)
            mae = float(mean_absolute_error(y_valid, pipeline.predict(X_valid)))
            mlflow.log_params({
                "data_sha256": data_sha256, "model": "Ridge", "alpha": alpha,
                "imputation": "median", "scaling": "StandardScaler",
                "encoding": "OneHotEncoder(handle_unknown=ignore)",
                "features": ",".join(FEATURES), "split": "chronological_unique_dates",
                "validation_start": cutoff.date().isoformat(),
                "validation_fraction": fraction,
                "train_rows": len(X_train), "validation_rows": len(X_valid),
            })
            mlflow.log_metric("validation_mae", mae)
            run_id = run.info.run_id
            print(f"run_id={run_id} alpha={alpha} validation_mae={mae:.10f}")
            if best is None or mae < best[0]:
                best = (mae, run_id, pipeline)

    mae, run_id, pipeline = best
    # Keep the fitted pipeline whose validation MAE was measured (no hidden refit).
    with mlflow.start_run(run_id=run_id):
        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline, name="model", serialization_format="cloudpickle",
            signature=infer_signature(X_train, pipeline.predict(X_train)),
            input_example=X_train.head(2),
        )
    version = mlflow.register_model(model_info.model_uri, name)
    if str(version.version) != "1":
        raise RuntimeError("Unexpected registry version; champion was not changed")
    client.set_registered_model_alias(name, "champion", version.version)
    model_path.parent.mkdir(exist_ok=True)
    joblib.dump(pipeline, model_path)
    update_tracking({
        "experiment_name": settings["experiment_name"], "best_run_id": run_id,
        "registered_model_name": name, "champion_version": int(version.version),
    })
    print(f"Winner: {run_id}; MAE={mae:.10f}; {name}@champion version={version.version}")
    print(f"Original training SHA-256: {data_sha256}")


if __name__ == "__main__":
    main()
