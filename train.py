"""Train and evaluate the King County house-price prediction model."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split


# Original King County dataset from Kaggle. The checksum identifies the version
# used by the original project.
DATASET_URL = "https://www.kaggle.com/api/v1/datasets/download/harlfoxem/housesalesprediction"
DATASET_SHA256 = "d0875baa0251b21d4bdc9d2ae940a4fe0bb6009824f23dd0e2a5b2bf04557b7e"
DATASET_ROWS = 21_613
DATASET_NAME = "kc_house_data.csv"
ROOT = Path(__file__).resolve().parent

RAW_FEATURES = [
    "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors",
    "waterfront", "view", "condition", "grade", "sqft_above",
    "sqft_basement", "yr_built", "zipcode", "lat", "long",
    "sqft_living15", "sqft_lot15", "date",
]
NUMERIC_FEATURES = [c for c in RAW_FEATURES if c not in {"zipcode", "date"}]
FEATURES = RAW_FEATURES[:-1] + [
    "sale_year", "sale_month", "house_age", "renovated",
    "years_since_renovation", "log_sqft_living", "grade_living",
]
CATEGORICAL_FEATURES = ["zipcode"]
TARGET = "price"

MODEL_PARAMETERS = {
    "iterations": 1583,
    "depth": 7,
    "learning_rate": 0.02976768278,
    "l2_leaf_reg": 2.862750053,
    "random_strength": 0.600264132,
}


def download_dataset() -> pd.DataFrame:
    """Download the original Kaggle CSV and check its SHA-256 checksum."""
    data_dir = ROOT / "data"
    data_dir.mkdir(exist_ok=True)
    csv_path = data_dir / DATASET_NAME

    if csv_path.exists():
        content = csv_path.read_bytes()
        if hashlib.sha256(content).hexdigest() == DATASET_SHA256:
            return pd.read_csv(csv_path, low_memory=False)

    request = Request(DATASET_URL, headers={"User-Agent": "house-price-project/1.0"})
    try:
        with urlopen(request, timeout=60) as response:
            archive_bytes = response.read()
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            matches = [
                name for name in archive.namelist()
                if name.replace("\\", "/").split("/")[-1].lower() == DATASET_NAME
            ]
            if len(matches) != 1:
                raise ValueError(f"Expected one {DATASET_NAME} file in the download.")
            content = archive.read(matches[0])
    except Exception as exc:
        raise RuntimeError(
            "Could not download the dataset. Check your internet connection.\n"
            f"Source: {DATASET_URL}\nDetails: {exc}"
        ) from exc

    file_hash = hashlib.sha256(content).hexdigest()
    if file_hash != DATASET_SHA256:
        raise ValueError("The downloaded dataset does not match the original file.")

    csv_path.write_bytes(content)
    data = pd.read_csv(csv_path, low_memory=False)
    if len(data) != DATASET_ROWS:
        raise ValueError(f"Expected {DATASET_ROWS:,} rows, found {len(data):,}.")
    return data


def prepare_data(data: pd.DataFrame) -> pd.DataFrame:
    """Keep the required columns, remove duplicate rows and validate prices."""
    required = RAW_FEATURES + ["yr_renovated", TARGET]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    result = data[required].copy()
    result[TARGET] = pd.to_numeric(result[TARGET], errors="coerce")
    valid_price = np.isfinite(result[TARGET].to_numpy(dtype=float, na_value=np.nan))
    result = result.loc[valid_price].dropna(subset=[TARGET])
    if result.empty:
        raise ValueError("No valid house prices were found in the dataset.")
    if (result[TARGET] <= 0).any():
        raise ValueError("All house prices must be greater than zero.")

    # The property ID is not a model input, so identical property records
    # are identified using their feature values and sale price.
    result = result.drop_duplicates().reset_index(drop=True)
    return result


def make_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create the same input variables used by the original project."""
    frame = data[RAW_FEATURES].copy()

    for column in NUMERIC_FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        values = frame[column].to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(values).any():
            raise ValueError(f"Column '{column}' cannot contain infinite values.")

    dates = pd.to_datetime(frame["date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("The date column contains invalid values.")

    zipcode = pd.to_numeric(frame["zipcode"], errors="coerce")
    invalid_zip = frame["zipcode"].notna() & zipcode.isna()
    if invalid_zip.any():
        raise ValueError("The zipcode column contains invalid values.")
    non_integer_zip = zipcode.notna() & ~np.isclose(zipcode.fillna(0), np.round(zipcode.fillna(0)))
    if non_integer_zip.any():
        raise ValueError("ZIP codes must be integers.")
    frame["zipcode"] = zipcode.round().astype("Int64").astype("string")
    frame["zipcode"] = frame["zipcode"].fillna("__MISSING__")

    if (frame["sqft_living"].dropna() < 0).any():
        raise ValueError("sqft_living cannot contain negative values.")

    frame["sale_year"] = dates.dt.year
    frame["sale_month"] = dates.dt.month
    frame["house_age"] = frame["sale_year"] - frame["yr_built"]

    renovation_input = data["yr_renovated"]
    renovation_year = pd.to_numeric(renovation_input, errors="coerce")
    if (renovation_input.notna() & renovation_year.isna()).any():
        raise ValueError("yr_renovated must contain numeric years.")
    renovation_year = renovation_year.fillna(0)
    if np.isinf(renovation_year.to_numpy(dtype=float)).any():
        raise ValueError("yr_renovated cannot contain infinite values.")
    frame["renovated"] = (renovation_year > 0).astype(int)
    frame["years_since_renovation"] = np.where(
        renovation_year == 0,
        frame["house_age"],
        frame["sale_year"] - renovation_year,
    )
    frame["log_sqft_living"] = np.log1p(frame["sqft_living"].clip(lower=0))
    frame["grade_living"] = frame["grade"] * frame["sqft_living"]

    return frame[FEATURES]


def calculate_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Calculate the four original regression metrics in US dollars."""
    actual = np.asarray(actual, dtype=float).reshape(-1)
    predicted = np.asarray(predicted, dtype=float).reshape(-1)
    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted values must have the same shape.")
    if actual.size == 0 or not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Actual and predicted values must be non-empty and finite.")
    if (actual <= 0).any():
        raise ValueError("Actual prices must be greater than zero for MAPE.")

    return {
        "r2": float(r2_score(actual, predicted)),
        "mae_usd": float(mean_absolute_error(actual, predicted)),
        "rmse_usd": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mape_pct": float(100 * mean_absolute_percentage_error(actual, predicted)),
    }


def train(data_path: Path | None = None, output_dir: Path | None = None,
          iterations: int | None = None) -> dict[str, object]:
    """Train on 80% of the data and evaluate on the remaining 20%."""
    if data_path:
        data = pd.read_csv(data_path, low_memory=False)
        dataset_label = str(data_path)
    else:
        data = download_dataset()
        dataset_label = "King County House Sales (Kaggle)"

    rows_read = len(data)
    clean = prepare_data(data)
    X = make_features(clean)
    y = clean[TARGET].to_numpy(dtype=float)
    y_log = np.log1p(y)

    X_train, X_test, y_train_log, y_test_log, y_train, y_test = train_test_split(
        X, y_log, y, test_size=0.20, random_state=42
    )

    parameters = MODEL_PARAMETERS.copy()
    if iterations is not None:
        parameters["iterations"] = iterations

    model = CatBoostRegressor(
        **parameters,
        loss_function="RMSE",
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=1,
    )
    model.fit(X_train, y_train_log, cat_features=CATEGORICAL_FEATURES)

    predicted_log = model.predict(X_test)
    predicted = np.maximum(np.expm1(predicted_log), 0)
    model_metrics = calculate_metrics(y_test, predicted)

    # Median baseline retained from the original project for comparison.
    baseline = DummyRegressor(strategy="median")
    baseline.fit(np.zeros((len(y_train_log), 1)), y_train_log)
    baseline_predicted = np.expm1(baseline.predict(np.zeros((len(y_test_log), 1))))
    baseline_metrics = calculate_metrics(y_test, baseline_predicted)
    baseline_mae = baseline_metrics["mae_usd"]
    mae_reduction = (
        None if baseline_mae == 0
        else 100 * (baseline_mae - model_metrics["mae_usd"]) / baseline_mae
    )

    output_dir = Path(output_dir or ROOT)
    model_dir = output_dir / "models"
    report_dir = output_dir / "reports"
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    model.save_model(str(model_dir / "catboost_house_price_model.cbm"))

    results = {
        "dataset": dataset_label,
        "rows_read": int(rows_read),
        "rows_after_cleaning": int(len(clean)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "evaluation": "single untouched random holdout",
        "test_size": 0.20,
        "random_state": 42,
        "target_transform": "log1p during training; metrics reported in USD",
        "baseline_median": baseline_metrics,
        "catboost": model_metrics,
        "mae_reduction_vs_baseline_pct": (
            None if mae_reduction is None else float(mae_reduction)
        ),
    }
    (report_dir / "metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    pd.DataFrame({
        "feature": FEATURES,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False).to_csv(
        report_dir / "feature_importance.csv", index=False
    )
    pd.DataFrame({
        "actual_price_usd": y_test,
        "predicted_price_usd": predicted,
        "absolute_error_usd": np.abs(y_test - predicted),
    }).to_csv(report_dir / "holdout_predictions.csv", index=False)

    print("Model training completed.")
    print(f"Model: {model_dir / 'catboost_house_price_model.cbm'}")
    print(f"Metrics: {report_dir / 'metrics.json'}")
    print(json.dumps(results, indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the King County house-price model.")
    parser.add_argument("--data", type=Path, help="Optional path to a local dataset CSV.")
    parser.add_argument("--output-dir", type=Path, default=ROOT,
                        help="Folder for the model and reports.")
    args = parser.parse_args()
    train(args.data, args.output_dir)


if __name__ == "__main__":
    main()
