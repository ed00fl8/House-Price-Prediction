"""Predict house prices using a model created by train.py."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from train import make_features


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict house prices from a CSV file.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/catboost_house_price_model.cbm"))
    args = parser.parse_args()

    data = pd.read_csv(args.input, low_memory=False)
    features = make_features(data)

    model = CatBoostRegressor()
    model.load_model(str(args.model))
    predictions = np.maximum(np.expm1(model.predict(features)), 0)

    result = pd.DataFrame({"predicted_price_usd": predictions})
    if "id" in data.columns:
        result.insert(0, "id", data["id"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Predictions saved to: {args.output}")


if __name__ == "__main__":
    main()
