# King County House Price Prediction

A Python machine-learning project that estimates house sale prices in King County, Washington, using the original Kaggle dataset and CatBoost.

## Run it

Python 3.13 is recommended.

```bash
python -m pip install -r requirements.txt
python train.py
```

The first run downloads the original dataset from Kaggle. An internet connection is required. The file is checked against its SHA-256 hash before training.

To use a CSV already on your computer:

```bash
python train.py --data path/to/kc_house_data.csv
```

## Results

The program creates:

- `models/catboost_house_price_model.cbm` — trained model.
- `reports/metrics.json` — model and baseline metrics.
- `reports/feature_importance.csv` — feature importance.
- `reports/holdout_predictions.csv` — actual and predicted prices for the test set.

The evaluation uses an 80/20 train-test split with `random_state=42`. The target is log-transformed during training, but metrics are calculated in USD.

## Metrics

The same four metrics from the original project are retained:

- **R²:** proportion of variation explained by the model.
- **MAE:** average absolute error in USD.
- **RMSE:** root mean squared error in USD.
- **MAPE:** mean absolute percentage error.

A median baseline is also calculated, and its MAE is compared with CatBoost's MAE.

## Make predictions

After training, provide a CSV with the property columns used by the dataset:

```bash
python predict.py --input samples/example_input.csv --output predictions.csv
```

The sample file contains illustrative example records, not actual sales.

## Dataset

King County House Sales: https://www.kaggle.com/datasets/harlfoxem/housesalesprediction

The project is intended for learning with historical King County sales. It is not a property appraisal tool, and its estimates should not be applied to other markets without validation.
