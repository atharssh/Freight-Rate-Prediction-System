from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

BASE_DIR = Path(".")
DATA_DIR = BASE_DIR / "data" if (BASE_DIR / "data" / "train-test.csv").exists() else BASE_DIR

train_test = pd.read_csv(DATA_DIR / "train-test.csv")
validation = pd.read_csv(DATA_DIR / "validation.csv")
december = pd.read_csv(DATA_DIR / "december-chart-inputs.csv")
template = pd.read_csv(DATA_DIR / "validation-predictions-template.csv")

cat_cols = ["pickup", "delivery", "equipment"]
num_cols = [
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "lat_diff", "lon_diff", "distance", "weight", "weight_per_mile",
    "month", "day_of_week", "day_of_month", "is_weekend",
    "market_index", "quote_signal", "market_x_quote",
]


def build_features(df: pd.DataFrame, city_coords: dict | None = None, is_december: bool = False) -> pd.DataFrame:
    out = df.copy()
    dt = pd.to_datetime(out["date"])
    out["month"] = dt.dt.month
    out["day_of_week"] = dt.dt.dayofweek
    out["day_of_month"] = dt.dt.day
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)

    if is_december and city_coords is not None:
        out["pickup_lat"] = out["pickup"].map(lambda c: city_coords.get(c, (np.nan, np.nan))[0])
        out["pickup_lon"] = out["pickup"].map(lambda c: city_coords.get(c, (np.nan, np.nan))[1])
        out["delivery_lat"] = out["delivery"].map(lambda c: city_coords.get(c, (np.nan, np.nan))[0])
        out["delivery_lon"] = out["delivery"].map(lambda c: city_coords.get(c, (np.nan, np.nan))[1])

    out["lat_diff"] = out["delivery_lat"] - out["pickup_lat"]
    out["lon_diff"] = out["delivery_lon"] - out["pickup_lon"]
    out["weight_per_mile"] = out["weight"] / out["distance"].clip(lower=1.0)

    if "market_index" not in out.columns:
        out["market_index"] = np.nan
    if "quote_signal" not in out.columns:
        out["quote_signal"] = np.nan

    out["market_x_quote"] = out["market_index"] * out["quote_signal"]

    for col in cat_cols:
        out[col] = out[col].astype(str)

    return out[cat_cols + num_cols]


def make_model() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
            ("num", "passthrough", num_cols),
        ],
        remainder="drop",
    )
    regressor = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_depth=8,
        min_samples_leaf=30,
        categorical_features=list(range(len(cat_cols))),
        random_state=42,
    )
    return Pipeline([("prep", preprocessor), ("model", regressor)])


# Learn city coordinates from train-test for December fixed-lane inputs
city_coords = {}
for _, row in train_test.dropna(subset=["pickup_lat", "pickup_lon"]).drop_duplicates("pickup").iterrows():
    city_coords[row["pickup"]] = (row["pickup_lat"], row["pickup_lon"])
for _, row in train_test.dropna(subset=["delivery_lat", "delivery_lon"]).drop_duplicates("delivery").iterrows():
    city_coords[row["delivery"]] = (row["delivery_lat"], row["delivery_lon"])

# 1. Time-based split: Train on Jan-Sep 2025, validate locally on Oct 2025
train_mask = pd.to_datetime(train_test["date"]) < "2025-10-01"
X_train = build_features(train_test[train_mask])
y_train_log = np.log1p(train_test.loc[train_mask, "posted_rate"])

X_val_local = build_features(train_test[~train_mask])
y_val_local = train_test.loc[~train_mask, "posted_rate"]

val_model = make_model()
val_model.fit(X_train, y_train_log)

val_local_pred = np.clip(np.expm1(val_model.predict(X_val_local)), 1.0, None)
mae = mean_absolute_error(y_val_local, val_local_pred)
rmse = root_mean_squared_error(y_val_local, val_local_pred)
mape = np.mean(np.abs(y_val_local - val_local_pred) / y_val_local) * 100
print(f"Oct 2025 Holdout -> MAE: ${mae:.2f} | RMSE: ${rmse:.2f} | MAPE: {mape:.2f}%")

# 2. Refit on full 48,000 rows (Jan-Oct 2025) for final predictions
full_model = make_model()
full_model.fit(build_features(train_test), np.log1p(train_test["posted_rate"]))

# 3. Predict 12,000 validation rows into template
X_final_val = build_features(validation)
final_val_preds = np.clip(np.expm1(full_model.predict(X_final_val)), 1.0, None)
pred_lookup = dict(zip(validation["load_id"], final_val_preds))

out_validation = template.copy()
out_validation["predicted_rate"] = out_validation["load_id"].map(pred_lookup)
out_validation.to_csv("validation_predictions.csv", index=False)

# 4. Predict 31 December rows (use Oct 2025 averages for market_index / quote_signal)
oct_market_mean = train_test.loc[~train_mask, "market_index"].mean()
oct_quote_mean = train_test.loc[~train_mask, "quote_signal"].mean()

X_dec = build_features(december, city_coords=city_coords, is_december=True)
X_dec["market_index"] = X_dec["market_index"].fillna(oct_market_mean)
X_dec["quote_signal"] = X_dec["quote_signal"].fillna(oct_quote_mean)
X_dec["market_x_quote"] = X_dec["market_index"] * X_dec["quote_signal"]

dec_preds = np.clip(np.expm1(full_model.predict(X_dec)), 1.0, None)
out_december = december.copy()
out_december["predicted_rate"] = np.round(dec_preds, 2)
out_december.to_csv("december_chart_filled.csv", index=False)

# 5. Run official scorer
subprocess.run(
    [
        "python", "score.py",
        "--predictions", "validation_predictions.csv",
        "--december-predictions", "december_chart_filled.csv",
    ],
    check=True,
)
