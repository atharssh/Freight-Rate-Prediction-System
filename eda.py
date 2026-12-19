from pathlib import Path
import pandas as pd

# Look in current folder first; if files are in a 'data' subfolder, use 'data'
BASE_DIR = Path(".")
DATA_DIR = BASE_DIR / "data" if (BASE_DIR / "data" / "train-test.csv").exists() else BASE_DIR

train_test = pd.read_csv(DATA_DIR / "train-test.csv")
validation = pd.read_csv(DATA_DIR / "validation.csv")
december = pd.read_csv(DATA_DIR / "december-chart-inputs.csv")
template = pd.read_csv(DATA_DIR / "validation-predictions-template.csv")

train_test["date"] = pd.to_datetime(train_test["date"])
validation["date"] = pd.to_datetime(validation["date"])

print("1. Row & Column Counts:")
print("  train-test:", train_test.shape)
print("  validation:", validation.shape)
print("  december inputs:", december.shape)
print("  validation template:", template.shape)

print("\n2. Date Ranges:")
print("  train-test:", train_test["date"].min().date(), "to", train_test["date"].max().date())
print("  validation:", validation["date"].min().date(), "to", validation["date"].max().date())

print("\n3. Missing Values:")
print("  train-test nulls:\n", train_test.isnull().sum()[train_test.isnull().sum() > 0])
print("  validation nulls:\n", validation.isnull().sum()[validation.isnull().sum() > 0])

print("\n4. Freight Rate (posted_rate) Summary:")
print(train_test["posted_rate"].describe())

print("\n5. Equipment Types in train-test:")
print(train_test["equipment"].value_counts())

# Split train-test by time: Jan-Sep 2025 to train, Oct 2025 to test/validate locally
train_df = train_test[train_test["date"] < "2025-10-01"]
val_local_df = train_test[train_test["date"] >= "2025-10-01"]
print("\n6. Time Split:")
print("  Train rows (Jan-Sep 2025):", len(train_df))
print("  Local check rows (Oct 2025):", len(val_local_df))
