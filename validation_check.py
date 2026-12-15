"""
validation_check.py
-------------------
Re-evaluates the Linear Regression / Random Forest / XGBoost models from
Unemployment_Analysis_India_Pakistan.ipynb with validation designs that do NOT
let near-duplicate rows leak between training and test data.

Why: in the notebook, each country-year appears three times in merged_df (one row
per sector: Agriculture, Industry, Services) with the SAME unemployment rate.
A random 80/20 row split therefore puts rows of the same country-year in both the
training and the test set, which makes test scores optimistic.

Run (from the folder that contains data/clean_data/merge_df.csv):
    pip install pandas numpy scikit-learn xgboost statsmodels
    python validation_check.py                      # uses data/clean_data/merge_df.csv
    python validation_check.py path/to/merge_df.csv

Outputs: printed tables and validation_results.csv (paste the numbers into the paper).
"""
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor
except ImportError:  # keep the rest of the script usable
    XGBRegressor = None
    print("NOTE: xgboost is not installed, so XGBoost will be skipped.")

path = sys.argv[1] if len(sys.argv) > 1 else "data/clean_data/merge_df.csv"
df = pd.read_csv(path, index_col=0)

TARGET = "rate"
needed = {TARGET, "year", "country_Pakistan"}
missing = needed - set(df.columns)
if missing:
    raise SystemExit(f"Columns missing from {path}: {missing}")

df["country"] = np.where(df["country_Pakistan"], "Pakistan", "India")
df["group"] = df["country"] + "_" + df["year"].astype(str)   # one group per country-year

# ------------------------------------------------------------------ 1. data audit
print("=" * 70)
print("1. DATA AUDIT")
print("=" * 70)
print(f"Rows in merged_df: {len(df)}")
print(f"Distinct country-years: {df['group'].nunique()}")
print(f"Years: {df['year'].min()}-{df['year'].max()}")
print(f"Rows per country: {df['country'].value_counts().to_dict()}")
rows_per_group = df.groupby("group").size()
print(f"Rows per country-year (min/max): {rows_per_group.min()}/{rows_per_group.max()}")
print("Max distinct target values within a country-year:",
      df.groupby("group")[TARGET].nunique().max(),
      "(1 means the rate is repeated across the sector rows)")

features = [c for c in df.columns if c not in (TARGET, "country", "group")]
X, y, groups = df[features], df[TARGET].values, df["group"].values


def make_models():
    models = {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest (tuned)": RandomForestRegressor(
            n_estimators=70, min_samples_split=3, min_samples_leaf=10,
            max_features=0.7, max_depth=3, random_state=1111),
    }
    if XGBRegressor is not None:
        models["XGBoost (tuned)"] = XGBRegressor(
            reg_lambda=7, reg_alpha=1, n_estimators=300, max_depth=8,
            learning_rate=0.2, random_state=1111)
    return models


def scores(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred))), float(r2_score(y_true, y_pred))


rows = []

# ------------------------------------------------------------------ 2. grouped CV
print("\n" + "=" * 70)
print("2. GROUPED 5-FOLD CROSS-VALIDATION (whole country-years held out)")
print("=" * 70)
n_splits = min(5, df["group"].nunique())
gkf = GroupKFold(n_splits=n_splits)
for name, model in make_models().items():
    oof = np.zeros(len(df))
    for tr, te in gkf.split(X, y, groups):
        model.fit(X.iloc[tr], y[tr])
        oof[te] = model.predict(X.iloc[te])
    rmse, r2 = scores(y, oof)
    print(f"{name:24s} RMSE = {rmse:7.3f}   R2 = {r2:7.4f}")
    rows.append(dict(design="GroupKFold by country-year", model=name, rmse=rmse, r2=r2))

# ------------------------------------------------------------------ 3. chronological
print("\n" + "=" * 70)
print("3. CHRONOLOGICAL HOLD-OUT (train on earlier years, test on the last 4 years)")
print("=" * 70)
years = sorted(df["year"].unique())
test_years = years[-4:]
train_mask = ~df["year"].isin(test_years)
print(f"Train years: {years[0]}-{years[-5]}   Test years: {test_years[0]}-{test_years[-1]}")
for name, model in make_models().items():
    model.fit(X[train_mask], y[train_mask])
    pred = model.predict(X[~train_mask])
    rmse, r2 = scores(y[~train_mask], pred)
    print(f"{name:24s} RMSE = {rmse:7.3f}   R2 = {r2:7.4f}")
    rows.append(dict(design="Chronological hold-out (last 4 years)", model=name, rmse=rmse, r2=r2))

# ------------------------------------------------------------------ 4. baselines
print("\n" + "=" * 70)
print("4. TIME-SERIES BASELINES on the unemployment rate alone (same hold-out years)")
print("=" * 70)
series = (df.groupby(["country", "year"])[TARGET].first().unstack(0))
actual_all, naive_all, arima_all = [], [], []
try:
    from statsmodels.tsa.arima.model import ARIMA
except ImportError:
    ARIMA = None
    print("NOTE: statsmodels is not installed, so ARIMA will be skipped (naive baseline only).")

for country in series.columns:
    s = series[country].dropna()
    train_s, test_s = s[~s.index.isin(test_years)], s[s.index.isin(test_years)]
    naive = np.repeat(train_s.iloc[-1], len(test_s))              # last observed value
    actual_all += list(test_s.values)
    naive_all += list(naive)
    if ARIMA is not None:
        try:
            fc = ARIMA(train_s.values, order=(1, 1, 0)).fit().forecast(len(test_s))
        except Exception as exc:                                  # tiny samples can fail
            print(f"ARIMA failed for {country}: {exc}")
            fc = naive
        arima_all += list(fc)

rmse, r2 = scores(actual_all, naive_all)
print(f"{'Naive (last value)':24s} RMSE = {rmse:7.3f}   R2 = {r2:7.4f}")
rows.append(dict(design="Chronological hold-out (last 4 years)", model="Naive last-value baseline", rmse=rmse, r2=r2))
if ARIMA is not None and arima_all:
    rmse, r2 = scores(actual_all, arima_all)
    print(f"{'ARIMA(1,1,0)':24s} RMSE = {rmse:7.3f}   R2 = {r2:7.4f}")
    rows.append(dict(design="Chronological hold-out (last 4 years)", model="ARIMA(1,1,0) baseline", rmse=rmse, r2=r2))

pd.DataFrame(rows).to_csv("validation_results.csv", index=False)
print("\nSaved validation_results.csv")
print("Report these results in Section 5.1 next to the random-split scores,")
print("and state which validation design each number comes from.")
