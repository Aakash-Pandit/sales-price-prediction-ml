# Bulldozer Sale Price Prediction

Random Forest regression model trained on the [Kaggle Bluebook for Bulldozers](https://www.kaggle.com/c/bluebook-for-bulldozers) dataset to predict heavy equipment auction prices.

## Problem Statement

Predict future auction sale prices of bulldozers using historical sales data. Evaluation metric: **RMSLE** (Root Mean Squared Log Error) — minimizing log-scale error penalizes large relative errors more than absolute ones.

## Dataset

| Split | File | Records | Date Range |
|---|---|---|---|
| Train+Valid | `TrainAndValid.csv` | 412,698 | 1989–2012 |
| Validation | `Valid.csv` | ~12k | Jan–Apr 2012 |
| Test | `Test.csv` | 12,457 | May–Nov 2012 |

**53 raw features** — mix of machine specs (YearMade, MachineHoursCurrentMeter), categorical equipment attributes (Enclosure, Hydraulics, Transmission, etc.), auction metadata (auctioneerID, state), and sale date.

Heavy missingness: several columns (Engine_Horsepower, Pushblock, Blade_Extension) are >93% null.

## Preprocessing Pipeline

```
TrainAndValid.csv
    → parse_dates(["saledate"])
    → sort by saledate ascending (temporal integrity)
    → date decomposition: saleYear, saleMonth, saleDay, saleDayOfWeek, saleDayOfYear
    → drop raw saledate column
    → numeric nulls → median fill + <col>_is_missing boolean flag
    → categorical strings → pd.Categorical().codes + 1 (0 reserved for NaN)
                          + <col>_is_missing boolean flag
    → 103 features total (57 original + 46 missingness indicators)
```

Train/validation split is **time-based** (not random): training on years ≤ 2011, validation on year == 2012. This avoids data leakage from future auction results.

| Split | Rows |
|---|---|
| X_train | 401,125 |
| X_valid | 11,573 |

## Model

`sklearn.ensemble.RandomForestRegressor` with the following configurations evaluated:

| Config | Training R² | Validation R² | Validation RMSLE |
|---|---|---|---|
| Baseline (`max_samples=10000`) | 0.861 | 0.832 | 0.294 |
| Full training set | 0.988 | 0.873 | 0.256 |
| RandomizedSearchCV best | 0.809 | 0.799 | 0.317 |
| **Ideal (tuned, full data)** | **0.959** | **0.882** | **0.245** |

**Ideal model hyperparameters** (derived from 100-iteration RandomizedSearchCV):

```python
RandomForestRegressor(
    n_estimators=40,
    min_samples_leaf=1,
    min_samples_split=14,
    max_features=0.5,
    max_samples=None,
    n_jobs=-1,
    random_state=42
)
```

Training time: ~16s wall time on all CPU cores.

## Top Features by Importance

| Rank | Feature | Importance |
|---|---|---|
| 1 | YearMade | 20.8% |
| 2 | ProductSize | 15.3% |
| 3 | fiProductClassDesc | 7.4% |
| 4 | fiBaseModel | 6.2% |
| 5 | fiModelDesc | 4.7% |
| 6 | saleYear | 4.2% |

Machine age (`YearMade`) is the dominant price driver by a large margin.

## Repo Structure

```
.
├── bulldozer-price-regression.ipynb   # EDA, preprocessing, training, evaluation
└── data/
    └── bluebook-for-bulldozers/
        ├── TrainAndValid.csv          # primary training data (412k rows, ~114MB)
        ├── Train.csv                  # training-only split (~111MB)
        ├── Valid.csv                  # public leaderboard validation
        ├── Test.csv                   # held-out test set (12.4k rows)
        ├── ValidSolution.csv          # ground truth for Valid.csv
        ├── Machine_Appendix.csv       # machine metadata lookup
        ├── Data Dictionary.xlsx       # feature definitions
        ├── test_predictions.csv       # model output on Test.csv
        └── *_benchmark*.csv           # competition baselines
```

## Requirements

```
numpy
pandas
matplotlib
scikit-learn
```

## Reproduction

```python
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

df = pd.read_csv("data/bluebook-for-bulldozers/TrainAndValid.csv",
                 low_memory=False, parse_dates=["saledate"])

# See notebook for full preprocess_data() implementation
df = preprocess_data(df)

X_train = df[df.saleYear != 2012].drop("SalePrice", axis=1)
y_train = df[df.saleYear != 2012]["SalePrice"]

model = RandomForestRegressor(n_estimators=40, min_samples_split=14,
                               max_features=0.5, n_jobs=-1, random_state=42)
model.fit(X_train, y_train)
```
