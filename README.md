# Neural Hack — MGNREGA Demand Forecasting 🏆

> **🥉 2nd Runner-Up — Neural Hack**
> A district-level time-series forecasting solution that predicts rural employment demand under India's MGNREGA scheme for Q1 2026.

---

## Problem

[MGNREGA](https://nrega.nic.in/) (the Mahatma Gandhi National Rural Employment Guarantee Act) guarantees 100 days of wage employment to rural households. Planning that scheme well means knowing **how much work each district will demand before the quarter starts** — so funds, materials, and labour budgets can be allocated ahead of time.

The challenge: given historical district-level records, forecast two targets for **Q1 2026** across every district:

| Target | Meaning |
|---|---|
| `Persondays_of_Central_Liability_so_far` | Total person-days of employment the centre is liable to fund |
| `Total_No_of_Works_Takenup` | Number of public works projects initiated |

Both are continuous, district- and season-dependent, and strongly autocorrelated year over year — which shapes the whole modelling approach.

## Approach

The solution is a **gradient-boosted regression pipeline** with feature engineering tuned to the seasonal, per-district structure of the data.

### 1. Feature engineering — capturing seasonality and memory

Rural employment demand is highly **seasonal** (agricultural cycles) and **path-dependent** (a district busy last year tends to stay busy). Two engineered feature families encode this:

- **24-month lag features** (`Persondays_Lag24`, `Works_Lag24`) — each row is joined to the same district's values from exactly 24 months earlier (`pd.DateOffset(months=24)`). This gives the model a same-season anchor from two years back, sidestepping the gap where the most recent 12 months aren't yet observable at prediction time.
- **District × calendar-month seasonal means** (`Persondays_Month_Mean`, `Works_Month_Mean`) — historical averages grouped by `(district_id, month)` so the model learns each district's typical monthly baseline.
- **Calendar decomposition** — `year` and `month_int` extracted from the date.
- **Label-encoded categoricals** — `district_id` and `state_id` encoded consistently across train and test so unseen-split districts map to stable IDs.

History from both the main training set and a separate `hidden_dist_history` panel is concatenated before computing lags and seasonal stats, maximising the signal available per district.

### 2. Models

Two independent **`HistGradientBoostingRegressor`** models (one per target) — scikit-learn's histogram-based gradient booster, chosen for its speed on tabular data and **native handling of missing values** (important, since lag features are null for the earliest periods).

```python
HistGradientBoostingRegressor(
    random_state=42,   # reproducible
    max_iter=300,      # boosting rounds
    learning_rate=0.05,
    max_depth=10,
)
```

### 3. Inference

The trained models predict both targets for the Q1 2026 test districts; results are written to `submission_improved_final.csv` in the required `district_id, date, <targets>` format.

## Pipeline at a glance

```
train_final.csv ─┐
hidden_dist_history.csv ─┼─► preprocess (dates, drop Remarks)
test_X_q1_2026.csv ─┘        │
                             ├─► 24-month lag join
                             ├─► district×month seasonal means
                             ├─► label-encode district_id / state_id
                             │
                  ┌──────────┴──────────┐
        HistGBR (persondays)   HistGBR (works)
                  └──────────┬──────────┘
                             ▼
                  submission_improved_final.csv
```

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white)

- **pandas / NumPy** — data wrangling, lag joins, seasonal aggregation
- **scikit-learn** — `HistGradientBoostingRegressor`, `LabelEncoder`
- **Jupyter** — the full solution lives in [`nh2.ipynb`](nh2.ipynb)

## Running it

```bash
pip install pandas numpy scikit-learn jupyter
jupyter notebook nh2.ipynb
```

Place the three competition CSVs (`train_final.csv`, `hidden_dist_history.csv`, `test_X_q1_2026.csv`) next to the notebook, then run all cells. The submission file is written to the working directory.

> **Note:** the datasets are competition-provided and are not redistributed in this repository.

## Design notes & next steps

- **Why a 24-month lag (not 12)?** At Q1-2026 prediction time the most recent year is unavailable, so a 24-month offset gives a reliably-observable same-season feature.
- **Why two separate models?** The targets have different scales and drivers; decoupling avoids forcing a shared representation and let each booster specialise.
- **Where it could go further:** cross-validated hyperparameter search, quantile loss for prediction intervals, explicit holiday/agricultural-season flags, and a 12-month lag once those periods become observable.
