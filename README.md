# Structural Break Detection via Distributional Feature Engineering

## Competition Context

This repository contains my solution to the **ADIA Lab Structural Break Challenge** ([official page](https://hub.crunchdao.com/competitions/structural-break)) hosted on [CrunchDAO](https://crunchdao.com/).

The task was to determine whether a structural change occurred between two phases of a time series.

## 1. Problem Overview

This project addresses a **binary classification problem** involving time series data.

Each sample consists of a **single time series split into two phases**:

* **Period 0** — the “pre” phase
* **Period 1** — the “post” phase

The objective is to determine whether a **structural change** occurred between the two phases.

Rather than treating this as a forecasting problem, we reformulate it as a **distributional comparison task**:

> If Period 0 and Period 1 are statistically similar → no break.
> If their statistical properties differ significantly → break.

This converts the problem into learning from **feature differences between two segments of the same series**.

---

## 2. Data Structure

The raw dataset has the following schema:

| id | period | time | value |
| -- | ------ | ---- | ----- |
| A  | 0      | 0    | ...   |
| A  | 0      | 1    | ...   |
| A  | 1      | 0    | ...   |
| A  | 1      | 1    | ...   |

* `id` → identifies a single time series
* `period` → indicates phase (0 = pre, 1 = post)
* `value` → observed measurement

Each `id` contains two segments (period 0 and period 1).  

[More info](https://hub.crunchdao.com/competitions/structural-break)

---

## 3. Methodology

The approach is **feature-based structural comparison**:

### Step 1 — Aggregate Features Per (id, period)

For each `(id, period)` pair, we compute a set of statistical descriptors capturing:

### A. Distributional Properties

* Mean
* Median
* Standard deviation
* Variance
* Min / Max
* Range
* Skewness
* Kurtosis
* Quantiles (10%, 25%, 75%, 90%)
* IQR
* Coefficient of variation
* Mean absolute deviation
* RMS
* Energy
* Entropy (histogram-based)

These features capture **shape, dispersion, tail behavior, and scale**.

---

### B. Temporal / Dynamic Properties

* Autocorrelation (lag 1, 5, 10)
* First-difference mean
* First-difference standard deviation
* Linear trend slope

These features capture:

* Serial dependence
* Volatility dynamics
* Trend behavior
* Smoothness vs randomness

---

### Step 2 — Pivot Periods

After aggregation:

```
mean_0, mean_1
std_0, std_1
...
```

Each row now represents a single `id`.

---

### Step 3 — Compute Period Differences

For every feature:

```
feature_diff = feature_1 - feature_0
```

This explicitly encodes **how the distribution changed** between phases.

These difference features are often the most predictive signals of structural change.

---

## 4. Why This Approach

This problem reduces to:

> Learning whether two distributions are statistically similar.

Instead of applying formal hypothesis tests (KS, AD, etc.), we let a machine learning classifier learn the nonlinear relationships between feature shifts.

This approach:

* Avoids assumptions of normality
* Captures multiple aspects of change (mean, variance, shape, dependence)
* Allows complex interactions between features
* Scales efficiently

---

## 5. Feature Extraction Function

The entire feature pipeline is implemented in:

```python
extract_features(df: pd.DataFrame) -> pd.DataFrame
```

Pipeline steps:

1. Group by `(id, period)`
2. Compute statistical + temporal aggregates
3. Unstack periods
4. Compute period differences
5. Return final feature table (one row per id)

---

## 6. Modeling

After feature extraction, the problem is treated as a binary classification task, where each row represents a single time series and its corresponding phase-comparison features.

The final model used in this solution is an optimized XGBoost classifier.

### Model Choice

I trained an XGBClassifier with hyperparameters optimized via cross-validation. The selected configuration was:

``` python
{
    'n_estimators': 2277,
    'max_depth': 13,
    'learning_rate': 0.0022163585677657987,
    'min_child_weight': 2,
    'gamma': 0.001976781014679352,
    'reg_alpha': 5.546943891128796e-07,
    'reg_lambda': 0.0007057588679978851,
    'subsample': 0.8682762060450429,
    'colsample_bytree': 0.9386084817288066,
    'random_state': 2
}
```

---

## 8. Summary

This project treats structural break detection as:

> A supervised similarity-learning problem over two segments of the same time series.

Rather than detecting breaks directly from raw signals, we:

1. Summarize each segment statistically
2. Compare summaries
3. Learn decision boundaries in feature space

This makes the solution:

* Efficient
* Interpretable
* Easily extensible
---

This solution had a ROC AUC score of **74.86** and was ranked **82nd**.