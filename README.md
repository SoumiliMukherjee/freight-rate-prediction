# Freight Rate Prediction — Spotter ML Assessment

Machine learning pipeline predicting posted freight rates (`posted_rate`) for November–December 2025 shipments and daily December 2025 rate trends (`Lexington` → `Fort Wayne`).

## Repository Contents
- `freight_rate_prediction.ipynb` — End-to-end exploratory data analysis, data cleaning, chronological validation split, spatial/temporal feature engineering, LightGBM training, and inference.
- `validation_predictions.csv` — Final predicted rates (`load_id,predicted_rate`) for all 12,000 loads in `validation.csv`.
- `december_prediction_chart.png` — 31-day December 2025 predicted freight rate chart (`Lexington` → `Fort Wayne`, 360 mi, Dry Van, 32,000 lbs).
- `requirements.txt` — Python dependencies required to run the notebook.

## Approach & Key Findings

### 1. Data Quality Remediation
- **Sign-Flipped Weights:** Identified 292 training loads and 145 validation loads with negative `weight` values alongside valid distances and rates; recovered these rows using `abs(weight)` and added binary missingness flags (`weight_missing`, `market_index_missing`).
- **Outlier Filtering:** Inspecting `rate_per_mile = posted_rate / distance` revealed ~98% of shipments fell between `$1.67/mi` and `$3.18/mi`, while ~1.35% (646 rows) contained extreme corrupted values (`< $1.00/mi` or `> $5.00/mi`). Filtering these outliers retained 47,354 clean training loads.

### 2. Chronological Validation Strategy
- To prevent temporal leakage and mirror forecasting future months (Nov–Dec 2025) across unseen cities, clean training data was split strictly by date:
  - **Development Train (`Jan 1 – Aug 31, 2025`):** 37,968 loads
  - **Local Validation (`Sep 1 – Oct 31, 2025`):** 9,386 loads

### 3. Feature Engineering & Target Normalization
- Replaced raw city names and calendar dates with transferable spatial and temporal features: Haversine straight-line distance (`straight_miles`), road `circuity_ratio`, directional coordinate deltas (`lat_diff`, `lon_diff`), load density (`weight_per_mile`), demand interaction (`market_index * quote_signal`), weekday indicators, and cyclical day-of-year encodings (`doy_sin`, `doy_cos`).
- Because raw `posted_rate` was dominated by `distance` (`0.985` correlation), reformulating the LightGBM target to predict **`rate_per_mile`** and multiplying back by `distance` improved Sep–Oct validation accuracy from **$169.39 RMSE / $70.50 MAE (3.02% MAPE)** to **$163.58 RMSE / $60.71 MAE (2.42% MAPE)**.
- The final LightGBM model (`n_estimators=125`, `learning_rate=0.05`, `num_leaves=32`) was retrained on all 47,354 clean Jan–Oct shipments before generating predictions.

## Setup & Execution
```bash
git clone [https://github.com/SoumiliMukherjee/freight-rate-prediction.git](https://github.com/SoumiliMukherjee/freight-rate-prediction.git)
cd freight-rate-prediction
pip install -r requirements.txt
jupyter notebook freight_rate_prediction.ipynb
