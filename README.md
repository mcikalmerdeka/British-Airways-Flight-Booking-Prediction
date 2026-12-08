# British Airways Flight Booking Prediction

![Project Header](assets/Project%20Header.jpg)

A machine learning solution that estimates the probability a customer will complete a British Airways flight booking, enabling proactive marketing and customer-acquisition decisions.

## Project Overview

This is an end-to-end data science project covering exploratory analysis, leakage-free preprocessing, model comparison, probability calibration, business-driven threshold selection, explainability, and a Streamlit application for individual and batch scoring.

The deployed model is a **sigmoid-calibrated XGBoost classifier** trained on 49,281 unique booking enquiries after duplicate removal (29,584 training rows after outlier filtering).

## Key Results

| Metric | Held-out test result |
|---|---|
| ROC-AUC | **0.758** |
| Recall at operating threshold | **60.1%** |
| Precision at operating threshold | **31.5%** |
| F1 at operating threshold | **41.3%** |
| Accuracy | **74.4%** |
| Brier score | **0.115** |
| Operating threshold | **0.16** |
| Test bookings | **7,393** |

**Business impact:** targeting the top 20% of test customers by calibrated propensity captures **48.0% of actual bookers**, a **2.40× lift** over random targeting.

> **Note:** the previous README reported 88.56% accuracy and 95% ROC-AUC. Those figures were not reproducible from the saved Random Forest artifact and have been replaced with the evaluated results above.

## Project Structure

```
├── main.py                         # Streamlit entry point
├── notebook.ipynb                  # EDA, preprocessing, modelling, evaluation
├── booking_predictor/              # Application package
│   ├── config.py                   # Filesystem paths
│   ├── schema.py                   # Columns, feature order, encoding/scaling contract
│   ├── pipeline.py                 # Raw row -> model input adapter
│   ├── analytics.py                # Metrics, thresholds, gains, explanations
│   ├── ui.py                       # Formatting, Altair charts, hero
│   └── views/                      # Predict, Batch, Insights, About
├── tests/                          # Pipeline, analytics, UI, app smoke tests
├── data/
│   ├── customer_booking.csv
│   ├── test_data_raw.csv
│   ├── test_data_preprocessed.csv
│   └── batch_example.csv
├── models/
│   ├── booking_model.joblib        # Calibrated deployment model
│   ├── booking_base_model.joblib   # Base XGBoost for local explanations
│   ├── encoders.joblib
│   ├── scalers.joblib
│   └── model_metadata.json
├── utils/                          # Vendored data-science utilities (do not edit)
├── assets/
└── .streamlit/config.toml
```

## Quick Start

### Prerequisites

- Python 3.14+
- [uv](https://docs.astral.sh/uv/) (recommended) or pip

### Installation

```bash
uv sync
```

Or with pip:

```bash
pip install -r requirements.txt
```

### Run the notebook

```bash
uv run jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=3600 notebook.ipynb
```

The notebook writes the calibrated model, encoders, scalers, metadata, test files, and batch example.

### Run the Streamlit app

```bash
uv run streamlit run main.py
```

Open `http://localhost:8501`.

### Run the tests

```bash
uv run pytest
```

## Features

- **Individual scoring:** choose the 11 fields the model uses, load a real high- or low-propensity example, and see the calibrated probability, lift, operating threshold, and local drivers.
- **Batch scoring:** upload a CSV or use the 25-row example, review predictions and intent tiers, and download results. If the target column is present, observed performance is shown.
- **Model insights:** held-out metrics, confusion matrix, precision/recall/F1 vs threshold, gain and permutation importance, dataset distributions, and cumulative gains.
- **Model card:** data dictionary, calibration and threshold rationale, limitations, and artifact provenance.
- **No silent row loss:** inference scores every row; outlier filtering happens only during training.

## Business Problem

British Airways wants to identify likely bookers before they finish their travel decisions. Waiting for customers to arrive at the airport is too late. A propensity model lets marketing prioritise high-intent enquiries, allocate campaign spend more efficiently, and measure lift against a random-targeting baseline.

## Model Methodology

- **Split:** stratified 70% train / 15% validation / 15% test (`random_state=42`).
- **Outliers:** IQR 1.5 on `purchase_lead` and `length_of_stay`, fitted on train and applied to validation; test untouched.
- **Encoding:** binary sales channel, frequency route/booking origin, one-hot trip type. Unknown categories are handled at inference.
- **Feature selection:** correlation, ANOVA, mutual information, and categorical association. `flight_hour` and `flight_day` were explored but excluded from the deployed schema.
- **Scaling:** robust scaling for skewed/count features; min-max for bounded features.
- **Imbalance:** SMOTE 4:5 on the training set only.
- **Model comparison:** Logistic Regression, KNN, Decision Tree, Random Forest, Gradient Boosting, and XGBoost. XGBoost won on validation ROC-AUC.
- **Calibration:** sigmoid calibration on validation, restoring a mean probability close to the real 15% booking rate.
- **Operating threshold:** maximum F1 subject to recall ≥ 0.60. The selected threshold is **0.16**.
- **Explainability:** gain importance, permutation importance with `scoring="roc_auc"`, and local XGBoost SHAP contributions.

## Data Dictionary

| Feature | Description | Used by model |
|---|---|---|
| `num_passengers` | Number of passengers travelling | Yes |
| `sales_channel` | Internet or Mobile | Yes |
| `trip_type` | Round trip, one way, or circle trip | Yes |
| `purchase_lead` | Days between booking and travel | Yes |
| `length_of_stay` | Days spent at the destination | Yes |
| `route` | Origin-to-destination route code | Yes |
| `booking_origin` | Country where the booking was made | Yes |
| `wants_extra_baggage` | Extra baggage preference | Yes |
| `wants_preferred_seat` | Preferred seat preference | Yes |
| `wants_in_flight_meals` | In-flight meals preference | Yes |
| `flight_duration` | Total flight duration in hours | Yes |
| `flight_hour` | Hour of flight departure | No |
| `flight_day` | Day of week of flight departure | No |
| `booking_complete` | Target: completed booking | Target |

`origin_airport` and `destination_airport` are EDA-only derived columns.

## How to Use

1. **Predict:** open the Predict tab, load an example or enter booking details, and submit. The result shows the calibrated probability, predicted outcome, lift, threshold, and top local drivers.
2. **Batch:** open the Batch tab, upload a CSV with the 11 required fields, or load the example. Review the table and download results.
3. **Insights:** inspect test metrics, the confusion matrix, threshold trade-offs, feature importance, dataset distributions, and targeting lift.
4. **About:** read the model card, data dictionary, and limitations.

## Limitations and Next Steps

- The dataset has limited signal; the honest test ROC-AUC is about **0.76**, not the stale 0.95 claim.
- Calibration and the operating threshold were selected on validation; the test set is the only fully held-out estimate.
- The model is trained on historical observational data. It supports prioritisation, not causal claims about individual features.
- Scores should not be used for pricing, eligibility, or other high-stakes decisions without human review and a fairness assessment.
- Retrain when booking rate, route mix, pricing, or seasonality shifts.
- A stronger next iteration would put SMOTE inside the cross-validation folds, add campaign holdout data, and monitor calibration drift in production.

## Technical Stack

- Python 3.14+
- pandas, numpy
- scikit-learn, XGBoost, imbalanced-learn, category-encoders
- Streamlit, Altair
- matplotlib, seaborn (notebook only)
- pytest

## Author

**Muhammad Cikal Merdeka** | Data Analyst / Data Scientist

- [GitHub](https://github.com/mcikalmerdeka)
- [LinkedIn](https://www.linkedin.com/in/mcikalmerdeka)
- [Email](mailto:mcikalmerdeka@gmail.com)
