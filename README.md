# Predicting Customer Purchase Behavior

**Supervised classification · Customer analytics · Reproducible ML · Model evaluation**

A reproducible machine-learning project that predicts the `PurchaseStatus` label from customer demographic, purchase-history, product-category, and website-engagement attributes.

> **Scope and evidence:** The accompanying notebook contains 1,500 rows and 9 columns, with `PurchaseStatus` as the target. It reports model `.score()` values on the training split for several classifiers. Those values are **training accuracy, not held-out test performance**. This repository adds a separate evaluation pipeline that produces test-set metrics when the source CSV is supplied. No test metrics are claimed until that pipeline has been run.

## Project overview

The original analysis explores the dataset, visualizes feature distributions and relationships, creates a 70/30 train/test split, and fits several classification algorithms. The reproducible pipeline in `src/` makes preprocessing part of the fitted model, compares candidate classifiers on a stratified holdout set, saves the selected model, and exports evaluation artifacts.

### Dataset

The notebook loads the Kaggle file:

`customer_purchase_data.csv`

The dataset is not embedded in this repository. Download it from the original dataset source and place it at `data/customer_purchase_data.csv`.

The notebook shows these 8 input features and one target:

| Column | Meaning in notebook | Treatment |
|---|---|---|
| `Age` | Customer age | Numeric |
| `Gender` | Encoded gender category | Categorical |
| `AnnualIncome` | Annual income | Numeric |
| `NumberOfPurchases` | Number of purchases | Numeric |
| `ProductCategory` | Encoded product category | Categorical |
| `TimeSpentOnWebsite` | Website time | Numeric |
| `LoyaltyProgram` | Loyalty-program indicator | Categorical |
| `DiscountsAvailed` | Discounts availed | Numeric |
| `PurchaseStatus` | Purchase outcome | Target |

The notebook preview reports 1,500 records and 9 columns, with no missing values in its displayed `info()` output. Re-check these properties after obtaining the dataset; the pipeline validates required columns and handles missing feature values through preprocessing.

## Repository structure

```text
customer-purchase-behavior/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md
├── models/
│   └── .gitkeep
├── reports/
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── train.py
│   └── predict.py
├── tests/
│   └── test_pipeline.py
└── .github/
    └── workflows/
        └── tests.yml
```

Keep the original notebook in the repository if you want to preserve the exploratory work; this package does not overwrite it.

## Methodology

1. Validate the expected columns and target.
2. Split the data with stratification and a fixed random seed.
3. Fit numeric imputation/scaling and categorical imputation/one-hot encoding **inside each model pipeline**, using training data only.
4. Compare Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, AdaBoost, K-Nearest Neighbors, SGD, and RBF-SVC.
5. Rank models by held-out test F1 (weighted by class support); also report accuracy, precision, recall, macro/weighted F1, and ROC-AUC when available.
6. Save the selected preprocessing + classifier pipeline and machine-readable evaluation reports.

The default holdout is 25%. Use the same test set for model comparison; for rigorous model selection, add cross-validation on the training partition and keep a final untouched test set.

## Quick start

Python 3.10–3.12 is recommended.

### 1. Create an environment and install dependencies

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Add the dataset

Place the downloaded file here:

```text
data/customer_purchase_data.csv
```

### 3. Train and evaluate

```bash
python -m src.train --data data/customer_purchase_data.csv --output-dir models --report-dir reports
```

Optional arguments:

```bash
python -m src.train --help
```

### 4. Predict from a new CSV

The input CSV must contain the eight feature columns listed above (it must not contain `PurchaseStatus`).

```bash
python -m src.predict --model models/best_model.joblib --input data/new_customers.csv --output reports/predictions.csv
```

The prediction output contains `predicted_PurchaseStatus` and, where supported, one probability column per class.

### 5. Run tests

```bash
pytest -q
```

Tests use synthetic data and do not require the Kaggle dataset.

## Outputs

After training, the pipeline writes:

- `models/best_model.joblib` — fitted preprocessing and classifier.
- `models/model_metadata.json` — selected model, feature list, target and split settings.
- `reports/model_comparison.csv` — holdout metrics for candidate models.
- `reports/classification_report.json` — per-class precision/recall/F1.
- `reports/confusion_matrix.csv` — holdout confusion matrix.
- `reports/run_summary.json` — run configuration and selected model.

These files are generated at runtime and are intentionally excluded from version control by default. Do not commit sensitive customer-level data or predictions.

## Results: what the original notebook actually reports

The notebook displays training-set `.score()` values after fitting each estimator. Its summary table lists:

| Model | Notebook score |
|---|---:|
| Decision Tree | 100.00% |
| Random Forest | 100.00% |
| Gradient Boosting | 95.71% |
| AdaBoost | 93.42% |
| Logistic Regression | 74.66% |
| K-Nearest Neighbors | 73.14% |
| SVC | 59.04% |
| SGD | 43.33% in summary table |

These are **not test-set metrics** and should not be used to claim generalization. The notebook's separate SGD cell shows 56.67%, which conflicts with the summary table's 43.33%. The notebook also imports CatBoost but does not fit it, and the XGBoost section is only a heading. The production-oriented pipeline therefore reports fresh, consistently computed holdout metrics instead of presenting the notebook scores as validated model performance.

## Important modelling considerations

- A random stratified split is suitable for a basic benchmark, but may not represent future deployment. If rows have a time dimension, use a time-aware split.
- Check for target leakage and confirm the business meaning and timing of each feature before deployment. For example, `NumberOfPurchases` may encode information that would not be available at the moment a purchase is being predicted.
- Accuracy alone can hide poor minority-class performance. Review per-class recall, confusion matrix, class balance and threshold behaviour.
- Model performance on the supplied dataset does not establish causal effects or guarantee future conversion.
- Add calibration, drift monitoring, data validation, privacy controls and an inference service before real production deployment.

## License

MIT License. See [LICENSE](LICENSE).

## Author

**Rahul Kumar Sharma**  
GitHub: [Rahul29999](https://github.com/Rahul29999)
