 <div align="center">

# Predicting Customer Purchase Behavior

**Supervised Machine Learning · Customer Analytics · Classification · Predictive Modeling**

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine_Learning-orange?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data_Analysis-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Scientific_Computing-013243?logo=numpy&logoColor=white)
![Status](https://img.shields.io/badge/Status-Active_Development-blue)

*An end-to-end machine learning project for analyzing customer purchasing patterns and predicting purchase decisions using demographic, transactional, and behavioral data.*

</div>

---

## Project Overview

Customer purchase prediction is an important application of machine learning in retail analytics and business intelligence. Understanding the factors that influence customer purchasing decisions enables businesses to identify potential buyers, improve marketing effectiveness, and develop targeted customer engagement strategies.

This project develops a supervised machine learning framework to predict customer purchase behavior using demographic information, purchasing history, product preferences, and website engagement attributes.

The workflow includes exploratory data analysis, data preprocessing, feature engineering, model development, comparative evaluation, and predictive inference.

The project also provides a reproducible training and prediction pipeline to make model experimentation and evaluation easier.

## Business Objectives

- Analyze customer demographics and purchasing behavior.
- Identify patterns associated with customer purchase decisions.
- Perform exploratory data analysis to understand feature distributions and relationships.
- Engineer and preprocess relevant customer attributes.
- Develop and compare multiple supervised classification algorithms.
- Evaluate predictive performance using standard classification metrics.
- Generate predictions to support data-driven marketing and customer engagement decisions.

## Dataset Description

The project uses the `customer_purchase_data.csv` dataset.

The accompanying notebook contains 1,500 records and 9 columns.

**Input Features**

| Feature | Description |
|---|---|
| Age | Customer age |
| Gender | Customer gender category |
| AnnualIncome | Annual customer income |
| NumberOfPurchases | Number of previous purchases |
| ProductCategory | Product category preference |
| TimeSpentOnWebsite | Time spent on the website |
| LoyaltyProgram | Customer loyalty program indicator |
| DiscountsAvailed | Number of discounts availed |

**Target Variable**

| Feature | Description |
|---|---|
| PurchaseStatus | Indicates whether the customer made a purchase (binary classification target) |

## Exploratory Data Analysis

The exploratory analysis focuses on understanding customer characteristics and identifying relationships between customer attributes and purchasing decisions.

Key analysis areas include:

- Dataset structure, data types, and statistical summaries.
- Missing-value and duplicate-value analysis.
- Distribution of numerical and categorical variables.
- Customer demographic analysis.
- Purchase behavior across product categories.
- Correlation analysis between numerical attributes.
- Relationships between customer engagement and purchase outcomes.

## Methodology

### 1. Data Preprocessing

- Load and inspect the customer purchase dataset.
- Validate feature columns and target variables.
- Handle missing values and duplicate records where applicable.
- Prepare numerical and categorical features.
- Apply suitable encoding and scaling techniques.

### 2. Feature Engineering

- Identify relevant customer attributes.
- Transform categorical variables into machine-readable representations.
- Prepare numerical features for classification algorithms.
- Maintain consistent preprocessing between training and prediction.

### 3. Model Development

The project explores multiple supervised machine learning algorithms:

| Algorithm | Purpose |
|---|---|
| Logistic Regression | Baseline binary classification |
| Decision Tree | Rule-based classification |
| Random Forest | Ensemble-based classification |
| Gradient Boosting | Sequential ensemble learning |
| AdaBoost | Adaptive boosting |
| K-Nearest Neighbors | Distance-based classification |
| Support Vector Classifier | Margin-based classification |
| Stochastic Gradient Descent | Efficient linear classification |

### 4. Model Evaluation

Model performance is assessed using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC (where applicable)

The comparative evaluation helps identify suitable models based on predictive performance and classification behavior.

## Machine Learning Workflow

```mermaid
flowchart TD
    A[Customer Purchase Dataset] --> B[Data Inspection]
    B --> C[Exploratory Data Analysis]
    C --> D[Data Preprocessing]
    D --> E[Feature Engineering]
    E --> F[Train-Test Split]
    F --> G[Model Training]
    G --> H[Model Comparison]
    H --> I[Model Evaluation]
    I --> J[Selected Model]
    J --> K[Purchase Prediction]
```

## Repository Structure

```text
customer-purchase-behavior/
│
├── .github/
│   └── workflows/
│       └── tests.yml
│
├── data/
│   └── README.md
│
├── models/
│   └── .gitkeep
│
├── reports/
│   └── .gitkeep
│
├── src/
│   ├── __init__.py
│   ├── train.py
│   └── predict.py
│
├── tests/
│   └── test_pipeline.py
│
├── predict-customer-purchase-behavior.ipynb
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Evaluation | Scikit-learn Metrics |
| Development Environment | Jupyter Notebook |
| Testing | Pytest |
| Version Control | Git, GitHub |

## Installation and Execution

### Prerequisites

- Python 3.10 or later
- Git
- pip

### 1. Clone the Repository

```bash
git clone https://github.com/Rahul29999/predict-customer-purchase-behavior.git

cd predict-customer-purchase-behavior
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### 4. Prepare the Dataset

Download the original customer purchase dataset and place it inside:

```text
data/customer_purchase_data.csv
```

### 5. Train and Evaluate the Model

```bash
python -m src.train --data data/customer_purchase_data.csv --output-dir models --report-dir reports
```

### 6. Generate Predictions

```bash
python -m src.predict --model models/best_model.joblib --input data/new_customers.csv --output reports/predictions.csv
```

### 7. Run Automated Tests

```bash
pytest -q
```

### 8. Explore the Jupyter Notebook

```bash
jupyter notebook predict-customer-purchase-behavior.ipynb
```

## Model Artifacts and Reports

The training pipeline generates the following artifacts:

| Artifact | Description |
|---|---|
| `best_model.joblib` | Trained machine learning pipeline |
| `model_metadata.json` | Model configuration and metadata |
| `model_comparison.csv` | Comparative model evaluation |
| `classification_report.json` | Classification performance report |
| `confusion_matrix.csv` | Confusion matrix results |
| `run_summary.json` | Training execution summary |
| `predictions.csv` | Generated customer purchase predictions |

## Applications

- Customer purchase probability analysis.
- Targeted marketing campaign optimization.
- Customer engagement and retention strategies.
- Identification of potential purchasing customers.
- Retail business intelligence and decision support.
- Customer behavior analysis.

## Future Enhancements

- Hyperparameter optimization using GridSearchCV and RandomizedSearchCV.
- Advanced ensemble methods such as XGBoost and LightGBM.
- Explainable AI using SHAP and feature importance.
- Model deployment through FastAPI or Flask.
- Interactive customer analytics dashboard using Streamlit.
- Model monitoring and prediction performance tracking.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

## Author

**Rahul Kumar Sharma**

Bachelor of Technology – Mining Engineering  
IIT (ISM) Dhanbad

- GitHub: [Rahul29999](https://github.com/Rahul29999)
- LinkedIn: [Rahul Kumar Sharma](https://linkedin.com/in/rahul-kumar-sharma-aa0b57233)
- Email: [20je0749@iitism.ac.in](mailto:20je0749@iitism.ac.in)

---

<div align="center">

**Predictive Analytics · Machine Learning · Customer Intelligence**

</div>
