# 🧠 Treatment Response Prediction using Machine Learning

A complete end-to-end **Machine Learning pipeline** built with Python and Scikit-learn for predicting **patient treatment response** based on synthetic medical data.  
The project demonstrates **data preprocessing, model training, evaluation, explainability (SHAP), and deployment-ready pipeline saving** — all in a reproducible Jupyter notebook workflow.

---

## 🚀 Features

✅ Synthetic data generation (reproducible)  
✅ Feature engineering (numeric + categorical)  
✅ Modular preprocessing pipelines  
✅ Training multiple ML models (XGBoost, Random Forest, Logistic Regression)  
✅ Model evaluation with ROC, PR, confusion, and calibration plots  
✅ Feature importance & permutation importance  
✅ SHAP-based explainability (interpret model behavior)  
✅ Saved pipelines for future inference (`.joblib` files)  
✅ Predict-new helper function for easy deployment

---

## 📁 Project Structure

├── artifacts/
│ ├── models/
│ │ ├── xgb_pipeline.joblib
│ │ ├── rf_pipeline.joblib
│ │ └── lr_pipeline.joblib
│ └── plots/
│ ├── xgb_roc.png
│ ├── rf_feature_importance.png
│ ├── ...
├── Treatment_Response_Prediction.ipynb # main notebook (with all cells)
├── README.md # this file
└── requirements.txt # dependencies

---

## 🧩 Workflow Overview

### 1️⃣ Data Generation
Synthetic dataset is generated with demographic and medical features such as:
- `age`, `gender`, `blood_pressure`, `cholesterol`
- `symptom_score`, `treatment_type`, `recovery_days`

The binary target variable **`treatment_response`** is derived based on recovery time and symptom severity.

---

### 2️⃣ Feature Engineering
- Derived categorical variables like `age_group` and `symptom_cat`
- Combined numeric and categorical columns for pipeline processing

---

### 3️⃣ Preprocessing Pipelines
- **Numeric pipeline:** `SimpleImputer(strategy="mean")` → `StandardScaler()`  
- **Categorical pipeline:** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder()`

All combined using `ColumnTransformer`.

---

### 4️⃣ Models Trained
| Model | Library | Key Notes |
|--------|----------|-----------|
| XGBoost | `xgboost.XGBClassifier` | Handles non-linearities & feature interactions well |
| Random Forest | `sklearn.ensemble.RandomForestClassifier` | Ensemble of decision trees |
| Logistic Regression | `sklearn.linear_model.LogisticRegression` | Simple, interpretable baseline |

Each wrapped in a pipeline for consistent preprocessing and inference.

---

### 5️⃣ Evaluation
Each model is evaluated using:
- Accuracy, ROC AUC, and Classification Report
- **Visuals:**  
  - ROC Curves  
  - Precision-Recall Curves  
  - Confusion Matrices  
  - Calibration Curves

All plots are automatically saved to `artifacts/plots/`.

---

### 6️⃣ Model Explainability
- **Feature Importance:** Bar charts for tree-based models  
- **Permutation Importance:** Random Forest example  
- **SHAP Values:**  
  - Global interpretability (`summary_plot`)  
  - Local dependence plot for top features  

---

### 7️⃣ Saving & Deployment
Trained pipelines are saved via `joblib`:
artifacts/models/xgb_pipeline.joblib
artifacts/models/rf_pipeline.joblib
artifacts/models/lr_pipeline.joblib

python
Copy code

Use the `predict_new()` helper to load a pipeline and predict on raw user input.

Example:

from joblib import load
from your_script import predict_new

sample = {
  "age": 45,
  "gender": "Male",
  "blood_pressure": 130,
  "cholesterol": 200,
  "symptom_score": 4,
  "treatment_type": "B",
  "recovery_days": 20,
  "age_group": "Adult",
  "symptom_cat": "Moderate"
}

result = predict_new("artifacts/models/xgb_pipeline.joblib", sample)
print(result)



📊 Outputs
All figures and metrics are auto-saved under artifacts/plots/, including:

ROC Curves (*_roc.png)

Precision-Recall Curves (*_pr.png)

Calibration Curves (*_calibration.png)

Confusion Matrices (*_confusion.png)

SHAP and feature importance visualizations

⚙️ Requirements
Create a requirements.txt file or install directly:

pip install numpy pandas scikit-learn xgboost shap seaborn matplotlib joblib

🧪 Run the Notebook


Clone this repository

Open the notebook in Jupyter:
jupyter notebook Treatment_Response_Prediction.ipynb
Run all cells sequentially

Check the artifacts/ folder for saved models and plots

📚 References
Scikit-learn Documentation

XGBoost Docs

SHAP Library

Matplotlib Gallery

💡 Author
Vaibhav Tyagi
