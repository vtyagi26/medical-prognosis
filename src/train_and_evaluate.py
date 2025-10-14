# src/train_and_evaluate.py
from src.data_preprocessing import load_data, preprocess_data
from src.model_training import train_random_forest, train_xgboost, train_logistic, save_model, save_preprocessor
from src.model_eval import evaluate_model, plot_roc_pr, plot_confusion_matrix, plot_calibration, plot_feature_importance, plot_shap_summary
from src.feature_eng import add_features
import os

DATA_PATH = "data/medical_data.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# 1) Load + feature engineering
df = load_data(DATA_PATH)
df, new_feats = add_features(df)  # returns df and new feature names (if any)

# 2) Preprocess
X, y, preprocessor, feature_names = preprocess_data(df, target_col="treatment_response")

# 3) Train-test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4) Train models
rf = train_random_forest(X_train, y_train)
xgb = train_xgboost(X_train, y_train)
lr = train_logistic(X_train, y_train)

# 5) Evaluate
print("Random Forest")
evaluate_model(rf, X_test, y_test)
plot_roc_pr(rf, X_test, y_test)
plot_confusion_matrix(rf, X_test, y_test, labels=[0,1])
plot_calibration(rf, X_test, y_test)
try:
    # if you have feature_names from preprocessing pipeline
    if feature_names is not None:
        plot_feature_importance(rf, feature_names)
except Exception as e:
    print("Feature importance plot skipped:", e)

print("\nXGBoost")
evaluate_model(xgb, X_test, y_test)
plot_roc_pr(xgb, X_test, y_test)
plot_shap_summary(xgb, X_test, feature_names)

print("\nLogistic Regression")
evaluate_model(lr, X_test, y_test)
plot_roc_pr(lr, X_test, y_test)

# 6) Save models + preprocessor
save_model(rf, os.path.join(MODEL_DIR, "rf_model.joblib"))
save_model(xgb, os.path.join(MODEL_DIR, "xgb_model.joblib"))
save_model(lr, os.path.join(MODEL_DIR, "lr_model.joblib"))
save_preprocessor(preprocessor, os.path.join(MODEL_DIR, "preprocessor.joblib"))

print("Saved models and preprocessor to:", MODEL_DIR)
