# --------------------------
# Paths
# --------------------------
DATA_PATH = "data/medical_data.csv"
MODEL_DIR = "models/"
LOG_FILE = "logs/training.log"

# --------------------------
# Model Hyperparameters
# --------------------------
RANDOM_STATE = 42

LOGISTIC_PARAMS = {
    "max_iter": 1000,
    "random_state": RANDOM_STATE
}

RANDOM_FOREST_PARAMS = {
    "n_estimators": 200,
    "max_depth": None,
    "random_state": RANDOM_STATE
}

XGBOOST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.1,
    "use_label_encoder": False,
    "eval_metric": "logloss",
    "random_state": RANDOM_STATE
}

# --------------------------
# Feature Engineering
# --------------------------
AGE_BINS = [0, 30, 50, 70, 100]
AGE_LABELS = ['Young', 'Adult', 'Middle-aged', 'Senior']

SYMPTOM_SEVERITY_BINS = [0, 3, 6, 10]
SYMPTOM_LABELS = ['Mild', 'Moderate', 'Severe']

# --------------------------
# Training Config
# --------------------------
TEST_SIZE = 0.2
SCORING_METRIC = "roc_auc"
