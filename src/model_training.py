# src/model_training.py
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import joblib

def train_logistic(X, y, **kwargs):
    params = {"max_iter": 1000}
    params.update(kwargs)
    model = LogisticRegression(**params)
    model.fit(X, y)
    return model

def train_random_forest(X, y, **kwargs):
    params = {"n_estimators": 200, "random_state": 42}
    params.update(kwargs)
    model = RandomForestClassifier(**params)
    model.fit(X, y)
    return model

def train_xgboost(X, y, **kwargs):
    params = {"n_estimators": 200, "use_label_encoder": False, "eval_metric": "logloss", "random_state": 42}
    params.update(kwargs)
    model = xgb.XGBClassifier(**params)
    model.fit(X, y)
    return model

def save_model(model, path):
    joblib.dump(model, path)

def load_model(path):
    return joblib.load(path)

def save_preprocessor(preprocessor, path):
    joblib.dump(preprocessor, path)

def load_preprocessor(path):
    return joblib.load(path)
