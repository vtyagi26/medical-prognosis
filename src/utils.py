# src/utils.py
import joblib
import matplotlib.pyplot as plt
import numpy as np

def save_model(model, path):
    joblib.dump(model, path)

def load_model(path):
    return joblib.load(path)

def save_preprocessor(preprocessor, path):
    joblib.dump(preprocessor, path)

def load_preprocessor(path):
    return joblib.load(path)

def plot_feature_importance(model, feature_names, top_n=20):
    """
    Generic feature importance visualizer (works for trees and linear models)
    """
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        coefs = model.coef_.ravel() if model.coef_.ndim > 1 else model.coef_
        importances = np.abs(coefs)
    else:
        raise ValueError("Model does not expose feature_importances_ or coef_")

    # get top features
    idx = np.argsort(importances)[-top_n:]
    plt.figure(figsize=(8, max(4, 0.25*len(idx))))
    plt.barh([feature_names[i] for i in idx], importances[idx])
    plt.title("Top Feature Importances")
    plt.show()
