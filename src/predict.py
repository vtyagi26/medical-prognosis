# src/predict.py
import joblib
import pandas as pd
import numpy as np

def _align_columns(X_transformed, preprocessor_columns, X_new_df):
    """
    If preprocessor returns a numpy array without feature names, we can't re-create column names reliably.
    Therefore we prefer to save the fitted preprocessor and use it directly.
    This function is kept as fallback if you store feature names separately.
    """
    # fallback/no-op: return the matrix as-is
    return X_transformed

def predict_new(model_path, preprocessor_path, new_data):
    """
    model_path: path to joblib model
    preprocessor_path: path to joblib preprocessor (fitted ColumnTransformer / Pipeline)
    new_data: pandas DataFrame or list/dict convertible to DataFrame with same raw feature names used in training

    Returns predicted labels and predicted probabilities (if available).
    """
    # Load model + preprocessor
    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)

    # Convert new_data into a dataframe
    if isinstance(new_data, dict):
        X_new_df = pd.DataFrame([new_data])
    elif isinstance(new_data, list):
        X_new_df = pd.DataFrame(new_data)
    elif isinstance(new_data, pd.DataFrame):
        X_new_df = new_data.copy()
    else:
        raise ValueError("new_data must be dict, list of dicts, or pandas.DataFrame")

    # Ensure columns expected by preprocessor exist in new data (fill missing with NaN)
    try:
        expected_cols = preprocessor.feature_names_in_
        for c in expected_cols:
            if c not in X_new_df.columns:
                X_new_df[c] = np.nan
    except Exception:
        # If preprocessor does not expose feature_names_in_, skip strict checking
        pass

    # Transform
    X_new = preprocessor.transform(X_new_df)

    # Predict
    preds = model.predict(X_new)
    probs = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_new)[:, 1]

    # Return DataFrame w/ results
    results = X_new_df.copy()
    results["pred"] = preds
    if probs is not None:
        results["prob"] = probs

    return results
