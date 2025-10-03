import joblib

def predict_new(model_path, preprocessor, new_data):
    # Preprocess new data
    X_new = preprocessor.transform(new_data)
    model = joblib.load(model_path)
    preds = model.predict(X_new)
    return preds
