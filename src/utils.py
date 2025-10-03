import joblib
import matplotlib.pyplot as plt

def save_model(model, path):
    joblib.dump(model, path)
    
def load_model(path):
    return joblib.load(path)

def plot_feature_importance(model, feature_names):
    importances = model.feature_importances_
    plt.figure(figsize=(10,6))
    plt.barh(feature_names, importances)
    plt.title("Feature Importance")
    plt.show()
