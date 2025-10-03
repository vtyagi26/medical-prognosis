from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import matplotlib.pyplot as plt
import shap

def evaluate_model(model, X, y):
    y_pred = model.predict(X)
    acc = accuracy_score(y, y_pred)
    try:
        auc = roc_auc_score(y, model.predict_proba(X)[:,1])
    except:
        auc = None
    print("Accuracy:", acc)
    if auc:
        print("AUC:", auc)
    print("\nClassification Report:\n", classification_report(y, y_pred))

def plot_shap(model, X, feature_names):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    shap.summary_plot(shap_values, X, feature_names=feature_names)
