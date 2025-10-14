# src/model_eval.py
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, roc_curve, precision_recall_curve, average_precision_score, confusion_matrix, brier_score_loss
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import shap
from sklearn.inspection import permutation_importance

sns.set(style="whitegrid", rc={"figure.figsize": (8, 6)})

def evaluate_model(model, X, y, show_report=True):
    y_pred = model.predict(X)
    acc = accuracy_score(y, y_pred)
    metrics = {"accuracy": acc}

    probs = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[:, 1]
        try:
            auc = roc_auc_score(y, probs)
            metrics["roc_auc"] = auc
        except Exception:
            metrics["roc_auc"] = None
    else:
        metrics["roc_auc"] = None

    if show_report:
        print("Accuracy:", acc)
        if metrics["roc_auc"] is not None:
            print("AUC:", metrics["roc_auc"])
        print("\nClassification Report:\n", classification_report(y, y_pred))

    return metrics

def plot_roc_pr(model, X, y, ax_roc=None, ax_pr=None):
    if not hasattr(model, "predict_proba"):
        raise ValueError("Model must support predict_proba for ROC/PR curves")

    probs = model.predict_proba(X)[:, 1]
    fpr, tpr, _ = roc_curve(y, probs)
    precision, recall, _ = precision_recall_curve(y, probs)
    avg_prec = average_precision_score(y, probs)

    if ax_roc is None:
        plt.figure(figsize=(6,5))
        plt.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y, probs):.3f}")
        plt.plot([0,1],[0,1],"--", linewidth=0.8)
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend()
        plt.show()
    else:
        ax_roc.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y, probs):.3f}")
        ax_roc.plot([0,1],[0,1],"--", linewidth=0.8)
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.legend()

    if ax_pr is None:
        plt.figure(figsize=(6,5))
        plt.plot(recall, precision, label=f"AP = {avg_prec:.3f}")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve")
        plt.legend()
        plt.show()
    else:
        ax_pr.plot(recall, precision, label=f"AP = {avg_prec:.3f}")
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.legend()

def plot_confusion_matrix(model, X, y, labels=None):
    y_pred = model.predict(X)
    cm = confusion_matrix(y, y_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.show()

def plot_calibration(model, X, y, n_bins=10):
    if not hasattr(model, "predict_proba"):
        raise ValueError("Model must support predict_proba for calibration plot")
    probs = model.predict_proba(X)[:, 1]
    fraction_of_positives, mean_predicted_value = calibration_curve(y, probs, n_bins=n_bins)
    plt.figure(figsize=(6,5))
    plt.plot(mean_predicted_value, fraction_of_positives, "s-", label="Model")
    plt.plot([0,1],[0,1], "--", label="Perfectly calibrated")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Fraction of positives")
    plt.title("Calibration Curve")
    plt.legend()
    plt.show()

def plot_feature_importance(model, feature_names, top_n=20):
    """
    Works for tree-based (feature_importances_) and linear models (coef_)
    feature_names should be list-like
    """
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        title = "Feature importances (model.feature_importances_)"
    elif hasattr(model, "coef_"):
        coefs = model.coef_.ravel() if model.coef_.ndim > 1 else model.coef_
        importances = np.abs(coefs)
        title = "Feature importances (absolute coefficients)"
    else:
        raise ValueError("Model has no feature_importances_ or coef_")

    idx = np.argsort(importances)[-top_n:]
    plt.figure(figsize=(8, max(4, 0.25 * len(idx))))
    plt.barh([feature_names[i] for i in idx], importances[idx])
    plt.title(title)
    plt.show()

def plot_permutation_importance(model, X, y, feature_names, n_repeats=10, random_state=42, top_n=20):
    r = permutation_importance(model, X, y, n_repeats=n_repeats, random_state=random_state, n_jobs=1)
    idx = np.argsort(r.importances_mean)[-top_n:]
    plt.figure(figsize=(8, max(4, 0.25 * len(idx))))
    plt.boxplot(r.importances[idx].T, vert=False, labels=[feature_names[i] for i in idx])
    plt.title("Permutation Importances (distribution over repeats)")
    plt.xlabel("Decrease in score (higher => more important)")
    plt.show()

def plot_shap_summary(model, X, feature_names=None, max_display=20):
    """
    Supports tree models and linear (via KernelExplainer fallback if necessary).
    """
    try:
        # Prefer TreeExplainer for tree-based methods
        explainer = shap.Explainer(model, X)
        shap_values = explainer(X)
        shap.summary_plot(shap_values, X, feature_names=feature_names, max_display=max_display)
    except Exception as e:
        # fallback to KernelExplainer - can be slow for large X
        print("Falling back to KernelExplainer for SHAP (this may be slow):", e)
        explainer = shap.KernelExplainer(model.predict_proba, shap.sample(X, 100))
        shap_values = explainer.shap_values(X, nsamples=100)
        shap.summary_plot(shap_values, X, feature_names=feature_names, max_display=max_display)
