"""Model evaluation: metrics, ROC curves, confusion matrices."""
from __future__ import annotations

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)


def evaluate(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    label: str = "Model",
) -> dict:
    """Compute and print classification metrics.

    Parameters
    ----------
    y_true : true labels
    y_pred : predicted labels (0/1)
    y_prob : predicted probabilities for the positive class (optional)
    label  : name to display in the report header

    Returns
    -------
    dict with keys: accuracy, auc, precision, recall
    """
    acc = accuracy_score(y_true, y_pred) * 100
    precision = precision_score(y_true, y_pred) * 100
    recall = recall_score(y_true, y_pred) * 100
    auc = roc_auc_score(y_true, y_prob) * 100 if y_prob is not None else None

    print(f"\n{'=' * 40}")
    print(f"  {label}")
    print(f"{'=' * 40}")
    print(f"  Accuracy:  {acc:.4f} %")
    if auc is not None:
        print(f"  AUC-ROC:   {auc:.4f} %")
    print(f"  Precision: {precision:.4f} %")
    print(f"  Recall:    {recall:.4f} %")
    print(f"{'=' * 40}\n")

    return {"accuracy": acc, "auc": auc, "precision": precision, "recall": recall}


def evaluate_split(
    y_train: pd.Series,
    y_test: pd.Series,
    train_pred: np.ndarray,
    test_pred: np.ndarray,
    train_prob: np.ndarray | None = None,
    test_prob: np.ndarray | None = None,
    label: str = "Model",
) -> dict:
    """Evaluate on both train and test splits and print a combined report."""
    train_acc = accuracy_score(y_train, train_pred) * 100
    test_acc = accuracy_score(y_test, test_pred) * 100
    train_prec = precision_score(y_train, train_pred) * 100
    test_prec = precision_score(y_test, test_pred) * 100
    train_rec = recall_score(y_train, train_pred) * 100
    test_rec = recall_score(y_test, test_pred) * 100
    train_auc = roc_auc_score(y_train, train_prob) * 100 if train_prob is not None else None
    test_auc = roc_auc_score(y_test, test_prob) * 100 if test_prob is not None else None

    print(f"\n{'=' * 50}")
    print(f"  {label}")
    print(f"{'=' * 50}")
    print(f"  {'Metric':<15} {'Train':>10} {'Test':>10}")
    print(f"  {'-' * 35}")
    print(f"  {'Accuracy':<15} {train_acc:>9.4f}% {test_acc:>9.4f}%")
    if train_auc is not None:
        print(f"  {'AUC-ROC':<15} {train_auc:>9.4f}% {test_auc:>9.4f}%")
    print(f"  {'Precision':<15} {train_prec:>9.4f}% {test_prec:>9.4f}%")
    print(f"  {'Recall':<15} {train_rec:>9.4f}% {test_rec:>9.4f}%")
    print(f"{'=' * 50}\n")

    return {
        "train": {"accuracy": train_acc, "auc": train_auc, "precision": train_prec, "recall": train_rec},
        "test":  {"accuracy": test_acc,  "auc": test_auc,  "precision": test_prec,  "recall": test_rec},
    }


def plot_roc(y_true: pd.Series | np.ndarray, y_prob: np.ndarray, title: str = "ROC Curve") -> None:
    """Plot the ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_prob, drop_intermediate=True)
    auc = roc_auc_score(y_true, y_prob)

    f, ax = plt.subplots(figsize=(9, 6))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.title(title)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    title: str = "Confusion Matrix",
) -> None:
    """Heatmap confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    f, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Non-Fraud", "Fraud"],
                yticklabels=["Non-Fraud", "Fraud"])
    plt.title(title)
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.show()


def plot_meta_feature_heatmap(meta_train: pd.DataFrame) -> None:
    """Heatmap of Level-1 meta-features to visualise prediction diversity."""
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(meta_train.values, cmap="YlGnBu", ax=ax)
    plt.title("Level-1 Meta-Feature Predictions (each column = one base model)")
    plt.tight_layout()
    plt.show()
