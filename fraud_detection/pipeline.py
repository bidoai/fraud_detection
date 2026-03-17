"""End-to-end fraud detection pipeline."""
from __future__ import annotations

import pandas as pd
import numpy as np

from .data import load_data, baseline_accuracy, plot_class_distribution
from .preprocessing import scale_features, undersample, split_data
from .stacking import build_meta_features
from .aggregators import (
    logreg_aggregator,
    build_nn,
    train_nn,
    plot_training_history,
    nn_predict,
    nn_predict_proba,
)
from .evaluation import evaluate_split, plot_roc, plot_confusion_matrix, plot_meta_feature_heatmap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score


def run(
    data_path: str,
    use_kfold: bool = True,
    n_fold: int = 10,
    undersample_multiplier: int = 9,
    nn_epochs: int = 100,
    plot: bool = True,
) -> dict:
    """Run the complete fraud detection pipeline end-to-end.

    Stages
    ------
    1. Load and explore data
    2. Scale features (RobustScaler on Amount and Time)
    3. Undersample to balance classes
    4. Train/test split
    5. Baseline logistic regression
    6. Level-1 stacking meta-features
    7. Level-2 aggregation: Logistic Regression
    8. Level-2 aggregation: Neural Network (meta-features only)
    9. Level-2 aggregation: Neural Network (meta + original features)

    Parameters
    ----------
    data_path : str
        Path to creditcard.csv.
    use_kfold : bool
        Whether to use K-fold cross-validation for meta-feature generation.
    n_fold : int
        Number of folds.
    undersample_multiplier : int
        Ratio of non-fraud to fraud rows in the balanced dataset.
    nn_epochs : int
        Training epochs for neural network aggregators.
    plot : bool
        Whether to show plots.

    Returns
    -------
    dict
        Results keyed by model stage.
    """
    results = {}

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    print("=" * 60)
    print("  STAGE 1: Loading Data")
    print("=" * 60)
    df = load_data(data_path)
    bla = baseline_accuracy(df)
    print(f"  Loaded {len(df):,} transactions")
    print(f"  Fraud cases: {df['Class'].sum():,} ({df['Class'].mean() * 100:.2f}%)")
    print(f"  Baseline accuracy (predict all non-fraud): {bla * 100:.4f}%")
    if plot:
        plot_class_distribution(df, "Raw Data: Fraud vs Non-Fraud")

    # ------------------------------------------------------------------
    # 2. Preprocessing
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  STAGE 2: Feature Engineering & Balancing")
    print("=" * 60)
    df = scale_features(df)
    balanced = undersample(df, multiplier=undersample_multiplier)
    print(f"  Balanced dataset: {len(balanced):,} rows "
          f"(fraud={balanced['Class'].sum()}, non-fraud={(balanced['Class']==0).sum()})")
    if plot:
        plot_class_distribution(balanced, "Balanced Data: Fraud vs Non-Fraud")

    # ------------------------------------------------------------------
    # 3. Train/test split
    # ------------------------------------------------------------------
    x_train, x_test, y_train, y_test = split_data(balanced)
    print(f"  Train: {len(x_train):,}  |  Test: {len(x_test):,}")

    # ------------------------------------------------------------------
    # 4. Baseline: Logistic Regression
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  STAGE 3: Baseline Logistic Regression")
    print("=" * 60)
    baseline = LogisticRegression()
    baseline.fit(x_train, y_train)

    bl_train_pred = baseline.predict(x_train)
    bl_test_pred = baseline.predict(x_test)
    bl_train_prob = baseline.predict_proba(x_train)[:, 1]
    bl_test_prob = baseline.predict_proba(x_test)[:, 1]

    results["baseline"] = evaluate_split(
        y_train, y_test,
        bl_train_pred, bl_test_pred,
        bl_train_prob, bl_test_prob,
        label="Baseline Logistic Regression",
    )
    if plot:
        plot_roc(y_test, bl_test_prob, "Baseline ROC Curve")
        plot_confusion_matrix(y_test, bl_test_pred, "Baseline Confusion Matrix")

    # ------------------------------------------------------------------
    # 5. Level-1: Stacking meta-features
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print(f"  STAGE 4: Level-1 Meta-Feature Generation ({'KFold' if use_kfold else 'No KFold'})")
    print("=" * 60)
    meta_train, meta_test, timings = build_meta_features(
        x_train, y_train, x_test,
        use_kfold=use_kfold,
        n_fold=n_fold,
    )
    print(f"  Total time: {sum(timings.values()):.1f}s")
    if plot:
        plot_meta_feature_heatmap(meta_train)

    # ------------------------------------------------------------------
    # 6. Level-2: Logistic Regression aggregator
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  STAGE 5: Level-2 — Logistic Regression Aggregator")
    print("=" * 60)
    lr_agg = logreg_aggregator(meta_train, y_train)

    lr_train_pred = lr_agg.predict(meta_train)
    lr_test_pred = lr_agg.predict(meta_test)
    lr_train_prob = lr_agg.predict_proba(meta_train)[:, 1]
    lr_test_prob = lr_agg.predict_proba(meta_test)[:, 1]

    results["logreg_aggregator"] = evaluate_split(
        y_train, y_test,
        lr_train_pred, lr_test_pred,
        lr_train_prob, lr_test_prob,
        label="Stacked Logistic Regression Aggregator",
    )
    if plot:
        plot_roc(y_test, lr_test_prob, "Stacked LR ROC Curve")
        plot_confusion_matrix(y_test, lr_test_pred, "Stacked LR Confusion Matrix")

    # ------------------------------------------------------------------
    # 7. Level-2: Neural Network (meta-features only)
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  STAGE 6: Level-2 — Neural Network (meta-features only)")
    print("=" * 60)
    nn_meta = build_nn(n_input_features=meta_train.shape[1])
    hist_meta = train_nn(nn_meta, meta_train, y_train, epochs=nn_epochs, validation_split=0.2)

    nn_meta_train_pred = nn_predict(nn_meta, meta_train)
    nn_meta_test_pred = nn_predict(nn_meta, meta_test)
    nn_meta_test_prob = nn_predict_proba(nn_meta, meta_test)

    results["nn_meta"] = evaluate_split(
        y_train, y_test,
        nn_meta_train_pred, nn_meta_test_pred,
        label="Neural Network (meta-features only)",
    )
    if plot:
        plot_training_history(hist_meta)
        plot_roc(y_test, nn_meta_test_prob, "NN (meta-only) ROC Curve")
        plot_confusion_matrix(y_test, nn_meta_test_pred, "NN (meta-only) Confusion Matrix")

    # ------------------------------------------------------------------
    # 8. Level-2: Neural Network (meta + original features)
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  STAGE 7: Level-2 — Neural Network (meta + original features)")
    print("=" * 60)
    meta_train_full, meta_test_full, _ = build_meta_features(
        x_train, y_train, x_test,
        use_kfold=use_kfold,
        n_fold=n_fold,
        include_original_features=True,
    )

    nn_full = build_nn(n_input_features=meta_train_full.shape[1])
    hist_full = train_nn(nn_full, meta_train_full, y_train, epochs=nn_epochs, validation_split=0.3)

    nn_full_train_pred = nn_predict(nn_full, meta_train_full)
    nn_full_test_pred = nn_predict(nn_full, meta_test_full)
    nn_full_test_prob = nn_predict_proba(nn_full, meta_test_full)

    results["nn_full"] = evaluate_split(
        y_train, y_test,
        nn_full_train_pred, nn_full_test_pred,
        label="Neural Network (meta + original features)",
    )
    if plot:
        plot_training_history(hist_full)
        plot_roc(y_test, nn_full_test_prob, "NN (full features) ROC Curve")
        plot_confusion_matrix(y_test, nn_full_test_pred, "NN (full features) Confusion Matrix")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  FINAL SUMMARY — Test Recall (key metric)")
    print("=" * 60)
    for stage, res in results.items():
        rec = res["test"]["recall"] if "test" in res else "n/a"
        print(f"  {stage:<30} Recall: {rec:.2f}%")

    return results
