"""Stacking meta-feature generation (K-fold and non-K-fold variants)."""
from __future__ import annotations

import timeit

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .models import get_base_models, AGGREGATION_MODELS


def kfold_stack(
    model,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    n_fold: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate stacking meta-features using K-fold cross-validation.

    For each fold the model is trained on the in-fold data and predicts
    on the hold-out fold to build train meta-features. After all folds,
    the model is re-fitted on the full training set to generate test
    meta-features.

    This approach prevents data leakage and reduces overfitting in the
    Level-2 aggregator.

    Parameters
    ----------
    model : sklearn estimator
    x_train, y_train : training data
    x_test : test features
    n_fold : number of cross-validation folds

    Returns
    -------
    (test_pred, train_pred) as DataFrames, shape (n_test, 1) and (n_train, 1)
    """
    folds = KFold(n_splits=n_fold)
    test_pred = np.empty((x_test.shape[0], 1), float)
    train_pred = np.empty((0, 1), float)

    for train_idx, val_idx in folds.split(x_train, y_train.values):
        X_tr, X_val = x_train.iloc[train_idx], x_train.iloc[val_idx]
        y_tr = y_train.iloc[train_idx]
        model.fit(X=X_tr, y=y_tr)
        train_pred = np.append(train_pred, model.predict(X_val))

    # Final fit on full training set for test predictions
    model.fit(x_train, y_train)
    test_pred = model.predict(x_test).reshape(-1, 1)

    return pd.DataFrame(test_pred), pd.DataFrame(train_pred)


def non_kfold_stack(
    model,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate stacking meta-features without cross-validation (faster).

    Trains on the full training set and predicts directly. Faster than
    K-fold but risks overfitting in the train meta-features.

    Parameters
    ----------
    model : sklearn estimator
    x_train, y_train : training data
    x_test : test features

    Returns
    -------
    (test_pred, train_pred) as DataFrames
    """
    model.fit(X=x_train, y=y_train)
    test_pred = model.predict(x_test).reshape(-1, 1)
    train_pred = model.predict(x_train)
    return pd.DataFrame(test_pred), pd.DataFrame(train_pred)


def build_meta_features(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    use_kfold: bool = True,
    n_fold: int = 10,
    include_original_features: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Run all base models and assemble Level-1 meta-feature matrices.

    Parameters
    ----------
    x_train, y_train : training data
    x_test : test features
    use_kfold : bool
        If True, use K-fold stacking (slower, less overfit).
        If False, use non-K-fold (faster, higher variance).
    n_fold : int
        Number of folds (only used when use_kfold=True).
    include_original_features : bool
        If True, concatenate original features with meta-features.
        Used for the full-feature neural network aggregator.

    Returns
    -------
    meta_train : pd.DataFrame, shape (n_train, n_models)
    meta_test  : pd.DataFrame, shape (n_test,  n_models)
    timings    : dict mapping model name → seconds to generate meta-features
    """
    base_models = get_base_models()
    train_preds = {}
    test_preds = {}
    timings = {}

    for name in AGGREGATION_MODELS:
        model = base_models[name]
        n_folds = 4 if name == "LogisticRegression" else n_fold

        t0 = timeit.default_timer()
        if use_kfold:
            test_pred, train_pred = kfold_stack(model, x_train, y_train, x_test, n_folds)
        else:
            test_pred, train_pred = non_kfold_stack(model, x_train, y_train, x_test)
        elapsed = timeit.default_timer() - t0

        train_preds[name] = train_pred.reset_index(drop=True)
        test_preds[name] = test_pred.reset_index(drop=True)
        timings[name] = elapsed
        print(f"  [{elapsed:.1f}s] {name}")

    meta_train = pd.concat(list(train_preds.values()), axis=1)
    meta_test = pd.concat(list(test_preds.values()), axis=1)
    meta_train.columns = AGGREGATION_MODELS
    meta_test.columns = AGGREGATION_MODELS

    if include_original_features:
        meta_train = pd.concat(
            [x_train.reset_index(drop=True), meta_train], axis=1
        )
        meta_test = pd.concat(
            [x_test.reset_index(drop=True), meta_test], axis=1
        )

    return meta_train, meta_test, timings
