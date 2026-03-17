"""Feature engineering, balancing, and train/test splitting."""
from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split


def scale_features(df: pd.DataFrame) -> pd.DataFrame:
    """Scale Amount and Time with RobustScaler (resistant to outliers).

    Drops original Amount and Time columns and replaces them with
    scaled_amount and scaled_time.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe. Modified in-place and returned.

    Returns
    -------
    pd.DataFrame
    """
    df = df.copy()
    rob_scaler = RobustScaler()
    df["scaled_amount"] = rob_scaler.fit_transform(df["Amount"].values.reshape(-1, 1))
    df["scaled_time"] = rob_scaler.fit_transform(df["Time"].values.reshape(-1, 1))
    df.drop(["Time", "Amount"], axis=1, inplace=True)
    return df


def undersample(df: pd.DataFrame, multiplier: int = 9, random_state: int = 42) -> pd.DataFrame:
    """Balance the dataset via random undersampling of the majority class.

    Keeps all fraud cases and samples (multiplier × n_fraud) non-fraud cases,
    yielding a ~1:(multiplier) fraud-to-non-fraud ratio.

    Parameters
    ----------
    df : pd.DataFrame
        Scaled dataframe with a 'Class' column.
    multiplier : int
        How many non-fraud rows to keep per fraud row (default 9).
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Shuffled balanced dataframe.
    """
    df = df.sample(frac=1)
    fraud = df[df["Class"] == 1]
    non_fraud = df[df["Class"] == 0][: len(fraud) * multiplier]
    balanced = pd.concat([fraud, non_fraud])
    return balanced.sample(frac=1, random_state=random_state).reset_index(drop=True)


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 751,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split balanced dataframe into train/test sets.

    Parameters
    ----------
    df : pd.DataFrame
        Balanced dataframe.
    test_size : float
        Fraction for the test set (default 0.2).
    random_state : int
        Random seed.

    Returns
    -------
    x_train, x_test, y_train, y_test
    """
    train, test = train_test_split(df, test_size=test_size, random_state=random_state)
    x_train = train.drop("Class", axis=1)
    y_train = train["Class"]
    x_test = test.drop("Class", axis=1)
    y_test = test["Class"]
    return x_train, x_test, y_train, y_test
