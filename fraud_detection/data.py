"""Data loading and exploratory analysis."""
from __future__ import annotations

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def load_data(path: str) -> pd.DataFrame:
    """Load credit card transaction CSV.

    Parameters
    ----------
    path : str
        Path to creditcard.csv.

    Returns
    -------
    pd.DataFrame
        Raw dataframe with columns Time, V1-V28, Amount, Class.
    """
    df = pd.read_csv(path)
    return df


def baseline_accuracy(df: pd.DataFrame) -> float:
    """Naive accuracy from predicting all transactions as non-fraud."""
    return 1 - df["Class"].sum() / len(df)


def plot_class_distribution(df: pd.DataFrame, title: str = "# Fraud vs NonFraud") -> None:
    """Bar plot of class counts."""
    f, ax = plt.subplots(figsize=(8, 4))
    sns.countplot(x="Class", data=df)
    plt.title(title)
    plt.xlabel("Class (1 = Fraud)")
    plt.tight_layout()
    plt.show()
