"""Base model definitions for Level-1 stacking."""
from __future__ import annotations

from sklearn import tree
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


def get_base_models() -> dict:
    """Return the Level-1 base models used for stacking.

    KMeans is included for completeness but excluded from the final
    aggregation step (it degrades performance when included).

    Returns
    -------
    dict
        Mapping of model name → fitted sklearn estimator.
    """
    return {
        "DecisionTree": tree.DecisionTreeClassifier(max_depth=10),
        "KNN": KNeighborsClassifier(),
        "SVC": SVC(),
        "RandomForest": RandomForestClassifier(),
        "KMeans": KMeans(n_clusters=2, init="k-means++"),
        "NaiveBayes": GaussianNB(),
        "LDA": LinearDiscriminantAnalysis(),
        "LogisticRegression": LogisticRegression(),
        "GradientBoosting": GradientBoostingClassifier(),
        "AdaBoost": AdaBoostClassifier(),
    }


# Models to include in the Level-2 aggregation (KMeans excluded — degrades performance)
AGGREGATION_MODELS = [
    "DecisionTree",
    "KNN",
    "SVC",
    "RandomForest",
    "NaiveBayes",
    "LDA",
    "LogisticRegression",
    "GradientBoosting",
    "AdaBoost",
]
