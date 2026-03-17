"""Level-2 aggregation models: Logistic Regression and Neural Network."""
from __future__ import annotations

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout


def logreg_aggregator(
    meta_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 751,
) -> LogisticRegression:
    """Train a Logistic Regression model on the Level-1 meta-features.

    Parameters
    ----------
    meta_train : pd.DataFrame
        Meta-feature matrix from stacking, shape (n_train, n_models).
    y_train : pd.Series
    random_state : int

    Returns
    -------
    Fitted LogisticRegression
    """
    model = LogisticRegression(random_state=random_state)
    model.fit(meta_train, y_train)
    return model


def build_nn(n_input_features: int) -> Sequential:
    """Build the neural network aggregator architecture.

    Architecture:
        Input(n_input_features)
        → Dense(30, relu) → Dropout(0.3)
        → Dense(15, relu) → Dropout(0.3)
        → Dense(7,  relu) → Dropout(0.3)
        → Dense(1, sigmoid)

    Parameters
    ----------
    n_input_features : int
        Number of input features (9 for meta-only, 39 for meta + original).

    Returns
    -------
    Compiled Keras Sequential model.
    """
    model = Sequential([
        Dense(30, input_shape=(n_input_features,), activation="relu"),
        Dropout(0.3),
        Dense(15, activation="relu"),
        Dropout(0.3),
        Dense(7, activation="relu"),
        Dropout(0.3),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def train_nn(
    model: Sequential,
    x: pd.DataFrame,
    y: pd.Series,
    epochs: int = 100,
    batch_size: int = 100,
    validation_split: float = 0.2,
) -> object:
    """Train the neural network and return the history object.

    Parameters
    ----------
    model : Compiled Keras model
    x : Training features (meta-only or meta + original)
    y : Labels
    epochs, batch_size, validation_split : training hyperparameters

    Returns
    -------
    Keras History object
    """
    history = model.fit(
        x, y,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        verbose=0,
    )
    return history


def plot_training_history(history) -> None:
    """Plot accuracy and loss curves from a Keras training history."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    axes[0].plot(history.history["accuracy"], label="Train")
    axes[0].plot(history.history["val_accuracy"], label="Val")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="Train")
    axes[1].plot(history.history["val_loss"], label="Val")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.show()


def nn_predict(model: Sequential, x: pd.DataFrame) -> np.ndarray:
    """Return binary predictions (0/1) from a trained Keras model."""
    probs = model.predict(x, verbose=0)
    return np.array([round(p[0]) for p in probs])


def nn_predict_proba(model: Sequential, x: pd.DataFrame) -> np.ndarray:
    """Return raw fraud probabilities from a trained Keras model."""
    return model.predict(x, verbose=0).flatten()
