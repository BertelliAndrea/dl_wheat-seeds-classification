"""
Module implementing a Deep Learning MLP model
for multiclass classification using TensorFlow/Keras.
"""

import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedShuffleSplit


def build_mlp(
    n_features: int,
    n_classes: int,
    hidden_units_1: int = 64,
    hidden_units_2: int = 32,
    dropout_rate: float = 0.5,
    seed: int = 42,
) -> tf.keras.Model:
    """
    Build and compile an MLP model.

    Parameters
    ----------
    n_features : int
        Number of input features.
    n_classes : int
        Number of output classes.
    seed : int
        Random seed.

    Returns
    -------
    tf.keras.Model
        Compiled Keras model.
    """
    tf.random.set_seed(seed)

    model = tf.keras.Sequential([
        tf.keras.Input(shape=(n_features,)),
        tf.keras.layers.Dense(hidden_units_1, activation="relu"),
        tf.keras.layers.Dropout(dropout_rate),
        tf.keras.layers.Dense(hidden_units_2, activation="relu"),
        tf.keras.layers.Dropout(dropout_rate),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def run_mlp_fold(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    n_features: int,
    n_classes: int,
    hidden_units_1: int = 64,
    hidden_units_2: int = 32,
    dropout_rate: float = 0.5,
    val_size: float = 0.2,
    patience: int = 10,
    epochs: int = 300,
    batch_size: int = 16,
    seed: int = 42,
) -> np.ndarray:
    """
    Train MLP model for one fold and return predictions.

    Parameters
    ----------
    X_train : np.ndarray
        Scaled training features.
    X_test : np.ndarray
        Scaled test features.
    y_train : np.ndarray
        Training labels.
    n_features : int
        Number of features.
    n_classes : int
        Number of classes.
    seed : int
        Random seed.

    Returns
    -------
    np.ndarray
        Predicted labels for test set.
    """
    model = build_mlp(
        n_features=n_features,
        n_classes=n_classes,
        hidden_units_1=hidden_units_1,
        hidden_units_2=hidden_units_2,
        dropout_rate=dropout_rate,
        seed=seed,
    )

    sss = StratifiedShuffleSplit(
        n_splits=1,
        test_size=val_size,
        random_state=seed,
    )
    train_idx, val_idx = next(sss.split(X_train, y_train))

    X_tr, y_tr = X_train[train_idx], y_train[train_idx]
    X_val, y_val = X_train[val_idx], y_train[val_idx]

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True,
    )

    model.fit(
        X_tr,
        y_tr,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        callbacks=[early_stop],
        verbose=2,
    )

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    return y_pred
