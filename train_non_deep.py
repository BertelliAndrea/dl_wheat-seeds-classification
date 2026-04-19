"""
Module containing classical machine learning models
for one-fold training and prediction.
"""

from typing import Any, Dict, Optional
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier


def run_classic_models_fold(
    X_train_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    X_train_raw: np.ndarray,
    X_test_raw: np.ndarray,
    y_train: np.ndarray,
    lr_params: Optional[Dict[str, Any]] = None,
    svm_params: Optional[Dict[str, Any]] = None,
    rf_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, np.ndarray]:
    """
    Train classical ML models on one fold and return predictions.

    Parameters
    ----------
    X_train_scaled : np.ndarray
        Scaled training features.
    X_test_scaled : np.ndarray
        Scaled test features.
    X_train_raw : np.ndarray
        Raw training features (for RF).
    X_test_raw : np.ndarray
        Raw test features (for RF).
    y_train : np.ndarray
        Training labels.

    Returns
    -------
    dict
        Dictionary mapping model names to predicted labels.
    """
    predictions: Dict[str, np.ndarray] = {}

    lr_cfg: Dict[str, Any] = {"max_iter": 2000}
    if lr_params:
        lr_cfg.update(lr_params)
    lr = LogisticRegression(**lr_cfg)
    lr.fit(X_train_scaled, y_train)
    predictions["Logistic Regression"] = lr.predict(X_test_scaled)

    svm_cfg: Dict[str, Any] = {"kernel": "rbf", "C": 0.1, "gamma": "scale"}
    if svm_params:
        svm_cfg.update(svm_params)
    svm = SVC(**svm_cfg)
    svm.fit(X_train_scaled, y_train)
    predictions["SVM (RBF)"] = svm.predict(X_test_scaled)

    rf_cfg: Dict[str, Any] = {"n_estimators": 200, "random_state": 42}
    if rf_params:
        rf_cfg.update(rf_params)
    rf = RandomForestClassifier(**rf_cfg)
    rf.fit(X_train_raw, y_train)
    predictions["Random Forest"] = rf.predict(X_test_raw)

    return predictions
