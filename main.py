"""
Main module for comparing classical Machine Learning models
(Logistic Regression, SVM, Random Forest) and a Deep Learning
MLP model on a multiclass classification dataset.

Evaluation is performed using 5-fold stratified cross-validation.
Metrics reported:
    - Accuracy
    - Macro-F1
    - Aggregated Confusion Matrix
"""

import json
import os
import random
from datetime import datetime
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from train_non_deep import run_classic_models_fold
from train_deep import run_mlp_fold


def save_metrics_report(
    metrics: Dict[str, Dict[str, List[float]]],
    agg_conf_mats: Dict[str, np.ndarray],
    model_names: List[str],
    class_names: List[str],
    model_params: Dict[str, Dict[str, Any]],
    output_dir: str = "results",
) -> Tuple[str, str, str]:
    """
    Save run metrics to files for future comparison.

    Returns
    -------
    tuple of str
        Paths for: summary CSV, history CSV, confusion-matrices JSON.
    """
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(output_dir, exist_ok=True)

    summary_rows = []
    for model_name in model_names:
        acc_values = metrics[model_name]["acc"]
        f1_values = metrics[model_name]["f1"]

        summary_rows.append(
            {
                "run_id": run_id,
                "model": model_name,
                "acc_mean": float(np.mean(acc_values)),
                "acc_std": float(np.std(acc_values)),
                "f1_mean": float(np.mean(f1_values)),
                "f1_std": float(np.std(f1_values)),
                "acc_folds": ",".join(f"{v:.6f}" for v in acc_values),
                "f1_folds": ",".join(f"{v:.6f}" for v in f1_values),
                "params_json": json.dumps(
                    model_params.get(model_name, {}),
                    sort_keys=True,
                ),
            }
        )

    summary_df = pd.DataFrame(summary_rows)

    summary_path = os.path.join(output_dir, f"summary_{run_id}.csv")
    history_path = os.path.join(output_dir, "metrics_history.csv")
    conf_path = os.path.join(output_dir, f"confusion_{run_id}.json")

    summary_df.to_csv(summary_path, index=False)
    summary_df.to_csv(
        history_path,
        mode="a",
        header=not os.path.exists(history_path),
        index=False,
    )

    conf_data = {
        "run_id": run_id,
        "class_names": class_names,
        "model_params": model_params,
        "confusion_matrices": {
            model_name: agg_conf_mats[model_name].tolist()
            for model_name in model_names
        },
    }
    with open(conf_path, "w", encoding="utf-8") as f:
        json.dump(conf_data, f, indent=2)

    return summary_path, history_path, conf_path


def set_seed(seed: int = 42) -> None:
    """
    Set global random seeds for reproducibility.

    Parameters
    ----------
    seed : int
        Random seed value.
    """

    random.seed(seed)
    np.random.seed(seed)

    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except Exception:
        pass


def load_dataset(path: str) -> Tuple[np.ndarray, np.ndarray, LabelEncoder]:
    """
    Load dataset from CSV file and encode labels.

    Parameters
    ----------
    path : str
        Path to CSV dataset.

    Returns
    -------
    X : np.ndarray
        Feature matrix.
    y : np.ndarray
        Encoded class labels.
    le : LabelEncoder
        Fitted label encoder.
    """
    df = pd.read_csv(path)
    X = np.asarray(df.drop(columns=["Type"]).to_numpy(), dtype=np.float64)
    y_raw = np.asarray(df["Type"].to_numpy())

    le = LabelEncoder()
    y = np.asarray(le.fit_transform(y_raw), dtype=np.int64)

    return X, y, le


def format_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str]
) -> str:
    """
    Format confusion matrix as a readable string.

    Parameters
    ----------
    cm : np.ndarray
        Confusion matrix.
    class_names : list of str
        Class labels.

    Returns
    -------
    str
        Formatted confusion matrix string.
    """
    header = " " * 7 + "Pred → " + "  ".join(f"{c:>6}" for c in class_names)
    lines = [header, "-" * len(header)]

    for i, row in enumerate(cm):
        lines.append(
            f"True {class_names[i]:>6} | "
            + "  ".join(f"{v:6d}" for v in row)
        )

    return "\n".join(lines)


def main() -> None:
    """Execute full cross-validation experiment."""
    #set_seed(42)

    X, y, le = load_dataset("4_wheatseeds.csv")
    class_names = list(le.classes_)
    n_classes = len(class_names)
    n_features = X.shape[1]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    model_names = [
        "Logistic Regression",
        "SVM (RBF)",
        "Random Forest",
        "Deep MLP",
    ]
    model_params: Dict[str, Dict[str, Any]] = {
        "Logistic Regression": {"max_iter": 2000},
        "SVM (RBF)": {"kernel": "rbf", "C": 1.0, "gamma": "scale"},
        "Random Forest": {"n_estimators": 200, "random_state": 42, "max_depth": None},
        "Deep MLP": {
            "hidden_units_1": 64,
            "hidden_units_2": 32,
            "dropout_rate": 0.5,
            "val_size": 0.2,
            "patience": 10,
            "epochs": 300,
            "batch_size": 16,
            "seed": 42,
            "optimizer": "adam",
            "loss": "sparse_categorical_crossentropy",
        },
    }

    metrics: Dict[str, Dict[str, List[float]]] = {
        name: {"acc": [], "f1": []} for name in model_names
    }

    agg_conf_mats: Dict[str, np.ndarray] = {
        name: np.zeros((n_classes, n_classes), dtype=int)
        for name in model_names
    }

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        print(f"\n--- Fold {fold}/5 ---")

        X_train_raw, X_test_raw = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train_raw)
        X_test = scaler.transform(X_test_raw)

        predictions = run_classic_models_fold(
            X_train_scaled=X_train,
            X_test_scaled=X_test,
            X_train_raw=X_train_raw,
            X_test_raw=X_test_raw,
            y_train=y_train,
            lr_params=model_params["Logistic Regression"],
            svm_params=model_params["SVM (RBF)"],
            rf_params=model_params["Random Forest"],
        )

        predictions["Deep MLP"] = run_mlp_fold(
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            n_features=n_features,
            n_classes=n_classes,
            hidden_units_1=int(model_params["Deep MLP"]["hidden_units_1"]),
            hidden_units_2=int(model_params["Deep MLP"]["hidden_units_2"]),
            dropout_rate=float(model_params["Deep MLP"]["dropout_rate"]),
            val_size=float(model_params["Deep MLP"]["val_size"]),
            patience=int(model_params["Deep MLP"]["patience"]),
            epochs=int(model_params["Deep MLP"]["epochs"]),
            batch_size=int(model_params["Deep MLP"]["batch_size"]),
            seed=int(model_params["Deep MLP"]["seed"]),
        )

        for model_name in model_names:
            y_pred = predictions[model_name]

            acc = float(accuracy_score(y_test, y_pred))
            f1m = float(f1_score(y_test, y_pred, average="macro"))
            cm = confusion_matrix(
                y_test, y_pred, labels=list(range(n_classes))
            )

            metrics[model_name]["acc"].append(acc)
            metrics[model_name]["f1"].append(f1m)
            agg_conf_mats[model_name] += cm

    print("\n" + "=" * 70)
    print("SUMMARY (5-Fold Stratified Cross-Validation)")
    print("=" * 70)

    for model_name in model_names:
        acc_mean = float(np.mean(metrics[model_name]["acc"]))
        acc_std = float(np.std(metrics[model_name]["acc"]))
        f1_mean = float(np.mean(metrics[model_name]["f1"]))
        f1_std = float(np.std(metrics[model_name]["f1"]))

        print(f"\n{model_name}")
        print(f"  Accuracy : {acc_mean:.4f} ± {acc_std:.4f}")
        print(f"  Macro-F1 : {f1_mean:.4f} ± {f1_std:.4f}")
        print("  Confusion Matrix (aggregated):")
        print(format_confusion_matrix(agg_conf_mats[model_name], class_names))

    # ---------------------------------------------------------
    # FINAL COMPARISON
    # ---------------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL MODEL COMPARISON")
    print("=" * 70)

    results_summary = []

    for model_name in model_names:
        acc_mean = float(np.mean(metrics[model_name]["acc"]))
        f1_mean = float(np.mean(metrics[model_name]["f1"]))
        results_summary.append((model_name, acc_mean, f1_mean))

    # Sort by Macro-F1 (more informative than accuracy)
    results_summary.sort(key=lambda x: x[2], reverse=True)

    best_model = results_summary[0][0]

    print("\nRanking based on Macro-F1 (descending):\n")
    for rank, (name, acc, f1m) in enumerate(results_summary, start=1):
        print(f"{rank}. {name}")
        print(f"   Mean Accuracy : {acc:.4f}")
        print(f"   Mean Macro-F1 : {f1m:.4f}\n")

    print("-" * 70)
    print(f"Best overall model (by Macro-F1): {best_model}")
    print("-" * 70)

    summary_path, history_path, conf_path = save_metrics_report(
        metrics=metrics,
        agg_conf_mats=agg_conf_mats,
        model_names=model_names,
        class_names=class_names,
        model_params=model_params,
    )
    print("\nSaved metrics files:")
    print(f"  - Summary  : {summary_path}")
    print(f"  - History  : {history_path}")
    print(f"  - Confusion: {conf_path}")


if __name__ == "__main__":
    main()
