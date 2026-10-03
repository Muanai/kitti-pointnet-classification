import numpy as np
from typing import Dict

CLASS_NAMES = ["car", "pedestrian", "cyclist"]


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 3) -> np.ndarray:
    """
    Compute a (num_classes, num_classes) confusion matrix where:
    rows = Ground Truth, columns = Predictions.
    """
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute aggregate classification metrics:
    - Overall Accuracy
    - Macro F1-Score
    - Per-class Recall for Car (0), Pedestrian (1), Cyclist (2)
    - Per-class Precision
    """
    cm = compute_confusion_matrix(y_true, y_pred, num_classes=3)
    total_samples = len(y_true)

    if total_samples == 0:
        return {
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "recall_car": 0.0,
            "recall_pedestrian": 0.0,
            "recall_cyclist": 0.0,
        }

    accuracy = float(np.trace(cm) / total_samples)

    recalls = []
    precisions = []
    f1_scores = []

    metrics: Dict[str, float] = {
        "accuracy": accuracy,
    }

    for i, cls_name in enumerate(CLASS_NAMES):
        tp = cm[i, i]
        fn = np.sum(cm[i, :]) - tp
        fp = np.sum(cm[:, i]) - tp

        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0

        if precision + recall > 0:
            f1 = float(2 * precision * recall / (precision + recall))
        else:
            f1 = 0.0

        metrics[f"recall_{cls_name}"] = recall
        metrics[f"precision_{cls_name}"] = precision
        metrics[f"f1_{cls_name}"] = f1

        recalls.append(recall)
        precisions.append(precision)
        f1_scores.append(f1)

    metrics["macro_f1"] = float(np.mean(f1_scores))
    metrics["macro_recall"] = float(np.mean(recalls))
    metrics["macro_precision"] = float(np.mean(precisions))

    return metrics


def compute_vru_misclassifications(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute specialized cross-class misclassification metrics for Vulnerable Road Users (VRUs):
    - R_{P -> C}: Proportion of true Pedestrians misclassified as Cyclists.
    - R_{C -> P}: Proportion of true Cyclists misclassified as Pedestrians.
    """
    cm = compute_confusion_matrix(y_true, y_pred, num_classes=3)

    # Class 1: Pedestrian, Class 2: Cyclist
    total_pedestrians = np.sum(cm[1, :])
    ped_as_cyclist = cm[1, 2]
    r_ped_to_cyc = float(ped_as_cyclist / total_pedestrians) if total_pedestrians > 0 else 0.0

    total_cyclists = np.sum(cm[2, :])
    cyc_as_pedestrian = cm[2, 1]
    r_cyc_to_ped = float(cyc_as_pedestrian / total_cyclists) if total_cyclists > 0 else 0.0

    return {
        "r_ped_to_cyc": r_ped_to_cyc,
        "r_cyc_to_ped": r_cyc_to_ped,
        "count_ped_to_cyc": int(ped_as_cyclist),
        "count_cyc_to_ped": int(cyc_as_pedestrian),
        "total_pedestrians": int(total_pedestrians),
        "total_cyclists": int(total_cyclists),
    }
