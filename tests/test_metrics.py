import numpy as np
from pointnet_thesis.evaluation.metrics import (
    compute_classification_metrics,
    compute_vru_misclassifications,
    compute_confusion_matrix,
)


def test_metrics_accuracy_and_macro_f1():
    # True: 0 (Car), 1 (Pedestrian), 2 (Cyclist)
    y_true = np.array([0, 0, 1, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 1, 2, 1, 1, 2])

    metrics = compute_classification_metrics(y_true, y_pred)
    assert "accuracy" in metrics
    assert "macro_f1" in metrics
    assert "recall_car" in metrics
    assert "recall_pedestrian" in metrics
    assert "recall_cyclist" in metrics

    # Car: 2/2 = 1.0 recall
    assert metrics["recall_car"] == 1.0
    # Pedestrian: 2/3 recall = 0.6667
    assert abs(metrics["recall_pedestrian"] - 2 / 3) < 1e-3
    # Cyclist: 1/2 recall = 0.5
    assert abs(metrics["recall_cyclist"] - 0.5) < 1e-3


def test_vru_cross_class_misclassifications():
    y_true = np.array([0, 0, 1, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 1, 2, 1, 1, 2])

    vru = compute_vru_misclassifications(y_true, y_pred)
    # 1 out of 3 pedestrians predicted as cyclist => 1/3
    assert abs(vru["r_ped_to_cyc"] - 1 / 3) < 1e-3
    # 1 out of 2 cyclists predicted as pedestrian => 1/2
    assert abs(vru["r_cyc_to_ped"] - 0.5) < 1e-3


def test_zero_division_protection():
    # If there are no Cyclists in y_true
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 1])

    vru = compute_vru_misclassifications(y_true, y_pred)
    assert vru["r_cyc_to_ped"] == 0.0


def test_confusion_matrix_shape():
    y_true = np.array([0, 1, 2])
    y_pred = np.array([0, 1, 2])
    cm = compute_confusion_matrix(y_true, y_pred, num_classes=3)
    assert cm.shape == (3, 3)
    assert np.array_equal(cm, np.eye(3))
