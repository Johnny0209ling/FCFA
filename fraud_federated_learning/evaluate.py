from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def predict_probabilities(
    model: nn.Module,
    x: np.ndarray,
    batch_size: int = 1024,
    device: str = "cpu",
) -> np.ndarray:
    model.eval()
    dataset = TensorDataset(torch.from_numpy(np.ascontiguousarray(x)).float())
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    probabilities: list[np.ndarray] = []
    with torch.no_grad():
        for (batch_x,) in loader:
            logits = model(batch_x.to(device))
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            probabilities.append(probs)

    return np.concatenate(probabilities)


def evaluate_model(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int = 1024,
    threshold: float = 0.5,
    device: str = "cpu",
) -> dict[str, float | int]:
    y_score = predict_probabilities(model, x, batch_size=batch_size, device=device)
    return evaluate_scores(y, y_score, threshold=threshold)


def evaluate_scores(
    y: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    y_true = y.astype(int)
    y_pred = (y_score >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics: dict[str, float | int] = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, y_score),
        "pr_auc": average_precision_score(y_true, y_score),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": float(threshold),
    }
    return metrics


def find_best_f1_threshold(y: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    y_true = y.astype(int)
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    f1_values = 2 * precision * recall / np.maximum(precision + recall, 1e-12)

    # The last precision/recall point has no corresponding threshold.
    threshold_f1 = f1_values[:-1]
    if threshold_f1.size == 0:
        return 0.5, 0.0

    best_index = int(np.argmax(threshold_f1))
    return float(thresholds[best_index]), float(threshold_f1[best_index])


def evaluate_scores_at_best_f1_threshold(
    y: np.ndarray,
    y_score: np.ndarray,
) -> dict[str, float | int]:
    threshold, _ = find_best_f1_threshold(y, y_score)
    return evaluate_scores(y, y_score, threshold=threshold)
