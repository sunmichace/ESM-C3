"""Evaluation metrics for binary C3 classification."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import numpy as np


def compute_metrics(
    y_true: List[int] | np.ndarray,
    y_score: List[float] | np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float | int]:
    """Compute binary classification metrics from ground truth labels and continuous scores."""
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_score_arr = np.asarray(y_score, dtype=np.float64)
    y_pred = (y_score_arr >= threshold).astype(np.int32)

    n = int(len(y_true_arr))
    n_pos = int(y_true_arr.sum())
    n_neg = n - n_pos

    tp = int(((y_true_arr == 1) & (y_pred == 1)).sum())
    tn = int(((y_true_arr == 0) & (y_pred == 0)).sum())
    fp = int(((y_true_arr == 0) & (y_pred == 1)).sum())
    fn = int(((y_true_arr == 1) & (y_pred == 0)).sum())

    accuracy = (tp + tn) / n if n > 0 else 0.0
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tpr
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    balanced_acc = (tpr + tnr) / 2.0

    numerator = tp * tn - fp * fn
    denominator = float(np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = numerator / denominator if denominator > 0 else 0.0

    auroc = _compute_auroc(y_true_arr, y_score_arr)
    auprc = _compute_auprc(y_true_arr, y_score_arr)
    recall_at_95p = _compute_recall_at_precision(y_true_arr, y_score_arr, target_precision=0.95)

    return {
        "count": n,
        "positive_count": n_pos,
        "negative_count": n_neg,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": round(accuracy, 6),
        "tpr": round(tpr, 6),
        "tnr": round(tnr, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "specificity": round(tnr, 6),
        "f1": round(f1, 6),
        "balanced_acc": round(balanced_acc, 6),
        "mcc": round(mcc, 6),
        "auroc": round(auroc, 6),
        "auprc": round(auprc, 6),
        "recall_at_95p": round(recall_at_95p, 6),
    }


def _compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    inds = np.argsort(y_score)
    y_true_sorted = y_true[inds]
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    pos_ranks = np.where(y_true_sorted == 1)[0] + 1
    return float((pos_ranks.sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _compute_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    inds = np.argsort(y_score)[::-1]
    y_true_s = y_true[inds]
    precision: list[float] = []
    recall: list[float] = []
    tp = 0
    n_pos = int(y_true.sum())
    if n_pos == 0:
        return 0.0
    for i in range(len(y_true_s)):
        if y_true_s[i] == 1:
            tp += 1
        precision.append(tp / (i + 1))
        recall.append(tp / n_pos)
    auc = 0.0
    for i in range(1, len(recall)):
        auc += (recall[i] - recall[i - 1]) * (precision[i] + precision[i - 1]) / 2.0
    return float(auc)


def _compute_recall_at_precision(
    y_true: np.ndarray, y_score: np.ndarray, target_precision: float = 0.95
) -> float:
    inds = np.argsort(y_score)
    y_true_sorted = y_true[inds]
    tp = 0
    best_recall = 0.0
    n_pos = int(y_true.sum())
    if n_pos == 0:
        return 0.0
    for i in range(len(y_true_sorted) - 1, -1, -1):
        if y_true_sorted[i] == 1:
            tp += 1
        count_from_high = len(y_true_sorted) - i
        p = tp / count_from_high if count_from_high > 0 else 0.0
        r = tp / n_pos
        if p >= target_precision:
            best_recall = r
    return float(best_recall)


def per_group_metrics(
    records: List[dict],
    group_key: str = "group",
    threshold: float = 0.5,
) -> Dict[str, Dict[str, float | int]]:
    """Compute per-group FPR/FNR statistics."""
    groups: Dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "fp": 0, "fn": 0, "tp": 0, "tn": 0}
    )
    for rec in records:
        group = str(rec.get(group_key, "unknown"))
        y_true = int(rec["label"])
        y_pred = int(float(rec["score"]) >= threshold)
        groups[group]["total"] += 1
        if y_true == 1 and y_pred == 1:
            groups[group]["tp"] += 1
        elif y_true == 0 and y_pred == 0:
            groups[group]["tn"] += 1
        elif y_true == 0 and y_pred == 1:
            groups[group]["fp"] += 1
        elif y_true == 1 and y_pred == 0:
            groups[group]["fn"] += 1

    result: Dict[str, Dict[str, float | int]] = {}
    for group, counts in sorted(groups.items()):
        fp = counts["fp"]
        fn = counts["fn"]
        tp = counts["tp"]
        tn = counts["tn"]
        result[group] = {
            "count": counts["total"],
            "fp": fp,
            "fn": fn,
            "fpr": round(fp / (fp + tn), 4) if (fp + tn) > 0 else 0.0,
            "fnr": round(fn / (fn + tp), 4) if (fn + tp) > 0 else 0.0,
        }
    return result


def print_metrics(metrics: Dict[str, float | int], title: str = "Metrics") -> None:
    """Pretty-print a metric dictionary."""
    print(f"\n{'=' * 50}")
    print(f"  {title}")
    print(f"{'=' * 50}")
    for key, val in metrics.items():
        if isinstance(val, float):
            print(f"  {key:25s}: {val:.4f}")
        else:
            print(f"  {key:25s}: {val}")
    print(f"{'=' * 50}\n")
