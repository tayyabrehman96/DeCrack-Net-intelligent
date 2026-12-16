"""Per-type presence from a single predicted class against the multi-label vector."""

from __future__ import annotations

import numpy as np


NAMES = ("alligator", "longitudinal", "transverse")


def presence_scores(multi_label, predicted) -> dict:
    """Precision, recall and F1 for each crack type that is present.

    `multi_label` is N by 3, with 1 where that type is in the image.
    `predicted` is the single predicted class index. The prediction counts
    as that type being present and the other two being absent.
    """
    truth = np.asarray(multi_label, dtype=np.int64)
    pred_index = np.asarray(predicted, dtype=np.int64)
    if truth.ndim != 2 or truth.shape[1] != 3 or truth.shape[0] != pred_index.shape[0]:
        raise ValueError("presence_scores expects multi_label (N, 3) and N predictions")
    pred = np.zeros_like(truth)
    valid = (pred_index >= 0) & (pred_index < 3)
    pred[np.arange(pred_index.shape[0])[valid], pred_index[valid]] = 1
    rows = {}
    for index, name in enumerate(NAMES):
        true_col = truth[:, index]
        pred_col = pred[:, index]
        tp = int(((true_col == 1) & (pred_col == 1)).sum())
        fp = int(((true_col == 0) & (pred_col == 1)).sum())
        fn = int(((true_col == 1) & (pred_col == 0)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(true_col.sum()),
        }
    return rows


def presence_line(multi_label, predicted) -> str:
    scores = presence_scores(multi_label, predicted)
    parts = [
        f"{name} P/R/F1={row['precision']:.3f}/{row['recall']:.3f}/{row['f1']:.3f} n={row['support']}"
        for name, row in scores.items()
    ]
    return "Presence " + " | ".join(parts)
