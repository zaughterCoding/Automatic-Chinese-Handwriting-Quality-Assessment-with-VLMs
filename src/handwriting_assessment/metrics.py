"""Evaluation metrics used by the handwriting assessment tasks."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

TASK1_LABELS = ("优秀", "中等", "不合格")


def normalize_label(text: str, labels: Sequence[str] = TASK1_LABELS) -> str | None:
    """Extract one known classification label from model output."""
    if not isinstance(text, str):
        return None
    candidate = re.sub(r"\s+", "", text).strip("：:，,。.!！\n\t")
    for label in labels:
        if candidate == label or label in candidate:
            return label
    return None


def compute_f1(
    predictions: Sequence[str],
    references: Sequence[str],
    labels: Sequence[str] = TASK1_LABELS,
) -> dict[str, dict[str, float]]:
    """Compute per-class, macro and micro precision/recall/F1."""
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length")
    if not labels:
        raise ValueError("labels must not be empty")

    preds = [normalize_label(item, labels) for item in predictions]
    refs = [normalize_label(item, labels) for item in references]
    result: dict[str, dict[str, float]] = {}
    total_tp = total_fp = total_fn = 0

    for label in labels:
        tp = sum(p == label and r == label for p, r in zip(preds, refs))
        fp = sum(p == label and r != label for p, r in zip(preds, refs))
        fn = sum(p != label and r == label for p, r in zip(preds, refs))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result[label] = {"P": round(precision, 4), "R": round(recall, 4), "F1": round(f1, 4)}
        total_tp += tp
        total_fp += fp
        total_fn += fn

    micro_p = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    micro_r = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if micro_p + micro_r else 0.0
    result["macro"] = {
        key: round(sum(result[label][key] for label in labels) / len(labels), 4)
        for key in ("P", "R", "F1")
    }
    result["micro"] = {"P": round(micro_p, 4), "R": round(micro_r, 4), "F1": round(micro_f1, 4)}
    return result


def compute_rouge_score(
    predictions: Sequence[str],
    references: Sequence[str],
    *,
    rouge_l_weight: float = 0.4,
    rouge_2_weight: float = 0.3,
    rouge_1_weight: float = 0.3,
) -> dict[str, float]:
    """Compute the weighted Task 2 ROUGE score used by the paper."""

    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length")

    from rouge_chinese import Rouge

    spaced_predictions = [" ".join(item) for item in predictions]
    spaced_references = [" ".join(item) for item in references]
    scores = Rouge().get_scores(spaced_predictions, spaced_references, avg=True)

    rouge_1 = scores["rouge-1"]["f"]
    rouge_2 = scores["rouge-2"]["f"]
    rouge_l = scores["rouge-l"]["f"]
    final_score = rouge_l_weight * rouge_l + rouge_2_weight * rouge_2 + rouge_1_weight * rouge_1

    return {
        "ROUGE-1": round(rouge_1, 4),
        "ROUGE-2": round(rouge_2, 4),
        "ROUGE-L": round(rouge_l, 4),
        "score": round(final_score, 4),
    }


def decode_label_ids(tokenizer: Any, labels: Any) -> list[str]:
    """Decode training labels without mutating the input tensor."""
    if hasattr(labels, "clone"):
        labels = labels.clone()
        labels[labels == -100] = tokenizer.pad_token_id
    return tokenizer.batch_decode(labels, skip_special_tokens=True)
