#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Evaluate a manually annotated low-confidence review CSV.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from typing import Dict, List

from pipeline_common import write_json

FINAL_LABELS = ("party1", "party2", "mixed", "other")


def _read_csv(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _norm_label(value: str) -> str:
    value = (value or "").strip().lower()
    return value if value in FINAL_LABELS else ""


def _safe_float(value: str) -> float:
    try:
        return float(value)
    except Exception:
        return 0.0


def _cohen_kappa(labels_a: List[str], labels_b: List[str]) -> float | None:
    if not labels_a or len(labels_a) != len(labels_b):
        return None
    n = len(labels_a)
    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    counts_a = Counter(labels_a)
    counts_b = Counter(labels_b)
    expected = sum((counts_a[label] / n) * (counts_b[label] / n) for label in FINAL_LABELS)
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def evaluate_review_rows(rows: List[dict], threshold: float = 0.75) -> dict:
    reviewed = []
    for row in rows:
        manual = _norm_label(row.get("manual_label") or "")
        predicted = _norm_label(row.get("predicted_attribution") or "")
        if manual and predicted:
            reviewed.append({**row, "manual_label": manual, "predicted_attribution": predicted})

    correct = [
        row for row in reviewed
        if row["manual_label"] == row["predicted_attribution"]
    ]

    by_pred: Dict[str, List[dict]] = defaultdict(list)
    for row in reviewed:
        by_pred[row["predicted_attribution"]].append(row)

    per_predicted_label_precision = {}
    for label in FINAL_LABELS:
        label_rows = by_pred.get(label, [])
        label_correct = sum(1 for row in label_rows if row["manual_label"] == label)
        per_predicted_label_precision[label] = {
            "reviewed": len(label_rows),
            "correct": label_correct,
            "precision": label_correct / len(label_rows) if label_rows else None,
        }

    matrix = {
        gold: {pred: 0 for pred in FINAL_LABELS}
        for gold in FINAL_LABELS
    }
    for row in reviewed:
        matrix[row["manual_label"]][row["predicted_attribution"]] += 1

    low_conf_rows = [
        row for row in reviewed
        if _safe_float(row.get("final_confidence") or "") < threshold
        or "below_threshold" in (row.get("sample_reason") or "")
    ]
    low_conf_correct = sum(
        1 for row in low_conf_rows
        if row["manual_label"] == row["predicted_attribution"]
    )

    kappa = None
    if reviewed and "manual_label_2" in reviewed[0]:
        pairs = [
            (_norm_label(row.get("manual_label") or ""), _norm_label(row.get("manual_label_2") or ""))
            for row in reviewed
        ]
        pairs = [(a, b) for a, b in pairs if a and b]
        if pairs:
            kappa = _cohen_kappa([a for a, _ in pairs], [b for _, b in pairs])

    return {
        "reviewed_count": len(reviewed),
        "unreviewed_count": len(rows) - len(reviewed),
        "accuracy": len(correct) / len(reviewed) if reviewed else None,
        "correct_count": len(correct),
        "per_predicted_label_precision": per_predicted_label_precision,
        "confusion_matrix": matrix,
        "low_confidence": {
            "threshold": threshold,
            "reviewed_count": len(low_conf_rows),
            "correct_count": low_conf_correct,
            "error_rate": (
                1.0 - (low_conf_correct / len(low_conf_rows))
                if low_conf_rows
                else None
            ),
        },
        "cohen_kappa": kappa,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--review-csv", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--threshold", type=float, default=0.75)
    args = ap.parse_args()

    rows = _read_csv(args.review_csv)
    write_json(args.report, evaluate_review_rows(rows, threshold=args.threshold))


if __name__ == "__main__":
    main()
