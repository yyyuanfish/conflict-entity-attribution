#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Sample low-confidence classifier outputs for manual review.

This script runs after attribution and does not change model predictions. It
creates an annotation queue for human error analysis / active learning.
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import Counter, defaultdict
from typing import Dict, Iterable, List

from pipeline_common import ensure_parent, read_jsonl, write_json, write_jsonl

FINAL_LABELS = ("party1", "party2", "mixed", "other")


CSV_FIELDS = [
    "qid",
    "best_label",
    "description_en",
    "description_ru",
    "description_uk",
    "predicted_attribution",
    "final_confidence",
    "rule_label",
    "used_rule_fallback",
    "source_type",
    "hint",
    "instance_of",
    "sitelinks",
    "sample_reason",
    "manual_label",
    "manual_notes",
]


def _lang_value(row: dict, field: str, lang: str) -> str:
    vals = row.get(field) if isinstance(row.get(field), dict) else {}
    val = vals.get(lang)
    return val if isinstance(val, str) else ""


def _best_label(row: dict) -> str:
    labels = row.get("labels") if isinstance(row.get("labels"), dict) else {}
    for lang in ("en", "ru", "uk"):
        val = labels.get(lang)
        if isinstance(val, str) and val.strip():
            return val.strip()
    titles = row.get("wiki_titles") if isinstance(row.get("wiki_titles"), dict) else {}
    for lang in ("en", "ru", "uk"):
        val = titles.get(lang)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _model_detail(row: dict) -> dict:
    detail = row.get("attribution_detail") if isinstance(row.get("attribution_detail"), dict) else {}
    model = detail.get("model") if isinstance(detail.get("model"), dict) else {}
    return model


def _rule_label(row: dict) -> str:
    model = _model_detail(row)
    label = model.get("rule_label")
    if isinstance(label, str) and label:
        return label

    detail = row.get("attribution_detail") if isinstance(row.get("attribution_detail"), dict) else {}
    rule_baseline = detail.get("rule_baseline") if isinstance(detail.get("rule_baseline"), dict) else {}
    label = rule_baseline.get("label")
    if isinstance(label, str) and label:
        return label

    label = row.get("rule_baseline_attribution")
    return label if isinstance(label, str) else ""


def _confidence(row: dict) -> float:
    model = _model_detail(row)
    try:
        return float(model.get("final_confidence"))
    except Exception:
        return 0.0


def _used_rule_fallback(row: dict) -> bool:
    model = _model_detail(row)
    return bool(model.get("used_rule_fallback"))


def _sample_reasons(row: dict, threshold: float) -> List[str]:
    reasons: List[str] = []
    predicted = row.get("attribution")
    confidence = _confidence(row)
    rule_label = _rule_label(row)

    if confidence < threshold:
        reasons.append("below_threshold")
    if _used_rule_fallback(row):
        reasons.append("rule_fallback")
    if rule_label and predicted and rule_label != predicted:
        reasons.append("model_rule_disagreement")
    return reasons


def _review_row(row: dict, threshold: float, filled_by_lowest_confidence: bool = False) -> dict:
    source = row.get("source") if isinstance(row.get("source"), dict) else {}
    sitelinks = row.get("sitelinks") if isinstance(row.get("sitelinks"), dict) else {}
    reasons = _sample_reasons(row, threshold)
    if filled_by_lowest_confidence and "lowest_confidence_fill" not in reasons:
        reasons.append("lowest_confidence_fill")

    return {
        "qid": row.get("qid") or "",
        "best_label": _best_label(row),
        "description_en": _lang_value(row, "descriptions", "en"),
        "description_ru": _lang_value(row, "descriptions", "ru"),
        "description_uk": _lang_value(row, "descriptions", "uk"),
        "predicted_attribution": row.get("attribution") or "",
        "final_confidence": f"{_confidence(row):.6f}",
        "rule_label": _rule_label(row),
        "used_rule_fallback": str(_used_rule_fallback(row)).lower(),
        "source_type": source.get("type") or "",
        "hint": source.get("hint") or "",
        "instance_of": " ".join(row.get("instance_of") or []),
        "sitelinks": " ".join(
            str(sitelinks.get(k))
            for k in ("enwiki", "ruwiki", "ukwiki")
            if sitelinks.get(k)
        ),
        "sample_reason": ";".join(reasons),
        "manual_label": "",
        "manual_notes": "",
    }


def select_review_sample(rows: List[dict], threshold: float, per_label: int) -> List[dict]:
    grouped: Dict[str, List[dict]] = defaultdict(list)
    for row in rows:
        label = row.get("attribution")
        if label in FINAL_LABELS:
            grouped[label].append(row)

    selected: List[dict] = []
    seen_qids = set()
    for label in FINAL_LABELS:
        label_rows = grouped.get(label, [])
        risky = [row for row in label_rows if _sample_reasons(row, threshold)]
        risky.sort(key=lambda row: (_confidence(row), str(row.get("qid") or "")))

        chosen = risky[:per_label]
        if len(chosen) < per_label:
            chosen_qids = {row.get("qid") for row in chosen}
            fillers = [
                row for row in label_rows
                if row.get("qid") not in chosen_qids
            ]
            fillers.sort(key=lambda row: (_confidence(row), str(row.get("qid") or "")))
            chosen.extend(fillers[: max(0, per_label - len(chosen))])

        for row in chosen:
            qid = row.get("qid")
            if qid in seen_qids:
                continue
            seen_qids.add(qid)
            selected.append(row)

    return selected


def write_review_csv(path: str, rows: Iterable[dict]) -> None:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})


def build_report(source_rows: List[dict], selected_rows: List[dict], threshold: float, per_label: int) -> dict:
    selected_review_rows = [
        _review_row(
            row,
            threshold,
            filled_by_lowest_confidence=not _sample_reasons(row, threshold),
        )
        for row in selected_rows
    ]
    return {
        "input_count": len(source_rows),
        "selected_count": len(selected_rows),
        "threshold": threshold,
        "per_label": per_label,
        "input_label_counts": dict(Counter(row.get("attribution") for row in source_rows)),
        "selected_label_counts": dict(Counter(row.get("attribution") for row in selected_rows)),
        "selected_reason_counts": dict(
            Counter(
                reason
                for row in selected_review_rows
                for reason in (row.get("sample_reason") or "").split(";")
                if reason
            )
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--classified", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--threshold", type=float, default=0.75)
    ap.add_argument("--per-label", type=int, default=20)
    ap.add_argument("--csv-name", default="low_confidence_review.csv")
    ap.add_argument("--jsonl-name", default="low_confidence_review.jsonl")
    ap.add_argument("--report-name", default="low_confidence_review_report.json")
    args = ap.parse_args()

    rows = read_jsonl(args.classified)
    selected = select_review_sample(rows, threshold=args.threshold, per_label=max(0, args.per_label))
    selected_qids = {row.get("qid") for row in selected}
    review_rows = [
        _review_row(
            row,
            args.threshold,
            filled_by_lowest_confidence=not _sample_reasons(row, args.threshold),
        )
        for row in selected
        if row.get("qid") in selected_qids
    ]

    os.makedirs(args.outdir, exist_ok=True)
    write_review_csv(os.path.join(args.outdir, args.csv_name), review_rows)
    write_jsonl(os.path.join(args.outdir, args.jsonl_name), review_rows)
    write_json(
        os.path.join(args.outdir, args.report_name),
        build_report(rows, selected, threshold=args.threshold, per_label=max(0, args.per_label)),
    )


if __name__ == "__main__":
    main()
