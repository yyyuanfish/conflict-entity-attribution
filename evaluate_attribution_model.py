#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os

from attribution_model import evaluate_model_bundle, load_model_bundle, predict_rows
from pipeline_common import read_jsonl, write_json
from reference_examples import KNOWN_GAP_REFERENCE_EXAMPLES


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-dir", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--report", required=True)
    args = ap.parse_args()

    bundle = load_model_bundle(args.artifact_dir)
    rows = read_jsonl(args.data)
    metrics = evaluate_model_bundle(bundle, rows)
    preds = predict_rows(bundle, rows, confidence_threshold=0.0)
    by_qid = {pred["qid"]: pred for pred in preds}

    known_gap_results = {}
    for row in rows:
        qid = row.get("qid")
        if qid not in KNOWN_GAP_REFERENCE_EXAMPLES:
            continue
        pred = by_qid.get(qid)
        known_gap_results[qid] = {
            "expected": KNOWN_GAP_REFERENCE_EXAMPLES[qid],
            "predicted": pred["final_label"] if pred else None,
            "correct": bool(pred and pred["final_label"] == KNOWN_GAP_REFERENCE_EXAMPLES[qid]),
            "final_confidence": pred["final_confidence"] if pred else None,
        }

    write_json(
        args.report,
        {
            "metrics": metrics,
            "known_gap_results": known_gap_results,
            "known_gap_accuracy": (
                sum(1 for result in known_gap_results.values() if result["correct"]) / max(1, len(known_gap_results))
            ),
        },
    )


if __name__ == "__main__":
    main()
