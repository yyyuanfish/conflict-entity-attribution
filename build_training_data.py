#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from typing import Dict, List, Set

from attribution_features import build_model_text, build_structured_feature_dict
from pipeline_common import party_sets, read_json, read_jsonl, write_json, write_jsonl
from reference_examples import ALL_REFERENCE_EXAMPLES, KNOWN_GAP_REFERENCE_EXAMPLES, gold_label_rows


def _baseline_label_from_row(row: dict) -> str | None:
    detail = row.get("attribution_detail") if isinstance(row.get("attribution_detail"), dict) else {}
    rule_baseline = detail.get("rule_baseline") if isinstance(detail.get("rule_baseline"), dict) else {}
    label = rule_baseline.get("label")
    if isinstance(label, str) and label:
        return label
    label = row.get("attribution")
    if isinstance(label, str) and label:
        return label
    return None


def _load_gold_labels(path: str | None) -> Dict[str, dict]:
    if path and os.path.exists(path):
        rows = read_jsonl(path)
    else:
        rows = gold_label_rows()
    out = {}
    for row in rows:
        qid = row.get("qid")
        label = row.get("label")
        if isinstance(qid, str) and qid.startswith("Q") and isinstance(label, str):
            out[qid] = row
    return out


def _load_place_country_map(rows: List[dict]) -> Dict[str, Set[str]]:
    out: Dict[str, Set[str]] = {}
    for row in rows:
        hits = ((row.get("attribution_detail") or {}).get("hits") or [])
        for hit in hits:
            if ":place_country:" not in hit or "->" not in hit:
                continue
            try:
                place_qid = hit.split(":")[-1].split("->")[0]
                country_qid = hit.split("->")[1]
            except Exception:
                continue
            if place_qid.startswith("Q") and country_qid.startswith("Q"):
                out.setdefault(place_qid, set()).add(country_qid)
    return out


def _rule_context_from_row(row: dict) -> dict:
    detail = row.get("attribution_detail") if isinstance(row.get("attribution_detail"), dict) else {}
    scores = detail.get("scores") if isinstance(detail.get("scores"), dict) else {}
    structured_scores = detail.get("structured_scores") if isinstance(detail.get("structured_scores"), dict) else {}
    text_scores = detail.get("text_scores") if isinstance(detail.get("text_scores"), dict) else {}
    other_guess = detail.get("other_country_guess") if isinstance(detail.get("other_country_guess"), dict) else {}
    return {
        "rule_label": _baseline_label_from_row(row),
        "party1_score": scores.get("party1", 0),
        "party2_score": scores.get("party2", 0),
        "other_score": scores.get("other", 0),
        "structured_party1_score": structured_scores.get("party1", 0),
        "structured_party2_score": structured_scores.get("party2", 0),
        "structured_other_score": structured_scores.get("other", 0),
        "text_party1_score": text_scores.get("party1", 0),
        "text_party2_score": text_scores.get("party2", 0),
        "text_other_score": text_scores.get("other", 0),
        "other_country_guess_qid": other_guess.get("qid"),
        "other_country_guess_score": other_guess.get("score", 0),
    }


def _is_high_confidence_weak_label(row: dict) -> bool:
    detail = row.get("attribution_detail") if isinstance(row.get("attribution_detail"), dict) else {}
    scores = detail.get("scores") if isinstance(detail.get("scores"), dict) else {}
    s1 = int(scores.get("party1", 0))
    s2 = int(scores.get("party2", 0))
    so = int(scores.get("other", 0))
    label = _baseline_label_from_row(row)
    hits = detail.get("hits") if isinstance(detail.get("hits"), list) else []

    if label == "party1":
        return s1 >= 4 and s2 == 0
    if label == "party2":
        return s2 >= 4 and s1 == 0
    if label == "other":
        return s1 == 0 and s2 == 0 and so >= 4
    if label == "mixed":
        direct_party1 = any(":direct:party1:" in hit for hit in hits)
        direct_party2 = any(":direct:party2:" in hit for hit in hits)
        return s1 >= 2 and s2 >= 2 and (direct_party1 or direct_party2)
    return False


def _split_rows(rows: List[dict]) -> dict:
    train, dev, test = [], [], []
    for row in rows:
        meta = row.get("metadata") or {}
        qid = row.get("qid")
        if meta.get("regression_required"):
            test.append(row)
        elif meta.get("label_source") == "researcher_gold":
            dev.append(row)
        else:
            train.append(row)

    # Keep enough training rows if the low-resource gold/dev partition gets too small.
    if len(train) < 50 and dev:
        train.extend(dev)
        dev = []
    return {"train": train, "dev": dev, "test": test}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--classified", required=True)
    ap.add_argument("--gold-labels", default=None)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    cfg = read_json(args.config)
    rows = read_jsonl(args.classified)
    gold = _load_gold_labels(args.gold_labels)
    place_country_map = _load_place_country_map(rows)

    party1_ids, party2_ids = party_sets(cfg)
    ccfg = cfg.get("classification") if isinstance(cfg.get("classification"), dict) else {}
    other_hints = {
        qid
        for qid in (ccfg.get("other_country_hints") or [])
        if isinstance(qid, str) and qid.startswith("Q")
    }
    place_cfg = ccfg.get("place_country_resolution") if isinstance(ccfg.get("place_country_resolution"), dict) else {}
    place_props = place_cfg.get("place_properties") if isinstance(place_cfg.get("place_properties"), list) else [
        "P159",
        "P131",
        "P276",
        "P19",
        "P740",
        "P551",
    ]
    langs = ((cfg.get("languages") or {}).get("all")) or ["en", "ru", "uk"]

    examples = []
    weak_label_rows = []
    label_source_counts = Counter()
    for row in rows:
        qid = row.get("qid")
        if not isinstance(qid, str):
            continue

        gold_row = gold.get(qid)
        if gold_row:
            label = gold_row["label"]
            label_source = "researcher_gold"
            regression_required = bool(gold_row.get("regression_required"))
            notes = gold_row.get("notes")
        elif _is_high_confidence_weak_label(row):
            label = _baseline_label_from_row(row)
            label_source = "rule_baseline"
            regression_required = False
            notes = None
            weak_label_rows.append(
                {
                    "qid": qid,
                    "label": label,
                    "source": "rule_baseline",
                    "confidence": 1.0,
                    "rule_margin": abs(int((row.get("pre_label_scores") or {}).get("party1", 0)) - int((row.get("pre_label_scores") or {}).get("party2", 0))),
                    "criteria": ["high_confidence_rule_label"],
                }
            )
        else:
            continue

        rule_context = _rule_context_from_row(row)
        example = {
            "qid": qid,
            "label": label,
            "stage1_label": "other" if label == "other" else "side_related",
            "stage2_label": None if label == "other" else label,
            "text": build_model_text(row, langs, cfg),
            "structured_features": build_structured_feature_dict(
                row,
                cfg,
                party1_ids=party1_ids,
                party2_ids=party2_ids,
                other_hints=other_hints,
                place_country_map=place_country_map,
                place_props=place_props,
                rule_context=rule_context,
            ),
            "metadata": {
                "label_source": label_source,
                "regression_required": regression_required,
                "notes": notes,
                "source_type": ((row.get("source") or {}).get("type")),
                "hint": ((row.get("source") or {}).get("hint")),
            },
        }
        examples.append(example)
        label_source_counts[label_source] += 1

    splits = _split_rows(examples)
    os.makedirs(args.outdir, exist_ok=True)
    for split_name, split_rows in splits.items():
        write_jsonl(os.path.join(args.outdir, f"{split_name}.jsonl"), split_rows)
    write_jsonl(os.path.join(args.outdir, "all_labeled.jsonl"), examples)
    write_jsonl(
        os.path.join(args.outdir, "regression.jsonl"),
        [row for row in examples if (row.get("metadata") or {}).get("regression_required")],
    )
    write_jsonl(os.path.join(args.outdir, "weak_labels.jsonl"), weak_label_rows)
    write_json(
        os.path.join(args.outdir, "build_report.json"),
        {
            "input_classified": args.classified,
            "gold_labels_count": len(gold),
            "weak_labels_count": len(weak_label_rows),
            "written_counts": {k: len(v) for k, v in splits.items()},
            "label_source_counts": dict(label_source_counts),
            "known_gap_qids": sorted(KNOWN_GAP_REFERENCE_EXAMPLES),
        },
    )


if __name__ == "__main__":
    main()
