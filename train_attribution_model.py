#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os

from attribution_model import save_model_bundle, train_model_bundle
from pipeline_common import read_json, read_jsonl, write_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--artifact-dir", required=True)
    args = ap.parse_args()

    cfg = read_json(args.config)
    ccfg = cfg.get("classification") if isinstance(cfg.get("classification"), dict) else {}
    mcfg = ccfg.get("model") if isinstance(ccfg.get("model"), dict) else {}

    train_rows = read_jsonl(args.train)
    dev_rows = read_jsonl(args.dev) if os.path.exists(args.dev) else []

    bundle, metrics = train_model_bundle(
        train_rows,
        dev_rows,
        encoder_name=mcfg.get("encoder_name", "xlm-roberta-base"),
        max_length=int(mcfg.get("max_length", 256)),
        batch_size=int(mcfg.get("batch_size", 8)),
        feature_schema_version=mcfg.get("feature_schema_version", "v1"),
        gold_weight=float(mcfg.get("gold_weight", 8.0)),
        weak_weight=float(mcfg.get("weak_weight", 1.0)),
    )
    save_model_bundle(bundle, args.artifact_dir)

    write_json(
        os.path.join(args.artifact_dir, "train_report.json"),
        {
            "train_rows": len(train_rows),
            "dev_rows": len(dev_rows),
            "artifact_dir": args.artifact_dir,
            "encoder_name": bundle.metadata["encoder_name"],
            "metrics": metrics,
        },
    )


if __name__ == "__main__":
    main()
