#!/usr/bin/env python3

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import numpy as np

STAGE1_LABELS = ("other", "side_related")
STAGE2_LABELS = ("party1", "party2", "mixed")
FINAL_LABELS = ("party1", "party2", "mixed", "other")


def _import_sklearn_stack():
    try:
        import joblib
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import classification_report, confusion_matrix, f1_score
    except Exception as exc:  # pragma: no cover - exercised in runtime environments
        raise RuntimeError(
            "Model backend requires working scikit-learn + joblib installation. "
            "Current environment cannot import them."
        ) from exc
    return joblib, DictVectorizer, LogisticRegression, classification_report, confusion_matrix, f1_score


def _import_model_stack():
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except Exception as exc:  # pragma: no cover - exercised in runtime environments
        raise RuntimeError(
            "Model backend requires working torch + transformers installation. "
            "Current environment cannot import them."
        ) from exc
    return torch, AutoModel, AutoTokenizer


def _mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def _device_name(torch):
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def encode_texts(
    texts: List[str],
    *,
    encoder_name: str,
    max_length: int = 256,
    batch_size: int = 8,
) -> np.ndarray:
    torch, AutoModel, AutoTokenizer = _import_model_stack()
    device = _device_name(torch)

    tokenizer = AutoTokenizer.from_pretrained(encoder_name)
    model = AutoModel.from_pretrained(encoder_name)
    model.to(device)
    model.eval()

    outputs: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            hidden = model(**encoded).last_hidden_state
            pooled = _mean_pool(hidden, encoded["attention_mask"])
            outputs.append(pooled.cpu().numpy())

    return np.vstack(outputs) if outputs else np.zeros((0, 768), dtype=np.float32)


def _row_weight(row: dict, gold_weight: float, weak_weight: float) -> float:
    source = ((row.get("metadata") or {}).get("label_source") or "").strip().lower()
    if source == "researcher_gold":
        return gold_weight
    return weak_weight


def _final_label_from_probs(stage1_probs: Dict[str, float], stage2_probs: Dict[str, float]) -> tuple[str, float]:
    if stage1_probs["other"] >= stage1_probs["side_related"]:
        return "other", float(stage1_probs["other"])

    label = max(stage2_probs.items(), key=lambda kv: kv[1])[0]
    confidence = float(stage1_probs["side_related"] * stage2_probs[label])
    return label, confidence


def _apply_generic_entity_constraints(row: dict, label: str, confidence: float, stage1_probs: Dict[str, float], stage2_probs: Dict[str, float]) -> tuple[str, float]:
    """
    Generic post-model calibration rules.

    These are intentionally conflict-agnostic. They encode broad research logic
    that should transfer across conflicts better than QID-specific patches:

    - for person entities, strong direct + place evidence on one side should
      outweigh opposite-side noise that comes only from war-topic wording
    """

    feat = row.get("structured_features") or {}
    is_person = float(feat.get("entity_type_person", 0.0)) > 0.5 or float(feat.get("hint_person", 0.0)) > 0.5
    if not is_person:
        return label, confidence

    p1_direct = float(feat.get("party1_direct_count", 0.0))
    p2_direct = float(feat.get("party2_direct_count", 0.0))
    p1_place = float(feat.get("party1_place_count", 0.0))
    p2_place = float(feat.get("party2_place_count", 0.0))
    p1_text = float(feat.get("text_party1_score", 0.0))
    p2_text = float(feat.get("text_party2_score", 0.0))

    if label == "mixed":
        if p1_direct > 0 and p2_direct == 0 and p1_place > 0 and p2_place == 0 and p2_text <= p1_text:
            return "party1", max(confidence, float(stage1_probs["side_related"] * stage2_probs.get("party1", 0.0)))
        if p2_direct > 0 and p1_direct == 0 and p2_place > 0 and p1_place == 0 and p1_text <= p2_text + 1.0:
            return "party2", max(confidence, float(stage1_probs["side_related"] * stage2_probs.get("party2", 0.0)))

    return label, confidence


@dataclass
class ModelBundle:
    metadata: dict
    vectorizer: object
    stage1_clf: object
    stage2_clf: object


def save_model_bundle(bundle: ModelBundle, artifact_dir: str) -> None:
    joblib, _, _, _, _, _ = _import_sklearn_stack()
    os.makedirs(artifact_dir, exist_ok=True)
    with open(os.path.join(artifact_dir, "metadata.json"), "w", encoding="utf-8") as handle:
        json.dump(bundle.metadata, handle, ensure_ascii=False, indent=2)
    joblib.dump(bundle.vectorizer, os.path.join(artifact_dir, "dict_vectorizer.joblib"))
    joblib.dump(bundle.stage1_clf, os.path.join(artifact_dir, "stage1_clf.joblib"))
    joblib.dump(bundle.stage2_clf, os.path.join(artifact_dir, "stage2_clf.joblib"))


def load_model_bundle(artifact_dir: str) -> ModelBundle:
    joblib, _, _, _, _, _ = _import_sklearn_stack()
    with open(os.path.join(artifact_dir, "metadata.json"), encoding="utf-8") as handle:
        metadata = json.load(handle)
    return ModelBundle(
        metadata=metadata,
        vectorizer=joblib.load(os.path.join(artifact_dir, "dict_vectorizer.joblib")),
        stage1_clf=joblib.load(os.path.join(artifact_dir, "stage1_clf.joblib")),
        stage2_clf=joblib.load(os.path.join(artifact_dir, "stage2_clf.joblib")),
    )


def _stack_features(
    rows: List[dict],
    vectorizer,
    *,
    encoder_name: str,
    max_length: int,
    batch_size: int,
    fit_vectorizer: bool = False,
) -> np.ndarray:
    texts = [row.get("text") or "" for row in rows]
    text_emb = encode_texts(texts, encoder_name=encoder_name, max_length=max_length, batch_size=batch_size)
    struct_dicts = [row.get("structured_features") or {} for row in rows]
    struct_mat = vectorizer.fit_transform(struct_dicts) if fit_vectorizer else vectorizer.transform(struct_dicts)
    struct_mat = np.asarray(struct_mat, dtype=np.float32)
    return np.hstack([text_emb.astype(np.float32), struct_mat])


def train_model_bundle(
    train_rows: List[dict],
    dev_rows: List[dict],
    *,
    encoder_name: str,
    max_length: int,
    batch_size: int,
    feature_schema_version: str,
    gold_weight: float = 8.0,
    weak_weight: float = 1.0,
) -> tuple[ModelBundle, dict]:
    _, DictVectorizer, LogisticRegression, _, _, _ = _import_sklearn_stack()
    vectorizer = DictVectorizer(sparse=False)
    x_train = _stack_features(
        train_rows,
        vectorizer,
        encoder_name=encoder_name,
        max_length=max_length,
        batch_size=batch_size,
        fit_vectorizer=True,
    )
    y_train = [row["label"] for row in train_rows]
    y1_train = [0 if label == "other" else 1 for label in y_train]
    y2_rows = [row for row in train_rows if row["label"] != "other"]
    x2_train = x_train[[idx for idx, row in enumerate(train_rows) if row["label"] != "other"]]
    y2_train = [row["label"] for row in y2_rows]

    w_train = np.asarray([_row_weight(row, gold_weight, weak_weight) for row in train_rows], dtype=np.float32)
    w2_train = np.asarray([_row_weight(row, gold_weight, weak_weight) for row in y2_rows], dtype=np.float32)

    stage1_clf = LogisticRegression(max_iter=4000, class_weight="balanced")
    stage1_clf.fit(x_train, y1_train, sample_weight=w_train)

    stage2_clf = LogisticRegression(max_iter=4000, class_weight="balanced")
    stage2_clf.fit(x2_train, y2_train, sample_weight=w2_train)

    bundle = ModelBundle(
        metadata={
            "encoder_name": encoder_name,
            "max_length": max_length,
            "batch_size": batch_size,
            "feature_schema_version": feature_schema_version,
        },
        vectorizer=vectorizer,
        stage1_clf=stage1_clf,
        stage2_clf=stage2_clf,
    )

    metrics = {}
    if dev_rows:
        metrics = evaluate_model_bundle(bundle, dev_rows)
    return bundle, metrics


def predict_rows(
    bundle: ModelBundle,
    rows: List[dict],
    *,
    confidence_threshold: float = 0.60,
    force_side_related_above: Optional[float] = None,
) -> List[dict]:
    if not rows:
        return []

    x = _stack_features(
        rows,
        bundle.vectorizer,
        encoder_name=bundle.metadata["encoder_name"],
        max_length=int(bundle.metadata["max_length"]),
        batch_size=int(bundle.metadata["batch_size"]),
        fit_vectorizer=False,
    )
    stage1_proba = bundle.stage1_clf.predict_proba(x)
    stage1_classes = list(bundle.stage1_clf.classes_)
    stage2_proba = bundle.stage2_clf.predict_proba(x)
    stage2_classes = list(bundle.stage2_clf.classes_)

    preds = []
    for idx, row in enumerate(rows):
        s1 = {
            "other": float(stage1_proba[idx][stage1_classes.index(0)]),
            "side_related": float(stage1_proba[idx][stage1_classes.index(1)]),
        }
        s2 = {label: float(stage2_proba[idx][stage2_classes.index(label)]) for label in STAGE2_LABELS}
        final_label, final_confidence = _final_label_from_probs(s1, s2)
        final_label, final_confidence = _apply_generic_entity_constraints(row, final_label, final_confidence, s1, s2)

        if force_side_related_above is not None and s1["side_related"] >= force_side_related_above and final_label == "other":
            final_label = max(s2.items(), key=lambda kv: kv[1])[0]
            final_confidence = float(s1["side_related"] * s2[final_label])

        preds.append(
            {
                "qid": row.get("qid"),
                "stage1_label": "other" if s1["other"] >= s1["side_related"] else "side_related",
                "stage1_probs": s1,
                "stage2_label": max(s2.items(), key=lambda kv: kv[1])[0],
                "stage2_probs": s2,
                "final_label": final_label,
                "final_confidence": final_confidence,
                "below_threshold": final_confidence < confidence_threshold,
            }
        )
    return preds


def evaluate_model_bundle(bundle: ModelBundle, rows: List[dict]) -> dict:
    _, _, _, classification_report, confusion_matrix, f1_score = _import_sklearn_stack()
    preds = predict_rows(bundle, rows, confidence_threshold=0.0)
    y_true = [row["label"] for row in rows]
    y_pred = [row["final_label"] for row in preds]

    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(FINAL_LABELS), average="macro", zero_division=0)),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=list(FINAL_LABELS),
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(FINAL_LABELS)).tolist(),
    }
