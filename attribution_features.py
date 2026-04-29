#!/usr/bin/env python3

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Set


TYPE_BUCKET_ORDER = ("person", "event", "organization", "policy", "media_narrative")


def _normalize_instance_of_map(cfg: dict) -> Dict[str, Set[str]]:
    out: Dict[str, Set[str]] = {}
    hcfg = cfg.get("harvest_hints") if isinstance(cfg.get("harvest_hints"), dict) else {}
    inst_map = hcfg.get("instance_of_map") if isinstance(hcfg.get("instance_of_map"), dict) else {}
    for bucket, qids in inst_map.items():
        if not isinstance(bucket, str) or not isinstance(qids, list):
            continue
        vals = {q for q in qids if isinstance(q, str) and q.startswith("Q")}
        if vals:
            out[bucket.strip().lower()] = vals
    return out


def _iter_sources(entity: dict) -> List[dict]:
    out = []
    primary = entity.get("source")
    if isinstance(primary, dict):
        out.append(primary)
    for src in entity.get("_sources") or []:
        if isinstance(src, dict):
            out.append(src)
    return out


def source_types(entity: dict) -> List[str]:
    vals = []
    for src in _iter_sources(entity):
        src_type = src.get("type")
        if isinstance(src_type, str) and src_type.strip():
            vals.append(src_type.strip().lower())
    return sorted(set(vals))


def effective_hint(entity: dict) -> str:
    hints = []
    for src in _iter_sources(entity):
        hint = src.get("hint")
        if isinstance(hint, str) and hint.strip():
            hints.append(hint.strip().lower())
    if not hints:
        return "unknown"
    for preferred in TYPE_BUCKET_ORDER:
        if preferred in hints:
            return preferred
    return hints[0]


def entity_type_bucket(entity: dict, cfg: dict) -> str:
    instance_ids = {q for q in (entity.get("instance_of") or []) if isinstance(q, str) and q.startswith("Q")}
    inst_map = _normalize_instance_of_map(cfg)
    for bucket in TYPE_BUCKET_ORDER:
        if instance_ids & inst_map.get(bucket, set()):
            return bucket

    hint = effective_hint(entity)
    if hint in TYPE_BUCKET_ORDER:
        return hint
    return "unknown"


def _nonempty_langs(d: Optional[dict], langs: Iterable[str]) -> List[str]:
    if not isinstance(d, dict):
        return []
    out = []
    for lang in langs:
        val = d.get(lang)
        if isinstance(val, str) and val.strip():
            out.append(lang)
    return out


def _format_lang_map_block(prefix: str, d: Optional[dict], langs: Iterable[str], max_items: int = 1) -> List[str]:
    if not isinstance(d, dict):
        return []
    out = []
    for lang in langs:
        val = d.get(lang)
        if isinstance(val, str) and val.strip():
            out.append(f"[{prefix}_{lang}] {val.strip()}")
    return out[: max_items * max(1, len(list(langs)))]


def build_model_text(entity: dict, langs: List[str], cfg: dict, max_aliases_per_lang: int = 5) -> str:
    parts = []

    etype = entity_type_bucket(entity, cfg)
    hint = effective_hint(entity)
    sources = source_types(entity)

    parts.append(f"[TYPE] {etype}")
    parts.append(f"[HINT] {hint}")
    if sources:
        parts.append(f"[SOURCES] {' '.join(sources)}")

    labels = entity.get("labels") if isinstance(entity.get("labels"), dict) else {}
    descs = entity.get("descriptions") if isinstance(entity.get("descriptions"), dict) else {}
    aliases = entity.get("aliases") if isinstance(entity.get("aliases"), dict) else {}
    titles = entity.get("wiki_titles") if isinstance(entity.get("wiki_titles"), dict) else {}

    for lang in langs:
        label = labels.get(lang)
        if isinstance(label, str) and label.strip():
            parts.append(f"[LABEL_{lang}] {label.strip()}")

    for lang in langs:
        desc = descs.get(lang)
        if isinstance(desc, str) and desc.strip():
            parts.append(f"[DESC_{lang}] {desc.strip()}")

    for lang in langs:
        lang_aliases = aliases.get(lang) if isinstance(aliases.get(lang), list) else []
        clean_aliases = [a.strip() for a in lang_aliases if isinstance(a, str) and a.strip()][:max_aliases_per_lang]
        if clean_aliases:
            parts.append(f"[ALIASES_{lang}] {' | '.join(clean_aliases)}")

    for lang in langs:
        title = titles.get(lang)
        if isinstance(title, str) and title.strip():
            parts.append(f"[WIKI_{lang}] {title.strip()}")

    return "\n".join(parts)


def _raw_qid_count(entity: dict, pid: str, target_qids: Set[str]) -> int:
    raw = entity.get("raw_attrib_qids") if isinstance(entity.get("raw_attrib_qids"), dict) else {}
    vals = raw.get(pid) or []
    return sum(1 for q in vals if isinstance(q, str) and q in target_qids)


def _place_country_count(entity: dict, place_props: List[str], place_country_map: Dict[str, Set[str]], target_qids: Set[str]) -> int:
    raw = entity.get("raw_attrib_qids") if isinstance(entity.get("raw_attrib_qids"), dict) else {}
    count = 0
    for pid in place_props:
        for place_qid in raw.get(pid) or []:
            if not isinstance(place_qid, str):
                continue
            countries = place_country_map.get(place_qid, set())
            if countries & target_qids:
                count += 1
    return count


def build_structured_feature_dict(
    entity: dict,
    cfg: dict,
    *,
    party1_ids: Set[str],
    party2_ids: Set[str],
    other_hints: Set[str],
    place_country_map: Dict[str, Set[str]],
    place_props: List[str],
    rule_context: Optional[dict] = None,
) -> dict:
    feat: Dict[str, float] = {}

    hint = effective_hint(entity)
    etype = entity_type_bucket(entity, cfg)
    for key in list(TYPE_BUCKET_ORDER) + ["unknown"]:
        feat[f"hint_{key}"] = 1.0 if hint == key else 0.0
        feat[f"entity_type_{key}"] = 1.0 if etype == key else 0.0

    src_types = set(source_types(entity))
    feat["source_wikidata"] = 1.0 if "wikidata_sparql" in src_types else 0.0
    feat["source_navboxes"] = 1.0 if "wikipedia_navboxes" in src_types else 0.0
    feat["source_categories"] = 1.0 if "wikipedia_categories" in src_types else 0.0

    labels = entity.get("labels") if isinstance(entity.get("labels"), dict) else {}
    descs = entity.get("descriptions") if isinstance(entity.get("descriptions"), dict) else {}
    aliases = entity.get("aliases") if isinstance(entity.get("aliases"), dict) else {}
    langs = (cfg.get("languages") or {}).get("all") or ["en", "ru", "uk"]
    for lang in langs:
        feat[f"has_{lang}_label"] = 1.0 if isinstance(labels.get(lang), str) and labels.get(lang).strip() else 0.0
        feat[f"has_{lang}_desc"] = 1.0 if isinstance(descs.get(lang), str) and descs.get(lang).strip() else 0.0
        feat[f"has_{lang}_alias"] = 1.0 if isinstance(aliases.get(lang), list) and any(isinstance(a, str) and a.strip() for a in aliases.get(lang)) else 0.0

    instance_ids = {q for q in (entity.get("instance_of") or []) if isinstance(q, str) and q.startswith("Q")}
    inst_map = _normalize_instance_of_map(cfg)
    for bucket in TYPE_BUCKET_ORDER:
        feat[f"instance_of_{bucket}"] = 1.0 if instance_ids & inst_map.get(bucket, set()) else 0.0

    direct_country_props = ["P27", "P17", "P495"]
    feat["party1_direct_count"] = float(sum(_raw_qid_count(entity, pid, party1_ids) for pid in direct_country_props))
    feat["party2_direct_count"] = float(sum(_raw_qid_count(entity, pid, party2_ids) for pid in direct_country_props))
    feat["other_direct_count"] = float(sum(_raw_qid_count(entity, pid, other_hints) for pid in direct_country_props))
    feat["party1_place_count"] = float(_place_country_count(entity, place_props, place_country_map, party1_ids))
    feat["party2_place_count"] = float(_place_country_count(entity, place_props, place_country_map, party2_ids))
    feat["other_place_count"] = float(_place_country_count(entity, place_props, place_country_map, other_hints))

    if rule_context:
        score1 = float(rule_context.get("party1_score", 0))
        score2 = float(rule_context.get("party2_score", 0))
        score_other = float(rule_context.get("other_score", 0))
        feat["rule_party1_score"] = score1
        feat["rule_party2_score"] = score2
        feat["rule_other_score"] = score_other
        feat["rule_margin_abs"] = abs(score1 - score2)
        feat["rule_predicts_party1"] = 1.0 if rule_context.get("rule_label") == "party1" else 0.0
        feat["rule_predicts_party2"] = 1.0 if rule_context.get("rule_label") == "party2" else 0.0
        feat["rule_predicts_mixed"] = 1.0 if rule_context.get("rule_label") == "mixed" else 0.0
        feat["rule_predicts_other"] = 1.0 if rule_context.get("rule_label") == "other" else 0.0
        feat["structured_party1_score"] = float(rule_context.get("structured_party1_score", 0))
        feat["structured_party2_score"] = float(rule_context.get("structured_party2_score", 0))
        feat["structured_other_score"] = float(rule_context.get("structured_other_score", 0))
        feat["text_party1_score"] = float(rule_context.get("text_party1_score", 0))
        feat["text_party2_score"] = float(rule_context.get("text_party2_score", 0))
        feat["text_other_score"] = float(rule_context.get("text_other_score", 0))

    return feat
