"""
Reference examples used by both tests and model-data preparation.

These examples come from manually curated researcher judgments.
They are not meant to be a complete labeled dataset. They serve two roles:

1. rule-regression checks for the current baseline
2. gold-label anchors for the first hybrid/model pipeline
"""

SUPPORTED_REFERENCE_EXAMPLES = {
    "Q105038767": "party1",
    "Q100605773": "party2",
    "Q112898425": "party1",
    "Q113687154": "party1",
    "Q111014380": "mixed",
    "Q111014904": "mixed",
    "Q111015252": "mixed",
    "Q111015860": "party2",
    "Q114738445": "party2",
    "Q108306133": "mixed",
    "Q110254389": "mixed",
    "Q111011730": "mixed",
    "Q111195201": "other",
    "Q111362750": "other",
    "Q125208615": "mixed",
    "Q128686808": "mixed",
    "Q114344966": "mixed",
    "Q114565965": "mixed",
    "Q114825840": "mixed",
    "Q111104576": "party2",
    "Q111134609": "mixed",
    "Q111148178": "mixed",
}

KNOWN_GAP_REFERENCE_EXAMPLES = {
    "Q107356545": "party1",
    "Q111103866": "party1",
    "Q111449823": "party1",
    "Q111699282": "other",
    "Q113182796": "party1",
    "Q114436433": "party2",
    "Q116838551": "party2",
    "Q131399616": "party1",
    "Q16389280": "party1",
    "Q19356545": "party2",
    "Q19887803": "mixed",
}

KNOWN_GAP_NOTES = {
    "Q107356545": "Black Sea place evidence resolves to both Russia and Ukraine; location alone should not force mixed.",
    "Q111103866": "Symbol entity; textual co-mention of Russia and Ukraine should not flatten into mixed.",
    "Q111449823": "Pro-Russian separatist affiliation is more important than war-topic mention.",
    "Q111699282": "Third-country response page; should resolve to other rather than mixed.",
    "Q113182796": "Strong Russian structured evidence should outweigh weak Ukraine topic mention.",
    "Q114436433": "Ukrainian person; cross-language war phrase causes spurious Russian text hit.",
    "Q116838551": "Sparse person record; needs model generalization from name/title/context rather than rule default.",
    "Q131399616": "Person with Russia nationality but mixed birthplace/admin signals; primary affiliation matters more than secondary geography.",
    "Q16389280": "Proxy / separatist armed formation; should align with party1 rather than literal mixed country signals.",
    "Q19356545": "Birthplace-only evidence is not enough for person-side attribution.",
    "Q19887803": "Conflict event; single-side location evidence should not collapse to party2.",
}

ALL_REFERENCE_EXAMPLES = {
    **SUPPORTED_REFERENCE_EXAMPLES,
    **KNOWN_GAP_REFERENCE_EXAMPLES,
}


def gold_label_rows():
    """
    Build a minimal gold-label row list for training-data bootstrapping.

    The current design intentionally keeps all known-gap examples as
    regression-required examples. They may still be used in training in the
    first low-resource iteration, but they should always be reported
    separately during evaluation.
    """

    rows = []
    for qid, label in sorted(ALL_REFERENCE_EXAMPLES.items()):
        rows.append(
            {
                "qid": qid,
                "label": label,
                "source": "researcher_gold",
                "regression_required": qid in KNOWN_GAP_REFERENCE_EXAMPLES,
                "notes": KNOWN_GAP_NOTES.get(qid),
            }
        )
    return rows
