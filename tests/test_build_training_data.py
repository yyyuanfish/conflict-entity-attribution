import pathlib
import sys
import unittest

PIPELINE_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import build_training_data


class BuildTrainingDataTests(unittest.TestCase):
    def test_baseline_label_prefers_rule_baseline_over_final_hybrid_label(self):
        row = {
            "attribution": "party1",
            "attribution_detail": {
                "rule_baseline": {
                    "label": "mixed",
                    "used_as_fallback": False,
                }
            },
        }

        self.assertEqual(build_training_data._baseline_label_from_row(row), "mixed")

    def test_rule_context_uses_rule_baseline_label_when_present(self):
        row = {
            "attribution": "party2",
            "attribution_detail": {
                "scores": {"party1": 1, "party2": 3, "other": 0},
                "structured_scores": {"party1": 0, "party2": 2, "other": 0},
                "text_scores": {"party1": 1, "party2": 1, "other": 0},
                "rule_baseline": {"label": "mixed"},
            },
        }

        ctx = build_training_data._rule_context_from_row(row)
        self.assertEqual(ctx["rule_label"], "mixed")
        self.assertEqual(ctx["party2_score"], 3)

