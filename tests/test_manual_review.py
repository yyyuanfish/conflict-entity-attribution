import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock


PIPELINE_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import evaluate_manual_review
import sample_low_confidence_review


def _row(qid, label, confidence, rule_label=None, fallback=False):
    return {
        "qid": qid,
        "attribution": label,
        "labels": {"en": f"Entity {qid}"},
        "descriptions": {"en": "description"},
        "source": {"type": "wikidata_sparql", "hint": "unknown"},
        "instance_of": ["Q5"],
        "sitelinks": {"enwiki": "https://example.org"},
        "attribution_detail": {
            "model": {
                "final_confidence": confidence,
                "rule_label": rule_label or label,
                "used_rule_fallback": fallback,
            }
        },
    }


class LowConfidenceReviewTests(unittest.TestCase):
    def test_select_review_sample_keeps_per_label_lowest_risk_rows(self):
        # Verify the review queue is balanced by predicted label and prioritizes low-confidence rows.
        rows = [
            _row("Q1", "party1", 0.20),
            _row("Q2", "party1", 0.90),
            _row("Q3", "party2", 0.30),
            _row("Q4", "party2", 0.95),
            _row("Q5", "mixed", 0.40),
            _row("Q6", "mixed", 0.99),
            _row("Q7", "other", 0.50),
            _row("Q8", "other", 0.98),
        ]

        selected = sample_low_confidence_review.select_review_sample(rows, threshold=0.75, per_label=1)

        self.assertEqual([row["qid"] for row in selected], ["Q1", "Q3", "Q5", "Q7"])

    def test_build_report_marks_lowest_confidence_fillers(self):
        # Verify the sampler still returns representative rows when none are below threshold.
        rows = [
            _row("Q1", "party1", 0.90),
            _row("Q2", "party1", 0.95),
        ]

        selected = sample_low_confidence_review.select_review_sample(rows, threshold=0.75, per_label=1)
        report = sample_low_confidence_review.build_report(rows, selected, threshold=0.75, per_label=1)

        self.assertEqual([row["qid"] for row in selected], ["Q1"])
        self.assertEqual(report["selected_reason_counts"]["lowest_confidence_fill"], 1)

    def test_review_row_marks_disagreement_and_fallback_reasons(self):
        # Verify rule/model disagreement and rule fallback are visible to the annotator.
        row = _row("Q9", "party1", 0.80, rule_label="mixed", fallback=True)

        review = sample_low_confidence_review._review_row(row, threshold=0.75)

        self.assertIn("rule_fallback", review["sample_reason"])
        self.assertIn("model_rule_disagreement", review["sample_reason"])
        self.assertEqual(review["manual_label"], "")

    def test_evaluate_review_rows_reports_accuracy_and_low_confidence_error_rate(self):
        # Verify manually filled labels are compared against model predictions.
        rows = [
            {
                "qid": "Q1",
                "predicted_attribution": "party1",
                "manual_label": "party1",
                "final_confidence": "0.70",
                "sample_reason": "below_threshold",
            },
            {
                "qid": "Q2",
                "predicted_attribution": "party2",
                "manual_label": "mixed",
                "final_confidence": "0.60",
                "sample_reason": "below_threshold",
            },
            {
                "qid": "Q3",
                "predicted_attribution": "other",
                "manual_label": "",
                "final_confidence": "0.50",
                "sample_reason": "below_threshold",
            },
        ]

        report = evaluate_manual_review.evaluate_review_rows(rows, threshold=0.75)

        self.assertEqual(report["reviewed_count"], 2)
        self.assertEqual(report["unreviewed_count"], 1)
        self.assertEqual(report["accuracy"], 0.5)
        self.assertEqual(report["low_confidence"]["error_rate"], 0.5)
        self.assertEqual(report["confusion_matrix"]["mixed"]["party2"], 1)

    def test_evaluate_review_rows_reports_cohen_kappa_for_second_annotator(self):
        # Verify optional second annotator labels produce an inter-annotator agreement score.
        rows = [
            {"predicted_attribution": "party1", "manual_label": "party1", "manual_label_2": "party1"},
            {"predicted_attribution": "party2", "manual_label": "party2", "manual_label_2": "mixed"},
        ]

        report = evaluate_manual_review.evaluate_review_rows(rows, threshold=0.75)

        self.assertAlmostEqual(report["cohen_kappa"], 1 / 3)

    def test_sample_script_writes_csv_jsonl_and_report(self):
        # Verify the sampler CLI writes the three files expected by the manual-review workflow.
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            classified = tmp / "classified.jsonl"
            classified.write_text(
                "\n".join(
                    [
                        json.dumps(_row("Q1", "party1", 0.40)),
                        json.dumps(_row("Q2", "party2", 0.45)),
                        json.dumps(_row("Q3", "mixed", 0.50)),
                        json.dumps(_row("Q4", "other", 0.55)),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            with mock.patch.object(
                sys,
                "argv",
                [
                    "sample_low_confidence_review.py",
                    "--classified",
                    str(classified),
                    "--outdir",
                    str(tmp / "review"),
                    "--threshold",
                    "0.75",
                    "--per-label",
                    "1",
                ],
            ):
                sample_low_confidence_review.main()

            self.assertTrue((tmp / "review" / "low_confidence_review.csv").exists())
            self.assertTrue((tmp / "review" / "low_confidence_review.jsonl").exists())
            self.assertTrue((tmp / "review" / "low_confidence_review_report.json").exists())

    def test_evaluate_script_writes_report_from_review_csv(self):
        # Verify the evaluator CLI can consume a manually filled CSV and write JSON metrics.
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            review_csv = tmp / "review.csv"
            review_csv.write_text(
                "qid,predicted_attribution,manual_label,final_confidence,sample_reason\n"
                "Q1,party1,party1,0.7,below_threshold\n",
                encoding="utf-8",
            )
            report_path = tmp / "report.json"

            with mock.patch.object(
                sys,
                "argv",
                [
                    "evaluate_manual_review.py",
                    "--review-csv",
                    str(review_csv),
                    "--report",
                    str(report_path),
                ],
            ):
                evaluate_manual_review.main()

            self.assertIn('"accuracy": 1.0', report_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
