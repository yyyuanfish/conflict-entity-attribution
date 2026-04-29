import json
import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock


PIPELINE_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import evaluate_attribution_model
import reference_examples
import train_attribution_model


class ModelTrainingEvalScriptTests(unittest.TestCase):
    def test_train_script_uses_config_and_writes_train_report(self):
        # Verify training CLI wiring without loading the real encoder stack.
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            config = tmp / "config.json"
            train = tmp / "train.jsonl"
            dev = tmp / "dev.jsonl"
            artifact_dir = tmp / "artifacts"
            config.write_text(
                json.dumps(
                    {
                        "classification": {
                            "model": {
                                "encoder_name": "test-encoder",
                                "max_length": 64,
                                "batch_size": 2,
                                "feature_schema_version": "test-v1",
                                "gold_weight": 9.0,
                                "weak_weight": 0.5,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            train.write_text('{"qid":"Q1","label":"party1"}\n', encoding="utf-8")
            dev.write_text('{"qid":"Q2","label":"other"}\n', encoding="utf-8")
            bundle = SimpleNamespace(metadata={"encoder_name": "test-encoder"})

            with mock.patch.object(
                sys,
                "argv",
                [
                    "train_attribution_model.py",
                    "--config",
                    str(config),
                    "--train",
                    str(train),
                    "--dev",
                    str(dev),
                    "--artifact-dir",
                    str(artifact_dir),
                ],
            ), mock.patch(
                "train_attribution_model.train_model_bundle",
                return_value=(bundle, {"macro_f1": 1.0}),
            ) as train_mock, mock.patch("train_attribution_model.save_model_bundle") as save_mock:
                train_attribution_model.main()

            train_mock.assert_called_once()
            kwargs = train_mock.call_args.kwargs
            self.assertEqual(kwargs["encoder_name"], "test-encoder")
            self.assertEqual(kwargs["max_length"], 64)
            self.assertEqual(kwargs["batch_size"], 2)
            self.assertEqual(kwargs["feature_schema_version"], "test-v1")
            self.assertEqual(kwargs["gold_weight"], 9.0)
            self.assertEqual(kwargs["weak_weight"], 0.5)
            save_mock.assert_called_once_with(bundle, str(artifact_dir))

            report = json.loads((artifact_dir / "train_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["train_rows"], 1)
            self.assertEqual(report["dev_rows"], 1)
            self.assertEqual(report["encoder_name"], "test-encoder")

    def test_evaluate_script_writes_known_gap_results(self):
        # Verify regression evaluation joins predictions back to known gold QIDs.
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            data = tmp / "regression.jsonl"
            report = tmp / "regression_report.json"
            data.write_text(
                '{"qid":"Q107356545","label":"party1"}\n'
                '{"qid":"Q111699282","label":"other"}\n',
                encoding="utf-8",
            )

            with mock.patch.object(
                sys,
                "argv",
                [
                    "evaluate_attribution_model.py",
                    "--artifact-dir",
                    str(tmp / "artifacts"),
                    "--data",
                    str(data),
                    "--report",
                    str(report),
                ],
            ), mock.patch("evaluate_attribution_model.load_model_bundle", return_value=object()), \
                    mock.patch("evaluate_attribution_model.evaluate_model_bundle", return_value={"macro_f1": 1.0}), \
                    mock.patch(
                        "evaluate_attribution_model.predict_rows",
                        return_value=[
                            {"qid": "Q107356545", "final_label": "party1", "final_confidence": 0.9},
                            {"qid": "Q111699282", "final_label": "other", "final_confidence": 0.8},
                        ],
                    ):
                evaluate_attribution_model.main()

            payload = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(payload["known_gap_accuracy"], 1.0)
            self.assertTrue(payload["known_gap_results"]["Q107356545"]["correct"])
            self.assertTrue(payload["known_gap_results"]["Q111699282"]["correct"])

    def test_reference_examples_keep_known_gap_rows_regression_required(self):
        # Verify manually curated known-gap examples remain protected regression cases.
        rows = {row["qid"]: row for row in reference_examples.gold_label_rows()}

        for qid, label in reference_examples.KNOWN_GAP_REFERENCE_EXAMPLES.items():
            with self.subTest(qid=qid):
                self.assertEqual(rows[qid]["label"], label)
                self.assertTrue(rows[qid]["regression_required"])


if __name__ == "__main__":
    unittest.main()
