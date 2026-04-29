import pathlib
import json
import sys
import tempfile
import unittest
from unittest import mock


PIPELINE_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import run_pipeline


class PipelineResolutionTests(unittest.TestCase):
    def test_resolve_entity_files_applies_visualization_overrides(self):
        # Verify entity file names come from visualization.entity_files when configured.
        cfg = {
            "visualization": {
                "entity_files": {
                    "wikidata": "wd_custom.jsonl",
                    "categories": "cat_custom.jsonl",
                }
            }
        }

        resolved = run_pipeline._resolve_entity_files(cfg)

        self.assertEqual(
            resolved,
            {
                "wikidata": "wd_custom.jsonl",
                "navboxes": "navboxes_entities.jsonl",
                "categories": "cat_custom.jsonl",
            },
        )

    def test_resolve_pipeline_resolves_relative_paths_and_run_flags(self):
        # Verify relative pipeline paths are anchored at the config location and run flags are respected.
        cfg = {
            "visualization": {
                "entity_files": {
                    "navboxes": "nav_custom.jsonl",
                }
            },
            "pipeline": {
                "run": {
                    "wikidata": False,
                    "navboxes": True,
                    "categories": False,
                    "attribution": True,
                    "visualization": True,
                    "manual_review": True,
                },
                "paths": {
                    "entities_folder": "outputs/entities",
                    "classified_output": "outputs/classified.jsonl",
                    "attribution_jsonl_output": "outputs/audit.jsonl",
                    "classified_report": "outputs/classified_report.json",
                    "visualization_outdir": "outputs/figures",
                    "visualization_report": "/tmp/custom_report.json",
                    "manual_review_outdir": "outputs/manual_review",
                },
                "manual_review": {
                    "threshold": 0.8,
                    "per_label": 7,
                },
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = pathlib.Path(tmpdir) / "config.json"
            config_path.write_text("{}", encoding="utf-8")

            resolved = run_pipeline._resolve_pipeline(cfg, str(config_path))

        expected_base = pathlib.Path(tmpdir) / "outputs"
        self.assertEqual(
            resolved["run"],
            {
                "wikidata": False,
                "navboxes": True,
                "categories": False,
                "attribution": True,
                "visualization": True,
                "manual_review": True,
            },
        )
        self.assertEqual(str(expected_base / "entities"), resolved["paths"]["entities_folder"])
        self.assertEqual(str(expected_base / "entities" / "wikidata_entities.jsonl"), resolved["paths"]["wikidata_output"])
        self.assertEqual(str(expected_base / "entities" / "nav_custom.jsonl"), resolved["paths"]["navboxes_output"])
        self.assertEqual(str(expected_base / "entities" / "categories_entities.jsonl"), resolved["paths"]["categories_output"])
        self.assertEqual("custom_report.json", resolved["paths"]["visualization_report"])
        self.assertEqual(str(expected_base / "manual_review"), resolved["paths"]["manual_review_outdir"])
        self.assertEqual(0.8, resolved["manual_review"]["threshold"])
        self.assertEqual(7, resolved["manual_review"]["per_label"])

    def test_run_step_invokes_subprocess_with_cwd_and_check(self):
        # Verify step execution forwards cwd and always runs subprocesses in checked mode.
        with mock.patch("run_pipeline.subprocess.run") as run_mock:
            run_pipeline._run_step("Step X", ["python", "script.py"], cwd="/tmp/pipeline")

        run_mock.assert_called_once_with(["python", "script.py"], cwd="/tmp/pipeline", check=True)

    def test_main_runs_manual_review_step_when_enabled(self):
        # Verify the one-command runner can trigger the manual-review sampler from config only.
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = pathlib.Path(tmpdir) / "config.json"
            cfg = {
                "pipeline": {
                    "run": {
                        "wikidata": False,
                        "navboxes": False,
                        "categories": False,
                        "attribution": False,
                        "visualization": False,
                        "manual_review": True,
                    },
                    "paths": {
                        "classified_output": "classified.jsonl",
                        "manual_review_outdir": "manual_review",
                    },
                    "manual_review": {
                        "threshold": 0.76,
                        "per_label": 3,
                        "csv_name": "review.csv",
                        "jsonl_name": "review.jsonl",
                        "report_name": "review_report.json",
                    },
                    "logging": {
                        "enabled": False,
                    },
                }
            }
            config_path.write_text(json.dumps(cfg), encoding="utf-8")

            with mock.patch.object(sys, "argv", ["run_pipeline.py", "--config", str(config_path)]), \
                    mock.patch("run_pipeline.subprocess.run") as run_mock:
                run_pipeline.main()

        run_mock.assert_called_once()
        cmd = run_mock.call_args.args[0]
        self.assertIn("sample_low_confidence_review.py", cmd)
        self.assertIn("--threshold", cmd)
        self.assertIn("0.76", cmd)
        self.assertIn("--per-label", cmd)
        self.assertIn("3", cmd)


if __name__ == "__main__":
    unittest.main()
