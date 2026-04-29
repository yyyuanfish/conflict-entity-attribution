import pathlib
import sys
import unittest

PIPELINE_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import attribution


class AttributionBackendConfigTests(unittest.TestCase):
    def test_resolve_model_backend_config_normalizes_relative_paths(self):
        ccfg = {
            "backend": "hybrid",
            "model": {
                "artifact_dir": "data/model_artifacts/attribution_xlmr",
                "encoder_name": "xlm-roberta-base",
                "max_length": 320,
                "batch_size": 4,
                "confidence_threshold": 0.7,
                "fallback_to_rules": True,
                "feature_schema_version": "v2",
            },
        }

        cfg = attribution._resolve_model_backend_config(ccfg, str(PIPELINE_DIR / "config.json"))
        self.assertEqual(cfg["backend"], "hybrid")
        self.assertTrue(cfg["artifact_dir"].endswith("conflict-entity-attribution/data/model_artifacts/attribution_xlmr"))
        self.assertEqual(cfg["encoder_name"], "xlm-roberta-base")
        self.assertEqual(cfg["max_length"], 320)
        self.assertEqual(cfg["batch_size"], 4)
        self.assertEqual(cfg["confidence_threshold"], 0.7)

    def test_resolve_model_backend_config_falls_back_to_rule_backend(self):
        cfg = attribution._resolve_model_backend_config({"backend": "not-real"}, str(PIPELINE_DIR / "config.json"))
        self.assertEqual(cfg["backend"], "rule")
