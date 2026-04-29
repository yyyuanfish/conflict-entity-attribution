import pathlib
import sys
import unittest

PIPELINE_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from attribution_features import build_model_text, build_structured_feature_dict, entity_type_bucket, effective_hint


class AttributionFeatureTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {
            "languages": {"all": ["en", "ru", "uk"]},
            "harvest_hints": {
                "instance_of_map": {
                    "person": ["Q5"],
                    "event": ["Q178561"],
                    "organization": ["Q43229"],
                    "policy": ["Q7163"],
                    "media_narrative": ["Q215080"],
                }
            },
        }

    def test_entity_type_bucket_prefers_instance_of_map(self):
        entity = {
            "instance_of": ["Q5"],
            "source": {"hint": "event"},
        }
        self.assertEqual(entity_type_bucket(entity, self.cfg), "person")

    def test_build_model_text_includes_multilingual_fields_and_metadata(self):
        entity = {
            "source": {"type": "wikidata_sparql", "hint": "person"},
            "labels": {"en": "Vitalii Skakun", "uk": "Скакун Віталій Володимирович"},
            "descriptions": {"en": "Ukrainian military figure", "uk": "український військовик"},
            "aliases": {"en": ["Vitalii Volodymyrovych Skakun"], "uk": ["Віталій Скакун"]},
            "wiki_titles": {"en": "Vitalii Skakun", "uk": "Скакун Віталій Володимирович"},
            "instance_of": ["Q5"],
        }

        text = build_model_text(entity, ["en", "uk"], self.cfg)

        self.assertIn("[TYPE] person", text)
        self.assertIn("[HINT] person", text)
        self.assertIn("[SOURCES] wikidata_sparql", text)
        self.assertIn("[LABEL_en] Vitalii Skakun", text)
        self.assertIn("[DESC_uk] український військовик", text)
        self.assertIn("[ALIASES_en] Vitalii Volodymyrovych Skakun", text)
        self.assertIn("[WIKI_uk] Скакун Віталій Володимирович", text)

    def test_build_structured_feature_dict_captures_direct_place_and_rule_context(self):
        entity = {
            "source": {"type": "wikipedia_navboxes", "hint": "event"},
            "_sources": [{"type": "wikidata_sparql", "hint": "event"}],
            "instance_of": ["Q178561"],
            "labels": {"en": "Battle of Example"},
            "descriptions": {"en": "battle"},
            "raw_attrib_qids": {
                "P27": ["Q212"],
                "P17": [],
                "P495": [],
                "P276": ["Q_KYIV"],
                "P19": [],
                "P159": [],
                "P131": [],
                "P740": [],
                "P551": [],
            },
        }
        feat = build_structured_feature_dict(
            entity,
            self.cfg,
            party1_ids={"Q159"},
            party2_ids={"Q212"},
            other_hints={"Q28"},
            place_country_map={"Q_KYIV": {"Q212"}},
            place_props=["P276", "P19"],
            rule_context={
                "rule_label": "party2",
                "party1_score": 0,
                "party2_score": 6,
                "other_score": 0,
                "structured_party1_score": 0,
                "structured_party2_score": 4,
                "structured_other_score": 0,
                "text_party1_score": 0,
                "text_party2_score": 2,
                "text_other_score": 0,
                "other_country_guess_qid": None,
                "other_country_guess_score": 0,
            },
        )

        self.assertEqual(feat["hint_event"], 1.0)
        self.assertEqual(feat["entity_type_event"], 1.0)
        self.assertEqual(feat["source_wikidata"], 1.0)
        self.assertEqual(feat["source_navboxes"], 1.0)
        self.assertEqual(feat["party2_direct_count"], 1.0)
        self.assertEqual(feat["party2_place_count"], 1.0)
        self.assertEqual(feat["rule_party2_score"], 6.0)
        self.assertEqual(feat["rule_predicts_party2"], 1.0)
        self.assertNotIn("other_country_guess_present", feat)
        self.assertNotIn("other_country_guess_score", feat)
