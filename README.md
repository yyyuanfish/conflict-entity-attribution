# Multilingual Pipeline for Conflict Entity Attribution

Multilingual pipeline for collecting conflict-related entities from Wikidata and Wikipedia, then assigning each entity to one of four research labels:

`party1`, `party2`, `mixed`, or `other`.

The current checked-in configuration is for the Russo-Ukrainian War:

- `party1 = Russia`
- `party2 = Ukraine`
- languages: English, Russian, Ukrainian

The code is meant to be portable. To study another conflict, change `config.json`, add a small gold set, rebuild training data, and retrain the model.

## 🧭 Workflow

![Multilingual Pipeline for Conflict Entity Attribution workflow](docs/workflow.svg)

Classifier used in the current run:

- Backend: `hybrid`
- Rule baseline: transparent keyword and Wikidata-property scoring
- Model backend: [`XLM-RoBERTa-base`](https://huggingface.co/FacebookAI/xlm-roberta-base) text embeddings plus structured Wikidata features
- Decision policy: use the model when `final_confidence >= 0.55`; otherwise fall back to the rule baseline
- Label hierarchy: first separate `other` from conflict-side-related entities, then classify side-related entities as `party1`, `party2`, or `mixed`

The design follows XLM-R for multilingual representation learning ([Conneau et al., 2020](https://aclanthology.org/2020.acl-main.747/)), background knowledge for stance-related classification ([Li et al., 2023](https://aclanthology.org/2023.emnlp-main.972/)), and weak-supervision practice where rules remain useful as baselines or noisy label sources ([Ratner et al., 2020](https://link.springer.com/article/10.1007/s00778-019-00552-1)).

## 🔎 What this project does

1. Harvests entities from three sources:
   - Wikidata SPARQL queries
   - Wikipedia navboxes
   - Wikipedia categories
2. Normalizes all records into one JSONL schema.
3. Adds structured evidence from Wikidata fields such as `P27`, `P17`, `P276`, `P19`.
4. Classifies each entity with a hybrid attribution backend.
5. Produces reports, visualizations, and low-confidence samples for human review.

## 📊 Current output snapshot

The current run contains:

| Item | Count |
|---|---:|
| Classified entities | 4,063 |
| Wikidata SPARQL source rows | 2,664 |
| Wikipedia category source rows | 1,321 |
| Wikipedia navbox source rows | 78 |
| Known gap regression cases fixed | 11 / 11 |
| Low-confidence review samples | 80 |

Current label distribution:

| Label | Count |
|---|---:|
| `party1` | 471 |
| `party2` | 2,731 |
| `mixed` | 447 |
| `other` | 414 |

## ⚙️ Install

From this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

In the original local workspace, you can also use the existing environment:

```bash
cd /Users/yuanyu/Desktop/Russia_Ukrain_War/conflict-entity-attribution
../ru_ua/bin/python -m unittest discover -s tests
```

## ▶️ One-command run

The main entry point is `run_pipeline.py`.

```bash
python run_pipeline.py --config config.json
```

The steps are controlled by `config.json`:

```json
"pipeline": {
  "run": {
    "wikidata": true,
    "navboxes": true,
    "categories": true,
    "attribution": true,
    "visualization": true,
    "manual_review": true
  }
}
```

Turn a step off by setting it to `false`. For example, if the entities are already harvested and you only want to regenerate classification, figures, and manual review:

```json
"pipeline": {
  "run": {
    "wikidata": false,
    "navboxes": false,
    "categories": false,
    "attribution": true,
    "visualization": true,
    "manual_review": true
  }
}
```

## 📁 Main files

| File | Purpose |
|---|---|
| `config.json` | Main project configuration: parties, languages, sources, model, output paths |
| `run_pipeline.py` | Runs the configured workflow in order |
| `harvest_wikidata.py` | Collects Wikidata-related entities |
| `harvest_navboxes.py` | Collects Wikipedia navbox entities |
| `harvest_categories.py` | Collects Wikipedia category entities |
| `pipeline_common.py` | Shared IO, schema, Wikidata, and config helpers |
| `wikipedia_common.py` | Shared Wikipedia API helpers |
| `attribution.py` | Rule/model/hybrid attribution backend |
| `attribution_features.py` | Builds model text and structured features |
| `attribution_model.py` | XLM-R encoder + structured-feature classifier helpers |
| `build_training_data.py` | Builds gold/weak-label train/dev/test JSONL files |
| `train_attribution_model.py` | Trains the attribution model |
| `evaluate_attribution_model.py` | Evaluates model artifacts and known regression cases |
| `visualization.py` | Builds plots, Venn diagrams, heatmaps, and reports |
| `sample_low_confidence_review.py` | Creates a CSV queue for manual review |
| `evaluate_manual_review.py` | Evaluates manually filled review CSV files |

`ru_ua_only/` contains older Russo-Ukrainian-specific scripts. They are kept for reference, but the main workflow is the config-driven code in the project root.

## 📦 Outputs

Important generated files:

| Path | Meaning |
|---|---|
| `data/entities/wikidata_entities.jsonl` | Entities harvested from Wikidata |
| `data/entities/navboxes_entities.jsonl` | Entities harvested from Wikipedia navboxes |
| `data/entities/categories_entities.jsonl` | Entities harvested from Wikipedia categories |
| `data/classified_entities.jsonl` | Main classified entity file |
| `data/attribution_scores.jsonl` | Compact audit log with scores and model details |
| `data/classified_report.json` | Classification summary |
| `data/visualization/` | Figures, heatmaps, tables, and visualization report |
| `data/model_artifacts/attribution_xlmr/` | Trained model artifacts and model reports |
| `data/manual_review/low_confidence_review.csv` | Human review sheet |

## 🧠 Classification backend

`classification.backend` in `config.json` supports three modes:

| Backend | Use case |
|---|---|
| `rule` | Transparent baseline; useful for debugging |
| `model` | Model-only prediction |
| `hybrid` | Recommended mode: model first, rule fallback if confidence is low |

The current model uses:

- multilingual text from labels, descriptions, aliases, and wiki titles
- structured Wikidata features
- two-stage classification:
  - stage 1: `other` vs conflict-side-related
  - stage 2: `party1` vs `party2` vs `mixed`

The rule system remains useful as a baseline and weak supervision source.

## 🧪 Training and regression checks

Build training data:

```bash
python build_training_data.py \
  --config config.json \
  --classified data/classified_entities.jsonl \
  --gold-labels data/training/gold_labels.jsonl \
  --outdir data/training
```

Train the model:

```bash
python train_attribution_model.py \
  --config config.json \
  --train data/training/all_labeled.jsonl \
  --dev data/training/dev.jsonl \
  --artifact-dir data/model_artifacts/attribution_xlmr
```

Evaluate the known regression cases:

```bash
python evaluate_attribution_model.py \
  --artifact-dir data/model_artifacts/attribution_xlmr \
  --data data/training/regression.jsonl \
  --report data/model_artifacts/attribution_xlmr/regression_report.json
```

Current regression result:

```text
known_gap_accuracy = 1.0
known_gap_results = 11 / 11 correct
```

This is a regression check on 11 manually curated difficult cases that were previously known to fail. `known_gap_accuracy = 1.0` means all 11 of these cases are now classified correctly. It does not mean the whole dataset is 100% accurate, because this set is small and deliberately non-random.

## 📝 Manual review

Low-confidence review is the human-in-the-loop part of the project.

Generate a review sheet:

```bash
python sample_low_confidence_review.py \
  --classified data/classified_entities.jsonl \
  --outdir data/manual_review \
  --threshold 0.75 \
  --per-label 20
```

This writes:

- `data/manual_review/low_confidence_review.csv`
- `data/manual_review/low_confidence_review.jsonl`
- `data/manual_review/low_confidence_review_report.json`

Fill the `manual_label` column in the CSV with one of:

```text
party1
party2
mixed
other
```

Then evaluate the reviewed sample:

```bash
python evaluate_manual_review.py \
  --review-csv data/manual_review/low_confidence_review.csv \
  --report data/manual_review/low_confidence_review_eval.json
```

The evaluator reports reviewed-sample accuracy, per-predicted-label precision, a confusion matrix, low-confidence error rate, and Cohen's kappa if a second annotator column is present.

Important: this low-confidence sample is for finding likely errors. It should not be used as an unbiased estimate of whole-dataset accuracy.

## 🎨 Visualizations

`visualization.py` writes plots and tables to `data/visualization/`.

Useful files:

| File | Meaning |
|---|---|
| `attribution_counts.png` | Count of `party1`, `party2`, `mixed`, `other` |
| `classified_language_coverage.png` | Language coverage after classification |
| `classified_source_presence.png` | Source overlap after merging |
| `hint_attribution_heatmap.png` | Hint type × attribution count |
| `hint_attribution_heatmap_row_normalized.png` | Row-normalized version of the heatmap |
| `venn_wikipedia_pages_by_language.png` | Wikipedia page overlap across en/ru/uk |
| `venn_wikidata_labels_by_language.png` | Wikidata label overlap across en/ru/uk |
| `unknown_hint_reason_counts.png` | Breakdown of unknown-hint entities |

Normalization note:

- Count heatmaps show raw counts.
- Row-normalized heatmaps show percentages within each row. Use these when comparing distributions across rows with different sizes.

## ✅ Tests

Run all tests:

```bash
python -m unittest discover -s tests
```

Latest local sanity check:

```text
54 tests passed; 1 expected failure is intentional.
```

The expected failure documents a known limitation of the transparent rule baseline. The hybrid backend is evaluated separately through the regression checks above.

## 🌍 Porting to another conflict

To reuse this for another war or political conflict:

1. Change `conflicting_parties` in `config.json`.
2. Change `navbox_seed_url`, `navbox_names`, `category_names`, and `wikidata.seed_qids`.
3. Add a small `data/training/gold_labels.jsonl` for the new conflict.
4. Rebuild training data.
5. Retrain the model.
6. Run regression checks and low-confidence manual review.

The scripts avoid hardcoding Russia/Ukraine in the main workflow. The current config and current data are Russo-Ukrainian War specific.
