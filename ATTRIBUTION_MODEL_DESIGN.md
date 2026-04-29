# Attribution Model Upgrade Design

## Goal

Replace the current rule-only attribution decision in `conflict-entity-attribution/attribution.py` with a production-facing hybrid system:

- keep the current rule system as a baseline and weak-supervision source
- make the primary classifier `XLM-R-base + structured Wikidata features`
- use hierarchical classification instead of one flat 4-way rule decision
- preserve the current JSONL/report outputs so `visualization.py` and existing downstream analysis still work

Target labels stay the same:

- `party1`
- `party2`
- `mixed`
- `other`

## Design Principles

1. Do not break the current harvest pipeline.
2. Do not delete the current rule functions. Reuse them as features and fallback logic.
3. Keep the current `run_pipeline.py` step order unchanged.
4. Keep the current output schema backward-compatible enough that current visualization and most tests continue to work.
5. Add the model as a new backend, not as a separate disconnected system.

## What Stays Unchanged

These scripts should stay functionally unchanged:

- `harvest_wikidata.py`
- `harvest_navboxes.py`
- `harvest_categories.py`
- `wikipedia_common.py`
- `pipeline_common.py`
- most of `run_pipeline.py`
- most of `visualization.py`

Reason:

- the three harvesters already produce the unified entity JSONL schema needed by the model
- `pipeline_common.py` already handles merge, normalization, IO, and config resolution
- `visualization.py` already reads only the final `attribution` label plus a few audit fields
- `run_pipeline.py` already has the correct orchestration order:
  1. harvest
  2. attribution
  3. visualization

## What Changes

The main change is in `attribution.py`.

Today it does:

1. merge harvested rows
2. compute rule scores
3. call `decide_label(...)`
4. write `classified_entities.jsonl`

The new version should do:

1. merge harvested rows
2. compute the current rule scores
3. build text input for `XLM-R-base`
4. build structured feature vector
5. run hierarchical model inference
6. optionally fall back to rules if model confidence is too low
7. write the same main outputs, with extra model audit fields

## Recommended File Layout

Keep the current flat script layout and add a few focused modules:

- `attribution.py`
  - remains the main pipeline entrypoint for attribution
  - becomes the inference orchestrator
- `attribution_model.py`
  - PyTorch/Transformers model definition and inference helpers
- `attribution_features.py`
  - builds text inputs and structured feature tensors
- `build_training_data.py`
  - converts harvested/classified data plus gold labels into train/dev/test JSONL
- `train_attribution_model.py`
  - trains the hierarchical classifier
- `evaluate_attribution_model.py`
  - evaluates model checkpoints against dev/test sets

Recommended artifact directories:

- `data/training/`
- `data/model_artifacts/attribution_xlmr/`

## Detailed Role of Each Script

### `attribution.py`

This should remain the script called by `run_pipeline.py`.

New responsibilities:

- read config
- load merged entity rows
- compute current rule features with the existing functions:
  - `text_score`
  - `structured_score`
  - `guess_other_country`
- choose backend:
  - `rule`
  - `model`
  - `hybrid`
- if backend is `model` or `hybrid`, load trained artifacts from disk
- produce final label and write the same output files as today

What should stay inside `attribution.py`:

- current rule-based functions that already have tests
- current CLI interface
- current output writing logic

What should stop living only in `decide_label(...)`:

- the full final decision logic

`decide_label(...)` should remain for:

- baseline mode
- compatibility
- fallback mode
- testing the current rule system

### `attribution_features.py`

This module should build two things per entity:

1. model text input
2. structured feature vector

Suggested functions:

- `build_model_text(entity, langs, max_aliases_per_lang=5) -> str`
- `build_structured_feature_dict(entity, rule_scores, config) -> dict`
- `vectorize_structured_features(feature_dict, schema) -> np.ndarray`
- `entity_type_bucket(entity, config) -> str`

### `attribution_model.py`

This module should define:

- tokenizer loading
- `XLM-R-base` encoder loading
- structured feature projection layer
- hierarchical prediction heads

Suggested components:

- `HierarchicalAttributionModel(nn.Module)`
- `load_model_bundle(artifact_dir)`
- `predict_one(...)`
- `predict_batch(...)`

### `build_training_data.py`

This script should:

1. read harvested source rows and/or merged classified rows
2. attach gold labels where available
3. attach weak labels from the rule system where confidence is high
4. split into train/dev/test by QID
5. write model-ready JSONL

### `train_attribution_model.py`

This script should:

1. load train/dev JSONL
2. build tokenizer and feature schema
3. train stage 1 and stage 2 jointly
4. save model artifacts and metrics

### `evaluate_attribution_model.py`

This script should:

1. load model checkpoint
2. run prediction on dev or test
3. compare against the rule baseline
4. write evaluation reports

## Recommended Data Layout

### Gold labels

Store manually reviewed labels in:

- `data/training/gold_labels.jsonl`

Suggested row format:

```json
{
  "qid": "Q111015252",
  "label": "mixed",
  "split": "test",
  "source": "researcher_gold",
  "notes": "Battle/event entity; location alone should not force party2."
}
```

### Weak labels

Store weak labels in:

- `data/training/weak_labels.jsonl`

Suggested row format:

```json
{
  "qid": "Q111015860",
  "label": "party2",
  "source": "rule_baseline",
  "confidence": 0.95,
  "rule_margin": 6,
  "criteria": ["P27=party2", "P19->party2", "no_cross_party_hits"]
}
```

### Model-ready examples

Store model-ready examples in:

- `data/training/train.jsonl`
- `data/training/dev.jsonl`
- `data/training/test.jsonl`

Suggested row format:

```json
{
  "qid": "Q111015252",
  "label": "mixed",
  "stage1_label": "side_related",
  "stage2_label": "mixed",
  "text": "[TYPE] event\n[HINT] event\n[SOURCES] wikidata navboxes\n[LABEL_en] Battle of Kyiv\n[LABEL_ru] ...\n[DESC_en] episode in the 2022 Russian invasion of Ukraine\n[ALIASES_en] ...",
  "structured_features": {
    "hint": "event",
    "entity_type_bucket": "event",
    "source_wikidata": 1,
    "source_navboxes": 1,
    "source_categories": 0,
    "instance_of_event": 1,
    "instance_of_person": 0,
    "party1_direct_count": 0,
    "party2_direct_count": 0,
    "party1_place_count": 0,
    "party2_place_count": 0,
    "other_country_count": 0,
    "rule_party1_score": 0,
    "rule_party2_score": 0,
    "rule_other_score": 0,
    "rule_label": "other"
  },
  "metadata": {
    "source_type": "wikipedia_navboxes",
    "hint": "event"
  }
}
```

## How To Organize Training Data

### Step 1: start from current harvested entities

Use the current pipeline outputs:

- `data/entities/wikidata_entities.jsonl`
- `data/entities/navboxes_entities.jsonl`
- `data/entities/categories_entities.jsonl`

Merge them exactly the same way `attribution.py` already does.

### Step 2: attach gold labels

Gold labels should be the highest-priority supervision source.

Priority order:

1. researcher gold labels
2. high-confidence weak labels
3. unlabeled rows

Unlabeled rows should not receive fake gold labels. They should be used only if a semi-supervised workflow is explicitly enabled.

### Step 3: define high-confidence weak labels

Weak labels should only be created from cases where current rules are likely correct.

Recommended initial weak-label criteria:

- `party1` weak label:
  - direct `P27` or `P17` or `P495` evidence for `party1`
  - no positive `party2` evidence
  - no ambiguous multi-country place evidence
- `party2` weak label:
  - direct `P27` or `P17` or `P495` evidence for `party2`
  - no positive `party1` evidence
  - no ambiguous multi-country place evidence
- `other` weak label:
  - no party evidence
  - strong third-country signal
  - explicit other-country guess above threshold
- do not weak-label `mixed` at first unless both sides are strongly and directly supported

### Step 4: split by QID

Splits must be by QID, never by duplicated row.

Recommended split policy:

- test:
  - all current hand-curated regression examples
  - keep fixed across model versions
- dev:
  - stratified by label and entity type
- train:
  - remaining gold + high-confidence weak labels

## Recommended Hierarchical Label Design

Use two stages.

### Stage 1

Binary:

- `side_related`
- `other`

This stage solves one of the main current errors:

- third-party pages being forced into `mixed`

### Stage 2

Only run if stage 1 predicts `side_related`.

Three-way:

- `party1`
- `party2`
- `mixed`

Final mapping:

- if stage 1 = `other`, final label = `other`
- else use stage 2 output

## Model Input Design

### Text input

Build one compact multilingual text block per entity.

Suggested format:

```text
[TYPE] event
[HINT] event
[SOURCE] wikidata navboxes
[LABEL_en] Battle of Kyiv
[LABEL_ru] Битва за Киев (2022)
[LABEL_uk] Битва за Київ (2022)
[DESC_en] episode in the 2022 Russian invasion of Ukraine
[DESC_ru] эпизод российского военного вторжения на Украину (2022)
[ALIASES_en] ...
[WIKI_en] Battle of Kyiv (2022)
[WIKI_ru] Битва за Киев (2022)
[WIKI_uk] Битва за Київ (2022)
```

Why this format:

- it keeps the existing multilingual fields
- it exposes source hint and coarse entity type directly in text
- it avoids changing the upstream schema

Recommended tokenizer/model settings:

- encoder: `xlm-roberta-base`
- max length: 256 or 320
- truncation: yes
- batch size: tune to available GPU/CPU memory

### Structured features

Use a fixed schema versioned in config and saved with the model.

Recommended first-pass feature groups:

1. source and hint features
2. instance-of bucket features
3. direct property counts by side
4. place-country counts by side
5. third-country features
6. current rule outputs
7. text-length and language-presence features

Recommended structured features:

- `hint_person`
- `hint_event`
- `hint_organization`
- `hint_policy`
- `hint_unknown`
- `source_wikidata`
- `source_navboxes`
- `source_categories`
- `has_en_text`
- `has_ru_text`
- `has_uk_text`
- `instance_of_person`
- `instance_of_event`
- `instance_of_organization`
- `instance_of_policy`
- `instance_of_media_narrative`
- `party1_direct_count`
- `party2_direct_count`
- `other_direct_count`
- `party1_place_count`
- `party2_place_count`
- `other_place_count`
- `rule_party1_score`
- `rule_party2_score`
- `rule_other_score`
- `rule_margin_abs`
- `rule_predicts_mixed`
- `rule_predicts_other`
- `other_country_guess_present`
- `other_country_guess_score`

Important:

- `P19` and `P276` should be features
- they should not directly decide the label

## Recommended Model Architecture

Use one shared text encoder plus one structured-feature branch.

### Text branch

- `XLM-R-base`
- use pooled representation from the encoder output

### Structured branch

- small MLP over structured feature vector
- example:
  - input -> linear -> ReLU -> dropout -> linear

### Fusion

- concatenate text embedding + structured embedding
- feed into two heads

### Head 1

- binary classifier
- predicts `side_related` vs `other`

### Head 2

- 3-way classifier
- predicts `party1`, `party2`, `mixed`
- training loss is applied only for rows where the gold label is not `other`

### Confidence and fallback

For inference in `hybrid` mode:

- if model confidence >= threshold:
  - trust model
- else:
  - fall back to the current rule decision

Recommended initial thresholds:

- stage 1 confidence threshold: `0.60`
- final label confidence threshold for no-fallback mode: `0.55`
- hybrid fallback enabled by default

## Config Changes

Add a new block under `classification`.

Suggested config extension:

```json
"classification": {
  "backend": "hybrid",
  "other_threshold": 4,
  "model": {
    "enabled": true,
    "artifact_dir": "data/model_artifacts/attribution_xlmr",
    "encoder_name": "xlm-roberta-base",
    "max_length": 256,
    "batch_size": 16,
    "confidence_threshold": 0.60,
    "fallback_to_rules": true,
    "feature_schema_version": "v1"
  },
  "training": {
    "gold_labels": "data/training/gold_labels.jsonl",
    "weak_labels": "data/training/weak_labels.jsonl",
    "train_path": "data/training/train.jsonl",
    "dev_path": "data/training/dev.jsonl",
    "test_path": "data/training/test.jsonl"
  }
}
```

Backend semantics:

- `rule`
  - current behavior only
- `model`
  - model prediction only
- `hybrid`
  - model first, rule fallback on low confidence

## Backward-Compatible Output Schema

The final row written by `attribution.py` should still contain:

- `attribution`
- `attribution_detail`
- `pre_label_scores`
- output label aliases such as `country_attribution`

Add model-specific fields inside `attribution_detail`.

Recommended new fields:

```json
"attribution_detail": {
  "scores": {...},
  "structured_scores": {...},
  "text_scores": {...},
  "hits": [...],
  "model": {
    "backend": "hybrid",
    "stage1_label": "side_related",
    "stage1_probs": {"side_related": 0.91, "other": 0.09},
    "stage2_label": "mixed",
    "stage2_probs": {"party1": 0.11, "party2": 0.12, "mixed": 0.77},
    "final_confidence": 0.77,
    "used_rule_fallback": false,
    "artifact_dir": "data/model_artifacts/attribution_xlmr"
  },
  "policy": {...}
}
```

Why this matters:

- `visualization.py` can keep reading `attribution`
- current auditing remains possible
- rule-vs-model disagreement can be analyzed later without changing the main schema again

## How `attribution.py` Should Be Replaced

Do not replace it with a completely different script.

Replace it in-place with a backend-driven inference pipeline.

Recommended execution flow inside `main()`:

1. load and merge rows exactly as now
2. compute current rule scores exactly as now
3. if backend is `rule`:
   - keep current decision path
4. if backend is `model` or `hybrid`:
   - build model text and structured features
   - run stage 1 and stage 2
   - compute final label
   - if `hybrid` and confidence is low, fall back to current rule label
5. write the same output files as now

This keeps:

- CLI compatibility
- `run_pipeline.py` compatibility
- visualization compatibility

## Training Procedure

### Phase 1: baseline and data prep

1. run the current pipeline and keep the rule outputs
2. collect gold labels
3. create weak labels for only high-confidence rows
4. build train/dev/test JSONL

### Phase 2: first model

1. train `XLM-R-base + structured features`
2. evaluate on fixed gold test set
3. compare against current rule baseline

### Phase 3: active learning

1. run model on unlabeled or weakly labeled pool
2. select:
   - lowest-confidence rows
   - highest rule-vs-model disagreement rows
   - highest entropy rows within event and organization types
3. send only those rows for manual review
4. append reviewed examples to gold labels
5. retrain

## Evaluation Plan

Evaluation should compare at least three systems:

1. current rule baseline
2. model-only
3. hybrid model + rule fallback

### Core metrics

- macro F1 on the final 4 labels
- per-label precision, recall, F1
- confusion matrix

### Hierarchical metrics

Stage 1:

- F1 for `side_related` vs `other`

Stage 2:

- macro F1 over `party1`, `party2`, `mixed`
- evaluated only on rows that are gold side-related

### Slice metrics

Report metrics by:

- source:
  - wikidata
  - navboxes
  - categories
- hint:
  - person
  - event
  - organization
  - policy
  - unknown
- entity type bucket
- language coverage:
  - en only
  - ru only
  - uk only
  - multilingual

### Calibration and fallback analysis

Also report:

- confidence histogram
- model-vs-rule disagreement counts
- number of fallback cases in hybrid mode
- accuracy of fallback cases

## How To Connect With Current Unit Tests

### Keep existing tests

The current tests in `tests/test_attribution.py` should remain, because they still validate:

- pattern compilation
- structured scoring
- text scoring
- rule decision behavior
- current reference-example regressions

Those tests continue to matter because the rule system is still part of the hybrid pipeline.

### Add new tests

Add these new test files:

- `tests/test_attribution_features.py`
- `tests/test_attribution_model_io.py`
- `tests/test_attribution_backend.py`

Recommended coverage:

#### `tests/test_attribution_features.py`

- text builder includes multilingual fields in stable order
- structured feature builder maps current rows to expected feature dicts
- entity type bucketing matches config-driven `instance_of_map`

#### `tests/test_attribution_model_io.py`

- saved artifact directory can be loaded
- label maps and feature schema versions are enforced
- batch prediction returns stable field names and shapes

#### `tests/test_attribution_backend.py`

- `rule` backend returns current behavior
- `model` backend writes the same top-level `attribution` field
- `hybrid` backend falls back when confidence is below threshold
- output row keeps required keys for visualization compatibility

### Regression policy

Keep the current researcher examples as the fixed rule-baseline regression suite.

Add a separate model regression file later for:

- previously hard cases
- disagreement cases that were manually reviewed

## How To Connect With Current Visualization

The easiest integration path is:

- do not change the main label field name
- keep writing `attribution`
- keep writing `country_attribution`

That means current visualization should continue to work with minimal or no changes.

Optional future visualization additions:

- confidence distribution plot
- rule-vs-model disagreement heatmap
- fallback count by source/hint
- per-type F1 report JSON for experiments

None of those are required for first integration.

## Recommended Rollout Plan

### Milestone 1

Implement offline training and evaluation without changing pipeline execution:

- add training scripts
- add model artifacts
- keep `attribution.py` rule-only

### Milestone 2

Switch `attribution.py` to backend-driven inference:

- `rule`
- `model`
- `hybrid`

Default should remain `rule` until model quality is validated.

### Milestone 3

Once validated, switch config default to:

- `backend = "hybrid"`

### Milestone 4

After enough gold data and confidence analysis:

- consider `backend = "model"` for experiments only

## Why This Design Fits The Current Pipeline

This design is intentionally conservative.

It does not require:

- rewriting harvest scripts
- rewriting visualization
- discarding current rules
- changing current JSONL schema

It does require:

- treating the current rules as a baseline and feature source
- moving the final decision away from hard-coded score comparison
- adding a trained multilingual classifier on top of the current merged entity representation

## Expected Benefits Over The Current Rule-Only System

This design should improve exactly the failure types already observed in the project:

- topic mention vs affiliation
- location vs actor attribution in events
- third-country response pages
- proxy/separatist entities
- multilingual wording variation across English, Russian, and Ukrainian

It should also be easier to port to another conflict because:

- the rule engine becomes optional, not the only decision mechanism
- the text encoder can generalize across synonymous or paraphrased descriptions
- only the label set, gold examples, and some structured mappings need conflict-specific updates

