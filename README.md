# Semantic Harmonization Pipeline

Browser app: https://ruurdkuiper.github.io/semantic-harmonization/

## Current manuscript and research results

The current local preprint is [the corrected-threshold manuscript](manuscript/preprint_corrected_threshold_20261215/main.pdf), with [editable sources and build instructions](manuscript/README.md). Its primary results use the 0.70 selective-review threshold. The browser deployment and historical command-line examples below have separate configurations.

See the [repository guide](REPOSITORY_GUIDE.md) for the current result folders, retained historical dependencies and regenerable build outputs.

The new **browser app with MiniLM or OpenAI ranking** can run retrieval on the visitor's computer and
be hosted on GitHub Pages. It downloads precomputed terminology packs, never
builds corpus embeddings, and uses a separate small API for classification and
GPT review. See [browser app setup and deployment](web/README.md).

An AI-assisted pipeline for finding clinical terminology codes that match a
medical condition and reducing the amount of expert code review required.

## Pipeline

An Event Definition Form (EDF) is the semantic input. Original EDF documents
are retained as DOCX, while reviewed YAML representations are used at runtime.
AESI codelist CSVs are expert-generated ground truth used only for evaluation.

The active default configuration uses `SNOMEDCT_US@2025_09_01-codes definitive.csv`.
It is byte-identical to the `new.csv` export and imports as 382,170 distinct codes
with populated descriptions. Its corpus and embedding caches use the
`snomed_definitive_20261030` subfolders. The original study configuration and
caches remain unchanged in their original locations; manuscript results still
refer to that original corpus. SNOMED indexes for the definitive export are
available for both MiniLM (384 dimensions) and OpenAI `text-embedding-3-large`
(3,072 dimensions). Existing embeddings
for the unchanged terminologies are retained in the new cache folder.

Build or resume the SNOMED indexes without running classification or evaluation:

```bash
PYTHONPATH=. .venv/bin/python scripts/build_snomed_embeddings.py --provider local
PYTHONPATH=. .venv/bin/python scripts/build_snomed_embeddings.py --provider openai
```

The builder reuses original vectors only when code, vocabulary and description
match exactly; it embeds changed wording again. Checkpoints retain completed
rows, while final `.npz` files use the cache names expected by the pipeline.

For a single phenotype, `main.py`:

1. Loads `data/edfs/yamls/<phenotype>.yaml`, including its definition,
   inclusion/exclusion criteria, decision rules, synonyms, anchor codes,
   ambiguities, and references.
2. Loads the selected complete terminology sources from `data/codes/csv/`.
   Parsed corpora are cached in the configured `paths.codes_parquet_dir`; a cache is rebuilt when
   its source CSV is newer. Non-codable dictionary range rows such as
   `N17-N19` or `N17–N19` are removed before retrieval and classification.
3. Gives every code a combined BM25 lexical and sentence-embedding similarity
   score (10% lexical, 90% semantic by default), then ranks the complete corpus.
   The lexical query contains the phenotype name and its EDF synonyms. OpenAI
   `text-embedding-3-large` at its full 3,072 dimensions is the default semantic
   encoder; the previous local `all-MiniLM-L6-v2` encoder remains selectable.
   Vector indexes are cached per vocabulary, provider, model, and dimension in
   the configured `paths.embeddings_dir`, so the OpenAI and local indexes coexist. An optional
   hard top-k cap is retained for fixed-size experiments.
   Cached vectors are reused only when their codes, vocabularies and descriptions match.
4. Passes ranked candidates directly to Jev classification in batches. LLM
   re-ranking is implemented but currently disabled. By default, classification
   stops adaptively once Narrow results remain sparse for several consecutive
   batches.
5. Classifies each candidate as `Narrow` or `Exclude`. The `Possible` category
   is optional via `llm.use_possible_category` and is off by default. When it
   is off, the EDF's Possible rules remain in the prompt and explicitly map to
   `Exclude` rather than being discarded.
6. Sends only low-confidence stage-2 decisions to GPT-6 Luna for final adjudication.
   High-confidence Jev decisions remain unchanged. The threshold and GPT stage
   are configurable under `uncertainty`. GPT reasoning can be switched on
   (`medium`) or off (`none`); it is on by default.
7. Optionally expands post-GPT `Narrow` decisions using direct CodeMapper CUI
   matches in other selected vocabularies. No descendants or recursive expansion
   are used. Matches must exist in the loaded corpus; they are added as `Narrow`
   even if an earlier model decision was `Exclude`. Provenance and the earlier
   decision are retained, and mapping decisions are flagged for manual review.
8. Adds a `manual_review` flag and reason to any low-confidence results that remain.
9. Evaluates the output against the phenotype's registered AESI codelist,
   restricted to selected vocabularies and gold codes actually present in the
   loaded terminology versions. The metrics report how many unavailable gold
   rows were excluded. Predictions and metrics are written to `results/`.

Available full code systems are ICD-10-CM, ICD-9-CM, ICPC, MedDRA (`MDR`),
RCD2, and SNOMED CT (US).

An optional standalone [CodeMapper API probe](experiments/codemapper_probe.md)
tests cross-vocabulary mapping and descendants using credentials from `.env`.
It records responses and timings without changing pipeline results.

Enable the production mapping pass with `codemapper.enabled: true` and set
`CODEMAPPER_USERNAME` / `CODEMAPPER_PASSWORD` in `.env`. Its default batch size
is 100 and interim request rate is six per minute, including login/logout.
Responses are cached under `results/codemapper/cache`; clients sharing that
directory also share a request limiter. Vocabulary versions are pinned in
`CodeMapperConfig`; clear the mapping cache when changing the underlying
mapping release. Unavailable mapped codes remain diagnostic records and cannot
bypass corpus validation. A mapping decision's confidence is stored as zero
to denote unassessed EDF applicability, not an LLM probability.

Run the paired eight-EDF experiment:

The [7 October 2026 experimental report](experiments/codemapper_edfs_report.md)
compares Jev, GPT review, and direct mapping expansion on all eight EDFs.

Older drafts and superseded analyses are consolidated into the current
preprint's legacy archive. See [the manuscript index](manuscript/README.md) and
[artefact index](artifacts/README.md).

```bash
.venv/bin/python scripts/run_codemapper_experiment.py
```

`configs/codemapper_experiment.yaml` uses the existing local MiniLM indexes,
Jev classification, GPT-6 Luna review below 0.3 confidence (at most 300 decisions,
medium reasoning), and direct mapping expansion. It scores and ranks the full
corpus with adaptive stopping, without a hard top-k cap. Stage codelists,
provenance, metrics, and a concise report are written to
`results/experiments/codemapper_edfs/`. Completed EDFs are reused on rerun if
configuration and source hashes match; use `--output-dir` for a fresh repetition.

This October development experiment retains its original settings, including
the 0.30 threshold and post-review mapping. It does not reproduce the current
paper's 0.70 threshold and parallel CodeMapper pathway.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # set ANTHROPIC_API_KEY, OPENAI_API_KEY, JEV_API_KEY, and/or GOOGLE_API_KEY
```

## Usage

Run one sample:

```bash
python main.py --phenotype myocarditis --config configs/default.yaml
```

This writes:

- `results/<phenotype>_predicted.csv` — AESI-compatible fields plus confidence,
  explanation, `manual_review`, and `review_reason`.
- `results/<phenotype>_metrics.json` — review summary and evaluation metrics.

Run the Streamlit app:

```bash
streamlit run app.py
```

The app supports every configured code system and bundled EDF. It writes the
same outputs to `results/` and provides download buttons for the classified CSV
and metrics JSON. The retrieval table only previews the configured top-k rows;
the full ranked list remains available to adaptive classification without being
rendered in the browser.

### Adaptive classification stopping

The default settings score the full selected terminology corpus and classify it
in similarity order. Classification stops after ten consecutive batches each
containing no `Narrow` results, once at least three batches have been
processed. These controls are available in the Streamlit app and under `llm`
in `configs/default.yaml`:

```yaml
retrieval:
  lexical_weight: 0.1
  embedding_weight: 0.9
  embedding_provider: openai
  embedding_model: text-embedding-3-large
  embedding_dimensions: 3072
  top_k: 5                  # preview size
  use_top_k_limit: false    # true restores a hard retrieval cap

llm:
  adaptive_stopping_enabled: true
  sparse_narrow_threshold: 0
  consecutive_sparse_batches: 10
  minimum_batches: 3

uncertainty:
  confidence_threshold: 0.7
  gpt_review_enabled: true
  gpt_review_batch_size: 10
  gpt_review_reasoning_enabled: true  # medium when true; none when false
```

All processed candidates still receive a `Narrow` or `Exclude` label. Adaptive
stopping only prevents lower-ranked, not-yet-processed candidates from being
sent to the classifier.

### Run all samples and compare settings

Run every registered EDF/AESI pair with the default settings:

```bash
python scripts/run_all_samples.py
```

Run a retrieval-settings grid:

```bash
python scripts/run_all_samples.py --top-k 5 10 25 --lexical-weight 0.25 0.5 0.75
```

The experiment runner treats `--top-k` as a hard cap and disables adaptive
stopping so fixed-size runs remain directly comparable.

The embedding weight is set to `1 - lexical weight`. Add `--possible` to test
three-label classification. Outputs are grouped beneath
`results/experiments/<run-id>/`; `summary.csv` and `summary.json` compare all
phenotype/setting combinations. By default, each phenotype is run only against
vocabularies present in its AESI ground truth; use `--all-vocabularies` to
override this. The command prints each pipeline stage and live progress bars
for embedding-index preparation and LLM classification.

The first run with the OpenAI embedding backend requires `OPENAI_API_KEY` and
creates a separately named cache. To use the existing local cache instead, set
`embedding_provider: local`, `embedding_model:
sentence-transformers/all-MiniLM-L6-v2`, and `embedding_dimensions: null`, or
choose the local backend in the Streamlit app.

Useful options:

```bash
python scripts/run_all_samples.py --phenotypes myocarditis kidney_disease
python scripts/run_all_samples.py --run-id baseline --top-k 10 25
```

Generate a publication-style Markdown report from an experiment:

```bash
python scripts/summarize_experiment.py results/experiments/top-k-50
```

This writes `experiment_report.md` beside the experiment summary. It includes
an abstract, settings-level averages, pooled Narrow TP/TN/FP/FN and derived
metrics, and a complete per-phenotype results table. Use `--output <path>` to
choose another destination.

## Data layout

```text
data/
├── codes/
│   ├── csv/          # source terminology exports
│   ├── parquet/      # regenerated normalized caches
│   └── embeddings/   # regenerated vector indexes
├── edfs/
│   ├── docx/         # original Event Definition Forms
│   └── yamls/        # structured runtime EDFs
└── codelists/
    └── AESI/         # expert reference codelists
results/              # predictions, metrics, and experiment summaries
```

Eight samples are registered: ADEM, AMI, eczema vaccinatum, erythema
multiforme, Guillain-Barré syndrome, kidney disease, myocarditis, and type 1
diabetes.

To add a phenotype, place its reviewed YAML in `data/edfs/yamls/`, retain the
source document in `data/edfs/docx/`, place its reference export in
`data/codelists/AESI/`, and register the AESI path in `configs/default.yaml`.

## Embedding release assets

To stage all configured precomputed embedding files for a GitHub Release:

```bash
python scripts/package_embeddings.py
gh release upload <tag> dist/release-assets/*
```

The app can download missing assets when `GITHUB_REPOSITORY_OWNER`,
`GITHUB_REPOSITORY_NAME`, and `GITHUB_RELEASE_TAG` are set. Otherwise it builds
missing indexes locally.

## Testing

```bash
pytest
pytest -m "not embeddings"
```
## Pipeline design study

The [resumable validation/test/benchmark study](experiments/pipeline_design/README.md)
compares lexical and MiniLM retrieval, four decision providers, three reviewers,
and optional direct CodeMapper expansion after review. Seven EDFs select settings;
type 1 diabetes supplies a provisional retrospective test. Successful batches are
saved so API spending limits or interrupted local runs can be resumed.
