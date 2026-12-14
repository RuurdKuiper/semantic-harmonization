# Renewed published phenotype benchmark

Seven Matthewman phenotypes, full and Read-only CPRD corpora, two frozen branches:
28 new final results. Local: MiniLM 30:70, pinned JPT-4B and Qwen3.5-9B-8bit.
Proprietary: OpenAI text-embedding-3-large 45:55, GPT-6 Luna Decisions and GPT-6.1
Sol review. Choices and stopping/review settings come only from the completed
internal validation. Classification uses the existing generic current-condition
policy; reference codes never enter queries, prompts or candidate discovery.

Both branches include the parallel CodeMapper pathway. Preferred phenotype
names, including the original benchmark spelling, enter concept recognition
and one narrower round. Native codes are projected through explicit browser
Read/SNOMED columns using the existing conservative alias adapter. Browser
identifiers and case are retained. Corpus-available linked candidates are added
to the ranked adaptive prefix, deduplicated and fully classified/reviewed. There
is no automatic Narrow promotion and no post-review mapping.

MiniLM scores are reused only with exact original input signatures and the
unchanged generic policy. New OpenAI description embeddings are checkpointed
on disk; the same full-corpus vectors supply the Read-only subset, with scores
normalised separately within each tested corpus. No old model predictions are
substituted. CodeMapper metadata must match validation before classification.
All published archived primary RAG submissions are rescored without rerunning
their models; all 168 outputs remain available for the comparator audit.

The proprietary worker prepares common discovery and its embedding cache.
The local worker waits for the fourteen-EDF local test run and uses the same
GPU lock, running JPT classification first and Qwen review second. Isolated
outputs, pinned model snapshots, exact input hashes and response audits allow
resumption after interruptions. Test outcomes never reselect our pipelines.

```sh
.venv-study/bin/python -m experiments.benchmark_refresh_20261214.run --prepare
.venv-study/bin/python -m experiments.benchmark_refresh_20261214.run --branch proprietary --detach
.venv-study/bin/python -m experiments.benchmark_refresh_20261214.run --branch local --detach
```

Progress: `results/experiments/benchmark_refresh_20261214/status.{branch}.json`.
The initial loader-schema failure is archived under `preflight_schema_recovery`;
it occurred before phenotype discovery and model classification. The current
protocol removes the redundant loader-supplied EDF name without changing policy.
