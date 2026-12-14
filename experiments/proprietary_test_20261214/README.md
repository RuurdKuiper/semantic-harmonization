# Proprietary retrospective test refresh

Fourteen updated EDF/reference pairs, disjoint from the seven validation EDFs.
Latest versioned inputs are snapshotted from the December manifest, which skips
folders without reference CSVs and selects version 02 where available.

The seven completed proprietary validation predictions select GPT-6 Luna
Decisions and GPT-6.1 Sol review by equally weighted mean EDF F1. The selection
is recomputed from saved predictions rather than trusting summary scores. OpenAI
text-embedding-3-large uses 45:55 lexical:semantic weighting. All choices, inputs,
implementation sources and model IDs are frozen before test inference. Test
labels do not enter retrieval, classification, candidate expansion or selection.
These are retrospective tests with prior developmental/exploratory exposure.

The ranked stream retains its adaptive stopping and 10,000-candidate ceiling.
Parallel CodeMapper uses the preferred name/synonyms, the same semantic-type
filter and one narrower-concept round as validation. All corpus-available
CodeMapper candidates are classified, including those outside the ranked prefix.
The union is deduplicated and reviewed at confidence below 0.30, up to 300
candidates in batches of ten. No linked code is automatically accepted. CodeMapper
service metadata must match the archived validation service metadata before
classification starts. Provider-returned model identifiers and times are archived.

This process uses hosted inference and read-only corpus embedding caches, with
separate checkpoints, audit records, metrics and locks. It loads no local model
and changes no validation files or manuscript results. Completed batches resume
without being repeated. Only the CodeMapper-inclusive arm is reviewed here.

```sh
.venv-study/bin/python -m experiments.proprietary_test_20261214.run --prepare
.venv-study/bin/python -m experiments.proprietary_test_20261214.run --detach
```

Outputs: `results/experiments/proprietary_test_20261214/`. The inference process
records `status.json`, `protocol.json`, `metrics.csv` and a final completion audit.
