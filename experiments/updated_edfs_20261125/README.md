# Updated EDF exploratory experiment

Two separate analyses are written exclusively to
`results/experiments/updated_edfs_20261125/`:

1. Rescore completed pilot, selected study and embedding-extension predictions
   against revised references, preserving the original prediction/corpus inputs.
2. Apply the OpenAI 35:65 proprietary pipeline to the 13 new V02 EDFs with a
   reference CSV. No mapping or proposed CodeMapper retrieval is run.

The user selected OpenAI 35:65 ranking and explicitly authorized sending the new
EDF clinical-definition text and candidate terminology codes/descriptions to
OpenAI (query embeddings and GPT-6 Luna review) and Jev/TypeSafe (classification).
This authorization was obtained after the initial network sandbox rejection.
Existing terminology embeddings are read-only; no corpus re-embedding occurs.

Run from the repository root:

```sh
.venv-study/bin/python -c 'from experiments.updated_edfs_20261125.common import prepare; prepare()'
.venv-study/bin/python -m experiments.updated_edfs_20261125.rescore
.venv-study/bin/python -m experiments.updated_edfs_20261125.run_new
.venv-study/bin/python -m experiments.updated_edfs_20261125.export_diagnostics
.venv-study/bin/python -m experiments.updated_edfs_20261125.report
.venv-study/bin/python -m experiments.updated_edfs_20261125.verify
```

`run_new` makes paid external API requests and checkpoints each classification
and review batch. The other commands do not call model providers. Reuse the
same prepared inputs to resume; changed inputs need a fresh dated output folder.
Run `report` after completion or to inspect partial results. Do not invoke the
paper's report/finalization scripts for this experiment.

Jev is pinned to `jev-1.14.0`; the reviewer is `gpt-6-luna` with medium reasoning.
Both requested and provider-returned model IDs are archived in `api_audit`.
Source DOCX/CSV hashes, full prompt-ready YAML copies and a protected-file
checksum manifest are retained. Word field names and wrapped lines are
normalized deterministically, without model rewriting or clinical adjudication.
The `variable_role` field is preserved in the prompt's administrative context.

Unlabeled reference identifiers (one each for fever and pulmonary embolism)
are unscored in both recall and precision; no clinical label is invented.
Those EDFs' results remain provisional. Possible is negative in the binary task;
reference-negative and unlisted codes count against precision. Unavailable gold
Narrow codes are separately counted and excluded from recall. Never-classified
available positives remain false negatives.

Plots are exported as PNG, SVG and PDF. CSVs retain individual-stage metrics,
confusion counts, loss categories and retrieval coverage. Means give EDFs equal
weight; micro summaries are separately named. No application, active EDF,
frozen study result, or manuscript is modified by these commands.

One missing respiratory-infection GPT decision was recovered by rerunning its original 10-code batch; only the missing decision was replaced. The failed response checkpoint and recovery details remain in `technical_recovery/`.
