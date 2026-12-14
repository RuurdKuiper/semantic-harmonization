# December 2026 manuscript refresh

This run refreshes **only the proprietary branch**, as requested on 14 December.
JPT-4B and Qwen outputs remain historical pending the same input refresh. Their
recorded revisions are `78312f855b8bebf83ae7e9e8f05b5a0f73f519a9` and
`16daa4818c54ce5f5436f929d52542eb65bbed9d`, respectively. Do not combine old local
and refreshed proprietary scores into a paired comparison on identical inputs.

Sources are the current repository directory `data/updated edfs`, not an absolute
`/data` mount. Preparation found seven validation and fourteen test phenotypes,
and skipped six folders without reference CSVs. The validation diseases are
unchanged. All selected EDFs are version 02. References use version 02 where
available, including AMI's `V0.2` spelling; erythema multiforme retains its only
version 01 reference. Myocarditis, eczema vaccinatum, Guillain–Barré and Bell's
palsy have unversioned reference CSVs. Fever and pulmonary embolism each have
one unlabeled MedDRA reference code: these codes are excluded from both recall
and precision, and their counts remain explicit. No labels are invented.

The fourteen test phenotypes are type 1 diabetes, acute heart failure, acute
respiratory distress syndrome, anaphylaxis, Bell's palsy, depressive disorder,
fever, gestational diabetes, gout, ischemic stroke, leukemia, pulmonary embolism,
acute respiratory tract infection and single organ cutaneous vasculitis. These
have prior developmental or exploratory exposure; this refresh does not turn
them into an independent holdout. The folders skipped for missing references
are any malignancy, autoimmune hepatitis, orofacial cleft, severe acute liver
injury, transplantation and thrombocytopenia.

## Model lock and evidence

Jev is requested as **`jev-1.14.0`**, never `jev-latest`. The provider's
[models page](https://docs.typesafe.ai/models) and
[changelog](https://docs.typesafe.ai/changelog), checked 14 December 2026, still
identify 1.14 as the newest stable release. The authenticated catalog lists
`jev-latest` and `jev-preview` rather than the versioned IDs; explicit versioned
requests are supported by the documented model API.

The OpenAI catalog and snapshot sections expose **`gpt-6-luna`** and
**`gpt-6.1-sol`**, with no dated replacements listed. Retain these exact requested
IDs rather than inventing date suffixes. Sources:
[Luna](https://developers.openai.com/api/docs/models/gpt-6-luna),
[Sol](https://developers.openai.com/api/docs/models/gpt-6.1-sol).
Requested/returned IDs, UTC execution times, usage, request IDs where provided,
and OpenAI system fingerprints are archived per response. A changed returned
model ID stops the worker. A missing Jev resolution also stops the worker;
missing OpenAI response metadata remains visibly missing. Pinning a hosted API
identifier cannot independently guarantee immutable provider weights.

MiniLM's existing revision is
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Updated-EDF ranking score arrays are
reused only with matching EDF fields, ordered corpus descriptions and source
signatures. New query vectors use the fixed snapshot. This lightweight retrieval
step does not run JPT or Qwen. The embedding extension retains
`text-embedding-3-large`, 3,072 dimensions, and existing corpus-vector caches.

## Manuscript experiment audit

| Manuscript analysis | Refresh action |
| --- | --- |
| Phase 1 retrieval weight sweep | Rescore all 21 weights on the revised seven validation pairs. Completed: MiniLM selected 0.30 lexical / 0.70 semantic, mean AP 0.641860. |
| Preliminary model comparison | Rerun pinned Jev and Luna Decisions on the newly selected ranking. Defer JPT. |
| Selective reviewer comparison | Rerun Luna and Sol on the selected proprietary preliminary outputs. Defer Qwen. |
| Post-review mapping ablation | Re-evaluate direct release-filtered CodeMapper links and select mapping using validation F1 only. |
| Freeze and Phase 2 | Freeze proprietary choices, then evaluate all fourteen revised test pairs. No test-based selection. |
| Phase 3 published benchmark | Rerun the selected proprietary pipeline for full and Read scopes, with the original generic policy. |
| Controlled embedding extension | Repeat MiniLM/OpenAI sweeps and fixed/optimal weight downstream comparisons with the same newly pinned classifier/reviewer. No mapping; validation only. |
| Published submissions | Reuse the published outputs and their deterministic rescoring; no published models need calling again. |
| Archived pilot / withdrawn Laya | Retain as historical, excluded from current selection. |
| Later CodeMapper topology experiments | Exploratory, absent from the active manuscript; no additional topology selection is introduced here. |

Historical Jev calls crossed the 1.13/1.14 release boundary. Consequently the
dependent reviewer, mapping, test, benchmark and embedding-comparison outputs
must be regenerated where their actual inputs change. Merely renaming an old
checkpoint's model does not update its predictions. Local-versus-proprietary
claims and historical numeric summaries need care until the local refresh.

The manuscript also identifies repeatability, confidence calibration, expert
adjudication and patient-level validity as future work. These are not completed
experiments or requirements of this refresh. A single final run does not resolve
those limitations. Its existing manuscript author/provenance placeholders remain
author completion items.

## Run and inspect

```sh
.venv-study/bin/python -m experiments.final_run_20261214.prepare
.venv-study/bin/python -m experiments.final_run_20261214.launch
tail -f results/experiments/final_run_20261214/run.log
```

The user explicitly approved transmitting the revised EDF definitions and
terminology candidates to Jev, OpenAI and CodeMapper after automatic approval
review initially blocked that transfer. The approved workflow launched on
14 December. Credentials come from `.env` and are never saved in artifacts.

Artifacts are confined to `results/experiments/final_run_20261214/`. Source and
normalized-input hashes, model lock, immutable protocol, configuration snapshots,
checkpointed batch predictions, timing, and per-stage CSV metrics are retained.
`workflow_status.json` tracks the primary/extension workflow; `status.json`
tracks primary phases. Relaunch after resolving an error to reuse successful
batches. Existing input/protocol changes require a separate output directory.
The launcher rejects a second live worker. The original implementation and
historical frozen result files are preserved.

References enter scoring and validation selection, not model prompts. If only a
reference changes later, rescore the saved rankings and predictions into separate
evaluation artifacts: no inference is required. Revised validation scores may
select different settings; run missing configurations only if those new choices
are adopted. Do not overwrite this run's immutable reference snapshots.

Do not invoke historical manuscript generators against this new output tree:
their defaults target earlier experiments. Numerical manuscript replacement must
wait for completed, audited result grids. A brief provenance sentence records
the deferred local refresh in both manuscript versions. The existing numerical
results remain historical while the new workflow runs.

Validation: 22 targeted checks passed for version selection, ambiguity rejection,
reference-only rescoring, unlabeled-code handling, classification resumption,
selection, decision providers and embedding-cache/comparison behavior.
