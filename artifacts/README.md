# Artefact index

Current performance analyses use the completed **0.70 review-threshold** results. Older analyses were assessed during the 16 December 2026 consolidation. Their original bytes and filenames are preserved in the current manuscript's [legacy archive](../manuscript/preprint_corrected_threshold_20261215/legacy/README.md), with an entry for every archived file. They are no longer mixed into the active artefact folders.

## Retained or refreshed

| Folder | Why it remains informative |
|---|---|
| `benchmark_stage_audit_corrected_20261216/` | Current local benchmark stage attribution, false-positive examples and review coverage; reproduces all 14 corrected results. |
| `reference_size_performance_20261216/` | Refreshed association plots for reference-list size versus performance, using all 21 EDFs and current 0.70 outputs. Descriptive, not causal. |
| `required_only_sensitivity_20261216/` | Refreshed benchmark scoring-definition comparison using current predictions, with no inference. Exploratory; outside the manuscript. |
| `reference_growth_20261215/` | Reference v.01–v.02 additions/removals and relabelling; independent of review threshold and still applicable. |
| `edf_update_audit/` | Versioned EDF/reference selection registry used by frozen experiment code; stable path retained. |
| `vocabularies/` | Terminology-purpose overview and corpus counts matching the 619,527-code study corpus. |
| `terminology_provenance/` | Concise source-provenance and export-description findings; separates the study corpus from the application's later definitive SNOMED export. |
| `manuscript_review_20261216/` | Latest numerical, appendix-reference and visual layout checks. |
| `repository_cleanup_20261216/` | Earlier disposable-file cleanup receipt and integrity checks. |
| `repository_consolidation_20261216/` | Consolidation decisions, archive integrity and build verification. |

## Archived

| Original folder | Assessment |
|---|---|
| `benchmark_stage_audit_20261215/` | Superseded by the corrected 0.70 stage audit. |
| `reference_size_performance_20261215/` | Superseded by the refreshed 0.70 reference-size analysis. |
| `required_only_sensitivity_20261215/` | Superseded by the refreshed 0.70 scoring comparison. |
| `guillain_barre_audit_20261215/` | Earlier 0.30 trajectories and rationales remain useful historical evidence, but its review-eligibility and final-performance statements are not current. |
| `review_budget_audit_20261215/` | Describes the old 0.30 eligibility rule. |
| `review_threshold_20261215/` | Optimistic perfect-review ceilings used to motivate the correction; superseded by actual 0.70 runs. |
| `review_run_pause_20261215/` | Transient pause/resume state; all authorised runs subsequently completed. |
| `experiment_timings/` | Initial-run timings exclude the later additional reviews; useful history, not total corrected-run timing. |
| `manuscript_review/` | Older reviewer merges and repetition proposals; superseded by the latest paper and review record. |
| `reference_availability/` | Detailed historical corpus investigations and redundant export snapshots; concise provenance findings are retained above. |
| `terminology_descriptions_audit_20261215/` | Informative deferred exploration; includes old prediction labels and does not support a current performance claim. |

To regenerate the two refreshed exploratory analyses without inference:

```bash
.venv-study/bin/python -m experiments.repository_consolidation_20261216.refresh_analyses
```

Historical runners retain their original settings and may recreate their dated output folders if explicitly run. They are not current-result entry points. The active manuscript and analyses remain backed by the saved predictions in `results/experiments/corrected_threshold_20261215/` and its source checkpoints.
