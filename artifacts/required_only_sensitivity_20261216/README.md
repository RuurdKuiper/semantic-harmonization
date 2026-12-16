# Required-only benchmark sensitivity analysis

Archived final predictions are rescored without new inference or manuscript changes.
Recall still uses required reference codes. Precision now accepts only required codes;
included optional codes count as false positives. Unknown/irrelevant predictions remain false positives.
Corpus scope, normalization, references and predicted lists are unchanged.

F1 is calculated per run before averaging three published repeats, then equally across
seven phenotypes. The primary benchmark comparator, Gemini 3 Pro, is retained to isolate
the scoring change; comparator_ranking.csv also checks all four archived models under both definitions.
Required/optional reference labels are retained as provided; this is a scoring sensitivity
analysis, not a clinical reclassification of those codes as Narrow/Possible.

benchmark_required_optional_precision shows precision accepting required or optional reference codes.
benchmark_required_recall shows recall using required reference codes only (unchanged by the precision definition).
benchmark_required_only is the alternative benchmark plot. benchmark_scoring_comparison places
current and required-only scores side by side. summary.csv includes per-scope mean
precision, recall, F1 and changes in percentage points; rescored CSVs preserve run-level counts.

Reproduce both current exploratory analyses: .venv-study/bin/python -m experiments.repository_consolidation_20261216.refresh_analyses

Current primary outputs use review confidence below 0.70 and the unchanged 300-code cap. This replaces the archived 0.30-threshold sensitivity analysis. These plots remain exploratory and are not manuscript figures.
