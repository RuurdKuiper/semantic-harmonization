# Final test and benchmark manuscript publication

The author approved Figure 7 as mean recall, precision and F1 across the same
fourteen test EDFs, at classification and selective review, including parallel
CodeMapper in both pipelines. Each EDF receives equal weight; F1 is calculated
per EDF before averaging, never from pooled confusion counts.

Figure 8 contains F1 only: our two renewed pipelines and the strongest published
Matthewman primary RAG model. One comparator is selected by mean per-run F1,
equally averaged over the seven phenotypes and two corpus scopes. No per-phenotype
winner selection is used. Current archived data select Gemini 3 Pro. Both corpus
scopes and the across-phenotype averages remain visible. All four archived models
and the full metrics remain in the appendix.

The publisher waits for both fourteen-EDF test runs and both benchmark branches.
It audits metrics against complete raw predictions and candidate unions, checks
the frozen model/input/scoring protocols, builds both PDFs, and rejects unresolved
references or incomplete grids. It updates Results, Abstract, Discussion, Methods,
provenance and supporting appendix tables without changing Figures 1–6. Timings
are refreshed from the saved test-run batches. No model calls occur in publication.

New version: `manuscript/jamia_open_final_results_20261214/`. The prior completed
validation manuscript stays in `manuscript/jamia_open_consistent_20261214/`.
The new version has no final PDFs until all required audited results are complete.

```sh
.venv-study/bin/python -m experiments.final_results_20261214.publish --prepare
.venv-study/bin/python -m experiments.final_results_20261214.publish --detach
```

Progress: `results/experiments/final_results_20261214/status.json`.
The approved appendix cleanup runs after result generation: superseded old
Tables A2–A5 are archived, retained tables are numbered A1–A14, the example
EDF comes verbatim from the frozen version 02 YAML, and all retained elements
must have a substantive main-text reference. The result templates temporarily
restore their original table numbers, then the cleanup reapplies the final
numbering before building either PDF. No model inputs or predictions change.
Completed checkpoints are retained if inference must be resumed. The publisher
continues waiting if a dependency is incomplete and does not fabricate partial
results. The plot/schema/PDF workflow passed an isolated layout smoke test in
`/tmp/final_results_smoke_8bafhdrf`; its fixture local values were not published
as real results. Actual publication requires all real inference grids.
