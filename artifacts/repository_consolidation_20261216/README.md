# Manuscript and artefact consolidation, 16 December 2026

## Outcome

One working manuscript remains: `manuscript/preprint_corrected_threshold_20261215/`. Six older draft versions, preview/comparison directories, loose original source bundles and eleven outdated artefact folders were consolidated into its `legacy/` archive. All meaningful source content was preserved: 1,509 original file paths map to 564 unique contents in a verified 56.4 MB archive. Temporary bytecode, LaTeX intermediates, desktop metadata and an obsolete Word owner file are not scientific provenance.

The colleague's commented DOCX remains directly readable under `legacy/editorial/`. The original completed 0.30 paper, old reviewer merges, superseded appendix tables and historical audits remain recoverable with `scripts/manuscript_archive.py`. The archive manifest records original paths and SHA-256 digests, not just filenames. Archive extraction was tested against the completed 0.30 paper PDF.

## Current dependencies

The active formatting helper was reduced to the five functions actually used by the current results renderer; its previous full renderer is archived. The dataset plot's reference-count input was copied into `supporting_data/` and reduced to the 21 metadata rows it reads. Current model locks, author-ready text, figures, prompt templates and bibliography remain in the working version. The current build is `scripts/build_manuscript.py` and does not read older draft folders. Historical publication scripts remain available in the repository and can be used after restoring their historical manuscript paths.

## Artefact decisions

See `artifacts/README.md` for a folder-by-folder assessment. Current benchmark-stage attribution, reference growth, EDF registry, vocabulary counts, source-provenance summaries and the latest review records were retained. Obsolete pause state, 0.30 review budgets, optimistic review ceilings, initial-only timings and superseded manuscript audits were archived with their settings labelled.

The reference-size/performance and required-only scoring analyses were regenerated from completed 0.70 predictions, with no new inference. Archived 0.30 plots are no longer presented beside active analyses. The refreshed scoring plots also name their F1 measures correctly in their titles. These exploratory analyses remain outside the manuscript.

## Verification

- Both manuscript layouts compile without the six older draft directories.
- The complete extracted text of the 42-page main article is unchanged.
- Sample rendered pages 2 and 20 are pixel-identical to the previous verified layout.
- 154 numerical table rows match the completed results; all appendix citations resolve.
- All 415 frozen scientific source hashes still match.
- Three manuscript audit tests pass.
- Every archived unique object passed SHA-256 verification; archive extraction passed.
- No model calls, raw scientific input changes, result/checkpoint deletion or Git history rewriting.

The manuscript directory and its legacy archive remain local/ignored by Git. Include the whole directory in the project's research backup. Previously tracked historical artefacts are also available through Git history. `archive_index.json` is a separate copy of the complete legacy path index; the archive's scientific contents are intentionally retained in the local manuscript bundle.
