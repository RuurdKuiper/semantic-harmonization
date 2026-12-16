# Repository guide

## Application code

- `src/`: shared Python retrieval, classification, review and scoring code.
- `main.py` and `app.py`: command-line and Streamlit applications.
- `web/`: GitHub Pages browser application, tests and build scripts.
- `backend/`: Python API used by the browser deployment.
- `scripts/`: model preparation, terminology export and deployment utilities.
- `tests/`: Python tests; browser tests are in `web/tests/`.

The applications have their own configurations. Reproducing the manuscript requires the frozen experiment protocols below.

## Current paper

The current manuscript is `manuscript/preprint_corrected_threshold_20261215/`. Its `main.pdf` includes the appendix; `review.pdf` contains the same content in the review layout. See `manuscript/README.md` for editable sources and building.

The completed primary results use confidence below **0.70**, a maximum of **300** reviewed candidates per phenotype, pinned models, and versioned EDF/reference inputs.

| Purpose | Current local results |
|---|---|
| Consolidated validation, test and benchmark metrics | `results/experiments/corrected_threshold_20261215/` |
| Additional reviews of the final EDF pipelines | `results/experiments/review_extension_20261215/` |
| Additional proprietary benchmark reviews | `results/experiments/benchmark_review_extension_20261215/` |
| Current local benchmark stage audit | `artifacts/benchmark_stage_audit_corrected_20261216/` |
| Latest manuscript review and appendix-reference audit | `artifacts/manuscript_review_20261216/` |

The corresponding scripts live in identically named `experiments/` directories. Source files covered by frozen protocol hashes must remain unchanged if checkpoints are to be resumed or verified. Authorised reference-only revisions can often be scored from saved predictions.

## Retained dependencies and history

Earlier experiment folders supply the initial classifications, rankings, archived model submissions and cached review answers reused by the current results. The 0.30-threshold outputs remain part of the correction audit. They are historical results, not the current primary results.

Earlier manuscript versions and superseded analyses are consolidated into the current paper's `legacy/history.zip`, with a SHA-256 manifest and a directly readable copy of the colleague's commented DOCX. The current build no longer reads old top-level manuscript directories. Use `scripts/manuscript_archive.py` to list, verify or restore historical files; historical publication scripts require their original paths to be restored first.

The [artefact index](artifacts/README.md) distinguishes retained, refreshed and archived analyses. The reference-size and scoring-definition comparisons were refreshed from completed 0.70 outputs without model calls.

`data/`, `results/`, `manuscript/` and downloaded dependencies contain local or licensed material and are largely ignored by Git. Git does not serve as a backup for ignored files. Keep these folders in the project's research backup.

## Build outputs and caches

Disposable outputs include Python bytecode, `.pytest_cache/`, pip download caches, LaTeX auxiliary files, `web/dist/`, old deployment archives, and browser pack directories absent from the current `dist/browser-assets/manifest.json`.

Keep the current browser manifest and every asset it references. Also retain model snapshots, precomputed embedding indexes, frozen experiment inputs, API responses, checkpoints, metrics, and manuscript sources/PDFs. Embedding indexes and saved model responses avoid unnecessary recomputation or new paid calls.

Rebuild the browser with `npm run build` in `web/`. Recreate release staging copies with `scripts/package_embeddings.py`, and export browser packs with `scripts/export_browser_embeddings.py`; consult each script's help and `web/README.md` for the intended configuration.

The cleanup inventory is recorded in `artifacts/repository_cleanup_20261216/`; manuscript/artefact consolidation decisions and verification are in `artifacts/repository_consolidation_20261216/`.
