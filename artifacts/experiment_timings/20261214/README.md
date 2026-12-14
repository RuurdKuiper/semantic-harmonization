# Test-run timings

Generated 2026-12-14T17:16:14.149827+01:00.

| Branch | Status | Elapsed overall | Checkpointed model time |
| --- | --- | --- | --- |
| proprietary | complete | 23m 51s | 15m 09s |
| local | running | 7m 41s | 7m 22s |

Overall elapsed time includes preparation, retrieval, model calls, checkpoint writing and service overhead. Launch times are inferred from the original log creation timestamps; completion times are explicitly recorded. Model time sums saved batch timers once per stage; parallel decision totals already include ranked classification, so these are not counted twice.

The proprietary run includes fresh CodeMapper discovery and hosted model calls. The local run reuses discovery and ranking caches and uses local model inference. This is observed operational timing, not a matched hardware or fresh-start benchmark. Incomplete local batches and later reviews are absent from its current model-time total.

Refresh this report without changing either run: `.venv-study/bin/python -m experiments.test_timings_20261214.report`.

Per-EDF stage durations and completion flags are in `test_set_timings.csv`.
