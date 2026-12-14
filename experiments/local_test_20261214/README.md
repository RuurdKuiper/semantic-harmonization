# Local retrospective test refresh

The fourteen updated EDF/reference pairs are identical to the proprietary
parallel-pathway test run and disjoint from the seven validation EDFs. The
completed validation selects MiniLM at 30:70 lexical:semantic weighting,
JPT-4B preliminary classification and Qwen3.5-9B-8bit selective review.

Model snapshots are pinned to the same revisions as validation and loaded
offline. The original MiniLM query score arrays are reused only after checking
their original signatures, complete EDF fields, ordered corpus and encoder
settings. Mixing the same arrays at 30:70 introduces no new embedding model.
CodeMapper discovery is copied from the completed proprietary test run after
checking the name/synonym query and exact corpus availability of every code.
No proprietary model predictions are reused.

The ranked prefix keeps the validation stopping rules and 10,000-candidate cap.
All available CodeMapper codes outside that prefix receive fresh JPT decisions.
One narrower-concept round is retained, with no automatic Narrow promotion.
Qwen reviews the union using the unchanged confidence threshold, 300-candidate
budget, batch size and thinking settings. Raw local responses, unique Read-code
padding repairs and exact request caches are archived separately.

All fourteen JPT cases run first, followed by all fourteen Qwen cases, releasing
model weights between phases. A GPU lock prevents duplicate local test workers.
Inputs, weights, settings and implementation hashes are frozen before inference.
Test references are used only for scoring; there is no test-set selection.
The historical exposure of these phenotypes makes this a retrospective test.

```sh
.venv-study/bin/python -m experiments.local_test_20261214.run --prepare
.venv-study/bin/python -m experiments.local_test_20261214.run --detach
```

Outputs and progress: `results/experiments/local_test_20261214/`. The inference
worker changes neither existing experiment results nor the manuscript. Completed
batches resume using the same fixed protocol. The pipeline includes cached
CodeMapper discovery from the hosted service; all new model inference is local.
