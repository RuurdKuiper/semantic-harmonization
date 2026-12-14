# Figure 6: selected final pipelines with and without parallel CodeMapper

This follow-up supplies the matched proprietary comparison requested for the
revised manuscript. It uses OpenAI text-embedding-3-large with 45:55
BM25:semantic weighting, GPT-6 Luna Decisions and GPT-6.1 Sol selective review.
These are the components selected by the current validation figures. Component
selection was sequential, not a joint search of every possible combination.

The seven complete baseline outputs and exact ranking arrays are reused from
`results/experiments/final_run_20261214/embedding_comparison/pipelines/openai_w0.45/`.
The baseline mean post-review F1 is 0.853424. The new arm unions the exact
adaptively classified prefix with all corpus-available codes from the existing
one-round CodeMapper discovery. Shared preliminary labels remain fixed. Only
additional candidates need fresh preliminary decisions. The same confidence
threshold and 300-code review cap apply to the union; changed review contexts
receive fresh inference, while exactly identical complete review batches reuse
their real baseline answers. Reuse identities include complete candidate records,
EDF fields and call settings. Provider-response metadata are retained by the
final-run audit adapter with this output directory recorded in each event.

The CodeMapper snapshot uses preferred-name/synonym Peregrine recognition,
default semantic-type filtering and one narrower-concept round. It supplies
candidates, never automatic Narrow acceptance after review. Cached discovery is
reused only after verifying identical EDF wording, references and study inputs.
There are no new CodeMapper calls, query embeddings or terminology embeddings.

The user explicitly chose to retain the saved local comparison at MiniLM 50:50,
JPT-4B and Qwen3.5-9B instead of rerunning local models at the new 30:70 weight.
Those paired final-pipeline runs already use the updated EDFs/references. They
are distinct from the earlier-input local component results retained in Figures
4–5. The local model steps run on-device; the optional CodeMapper service is
hosted. No new local model inference is performed here.

All comparisons concern the same seven development diseases and corpus. Each
arm has one completed run. Review selection/context and stochastic generation
can contribute to score changes when batches differ. Scores and macro means do
not establish statistical significance. References enter scoring, not discovery
or model prompts.

```sh
.venv-study/bin/python -m experiments.figure6_parallel_20261214.run --prepare
.venv-study/bin/python -m experiments.figure6_parallel_20261214.run --detach
tail -f results/experiments/figure6_parallel_20261214/run.log
```

The existing user approval for EDF/candidate processing by OpenAI covers this
requested follow-up. Credentials are read from `.env`, never archived. Completed
batches are checkpointed. `protocol.json` freezes all consumed baseline, score,
discovery and implementation hashes. `status.json` records completion or errors.
`metrics.csv` is complete only after both arms cover all seven diseases.

After completion, `manuscript/jamia_open_parallel_20261214/revise_figure6.py`
recomputes all 28 proprietary/local, linear/parallel post-review metrics directly
from saved records, checks them against the experiment CSVs, regenerates Figure
6 and its appendix counts, and verifies that Figures 1–5 and Figure 7 onward
remain unchanged. Source audit and per-EDF values accompany the manuscript.

Verification before execution: 12 focused checks passed for the existing
parallel-union behavior and final-run reference/scoring safeguards.
