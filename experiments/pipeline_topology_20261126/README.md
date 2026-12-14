# Linear versus parallel CodeMapper retrieval (exploratory)

This experiment is separate from the implementation and paper. It uses updated
EDF wording and updated references for the **same seven original validation
phenotypes**, excluding diabetes and every newly added phenotype. The original
619,527-code study corpus remains fixed. Component choices are not reselected.

| Model steps | Ranking (BM25:semantic) | Decision | Review |
| --- | --- | --- | --- |
| Local | MiniLM, 50:50 | kirp/jpt-4b | Qwen3.5-9B, MLX 8-bit |
| Proprietary | OpenAI text-embedding-3-large, 35:65 | jev-1.14.0 | gpt-6-luna, medium |

Within each branch:

1. **Linear:** the original ranking, stopping, classification and review rules.
2. **Parallel:** union that exact classified ranking prefix with all available
   CodeMapper-derived codes, classify the additional codes, then apply the same
   confidence-based review policy to the union. Shared preliminary decisions are
   reused. Every CodeMapper code in the study corpus receives a decision, even
   beyond ranking's adaptive stopping point. Duplicate codes are classified once.

CodeMapper uses its actual production Peregrine concept recognizer on the EDF
preferred name and synonyms, selects all concepts retained by its default
semantic-type filter, retrieves their terminology codes, and performs **one
narrower-concept expansion round**. This is a fixed, simple automatic variant;
there is no manual concept selection, gold-code seeding, ranking-code seeding,
broader-concept expansion, iterative loop, or Jev expansion selector. Full EDF
definitions and rules guide every classification. Names/synonyms are deliberately
used for discovery to avoid treating incidental diseases mentioned in the
definition or exclusion rules as seed concepts. This choice is fixed before
scoring; other CodeMapper policies are outside this experiment.

Both parallel arms depend on **hosted VAC4EU CodeMapper**, so “local” describes
the ranking, decision and review models, not an offline end-to-end system.
The production service uses UMLS 2025AB and its own vocabulary releases, which
are archived in service_metadata.json. Retrieved identifiers are intersected
with the original study corpus; this does not imply that the concept graph
itself is pinned to each study vocabulary release. Original corpus descriptions
are used for all classification calls. The older release-pinned testing API
used for our post-review mapping does not expose text recognition or narrower
concept expansion; this experiment uses the actual production frontend API.

Recall's denominator is **available Narrow reference codes**. Unavailable codes
are reported separately. Precision treats predicted Narrow codes absent from
the reference as false positives, so it remains dependent on reference
completeness. Paired changes describe these seven development conditions; they
are not held-out evidence. Final review is independently capped at the original
300 lowest-confidence codes per arm, so extra candidates can displace other
review candidates; this is part of the fixed pipeline behavior being tested.

Run from the repository root with `.venv-study/bin/python`:

```sh
python -m experiments.pipeline_topology_20261126.common
python -m experiments.pipeline_topology_20261126.collect_concepts
python -m experiments.pipeline_topology_20261126.run --branch proprietary
python -m experiments.pipeline_topology_20261126.prepare_local_scores
python -m experiments.pipeline_topology_20261126.run --branch local
python -m experiments.pipeline_topology_20261126.report
python -m experiments.pipeline_topology_20261126.verify
```

External clinical-text processing by VAC4EU CodeMapper, OpenAI and Jev/TypeSafe
was explicitly authorized for these seven EDFs. Existing corpus embeddings are
read only; only the seven proprietary query embeddings are requested. Sessions
stay in memory and reports contain no credentials. Each completed model batch
is checkpointed, allowing the same commands to resume interrupted runs.
Model response identifiers, local reviewer raw outputs, source hashes, candidate
provenance, and per-code decisions remain in the isolated result directory:
`results/experiments/pipeline_topology_20261126/`.

An existing local run can be resumed with
`python -m experiments.pipeline_topology_20261126.run_cached_local --branch local`.
This holds previously generated Qwen answers fixed for identical complete
requests (EDF, candidate records, model revision, implementation and settings).
It changes no model inputs or settings; changed batches still receive fresh
inference. The cache and reuse audit are retained alongside the checkpoints.
The wrapper also restores omitted trailing Read-v2 padding dots only when
they uniquely identify an explicitly requested five-character code. This
formatting correction never changes a clinical label or maps unrelated codes.
All corrections and helper versions are audited; shared source files are not
modified.
