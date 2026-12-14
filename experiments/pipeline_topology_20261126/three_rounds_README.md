# Two additional CodeMapper expansion rounds

This is the proprietary-only follow-up requested after the original seven-EDF
comparison finished. Outputs are separate in
`results/experiments/pipeline_topology_20261126/proprietary_three_rounds/`.
The active implementation, paper and completed original comparison are unchanged.

The original automatic concept recognizer, names/synonyms, semantic filters,
dictionary and model choices remain fixed. The follow-up accumulates **three
narrower-concept rounds in total**: the original round plus two additional
rounds from newly discovered CUIs. Visited concepts are not expanded repeatedly.
Unavailable intermediate concepts remain eligible for expansion, because their
children can map to available dictionary codes. No Jev expansion selector is used.

Original ranked prefixes and preliminary decisions are reused. New available
codes receive Jev-1.14.0 decisions; GPT-6 Luna reviews the expanded union using
the original confidence threshold and 300-code cap. GPT review runs afresh, so
changes can include review variation. In particular, AMI's candidate union was
unchanged and its score change cannot be attributed to additional retrieval.

The original completed experiment, definitions, references, ranking scores and
model outputs must be present. With the existing isolated inputs/checkpoints:

```sh
.venv-study/bin/python -m experiments.pipeline_topology_20261126.three_rounds
.venv-study/bin/python -m experiments.pipeline_topology_20261126.three_round_report
```

`ranking_score_hashes.json` archives the seven preserved ranking score files;
their ordered prefixes were checked against the original linear decisions.
The report verifies those hashes, input and original-output hashes, component
settings, candidate unions, shared labels and recomputed scores. Expansion API
audits are retained in `codemapper/initial_collection_calls.json` and
`codemapper/calls.json`; model response IDs and usage are in `api_audit/`.

The report and plots compare the proprietary linear, parallel one-round and
parallel three-round pipelines. Recall is restricted to available reference
Narrow codes. All results remain exploratory and use the seven previously used
development conditions; no component selection was repeated.
