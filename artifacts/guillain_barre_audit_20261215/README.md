# Guillain–Barré missed-code audit

Both selected final pipelines include parallel CodeMapper retrieval and selective review. Scoring uses 16 corpus-present Narrow reference pairs. Proprietary includes 13/16 (recall 81.25%); local includes 12/16 (75%). The saved final metrics are reproduced exactly. No new model calls, reference changes or manuscript changes.

## Saved stage evidence

| Pipeline | Code | Description | Rank | Initial label | Confidence | Reviewed | Final label | Saved review explanation |
|---|---|---|---:|---|---:|---|---|---|
| proprietary | 230657007 | Axonal sensorimotor neuropathy | 1225 | Unclassified | — | False | Unclassified | No reasoning-review explanation archived for this code. |
| proprietary | 277189006 | Subacute inflammatory demyelinating polyradiculoneuropathy (disorder) | 186 | Exclude | 1.000 | False | Exclude | No reasoning-review explanation archived for this code. |
| proprietary | 766049000 | Acute sensory ataxic neuropathy | 697 | Exclude | 1.000 | False | Exclude | No reasoning-review explanation archived for this code. |
| local | 1172701002 | Facial diplegia with paresthesia (disorder) | 296 | Exclude | 0.376 | False | Exclude | No reasoning-review explanation archived for this code. |
| local | 230657007 | Axonal sensorimotor neuropathy | 2484 | Unclassified | — | False | Unclassified | No reasoning-review explanation archived for this code. |
| local | 277189006 | Subacute inflammatory demyelinating polyradiculoneuropathy (disorder) | 34 | Exclude | 0.650 | False | Exclude | No reasoning-review explanation archived for this code. |
| local | 766049000 | Acute sensory ataxic neuropathy | 3462 | Exclude | 0.298 | True | Exclude | Acute sensory ataxic neuropathy is a specific neuropathy variant but lacks explicit GBS diagnosis; insufficient specificity. |

## Interpretation

- Axonal sensorimotor neuropathy (230657007) lies below the processed ranked prefix in both branches (rank 1,225 after 640 processed candidates for proprietary; rank 2,484 after 480 for local). It was not supplied by the parallel candidate union. Neither classifier made a decision on it.
- Subacute inflammatory demyelinating polyradiculoneuropathy (277189006) was classified Exclude by both initial models, with confidence above the 0.30 review threshold. Saved initial explanations contain option probabilities, not clinical rationales.
- Acute sensory ataxic neuropathy (766049000) was outside both processed ranked prefixes but was added by parallel CodeMapper retrieval. Proprietary Exclude confidence 1.0 prevented review. Local confidence 0.298 triggered Qwen review, which retained Exclude with the explanation quoted in the table.
- Facial diplegia with paresthesia (1172701002) was included by the proprietary branch but excluded by JPT. JPT confidence 0.376 exceeded the review threshold. This wording is explicitly listed among the frozen EDF synonyms, so the exclusion conflicts with that supplied guidance; no natural-language JPT rationale is available.
- The reference marks all four as Narrow. The EDF explicitly accepts named GBS variants but treats nonspecific acute inflammatory neuropathy without a specific GBS diagnosis as insufficient for Narrow. The sensory/subacute boundary warrants expert checking for consistent reference/EDF interpretation; the audit does not adjudicate their clinical validity.
- This is not a review-cap bottleneck: all 2 proprietary and all 10 local eligible decisions were reviewed. Errors can remain when an initial wrong answer has confidence above the review threshold.

`all_reference_positives.csv` preserves all 32 code-by-branch trajectories, `missed_codes.csv` the seven missed instances, and `audit.json` the source hashes.
