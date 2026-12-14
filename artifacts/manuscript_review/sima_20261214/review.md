# Sima’s returned Introduction/Methods: incorporation and synchronisation audit

**Subsequent update:** following authorisation, compatible edits were selectively
merged into `manuscript/jamia_open_sima_merged_20261214/` and staged for
`manuscript/jamia_open_consistent_20261214/`. See the new version's
`sima_merge_notes.md` and `sima_before_after.html`. The assessment below records
the pre-merge state and explains the selections and unresolved items.

Assessment date: 14 December 2026. **This returned Word review has not been
incorporated as a review into the then-current manuscript.** It is different from
Miriam’s October review, which was assessed and partly incorporated on 28 October.
Some of Sima’s points overlap with existing prose or have since been addressed
independently by the new parallel-pathway design.

## File identity and history

- Reviewed file: `manuscript/merged_introduction_methods_20261029.docx`.
- Reviewer: Sima Mohammadi; seven comments dated 4–6 November 2026.
- Word metadata: last saved 27 November 2026. The October date in the filename
  identifies its underlying export, not the date of Sima’s review.
- Track Changes: 437 insertion elements and 141 deletion elements. Word splits
  edits into fragments, so these are **not 578 separate scientific suggestions**.
- The view with Sima’s edits rejected closely matches the archived 29 October
  Word export (word-sequence match 0.9954). This identifies the base document;
  it does not measure incorporation or scientific agreement.
- Earlier reviewed file: `/Users/rkuiper/Downloads/Manuscript.docx`, with Miriam’s
  31 comments and a separate matching source-hash audit. That earlier audit
  does not cover this returned Sima document.

The compiled December manuscript used for this comparison is
`manuscript/jamia_open_parallel_20261214/`. The consistent-validation version is
being generated separately and does not automatically ingest Sima’s Word edits.
The current compiled Introduction and EDF-preparation source are byte-identical
to the October colleague-merged versions. Methods has changed substantially
since then to describe updated data, models and the optional parallel pathway.

## How far out of sync?

| Area | Assessment | Appropriate treatment |
| --- | --- | --- |
| Introduction | Mostly the same underlying text. Sima trims the closing technical paragraph, sharpens the two objectives, adjusts citations and expands the TrialCode Agent account. | Her editorial work is still usable; merge selectively while keeping the current study aim and accurate citations. |
| Title/authors/affiliations | Sima supplies a revised title and a proposed author/affiliation block; the manuscript still has placeholders. | These are unincorporated author details, not obsolete experimental results. Confirm the final author list and affiliations before applying. |
| Study organisation | Her copy proposes four phases, separating type 1 diabetes from 13 additional phenotypes. The current dataset has seven validation plus fourteen retrospective test EDFs, including diabetes. | The internal phenotype counts largely reconcile: 7 + 1 + 13 = 21. Decide whether to retain three phases or split out the additional-phenotype evaluation. Do not imply that every proposed branch/phase has completed just because it appears in the Word text. |
| EDF-development pilot | Current prose says ten pilot phenotypes; her revisions say seven and promise an initial-versus-final EDF comparison in Appendix 2. | Confirm whether these describe different development/evaluation sets. Do not silently change ten to seven or claim a controlled EDF-version experiment without a matching documented analysis. |
| EDF preparation/review | New detail includes standard ChatGPT access, handling missing/conflicting source information, two named medical reviewers, third-reviewer adjudication, and versioned prompt/template records. | These useful author-supplied details are not yet in the manuscript. Reconcile them with the actual preparation history and available archives. |
| Reference construction | Adds initial review independent of LLM predictions, subsequent expert adjudication of discrepancies, reference corrections/additions, retention of initial/final lists, and separate counts of newly confirmed codes. | Important new provenance information. Establish which reference versions were produced this way and which frozen runs used them; do not infer independence of the final reference from the initial-reference statement. Separate counts need a source change/adjudication ledger. |
| Terminology sources | The returned text says “five” exports while listing six. It proposes ICD-10-CM 2025 and SNOMED March 2025, whereas recorded local source identifiers contain ICD-10-CM 2026 and SNOMED 2025-09-01. It also describes unavailable reference codes as primarily historical. | Resolve the number and verify edition metadata. Filenames are source identifiers, not independent proof of official release dates. Absence from the loaded corpus does not by itself establish that a code is historical. |
| Pipeline models and ranking | Still describes MiniLM/shared historical configurations, Jev/Luna selection and a later exploratory embedding extension. Current branch settings are MiniLM 30:70 and OpenAI 45:55, with pinned versions and refreshed model/reviewer selection in progress. | Replace these technical particulars with the consistent run’s actual protocol and selected results. Preserve wording that still accurately describes tokenisation, queries and stopping. |
| CodeMapper | The comments favour retrieval, but much proposed text still describes post-review Narrow seeds, direct links, promotions and no descendants. Current Figure 2A and Figure 6 use optional parallel retrieval with one narrower-concept round before classification/review. | Her retrieval principle now aligns with the chosen architecture. Rewrite the old mapping section rather than accepting it literally. Two “what does it mean?” comments concern passages that are now obsolete. |
| Performance table | Introduces conditional classification recall/precision/F1 alongside retrieval and end-to-end metrics. Current primary results are end-to-end, with classified/unclassified misses reported separately. | Conditional metrics would be additional derived analyses; do not label them as already reported. They can be calculated from saved predictions if included. Keep denominator definitions explicit. |
| Promised appendices/release | Promises prompt/source archives, an EDF-version comparison and adjudicated-addition counts; leaves a release/commit placeholder. | Verify that these materials and analyses exist before converting promises into submission claims. |

This is **not a document that needs discarding or rewriting from scratch**.
Its Introduction remains close to the current source, and its EDF/reference
preparation details may fill genuine documentation gaps. The technical Methods
require a targeted rebase onto the actual current experiments. A single global
percentage of “out of sync” would obscure those different issues.

## Seven comments and current disposition

1. **Too much methodological detail in the Introduction:** still applicable and
   not implemented; the current closing Introduction paragraph retains the
   detailed workflow/study-phase account that Sima proposes cutting.
2. **Embedding paragraph versus classification section:** her exact
   restructuring is unmerged. Adapt it to the coherent encoder/model comparison
   rather than preserving the old post-freeze account.
3. **“Descendants are outside this study”:** superseded. The new optional
   pathway explicitly has one narrower-concept expansion round.
4. **“Post-review Narrow codes are frozen as CodeMapper seeds”:** superseded.
   Current parallel discovery uses the EDF preferred name and synonyms before
   classification.
5. **UMLS should support retrieval rather than classification:** the substantive
   direction is now addressed independently by the parallel candidate pathway.
   Its codes still receive full EDF-based classification and selective review.
6. **Streamlit loads EDFs rather than creating them:** preparation and runtime
   selection are already described separately. “Loads/selects previously
   prepared EDFs” would make the interface sentence clearer.
7. **Is “168” correct?** Yes. The saved published-baseline metrics contain 168
   submissions: four models × seven phenotypes × two corpus scopes × three runs.
   These are archived published outputs, not 168 new calls to those models.

## Recommended merge approach

1. Carry over the usable Introduction edits and author-supplied preparation
   details into the new manuscript version, without overwriting current
   experimental descriptions.
2. Reconcile the pilot count, review/adjudication history, reference-version
   lineage, terminology releases and promised appendix material with the authors.
3. Rewrite the technical pipeline and study-phase passages using the actual
   coherent-run configuration and completion record.
4. Apply the remaining applicable comments and keep superseded comments marked
   as such. Avoid accepting all tracked changes at once.

This audit changed no Word documents, manuscript sources, clinical references,
model inputs or frozen protocols. The running consistency refresh is unaffected.

## Audit artifacts

- `review_audit.json`: source hashes, comments, exact anchors, dates and extracted
  original/proposed paragraph text.
- `tracked_text_comparison.html`: self-contained side-by-side tracked-text
  comparison, with a toggle for unchanged paragraphs. It compares the Word base
  with Sima’s proposed text; it is **not** an accepted-edit manuscript.
- `word_original_view.txt` and `word_proposed_view.txt`: readable text views.
- Existing earlier review: `manuscript/jamia_open_colleague_merged/miriam_review_20261028/comment_review.md`.
