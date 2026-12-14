# Proposed prose cuts for author approval

Update: the author subsequently approved items 3, 4 and 6. These are now
implemented, along with moving the condensed related-work table to Appendix
Table A18 and retaining a brief comparison in the main text. The author then
approved the specific before/after proposal for item 2; that consolidation and
the shorter Figure 2 caption are now implemented. Items 1 and 5 remain unapplied.
The original proposals below are retained as a decision record.

Reviewed the current `jamia_open_sima_merged_20261214` manuscript. These are
proposals only: none of the prose cuts below has been applied. The authorised
table relocation/condensation and the necessary table-reference updates are
implemented separately. Approximate savings below are editorial estimates,
not measured changes; allow roughly 350–500 words overall after a careful pass.

1. **Introduction: detailed descriptions of related systems.**
   The paragraph starting “Recent work has extended LLM applications…” describes
   Matthewman, TrialCode Agent, PhenotypeRefiner and DARWIN EU. Related-work
   discussion and the comparison table cover those systems again. Keep a short
   introduction establishing the research context and gap, including the
   TrialCode Agent citation; leave system-specific workflows and evaluation
   limitations in the comparison section. Estimated saving: 70–100 words.

2. **Methods: repeated study design.**
   “Event selection and study design,” the Figure 2 caption, and “Frozen-pipeline
   evaluation” each describe selection, the retrospective test and the external
   benchmark. Keep the phase outline and split in the first subsection, leave
   selection/freeze policy in the evaluation subsection, and shorten the caption
   to what the diagram needs. Preserve retrospective exposure and the absence
   of an independent hold-out. Estimated saving: 60–90 words.

3. **Methods and captions: repeated optional-pathway mechanics.**
   The optional CodeMapper subsection, Figure 2 caption and Figure 6 caption
   repeat name/synonym recognition, one narrower expansion round, deduplication,
   classification and review, and no automatic acceptance/post-review mapping.
   Keep the complete protocol in Methods; captions need the compared arms and
   a short explanation of the dashed route or hatched bars. Preserve the hosted
   service qualification for the otherwise local branch. Estimated saving:
   60–90 words, allowing for overlap with item 2.

4. **Discussion: repeated benchmark interpretation.**
   The opening Discussion paragraph, the matched-comparison paragraph in
   related work and the paragraph starting “The Matthewman evaluation extends…”
   all reiterate high recovery with weaker local precision. Keep comparative
   numbers and caveats in related work. Reduce the practical implication to
   one sentence about phenotype-name inputs, retaining the limitation that this
   is not a controlled EDF-versus-no-EDF experiment. Estimated saving: 70–100 words.

5. **Methods and Discussion: repeated validity qualifications.**
   Corpus constraints, the distinction between code validity and clinical
   appropriateness, missing-reference false positives and available-reference
   denominators appear in several subsections. Keep scoring definitions in
   Methods and their implications in Limitations; shorten their restatement in
   “Practical implications and strengths.” Do not remove the clinical or scoring
   caveats themselves. Estimated saving: 30–50 words.

6. **Limitations, Future work and Conclusion: repeated next steps.**
   Independent phenotypes, repeated runs, workload measurement and patient-level
   validation recur across these sections. Keep the evidential limitations in
   Limitations, a concise evaluation agenda in Future work, and one concluding
   sentence. Retain the distinction between code-level and patient-level
   validation. Estimated saving: 60–90 words.

The protocol-driven rewrite of the still-running validation results will
supersede some older configuration wording automatically. That update is
separate from these discretionary prose cuts. Counts and performance estimates
must continue to match their specific validation/test configurations.
