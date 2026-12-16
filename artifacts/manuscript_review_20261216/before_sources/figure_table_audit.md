# Figure and table audit

The audit covers the compiled article and its integrated appendix. Archived drafts and the review-layout wrapper are excluded from duplicate counts.

## Corrections

- Removed the appendix copies of main Figures 4 and 5, which used the same graphic files.
- Ordered all appendix tables first (A1–A15), followed by figures (A1–A4).
- Renumbered the remaining appendix figures in study order: MiniLM/OpenAI weight sweeps, retrieval recall, local selective review, and the embedding comparison after selective review.
- Updated text references and the generation code so rebuilding preserves these changes.

## Verification

- Eight main figures and four appendix figures; all 12 graphic files have distinct content hashes.
- Two main tables and 15 numbered appendix tables. Table A7 contains several stage-specific component tables.
- No identical complete table bodies in the expanded article source.
- No repeated LaTeX labels, unresolved figure/table references, or unmentioned numbered appendix items.
- Appendix numbering and order checked in the compiled PDF.

## Overlap retained for review

- Table A9 repeats the diabetes confusion-count subset of Table A7 in a more compact arrangement. The table is retained because the current removal authorization covers the two exact figure duplicates.
- Tables A6 and A8 provide numerical recall/precision/F1 values corresponding to main review and preliminary-decision figures. These are numerical companions, rather than duplicate tables.
- Table A14 and Table A15 retain the original MiniLM baseline alongside the controlled embedding alternatives. Some baseline values also appear in Tables A6 and A7; retaining that baseline enables within-experiment comparison.
- Pilot Tables A2 and A3 share true-positive counts. Table A3 additionally separates missed positives into classified and unclassified codes.

All distinct analyses and all tables were retained. Results and model configurations were unchanged.
