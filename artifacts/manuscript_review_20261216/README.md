# Manuscript review, 16 December 2026

The completed corrected-threshold preprint was reviewed against the final saved metrics and rendered page by page. No inference or scientific configuration changed.

## Changes

- Clarified 7,000 code--phenotype memberships, permitting overlap across EDFs.
- Added full CPRD (291,711) and Read-only (105,349) corpus sizes.
- Clarified Sol selection among hosted reviewers.
- Made differing EDF/benchmark precision definitions explicit in Discussion.
- Made parallel CodeMapper explicit in the Phase 3 figure caption.
- Expanded guiding text for appendix metrics, confusion counts, stage definitions, reference outcomes and benchmark grades.
- Corrected model-prompt quotation marks and obsolete Streamlit availability wording.
- Removed an empty appendix divider, combined short adjacent tables, kept table headings with their content, and removed artificial vertical stretching.

## Appendix coverage and necessity

All 14 numbered appendix tables, eight appendix figures and five standalone explanatory sections have substantive main-text references. The generic Additional material listing was not counted as a citation. The standalone EDF field-use table is covered by the Methods hyperlink to its section. All retained figures and tables have accompanying guidance. Numerical companions to figures retain exact values or confusion counts; comparator tables retain distinct grading, reference, run-variation and formatting audits. No scientific appendix item was removed.

## Validation and layout

154 numerical table rows were matched against final saved results (Tables A2, A4, A5, A11 and A13); main numerical summaries were checked against regenerated means. Both PDF layouts compiled without errors or unresolved references. All 42 main-PDF pages were visually inspected in rendered contact sheets, with selected pages inspected at larger size. Main Figures 1 and 2 remain on pages 2 and 3. The preprint was reduced from 46 to 42 pages without reducing plot sizes. The main PDF has no overfull boxes. The review layout has a template title-box warning without a visible clipping defect.

## Remaining author input

Corresponding contact, contribution roles, funding/conflict statements, ethics/data-permission confirmation, acknowledgments and final AI-use disclosure approval remain explicitly incomplete. Existing caveats on terminology source identifiers, EDF provenance and independent validation were retained.

## Background-first appendix guidance

All fourteen numbered appendix tables, eight figures and the EDF field-use table now introduce the purpose/background before explaining their contents and notation. The approved Table A9 explanation is retained. All numerical table contents and figure data are unchanged; 154 numerical rows and all appendix references were checked. Both layouts compile, the main text is unchanged, and the main PDF remains 42 pages. Table A10 uses slightly tighter row gaps, with unchanged font size, to keep its text and data on one page. The current results publisher reapplies this editorial layer after regenerating tables. Full before/after text and checks are recorded in `appendix_plain_language.json`.

## Appendix streamlining and landscape test plot

The later author-requested revision removes former Tables A2, A4, A5, A6, A7, A8, A10 and A11 from the integrated appendix. The five remaining tables are renumbered A1--A5. The administrative reference-availability table is retained outside the public appendix. Table A1 now includes both CPRD scopes below a thin divider and sorts the six study vocabularies by decreasing size. Former A3 is now Table A2, titled Phase 1: per-EDF confusion counts, with its separate local-review panel removed. Reference harmonisation is described in Methods. Detailed grading and published-run rescoring are in the manuscript's `additional_supplementary_material/` folder; original runs are attributed to Matthewman et al. Figure A8 is a single landscape page of final reviewed results, with averages on the right and two bars per EDF. The main PDF is 35 pages. All 114 retained numerical table rows and 90 plotted bar values match saved results; all appendix references resolve and 415 frozen scientific hashes remain unchanged. The historic table-template restoration and re-streamlining path was checked on a temporary copy.

The final presentation check confirms matching appendix heading styles, removal of both requested execution passages, and a lossless table-template regeneration roundtrip. Independent rescoring of 42 final EDF pipelines and checks of 189 saved EDF metric rows and 28 benchmark rows confirm corpus-present reference denominators. Evidence is retained in `legacy/internal_administration/metric_denominator_verification.json`. All 415 frozen scientific source hashes still match.

## Final appendix organisation

The current edition leads with Appendix A (metrics), then B (example EDF), C (EDF field use), D (execution details), and E (model prompts). Appendix F1--F5 headings identify the descriptions of Tables S1--S5; G1--G8 identify Figures S1--S8. Former phase prefixes were removed from the example and field-use chapter names. The identifier-format audit is Table S2, confusion counts Table S3, controlled post-review embeddings Figure S3, local review Figure S4, landscape Phase 2 test results Figure S5, and Phase 3 benchmark detail Figures S6--S8. Each numbered series follows its first substantive main-text citation. All 114 retained numerical rows and 90 plotted values match saved results. The 35-page PDF was visually inspected and the restore/regenerate/reorganise cycle preserves source text ignoring whitespace. All 415 frozen scientific hashes match. Current evidence: `appendix_organization_verification.json`.

Ranking terminology: the full terminology corpus is ranked, with AP per EDF and MAP across validation EDFs selecting ranking weights. Figure S2 is supplementary ranking coverage at fixed cutoffs. The hit/miss terminology was removed; CodeMapper candidate retrieval and literature descriptions retain retrieval terminology. `ranking_language.py` reapplies the editorial changes after result regeneration. Predictions and numerical results are unchanged.
