"""Record editorial checks and final PDF hashes without modifying inference outputs."""
from pathlib import Path
import hashlib,json,re,shutil
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'manuscript/preprint_corrected_threshold_20261215';O=ROOT/'artifacts/manuscript_review_20261216'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
text=(O/'after.txt').read_text();pages=text.split('\f');figpages={}
for i,t in enumerate(pages,1):
 for m in re.finditer(r'Figure ([1-9]) (?=[A-Z(])',t):figpages[int(m[1])]=i
assert figpages[1]==2 and figpages[2]==3 and len(figpages)==9,figpages
assert len([p for p in pages if p.strip()])==42
for n in ['main.log','review.log']:
 s=(P/n).read_text(errors='replace')
 assert not any(x in s for x in ['LaTeX Error','Undefined control sequence','undefined references','undefined citations','Float too large'])
assert 'Overfull' not in (P/'main.log').read_text(errors='replace')
report={'status':'complete','pages_before':46,'pages_after':42,'main_figures':9,'appendix_tables':14,'appendix_figures':8,'standalone_appendix_sections':5,'verified_numerical_table_rows':154,'main_figure_pages':figpages,'pdf_sha256':{n:sha(P/n) for n in ['main.pdf','review.pdf']},'changes':['Clarified 7,000 code--phenotype memberships, permitting overlap across EDFs.','Added full CPRD (291,711) and Read-only (105,349) corpus sizes.','Clarified Sol selection among hosted reviewers.','Made differing EDF/benchmark precision definitions explicit in Discussion.','Made parallel CodeMapper explicit in the Phase 3 figure caption.','Expanded guiding text for appendix metrics, confusion counts, stage definitions, reference outcomes and benchmark grades.','Corrected model-prompt quotation marks and obsolete Streamlit availability wording.','Removed an empty appendix divider, combined short adjacent tables, kept table headings with their content, and removed artificial vertical stretching.'],'removed_scientific_items':[],'unresolved_author_items':['Corresponding author and email','Detailed contribution roles','Funding and conflict disclosures','Institutional ethics determination and data permissions','Acknowledgments and final AI-use disclosure approval'],'layout_note':'Full-width detailed plots retain space below them to preserve label legibility. The review layout retains a template-generated 12pt title-box warning; the rendered title is visually intact.'}
for p in [O/'review_report.json',P/'editorial_review_20261216.json']:p.write_text(json.dumps(report,indent=2)+'\n')
md='''# Manuscript review, 16 December 2026

The completed corrected-threshold preprint was reviewed against the final saved metrics and rendered page by page. No inference or scientific configuration changed.

## Changes

'''+''.join('- '+x+'\n' for x in report['changes'])+'''
## Appendix coverage and necessity

All 14 numbered appendix tables, eight appendix figures and five standalone explanatory sections have substantive main-text references. The generic Additional material listing was not counted as a citation. The standalone EDF field-use table is covered by the Methods hyperlink to its section. All retained figures and tables have accompanying guidance. Numerical companions to figures retain exact values or confusion counts; comparator tables retain distinct grading, reference, run-variation and formatting audits. No scientific appendix item was removed.

## Validation and layout

154 numerical table rows were matched against final saved results (Tables A2, A4, A5, A11 and A13); main numerical summaries were checked against regenerated means. Both PDF layouts compiled without errors or unresolved references. All 42 main-PDF pages were visually inspected in rendered contact sheets, with selected pages inspected at larger size. Main Figures 1 and 2 remain on pages 2 and 3. The preprint was reduced from 46 to 42 pages without reducing plot sizes. The main PDF has no overfull boxes. The review layout has a template title-box warning without a visible clipping defect.

## Remaining author input

Corresponding contact, contribution roles, funding/conflict statements, ethics/data-permission confirmation, acknowledgments and final AI-use disclosure approval remain explicitly incomplete. Existing caveats on terminology source identifiers, EDF provenance and independent validation were retained.
'''
(O/'README.md').write_text(md)
old=P/'figure_table_audit.md'
if not (O/'before_sources/figure_table_audit.md').exists():shutil.copy2(old,O/'before_sources/figure_table_audit.md')
old.write_text(md)
for name in ['corrected_primary_results_audit.json','consistency_audit.json','final_results_audit.json']:
 p=P/name
 if p.exists():
  v=json.loads(p.read_text());v['pdf_sha256']=report['pdf_sha256'];v['editorial_review']='editorial_review_20261216.json';p.write_text(json.dumps(v,indent=2)+'\n')
print(json.dumps({k:report[k] for k in ['status','pages_before','pages_after','verified_numerical_table_rows','main_figure_pages']}))
