"""Editorial review of the completed corrected-threshold preprint; no inference."""
from pathlib import Path
import json,re,shutil
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'manuscript/preprint_corrected_threshold_20261215'
OUT=ROOT/'artifacts/manuscript_review_20261216'
NAMES=['main.tex','study_results.tex','methods_merged.tex','appendix.tex','study_recall_losses.tex','benchmark_table_appendix.tex','related_work_appendix.tex','model_prompts_appendix.tex']

def apply():
 (OUT/'before_sources').mkdir(parents=True,exist_ok=True)
 for n in NAMES:
  dest=OUT/'before_sources'/n
  if not dest.exists():shutil.copy2(P/n,dest)
 main=(P/'main.tex').read_text()
 main=main.replace(r'\usepackage{longtable}',r'\usepackage{longtable}'+'\n'+r'\usepackage{needspace}')
 main=main.replace('Source code and the Streamlit interface are linked in Methods.','Source code and the browser application are linked in Methods.')
 main=main.replace('Tables A1--A14 and Figures A1--A8 report the current study, controlled embedding comparisons and published-output audits. Tables precede figures in numerical order.','The appendix defines the metrics and EDF inputs, provides numerical results and comparator audits (Tables A1--A14), and presents detailed plots (Figures A1--A8), model prompts and execution provenance.')
 main=main.replace(r'\section*{Appendix: additional analyses and provenance}',r'\raggedbottom'+'\n'+r'\setlength{\LTpre}{6pt}\setlength{\LTpost}{8pt}'+'\n'+r'\section*{Appendix: additional analyses and provenance}')
 (P/'main.tex').write_text(main)
 s=(P/'study_results.tex').read_text().replace('Together they contain 7,000 evaluated Narrow reference codes,','Together they contain 7,000 evaluated Narrow code--phenotype memberships (codes can recur across EDFs),')
 s=s.replace(' Laya remains excluded from selection.','')
 s=s.replace('Phase 3: mean recall, precision and F1 across seven published benchmark phenotypes, separately for the full CPRD and Read-only corpora.','Phase 3: mean recall, precision and F1 across seven published benchmark phenotypes, separately for the full CPRD and Read-only corpora. Both study pipelines include parallel CodeMapper retrieval.')
 (P/'study_results.tex').write_text(s)
 m=(P/'methods_merged.tex').read_text().replace('Full and Read-only corpora are evaluated separately.','The full corpus contains 291,711 distinct browser identifiers; its Read-only subset contains 105,349. The two corpus scopes are evaluated separately.')
 (P/'methods_merged.tex').write_text(m)
 a=(P/'appendix.tex').read_text()
 a=a.replace('\\clearpage\n\\section*{Revised study: stage results}\nThese tables report the completed renewed validation analyses.\n\n','')
 a=a.replace('All three reviewers use the same selected proprietary preliminary outputs and updated validation inputs. Local branch-compatible Qwen review is shown separately.','All three reviewers assess the same OpenAI Decisions outputs, without parallel CodeMapper retrieval. R, P and F1 denote end-to-end recall, precision and F1; values are percentages. Qwen review of JPT-4B outputs is reported separately in Table A3 and Figure A3.')
 a=a.replace('FN includes available reference Narrow codes that were never classified. TN counts assessed negatives only.','TP, TN, FP and FN are true-positive, true-negative, false-positive and false-negative counts within the evaluated reference scope. FN includes reference Narrow codes that were never classified; TN counts assessed negatives only. The four panels separate preliminary decisions, shared-input reviewer comparisons, local-pipeline review and the final parallel-pathway comparison.')
 a=a.replace('All results use current EDFs, references and pinned model revisions; rankings are selected within each branch.','Preliminary decisions before selective review or parallel CodeMapper retrieval. R, P and F1 denote end-to-end recall, precision and F1; values are percentages. All models use the same EDFs and references, with branch-specific rankings and pinned model revisions.')
 a=a.replace('All conditions use OpenAI Decisions and GPT-6.1 Sol. AP is average precision; R/P/F1 are post-review percentages.','All conditions use OpenAI Decisions and GPT-6.1 Sol, without parallel CodeMapper retrieval. Weights are BM25:semantic. AP is retrieval average precision on a 0--1 scale; R, P and F1 are end-to-end post-review percentages. Only the encoder and retrieval weight vary.')
 a=a.replace('\\section*{Table A11. Controlled embedding comparison: confusion counts}\n','\\section*{Table A11. Controlled embedding comparison: confusion counts}\nNumerical stage results for the same encoder/weight conditions as Table A10. Decision denotes preliminary classification; review denotes selective review. N is the number of classified candidates and Reviewed the number sent for review. FN includes unclassified reference positives, whereas TN counts assessed negatives only; therefore N is not generally the sum of TP, TN, FP and FN.\n')
 # Keep short neighbouring tables together; large tables and detailed plots retain page starts.
 a=a.replace('\\clearpage\n\\subsection*{Table A2.', '\\Needspace{0.52\\textheight}\n\\subsection*{Table A2.')
 a=a.replace('\\section*{Table A4.', '\\Needspace{0.52\\textheight}\n\\section*{Table A4.')
 a=a.replace('\\clearpage\n\\section*{Table A7.', '\\Needspace{0.40\\textheight}\n\\section*{Table A7.')
 a=a.replace('\\clearpage\n\\section*{Table A10.', '\\Needspace{0.53\\textheight}\n\\section*{Table A10.')
 # A3's component headings must remain attached to their first rows.
 for title in ['Preliminary decisions','Reviewer comparisons','Local-pipeline reviews','Final pipelines with and without parallel CodeMapper']:
  a=a.replace('\\subsection*{'+title+'}', '\\Needspace{7\\baselineskip}\n\\subsection*{'+title+'}')
 a=a.replace('Qwen reviews JPT-4B decisions on updated EDFs/references with MiniLM 30:70, matching the local branch throughout Figures~\\ref{fig:study-decision_models}--\\ref{fig:study-mapping_branches}.','Qwen reviews JPT-4B decisions on updated validation EDFs/references with MiniLM 30:70, before parallel CodeMapper retrieval. Recall, precision and F1 are end-to-end percentages; Average weights the seven EDFs equally. This is the branch-compatible comparison for Figures~\\ref{fig:study-decision_models}--\\ref{fig:study-mapping_branches}.')
 (P/'appendix.tex').write_text(a)
 r=(P/'study_recall_losses.tex').read_text().replace('Available positives equal included, never classified and classified non-Narrow counts. Unavailable positives remain outside the recall denominator.','This validation-set audit separates ranking/stopping losses from classification exclusions in final reviewed lists, with and without parallel CodeMapper retrieval. Available positives equal Included + Unclassified + Non-Narrow; the last two columns sum to FN. Unavailable reference positives are shown for provenance and remain outside the recall denominator.')
 (P/'study_recall_losses.tex').write_text(r)
 b=(P/'benchmark_table_appendix.tex').read_text()
 b=b.replace('\\caption{Renewed published-benchmark results with parallel CodeMapper retrieval. Recall uses required references; precision accepts required or optional codes. Whole-list grades are deterministic.}','\\caption{Published-benchmark results after selective review, including parallel CodeMapper retrieval in both branches. Recall uses required references; precision accepts required or optional codes. Required is the number of reference positives in that corpus. Whole-list grades are C (all required codes, no reference-negative additions), P (all required codes with reference-negative additions), or I (one or more required codes missing).}')
 # This table follows a large validation audit and needs an independent page; keep explanatory caption with it.
 (P/'benchmark_table_appendix.tex').write_text(b)
 r=(P/'related_work_appendix.tex').read_text().replace('\\caption{Related approaches by task, evaluation and comparison with this study. CUI, UMLS concept unique identifier; OMOP, Observational Medical Outcomes Partnership.}','\\caption{Related approaches by task, evaluation and comparison with this study. Read across each row to distinguish output units, study designs and limits of direct performance comparisons. CUI, UMLS concept unique identifier; OMOP, Observational Medical Outcomes Partnership.}')
 (P/'related_work_appendix.tex').write_text(r)
 q=(P/'model_prompts_appendix.tex').read_text().replace('``Phenotype definition: followed', "``Phenotype definition:'' followed").replace('``Answer:.', "``Answer:''.")
 (P/'model_prompts_appendix.tex').write_text(q)
 from experiments.figure_placement_20261215.update import apply as layout
 layout(P,redraw_counts=False)
 from experiments.appendix_review_20261214.update import inventory
 report=inventory(P)
 report['standalone_sections']['app:model-prompts']={'main_text_references':[{'file':'methods_merged.tex','text':line} for line in m.splitlines() if r'\hyperlink{app:model-prompts}' in line]}
 report['unreferenced_elements'] += [k for k,v in report['standalone_sections'].items() if not v['main_text_references'] and k not in report['unreferenced_elements']]
 assert not report['unreferenced_elements'] and not report['references_to_absent_elements'],report
 (P/'appendix_reference_audit.json').write_text(json.dumps(report,indent=2)+'\n')
 (OUT/'appendix_reference_audit.json').write_text(json.dumps(report,indent=2)+'\n')
 print('Updated manuscript sources; all 14 appendix tables, 8 appendix figures and 5 standalone sections have main-text references.')

if __name__=='__main__':apply()
