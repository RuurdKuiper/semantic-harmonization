"""Streamline the appendix, retain detached audit data, and draw final test results."""
from pathlib import Path
import hashlib,json,re,shutil
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];PAPER=ROOT/'manuscript/preprint_corrected_threshold_20261215'
SOURCE=ROOT/'results/experiments/corrected_threshold_20261215'
MAP={1:1,3:2,9:3,13:4,14:5};REMOVED=[2,4,5,6,7,8,10,11,12]
SNAPSHOTS=['appendix.tex','study_recall_losses.tex','benchmark_table_appendix.tex','related_work_appendix.tex','appendix_cleanup_state.json','tables/vocabularies.tex']
TEXTS=['main.tex','methods_merged.tex','study_results.tex','discussion_merged.tex','related_work.tex','study_model_provenance.tex','edf_preparation_merged.tex']

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def number_tables(s,mapping=MAP):
 from experiments.appendix_review_20261214.update import transform_numbers
 return transform_numbers(s,mapping)
def table_block(text,num):
 m=re.search(r'\\(?:sub)?section\*\{Table A'+str(num)+r'\.[^\n]*\}',text);assert m,num
 following=re.search(r'\\(?:sub)?section\*\{Table A\d+\.',text[m.end():])
 end=m.end()+following.start() if following else len(text)
 # The old A11 block ends before the separate recall-loss input.
 if num==11:end=text.index(r'\input{study_recall_losses.tex}',m.end())
 return text[m.start():end]

def prepare_regeneration(target=PAPER):
 """Restore only the generated table template before the original full-result writer."""
 from experiments.appendix_organization_20261216.update import restore
 restore(target)
 marker=target/'appendix_structure_20261216.json'
 if not marker.exists() or r'\section*{Table A11.' in (target/'appendix.tex').read_text():return
 saved=target/'legacy/editorial_snapshots/appendix_before_streamline_20261216'
 assert saved.exists(),saved
 for name in SNAPSHOTS:
  src=saved/name
  if src.exists():
   dest=target/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest)
 reverse={v:k for k,v in MAP.items()}
 for name in TEXTS:
  p=target/name;p.write_text(number_tables(p.read_text(),reverse))
 p=target/'methods_merged.tex';text=p.read_text()
 if 'reports the reference-code audit' not in text:
  anchor='End-to-end recall is TP divided by the number of available reference Narrow codes, including available positives never assessed by the decision model.'
  note='Appendix Table A12 reports the reference-code audit, including evaluated positives that were included, never classified, or classified non-Narrow. The last two categories sum to end-to-end FN.'
  assert anchor in text
  p.write_text(text.replace(anchor,anchor+' '+note,1))

def supplementary(target,text):
 out=target/'additional_supplementary_material';out.mkdir(exist_ok=True)
 b=table_block(text,6);rows=[]
 for line in b.splitlines():
  cells=[x.strip().removesuffix('\\\\').strip() for x in line.split('&')]
  if len(cells)==6 and cells[1] in {'full','read'}:
   rows.append([*cells[:2],*[float(x) for x in cells[2:]]])
 assert len(rows)==8
 pd.DataFrame(rows,columns=['model','corpus','required_recall_pct','required_optional_precision_pct','original_list_score_pct','rescored_list_score_pct']).to_csv(out/'published_grading_summary.csv',index=False)
 public=pd.read_csv(SOURCE/'published_metrics.csv');assert len(public)==168
 public.to_csv(out/'published_run_metrics.csv',index=False)
 # Keep the original table representations directly readable without including them in the paper.
 for num,label in [(6,'published_grades'),(7,'reference_harmonisation'),(8,'published_run_triplets')]:
  (out/(label+'.tex')).write_text(table_block(text,num))
 tests=pd.read_csv(SOURCE/'test_metrics.csv');tests.to_csv(out/'edf_test_stage_metrics.csv',index=False)
 (out/'README.md').write_text('''# Additional supplementary audit data

These files are retained separately from the integrated manuscript appendix. They are not additional results or new model runs.

- `published_grading_summary.csv` and `published_grades.tex`: the original LLM-assigned whole-list grades and our deterministic rescoring (formerly Table A6).
- `published_run_metrics.csv`: all 168 archived primary RAG submissions rescored by us against the common references. It contains four published models, seven phenotypes, two corpus scopes and three repeats.
- `published_run_triplets.tex`: the compact per-run recall/precision table formerly presented as Table A8.
- `reference_harmonisation.tex`: the reference-list comparison formerly presented as Table A7; the harmonisation procedure remains described in Methods.
- `edf_test_stage_metrics.csv`: both classification stages for our fourteen EDFs. Only final reviewed results appear in the landscape appendix graph.

For the original published runs, outputs and evaluation, consult Matthewman et al., *Large language models and retrieval augmented generation for complex clinical codelists: evaluating performance and assessing failure modes*, medRxiv 2026.04.23.26351098, and their public repository https://github.com/julianmatthewman/llmcodelists_public. The rescored metrics here were produced for our comparison and should not be attributed to their original evaluation.

The `.tex` excerpts retain their former table numbers as historical identifiers and are not inputs to the current manuscript. CSVs are the portable numerical data. No inference was performed when preparing this folder.
''')
 audit={'source_sha256':{n:sha(SOURCE/n) for n in ['published_metrics.csv','test_metrics.csv']},'published_runs':168,'grading_summary_rows':8,'test_stage_rows':56,'former_appendix_tables':[6,7,8]}
 (out/'manifest.json').write_text(json.dumps(audit,indent=2)+'\n')

def plot(target):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from experiments.test_appendix_figures_20261215.update import NAMES
 final=pd.read_csv(SOURCE/'test_metrics.csv').query("stage == 'review'").copy();assert len(final)==28
 cases=list(NAMES);x=np.arange(15);width=.38
 fig,axes=plt.subplots(3,1,figsize=(10.9,6.1),sharex=True,sharey=True)
 plotted=[]
 for ax,metric,panel in zip(axes,['recall','precision','f1'],['A','B','C']):
  for i,(branch,color) in enumerate([('proprietary','#2566a5'),('local','#c55b13')]):
   values=final[final.branch.eq(branch)].set_index('phenotype').loc[cases,metric]
   heights=np.r_[values.to_numpy(),values.mean()]
   ax.bar(x+(i-.5)*width,heights*100,width,color=color,label=branch.title()+' + CodeMapper')
   plotted.extend({'branch':branch,'phenotype':name,'metric':metric,'value':float(value)} for name,value in zip([*cases,'__average__'],heights))
  title='F1' if metric=='f1' else metric.title()
  ax.set(ylim=(0,105),ylabel=title+' (%)',title=f'({panel}) {title}',xlim=(-.6,14.6))
  ax.title.set_size(10);ax.tick_params(axis='y',labelsize=9);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
  ax.axvline(13.5,color='.5',linestyle=':',linewidth=.8)
 axes[-1].set_xticks(x,labels=[*[NAMES[n] for n in cases],'Average'])
 plt.setp(axes[-1].get_xticklabels(),rotation=45,ha='right',fontsize=8)
 handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=2,fontsize=10,loc='upper center',bbox_to_anchor=(.5,1))
 fig.tight_layout(rect=(0,0,1,.95),h_pad=.7)
 for suffix in ['pdf','png','svg']:fig.savefig(target/'figures'/f'study_test_edf_summary.{suffix}',dpi=220)
 plt.close(fig)
 out=target/'supporting_data';out.mkdir(exist_ok=True)
 pd.DataFrame(plotted).to_csv(out/'test_landscape_plot_data.csv',index=False)
 return final

def apply(target=PAPER,redraw=True):
 text=(target/'appendix.tex').read_text();full=r'\section*{Table A11.' in text
 state=target/'appendix_structure_20261216.json'
 if not full and state.exists() and json.loads(state.read_text()).get('remaining_tables')==6:
  for name in [*TEXTS,'appendix.tex','benchmark_table_appendix.tex','related_work_appendix.tex']:
   p=target/name;p.write_text(number_tables(p.read_text(),{5:4,6:5}))
  text=(target/'appendix.tex').read_text()
 if full:
  archive=target/'legacy/editorial_snapshots/appendix_before_streamline_20261216';archive.mkdir(parents=True,exist_ok=True)
  for name in SNAPSHOTS:
   src=target/name;dest=archive/name
   if src.exists() and not dest.exists():dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest)
  supplementary(target,text)
  # Remove entire numbered tables while retaining the surrounding appendix structure.
  for num in REMOVED:
   if num==12:continue
   b=table_block(text,num);text=text.replace(b,'',1)
  text=text.replace('Table A3. Revised study: per-EDF confusion counts','Table A3. Phase 1: per-EDF confusion counts')
  start=text.index(r'\subsection*{Local-pipeline reviews}');end=text.index(r'\subsection*{Final pipelines with and without parallel CodeMapper}',start)
  # Also remove the local panel's preceding keep-with-heading command.
  prefix=text[:start];prefix=re.sub(r'\\Needspace\{7\\baselineskip\}\s*$','',prefix)
  text=prefix+text[end:]
  text=text.replace('preliminary decisions, shared-input reviewer comparisons, local-pipeline review and the final parallel-pathway comparison','preliminary decisions, shared-input reviewer comparisons and the final parallel-pathway comparison')
  # Replace the deleted numerical-table references with retained figures/counts.
  text=text.replace('Qwen\'s review of the local JPT-4B outputs is a separate comparison, shown in Table A3 and Figure A3.','Qwen\'s review of JPT-4B outputs is shown in Figure A3.')
  text=number_tables(text)
  (target/'appendix.tex').write_text(text)
  for name in ['study_recall_losses.tex','benchmark_table_appendix.tex','related_work_appendix.tex']:
   p=target/name;p.write_text(number_tables(p.read_text()))
  for name in TEXTS:
   p=target/name;s=p.read_text()
   if name=='study_results.tex':
    s=s.replace('Appendix Figure A4 and Tables A10--A11 give the controlled embedding comparison.','Appendix Figure A4 shows the controlled embedding comparison.')
    s=s.replace('Appendix Table A4 gives the per-EDF metrics.','The per-EDF metrics are shown in Figure~\\ref{fig:study-decision_models}.')
    s=s.replace('Tables A2--A3 give metrics and confusion counts.','Table A3 gives the underlying confusion counts.')
    s=s.replace('Appendix Table A5 reports per-EDF results and confusion counts. ','')
    s=s.replace('Appendix Tables A6--A9 retain grading, reference and identifier-formatting audits.','Appendix Table A9 documents identifier-formatting sensitivity. Detailed published runs are reported by Matthewman et al.\\cite{matthewman2026} Our per-run rescoring and grading summaries are retained in the additional supplementary material.')
   if name=='methods_merged.tex':
    old='Original LLM-assigned whole-list grades were retained separately from harmonised code-level rescoring in Appendix Table A6. Reference changes were documented in Table A7; individual published runs and the sensitivity to identifier-format normalisation appear in Tables A8 and A9.'
    new='We harmonised the reference lists by reconciling differences in code membership and required/optional labels between archived evaluation targets and the fixed lists, then restricting each list to its tested corpus. Appendix Table A9 shows identifier-formatting sensitivity; Matthewman et al. report the original individual runs.\\cite{matthewman2026} Our per-run rescoring and original-versus-rescored grading summaries are retained in the additional supplementary material.'
    if old in s:s=s.replace(old,new)
   s=number_tables(s)
   s=s.replace('Tables A1--A14','Tables A1--A5')
   p.write_text(s)
 # Distinguish the authors' original outputs/grades from our code-level rescoring.
 p=target/'methods_merged.tex';s=p.read_text().replace('Matthewman et al. report the original individual runs.', 'Original per-run outputs and grades are reported by Matthewman et al.');p.write_text(s)
 # Avoid repeating the supplementary-data pointer in both Results and Methods.
 p=target/'study_results.tex';s=p.read_text()
 s=s.replace('The per-EDF metrics are shown in Figure~\ref{fig:study-decision_models}.','')
 s=s.replace(r' Detailed published runs are reported by Matthewman et al.\cite{matthewman2026} Our per-run rescoring and grading summaries are retained in the additional supplementary material.','')
 p.write_text(s)
 # The corpus table is authoritative and can be rebuilt independently of old drafts.
 (target/'tables/vocabularies.tex').write_text(r'''\begin{tabular}{llr}
\toprule
Terminology / corpus & Source identifier & Retained codes \\
\midrule
SNOMEDCT\_US & 2025\_09\_01 & 384,620 \\
ICD10CM & 2026 & 98,187 \\
RCD2 & 20200401 & 84,888 \\
MDR & 28.0 & 28,889 \\
ICD9CM & 2014 & 22,203 \\
ICPC & 1993 & 740 \\
\midrule
CPRD Aurum, full corpus & September 2025 & 291,711 \\
CPRD Aurum, Read-only subset & September 2025 & 105,349 \\
\bottomrule
\end{tabular}
''')
 p=target/'appendix.tex';s=p.read_text()
 start=s.index('\n',s.index(r'\section*{Table A1.'))+1;end=s.index(r'\begin{center}',start)
 guide=r'''A code can be selected only if it occurs in the corpus searched by the pipeline. This table lists the six terminology exports used in Phases 1 and 2, ordered from largest to smallest. The separate Phase 3 CPRD corpora appear below the dividing line; Read-only is a subset of the full browser and should not be added to it.

Counts are distinct searchable entries after preprocessing, not official terminology sizes or numbers of billable codes. MDR denotes MedDRA, RCD2 Read version 2, and SNOMEDCT\_US the US SNOMED edition. Source identifiers label the local exports and do not independently verify official releases. MedDRA is 28.0; the ICPC edition cannot be confirmed from its 1993 identifier and the Read identifier denotes a local export. Separate language, hierarchy-level and active-status metadata were not documented.
'''
 s=s[:start]+guide+s[end:]
 s=s.replace('Table A1. EDF evaluation: terminology sources','Table A1. Terminology sources and corpus sizes')
 # Keep one final-only test plot: replace the existing Figure A8 instead of adding a duplicate.
 start=s.index(r'\clearpage',s.index(r'\section*{Figure A7.'))
 end=s.index(r'\input{model_prompts_appendix.tex}',start)
 s=s[:start]+r'''\clearpage
\begin{landscape}
\section*{Figure A8. Retrospective test: final per-EDF recall, precision and F1}
The fourteen-EDF test average can hide phenotypes with low recall or precision. This figure shows each final codelist separately, with the equally weighted average at the right of each panel.

Panels show (A) recall, (B) precision and (C) F1 after selective review. Each EDF has two bars: proprietary and local, both including parallel CodeMapper retrieval. Only evaluated Narrow references count as positive; Possible, Exclude and unlisted codes count as negative within the scoring scope. Each pipeline has one run per EDF; F1 is calculated per EDF before averaging.
\begin{center}\includegraphics[width=\linewidth]{figures/study_test_edf_summary.pdf}\end{center}
\end{landscape}

'''+s[end:]
 (target/'appendix.tex').write_text(s)
 p=target/'main.tex';s=p.read_text()
 if r'\usepackage{pdflscape}' not in s:s=s.replace(r'\usepackage{needspace}',r'\usepackage{needspace}'+'\n'+r'\usepackage{pdflscape}')
 s=s.replace('Tables A1--A14','Tables A1--A5')
 s=s.replace('Appendix Tables A1--A5 and Figures A1--A8, figure descriptions, and saved-result provenance appear in the appendix of this document. Detailed published-run rescoring and grading data are supplied separately in the additional supplementary material.','Appendix Tables A1--A5 and Figures A1--A8 provide detailed results and provenance. Published-run rescoring and grading data are supplied separately in the additional supplementary material.')
 p.write_text(s)
 from experiments.appendix_streamline_20261216.presentation import apply as presentation
 presentation(target)
 if redraw:final=plot(target)
 audit={'status':'complete','old_to_new_table_numbers':MAP,'removed_former_tables':REMOVED,'local_review_panel_removed':True,'remaining_tables':5,'appendix_figures':8,'test_plot':'Figure A8, landscape, final reviewed + CodeMapper results only, average last','supplementary_folder':'additional_supplementary_material','scientific_results_unchanged':True,'source_sha256':sha(SOURCE/'test_metrics.csv')}
 (target/'appendix_structure_20261216.json').write_text(json.dumps(audit,indent=2)+'\n')
 from experiments.figure_placement_20261215.update import apply as placement
 placement(target,redraw_counts=False)
 from experiments.appendix_review_20261214.update import inventory
 refs=inventory(target);assert not refs['unreferenced_elements'] and not refs['references_to_absent_elements'],refs
 (target/'appendix_reference_audit.json').write_text(json.dumps(refs,indent=2)+'\n')
 out=ROOT/'artifacts/manuscript_review_20261216/appendix_streamlining.json';out.write_text(json.dumps(audit,indent=2)+'\n')
 return audit
if __name__=='__main__':
 print(json.dumps(apply(),indent=2))
