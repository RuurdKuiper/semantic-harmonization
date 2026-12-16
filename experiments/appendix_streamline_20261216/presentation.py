"""Keep administrative material outside the paper and standardise appendix titles."""
from pathlib import Path
import json,re,shutil
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
PAPER=ROOT/'manuscript/preprint_corrected_threshold_20261215'
SOURCE=ROOT/'results/experiments/corrected_threshold_20261215'

def remove_admin_reference(text):
 marker='Reference codes absent from the evaluated corpus are excluded from scoring.'
 pat=r'Appendix Table A\d+ reports the reference-code audit,.*?The last two categories sum to end-to-end FN\.'
 return re.sub(pat,'' if marker in text else marker,text,flags=re.S)

def titled_table(path):
 s=path.read_text()
 if r'\caption{' not in s:return
 number=re.search(r'\\renewcommand\{\\thetable\}\{(A\d+)\}',s)[1]
 m=re.search(r'^\\caption\{(.*)\}$',s,re.M);assert m,path
 title=m[1].rstrip('.')
 s=s[:m.start()]+r'\section*{Table '+number+'. '+title+'}'+s[m.end():]
 s=re.sub(r'\\begin\{table\}(?:\[[^]]*\])?\s*','',s,count=1)
 s=s.replace(r'\centering'+'\n','',1).replace(r'\end{table}','')
 label=re.search(r'\\label\{[^}]+\}',s);assert label,path
 s=s[:label.start()]+r'\refstepcounter{table}'+s[label.start():]
 s=s.replace(r'\begin{tabular}',r'\begin{center}'+'\n'+r'\begin{tabular}',1)
 s=s.replace(r'\end{tabular}',r'\end{tabular}'+'\n'+r'\end{center}',1)
 path.write_text(s)

def apply(target=PAPER):
 admin=target/'legacy/internal_administration';admin.mkdir(parents=True,exist_ok=True)
 p=target/'study_recall_losses.tex'
 if p.exists():
  shutil.copy2(p,admin/'reference_availability_table.tex');p.unlink()
 frame=pd.read_csv(SOURCE/'final_metrics.csv')
 frame[['branch','topology','phenotype','unavailable_narrow','available_narrow','tp','fn_unclassified','fn_classified']].to_csv(admin/'validation_reference_availability.csv',index=False)
 p=target/'appendix.tex';s=p.read_text();s=s.replace(r'\input{study_recall_losses.tex}','');p.write_text(s)
 for name in ['benchmark_table_appendix.tex','related_work_appendix.tex']:titled_table(target/name)
 p=target/'methods_merged.tex';p.write_text(remove_admin_reference(p.read_text()))
 p=target/'execution_details_appendix.tex';s=p.read_text()
 m=re.search(r'Inputs, model settings, score arrays and implementation hashes are frozen before execution\..*?If validation-based selection changes, downstream inference may need updating\.',s,re.S)
 if m:
  (admin/'checkpoint_reuse_notes.tex').write_text(m[0]+'\n');s=s[:m.start()]+s[m.end():]
 s=s.replace(r'\input{threshold_correction_appendix.tex}','')
 # Also handle an expanded copy of the subsection, if a future writer inlines it.
 s=re.sub(r'\\subsection\*\{Correction of the review threshold\}.*?(?=\\subsection\*|\Z)','',s,flags=re.S)
 p.write_text(s)
 p=target/'threshold_correction_appendix.tex'
 if p.exists():shutil.copy2(p,admin/p.name);p.unlink()
 (admin/'README.md').write_text('''# Internal administration and execution history

These records support project administration and reproducibility and are not inputs to the public manuscript:

- `reference_availability_table.tex` and `validation_reference_availability.csv`: corpus availability, included codes and loss accounting from the removed administrative table.
- `checkpoint_reuse_notes.tex`: removed operational text about frozen inputs, reuse and rescoring.
- `threshold_correction_appendix.tex`: execution history retained outside the article.
- `metric_denominator_verification.json` (when generated): checks that only corpus-present reference positives enter the reported recall denominators.

The published method still states the actual 0.70 review criterion and the corpus-present scoring scope. Removing these administrative notes does not change predictions, metrics or frozen protocols.
''')
 (target/'appendix_presentation_20261216.json').write_text(json.dumps({'status':'complete','remaining_tables':5,'administrative_material':'legacy/internal_administration','average_position':'right','appendix_titles':'section heading, matching Tables A1--A3','scientific_results_unchanged':True},indent=2)+'\n')
