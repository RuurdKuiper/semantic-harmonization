"""Validate manuscript numerical tables against final saved metrics."""
from pathlib import Path
import json,re,unicodedata
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'manuscript/preprint_corrected_threshold_20261215';B=ROOT/'results/experiments/corrected_threshold_20261215';OUT=ROOT/'artifacts/manuscript_review_20261216'
def norm(s):return re.sub('[^a-z0-9]','',unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode().lower())
labels={'ADEM':'acute_disseminated_encephalomyelitis','Acute myocardial infarction':'acute_myocardial_infarction','Eczema vaccinatum':'eczema_vaccinatum','Erythema multiforme':'erythema_multiforme','Guillain–Barré syndrome':'guillain_barre','Kidney disease':'kidney_disease','Myocarditis':'myocarditis'}
if (P/'appendix_organization_20261216.json').exists():
 from experiments.appendix_organization_20261216.audit import audit
 audit(P)
 raise SystemExit(0)
if (P/'appendix_structure_20261216.json').exists():
 from experiments.appendix_streamline_20261216.audit import audit
 audit(P)
 raise SystemExit(0)
checks=[]
def check(table,ident,actual,expected):
 assert actual==expected,(table,ident,actual,expected)
 checks.append({'table':table,'row':ident,'verified':True})
a=(P/'appendix.tex').read_text();d=pd.read_csv(B/'decision_metrics.csv');v=pd.read_csv(B/'review_metrics.csv');e=pd.read_csv(B/'embedding_metrics.csv');f=pd.read_csv(B/'final_metrics.csv')
for num,frame,names in [(2,v,['gpt6_luna','gpt61_sol','qwen35_9b_8bit']),(4,d,['jev','openai_decisions','jpt4b'])]:
 section=re.search(r'\\(?:sub)?section\*\{Table A'+str(num)+r'\..*?(?=\\(?:sub)?section\*\{Table A|\\clearpage|\Z)',a,re.S)[0]
 for line in section.splitlines():
  if '\\shortstack' not in line:continue
  label=line.split('&')[0].strip();p=labels[label];actual=[float(x) for x in re.findall(r'(?:R|P|F1) ([0-9.]+)\\%',line)]
  expected=[]
  for name in names:
   rows=frame[(frame.phenotype==p)&(frame.name==name)]
   if num==2:rows=rows[rows.decision_name=='openai_decisions']
   row=rows.iloc[0];expected += [float(f'{100*row[m]:.1f}') for m in ['recall','precision','f1']]
  check(f'A{num}',p,actual,expected)
section=a.split('\\section*{Table A5.')[1].split('\\section*{Table A6.')[0];t=pd.read_csv(B/'test_metrics.csv')
for line in section.splitlines():
 cells=[x.strip().removesuffix('\\\\').strip() for x in line.split('&')]
 if len(cells)!=9 or cells[0] not in ['Local','Proprietary']:continue
 row=t[(t.branch==cells[0].lower())&(t.stage=={'Classified':'decision','Reviewed':'review'}[cells[1]])&(t.phenotype.map(norm)==norm(cells[2]))].iloc[0]
 check('A5','/'.join(cells[:3]),[float(x) for x in cells[3:]],[float(row[x]) for x in ['tp','fp','fn']]+[float(f'{100*row[x]:.1f}') for x in ['recall','precision','f1']])
section=a.split('\\section*{Table A11.')[1].split('\\input{study_recall_losses.tex}')[0]
for line in section.splitlines():
 cells=[x.strip().removesuffix('\\\\').strip() for x in line.split('&')]
 if len(cells)!=9 or cells[0] not in labels:continue
 enc,weight=cells[1].split();row=e[(e.phenotype==labels[cells[0]])&(e.embedder=={'MiniLM':'local','OpenAI':'openai'}[enc])&(e.lexical_weight==float(weight.split(':')[0])/100)&(e.stage==cells[2])].iloc[0]
 check('A11','/'.join(cells[:3]),[int(x) for x in cells[3:]],[int(row[x]) for x in ['tp','tn','fp','fn','classified']]+[int(row.reviewed) if cells[2]=='review' else 0])
b=pd.read_csv(B/'benchmark_metrics.csv')
for line in (P/'benchmark_table_appendix.tex').read_text().splitlines():
 cells=[x.strip().removesuffix('\\\\').strip() for x in line.split('&')]
 if len(cells)!=7 or cells[2] not in ['Local','Proprietary']:continue
 row=b[(b.branch==cells[2].lower())&(b.subset==cells[1])&(b.phenotype.map(norm)==norm(cells[0]))].iloc[0]
 check('A13','/'.join(cells[:3]),[int(cells[3]),float(cells[4]),float(cells[5]),cells[6]],[int(row.required_total),float(f'{100*row.recall:.1f}'),float(f'{100*row.precision:.1f}'),row.grade])
from experiments.appendix_review_20261214.update import inventory
refs=inventory(P);refs['standalone_sections']['app:model-prompts']={'main_text_references':[{'file':'methods_merged.tex','text':s} for s in (P/'methods_merged.tex').read_text().splitlines() if '\\hyperlink{app:model-prompts}' in s]}
assert not refs['unreferenced_elements'] and not refs['references_to_absent_elements']
assert all(x['main_text_references'] for x in refs['standalone_sections'].values())
(P/'appendix_reference_audit.json').write_text(json.dumps(refs,indent=2)+'\n');(OUT/'appendix_reference_audit.json').write_text(json.dumps(refs,indent=2)+'\n')
pd.DataFrame(checks).to_csv(OUT/'numeric_table_checks.csv',index=False)
means={'decision':d.groupby('name')[['recall','precision','f1']].mean().to_dict('index'),'review':{'/'.join(k):x for k,x in v.groupby(['name','decision_name'])[['recall','precision','f1']].mean().to_dict('index').items()},'final':{'/'.join(k):x for k,x in f.groupby(['branch','topology'])[['recall','precision','f1']].mean().to_dict('index').items()},'tests':{'/'.join(k):x for k,x in t.groupby(['branch','stage'])[['recall','precision','f1']].mean().to_dict('index').items()},'benchmark':{'/'.join(k):x for k,x in b.groupby(['branch','subset'])[['recall','precision','f1']].mean().to_dict('index').items()}}
(OUT/'verified_means.json').write_text(json.dumps(means,indent=2)+'\n')
print(f'Verified {len(checks)} numerical table rows against completed results; all appendix references resolve.')
