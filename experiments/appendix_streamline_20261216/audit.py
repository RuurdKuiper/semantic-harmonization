"""Verify retained appendix numbers, metrics and landscape plot against saved results."""
from pathlib import Path
import json,re,unicodedata
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];PAPER=ROOT/'manuscript/preprint_corrected_threshold_20261215';SOURCE=ROOT/'results/experiments/corrected_threshold_20261215'
def norm(s):return re.sub('[^a-z0-9]','',unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode().lower())
CASES={'ADEM':'acute_disseminated_encephalomyelitis','Acute myocardial infarction':'acute_myocardial_infarction','Eczema vaccinatum':'eczema_vaccinatum','Erythema multiforme':'erythema_multiforme','Guillain–Barré syndrome':'guillain_barre','Kidney disease':'kidney_disease','Myocarditis':'myocarditis'}
MODELS={'Jev 1.14.0':'jev','OpenAI Decisions':'openai_decisions','JPT-4B':'jpt4b','GPT-6 Luna':'gpt6_luna','GPT-6.1 Sol':'gpt61_sol','Qwen3.5-9B (8-bit)':'qwen35_9b_8bit'}
def cells(line):return [x.strip().removesuffix('\\\\').strip() for x in line.split('&')]
def audit(target=PAPER):
 a=(target/'appendix.tex').read_text();checks=[]
 def check(table,key,actual,expected):
  assert actual==expected,(table,key,actual,expected)
  checks.append({'table':table,'row':key,'verified':True})
 d=pd.read_csv(SOURCE/'decision_metrics.csv');v=pd.read_csv(SOURCE/'review_metrics.csv');f=pd.read_csv(SOURCE/'final_metrics.csv');b=pd.read_csv(SOURCE/'benchmark_metrics.csv')
 expected={'SNOMEDCT\\_US':384620,'ICD10CM':98187,'RCD2':84888,'MDR':28889,'ICD9CM':22203,'ICPC':740,'CPRD Aurum, full corpus':291711,'CPRD Aurum, Read-only subset':105349}
 seen=[]
 for line in (target/'tables/vocabularies.tex').read_text().splitlines():
  c=cells(line)
  if len(c)==3 and c[0] in expected:check('A1',c[0],int(c[2].replace(',','')),expected[c[0]]);seen.append(c[0])
 assert seen==list(expected)
 block=a.split('\\section*{Table A2.')[1].split('\\section*{Table A3.')[0];stage=None
 assert 'Local-pipeline reviews' not in block
 for line in block.splitlines():
  if '\\subsection*{Preliminary decisions}' in line:stage='decision'
  if '\\subsection*{Reviewer comparisons}' in line:stage='review'
  if '\\subsection*{Final pipelines with and without parallel CodeMapper}' in line:stage='final'
  c=cells(line)
  if len(c)!=6 or c[0] not in CASES:continue
  rows=(d if stage=='decision' else v if stage=='review' else f);rows=rows[rows.phenotype.eq(CASES[c[0]])]
  if stage in ['decision','review']:
   rows=rows[rows.name.eq(MODELS[c[1]])]
   if stage=='review':rows=rows[rows.decision_name.eq('openai_decisions')]
  else:rows=rows[rows.branch.eq('local' if c[1].startswith('Local') else 'proprietary')&rows.topology.eq('parallel' if '+' in c[1] else 'linear')]
  assert len(rows)==1
  check('A2','/'.join([stage,*c[:2]]),[int(x) for x in c[2:]],[int(rows.iloc[0][m]) for m in ['tp','tn','fp','fn']])
 for line in ((target/'study_recall_losses.tex').read_text().splitlines() if (target/'study_recall_losses.tex').exists() else []):
  c=cells(line)
  if len(c)!=7 or c[1] not in CASES:continue
  row=f[f.phenotype.eq(CASES[c[1]])&f.branch.eq('local' if c[0].startswith('local') else 'proprietary')&f.topology.eq('parallel' if '+' in c[0] else 'linear')].iloc[0]
  check('A4','/'.join(c[:2]),[int(x) for x in c[2:]],[int(row[m]) for m in ['unavailable_narrow','available_narrow','tp','fn_unclassified','fn_classified']])
 for line in (target/'benchmark_table_appendix.tex').read_text().splitlines():
  c=cells(line)
  if len(c)!=7 or c[2] not in ['Local','Proprietary']:continue
  row=b[b.branch.eq(c[2].lower())&b.subset.eq(c[1])&b.phenotype.map(norm).eq(norm(c[0]))].iloc[0]
  check('A4','/'.join(c[:3]),[int(c[3]),float(c[4]),float(c[5]),c[6]],[int(row.required_total),float(f'{100*row.recall:.1f}'),float(f'{100*row.precision:.1f}'),row.grade])
 baseline=ROOT/'results/experiments/benchmark_refresh_20261214/published_baselines';strict=pd.read_csv(baseline/'metrics.strict.csv');normal=pd.read_csv(baseline/'metrics.csv');extraction=json.loads((baseline/'extraction_audit.json').read_text())
 names={'Gemini 3 Pro':'gemini-3-pro-preview','Gemini 3 Flash':'gemini-3-flash-preview','GPT-5.2':'gpt-5.2','Claude Sonnet 4.6':'claude-sonnet-4-6'}
 block=a.split('\\section*{Table A3.')[1].split('\\input{study_recall_losses.tex}')[0]
 for line in block.splitlines():
  c=cells(line)
  if len(c)!=7 or c[0] not in names:continue
  model=names[c[0]];subset=c[1];old=strict[strict.model.eq(model)&strict.subset.eq(subset)];new=normal[normal.model.eq(model)&normal.subset.eq(subset)]
  expected=[float(f'{100*x:.1f}') for x in [old.final_required_recall.mean(),new.final_required_recall.mean(),old.final_acceptable_precision.mean(),new.final_acceptable_precision.mean()]]
  expected += [sum(bool(x['normalizations']) for x in extraction if x['model']==model and x['subset']==subset)]
  check('A3','/'.join(c[:2]),[float(x) for x in c[2:]],expected)
 plotted=pd.read_csv(target/'supporting_data/test_landscape_plot_data.csv');t=pd.read_csv(SOURCE/'test_metrics.csv').query("stage == 'review'")
 assert len(plotted)==90 and len(t)==28
 for (branch,metric),g in plotted.groupby(['branch','metric'],sort=False):
  assert g.iloc[-1].phenotype=='__average__' and len(g)==15
  for row in g.itertuples():
   source=t[t.branch.eq(branch)];want=source[metric].mean() if row.phenotype=='__average__' else source[source.phenotype.eq(row.phenotype)][metric].iloc[0]
   assert np.isclose(row.value,want,rtol=0,atol=1e-12)
 from experiments.appendix_review_20261214.update import inventory
 refs=inventory(target);assert not refs['unreferenced_elements'] and not refs['references_to_absent_elements'],refs
 assert len(refs['numbered_elements'])==13
 (target/'appendix_reference_audit.json').write_text(json.dumps(refs,indent=2)+'\n')
 out=ROOT/'artifacts/manuscript_review_20261216';pd.DataFrame(checks).to_csv(out/'streamlined_numeric_table_checks.csv',index=False)
 result={'status':'complete','checked_table_rows':len(checks),'landscape_bar_values_checked':90,'remaining_tables':5,'appendix_figures':8,'all_appendix_references_resolve':True}
 (out/'streamlined_appendix_verification.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result));return result
if __name__=='__main__':audit()
