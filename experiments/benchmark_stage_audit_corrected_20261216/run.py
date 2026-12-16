"""Read-only stage attribution from saved benchmark predictions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.matthewman_2026.experiment import load_cprd_browser,load_reference_codelists,scope_reference_to_corpus
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/experiments/benchmark_refresh_20261214'
OUT=ROOT/'artifacts/benchmark_stage_audit_corrected_20261216'
CORRECTED=ROOT/'results/experiments/corrected_threshold_20261215'
TASKS=json.loads((CORRECTED/'protocol.json').read_text())['tasks']

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 full,read=load_cprd_browser(ROOT/'experiments/matthewman_2026/data/CPRDAurumMedical.txt')
 refs=load_reference_codelists(ROOT/'experiments/matthewman_2026/data/llmcodelists_public')
 rows=[];examples=[]
 for branch,model,reviewer in [('local','jpt4b','qwen35_9b_8bit')]:
  for scope,corpus in [('full',full),('read',read)]:
   for phenotype,reference in refs.items():
    ref=scope_reference_to_corpus(reference,corpus);required=set(ref.loc[ref.required.eq(1),'code']);acceptable=set(ref.code)
    folder=BASE/branch/scope
    paths=[folder/'decisions'/model/f'{phenotype}.json',folder/'decisions'/f'{branch}_parallel'/f'{phenotype}.json',folder/'reviews'/reviewer/f'{branch}_parallel'/f'{phenotype}.json']
    saved=[json.loads(path.read_text()) for path in paths]
    if branch=='local':
     task=next(t for t in TASKS if t['branch']==branch and t['scope']==scope and t['name']==phenotype)
     saved[2]=json.loads((CORRECTED/branch/'final'/f"{task['id']}.json").read_text())
     saved[2]['reviewed']=task['total_reviewed']
     saved[2]['eligible']=sum(r.get('confidence',1)<.7 for r in saved[1]['records'])
    else:
     saved[2]=json.loads((ROOT/'results/experiments/benchmark_review_extension_20261215/final'/scope/f'{phenotype}.json').read_text())
    decisions={r['code']:r for r in saved[1]['records']}
    for stage,result in zip(['ranked_classification','parallel_classification','review'],saved):
     records={r['code']:r for r in result['records']};pred={code for code,r in records.items() if r['label']=='Narrow'}
     tp=len(pred&required);fp=len(pred-acceptable)
     r=tp/len(required);p=len(pred&acceptable)/len(pred) if pred else 0
     row=dict(branch=branch,subset=scope,phenotype=phenotype,stage=stage,recall=r,precision=p,f1=2*r*p/(r+p) if r+p else 0,
      predicted=len(pred),required=len(required),false_positives=fp,required_assessed=len(required&records.keys()),required_assessed_recall=len(required&records.keys())/len(required),
      required_assessed_but_excluded=len((required&records.keys())-pred),reviewed=result.get('reviewed',0),eligible=result.get('eligible',0))
     if stage=='review':
      old={code for code,r in decisions.items() if r['label']=='Narrow'}
      row.update(fp_corrected=len((old-acceptable)-pred),fp_added=len((pred-acceptable)-old),
       required_added=len((pred&required)-old),required_removed=len((old&required)-pred),
       remaining_fp_unchanged=len((pred-acceptable)&old))
      for code in sorted(pred-acceptable):
       if len([e for e in examples if e['branch']==branch and e['subset']==scope and e['phenotype']==phenotype])>=8:break
       examples.append(dict(branch=branch,subset=scope,phenotype=phenotype,code=code,description=records[code]['description'],confidence=decisions.get(code,{}).get('confidence'),explanation=records[code].get('explanation')))
     rows.append(row)
 frame=pd.DataFrame(rows);frame.to_csv(OUT/'stage_metrics.csv',index=False)
 examples=pd.DataFrame(examples);examples.to_csv(OUT/'false_positive_examples.csv',index=False)
 means=frame.groupby(['branch','subset','stage'])[['recall','precision','f1','required_assessed_recall','false_positives','predicted','reviewed','eligible']].mean()
 means.to_csv(OUT/'mean_metrics.csv')
 print(means.round(4).to_string())
 local=frame[frame.branch.eq('local')]
 print('\nLOCAL REVIEW DETAIL\n'+local[local.stage.eq('review')][['subset','phenotype','recall','precision','f1','false_positives','predicted','reviewed','eligible','fp_corrected','fp_added','required_added','required_removed']].round(4).to_string(index=False))
 print('\nLOCAL TRANSITIONS\n'+local[local.stage.eq('review')].groupby('subset')[['fp_corrected','fp_added','required_added','required_removed','remaining_fp_unchanged']].sum().to_string())
 saved=pd.read_csv(CORRECTED/'benchmark_metrics.csv').query("branch == 'local'")
 check=local[local.stage.eq('review')].merge(saved,on=['subset','phenotype'],suffixes=('_audit','_saved'))
 for metric in ['recall','precision','f1']:assert np.allclose(check[metric+'_audit'],check[metric+'_saved'])
 (OUT/'README.md').write_text('Read-only audit of saved ranked classification, parallel classification, and selective-review outputs. Precision accepts required or optional codes; recall uses required codes. required_assessed_recall measures required codes actually present among classified records, not the entire ranked corpus. No inference or manuscript changes. Final local metrics reproduce all 14 corrected 0.70-threshold results.\n')

if __name__=='__main__':main()
