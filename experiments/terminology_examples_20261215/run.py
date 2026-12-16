"""Find exported alternate descriptions absent from the frozen one-term corpus."""
import json,re,unicodedata
from pathlib import Path
import pandas as pd
from experiments.updated_edfs_20261125.common import ROOT,references,key


def base(t):
 return unicodedata.normalize('NFKD',re.sub(r'\s*\([^()]*\)\s*$','',t)).encode('ascii','ignore').decode().lower().strip()


def main():
 manifest=json.loads((ROOT/'results/experiments/consistent_figures_20261214/inputs_manifest.json').read_text())['cases']
 corpus=pd.read_parquet(ROOT/'results/experiments/final_run_20261214/embedding_comparison/corpus.parquet')
 kept=corpus[corpus.vocabulary.eq('SNOMEDCT_US')].set_index('code').description.to_dict()
 raw=pd.read_csv(ROOT/'data/codes/csv/SNOMEDCT_US@2025_09_01-codes.csv',dtype=str,keep_default_na=False)
 raw=raw[raw.code.isin(kept)&raw.term.ne('')]
 groups=raw.groupby('code',sort=False).term.agg(lambda x:list(dict.fromkeys(x)))
 rows=[]
 for name,item in manifest.items():
  refs,_=references(ROOT/item['reference_source'])
  keys=[k for k,v in refs.items() if k[1]=='SNOMEDCT_US' and v=='Narrow' and k[0] in kept]
  outcomes={}
  for branch,reviewer in [('proprietary','gpt61_sol'),('local','qwen35_9b_8bit')]:
   folder=ROOT/'results/experiments/consistent_figures_20261214'/branch if item['split']=='validation' else ROOT/f'results/experiments/{branch}_test_20261214'
   saved=json.loads((folder/'reviews'/reviewer/(branch+'_parallel')/(name+'.json')).read_text())
   outcomes[branch]={key(r['code'],r['vocabulary']):r['label'] for r in saved['records']}
  for k in keys:
   terms=groups.get(k[0],[]);additional=[t for t in terms if t!=kept[k[0]] and base(t)!=base(kept[k[0]])]
   if not additional:continue
   rows.append({'phenotype':name,'code':k[0],'used_description':kept[k[0]],'additional_terms':additional,
     **{b:outcomes[b].get(k,'Unclassified') for b in outcomes}})
 out=ROOT/'artifacts/terminology_descriptions_audit_20261215'
 pd.DataFrame([{**r,'additional_terms':' | '.join(r['additional_terms'])} for r in rows]).to_csv(out/'study_positive_additional_terms.csv',index=False)
 missed=[r for r in rows if r['proprietary']!='Narrow' or r['local']!='Narrow']
 print('Missed positives with additional exported terms:')
 for r in missed[:50]:print(json.dumps(r,ensure_ascii=False))
 print('\nGBS/MI/Fever examples:')
 for r in rows:
  if r['phenotype'] in ['guillain_barre','acute_myocardial_infarction','fever']:print(json.dumps(r,ensure_ascii=False))

if __name__=='__main__':main()
