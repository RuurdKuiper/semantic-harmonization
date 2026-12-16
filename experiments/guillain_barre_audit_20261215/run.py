"""Trace every corpus-present GBS reference positive through saved final pipelines."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.updated_edfs_20261125.common import ROOT,references,key,sha

BASE=ROOT/'results/experiments/consistent_figures_20261214'
EXT=ROOT/'results/experiments/final_run_20261214/embedding_comparison'
OUT=ROOT/'artifacts/guillain_barre_audit_20261215'
NAME='guillain_barre'


def main():
 OUT.mkdir(parents=True,exist_ok=True)
 manifest=json.loads((BASE/'inputs_manifest.json').read_text())['cases'][NAME]
 reference=ROOT/manifest['reference_source'];labels,unknown=references(reference)
 raw=pd.read_csv(reference,dtype=str).fillna('');descriptions={key(r.code,r.coding_system):r.code_name for r in raw.itertuples()}
 corpus=pd.read_parquet(EXT/'corpus.parquet');keys=[key(c,v) for c,v in corpus[['code','vocabulary']].itertuples(index=False,name=None)];indexes={k:i for i,k in enumerate(keys)}
 positives={k for k,v in labels.items() if v=='Narrow' and k in indexes}
 rows=[];hashes={str(reference.relative_to(ROOT)):sha(reference)}
 for branch,model,reviewer,provider,weight in [('proprietary','openai_decisions','gpt61_sol','openai',.45),('local','jpt4b','qwen35_9b_8bit','local',.30)]:
  scores=list((EXT/'rankings'/provider/'scores').glob(NAME+'_*.npz'));assert len(scores)==1
  with np.load(scores[0]) as a:combined=np.round(weight*a['lexical']+(1-weight)*a['embedding'],6)
  order=np.argsort(-combined,kind='stable');ranks=np.empty(len(order),dtype=int);ranks[order]=np.arange(1,len(order)+1)
  folder=BASE/branch
  paths=[folder/'decisions'/model/(NAME+'.json'),folder/'decisions'/(branch+'_parallel')/(NAME+'.json'),folder/'reviews'/reviewer/(branch+'_parallel')/(NAME+'.json')]
  results=[json.loads(p.read_text()) for p in paths]
  maps=[{key(r['code'],r['vocabulary']):r for r in d['records']} for d in results]
  reviewed={key(r['code'],r['vocabulary']):r for r in results[2]['replacements']}
  for p in [scores[0],*paths]:hashes[str(p.relative_to(ROOT))]=sha(p)
  for k in sorted(positives):
   initial=maps[1].get(k);final=maps[2].get(k);review=reviewed.get(k)
   row={'branch':branch,'code':k[0],'vocabulary':k[1],'reference_description':descriptions.get(k,''),
    'corpus_description':corpus.iloc[indexes[k]].description,'rank':int(ranks[indexes[k]]),'ranked_prefix_count':len(results[0]['records']),
    'ranked_stop_reason':results[0]['stop_reason'],'reached_by_ranked_path':k in maps[0],'reached_by_parallel_union':initial is not None,
    'initial_label':initial['label'] if initial else 'Unclassified','initial_confidence':initial['confidence'] if initial else None,
    'initial_explanation':initial['explanation'] if initial else '', 'reviewed':review is not None,
    'review_label':review['label'] if review else '', 'review_explanation':review['explanation'] if review else '',
    'final_label':final['label'] if final else 'Unclassified','final_explanation':final['explanation'] if final else '',
    'missed':final is None or final['label']!='Narrow'}
   rows.append(row)
 f=pd.DataFrame(rows);f.to_csv(OUT/'all_reference_positives.csv',index=False)
 missed=f[f.missed];missed.to_csv(OUT/'missed_codes.csv',index=False)
 metrics=pd.read_csv(BASE/'final_metrics.csv')
 for branch,g in f.groupby('branch'):
  old=metrics[metrics.phenotype.eq(NAME)&metrics.branch.eq(branch)&metrics.topology.eq('parallel')].iloc[0]
  assert len(g)==old.available_narrow and g.missed.sum()==old.fn and g.final_label.eq('Narrow').sum()==old.tp
 audit={'phenotype':NAME,'reference_positives':len(positives),'rows':len(f),'missed_by_branch':missed.groupby('branch').size().to_dict(),
  'source_sha256':hashes,'model_calls':0,'scientific_inputs_changed':False}
 (OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
 print(missed.to_string(index=False,max_colwidth=220))

if __name__=='__main__':main()
