"""Audit additional review opportunities at threshold .5, with cap 300 unchanged."""
import argparse
import json
from pathlib import Path
import pandas as pd
import numpy as np
from experiments.updated_edfs_20261125.common import ROOT,references,key,score,sha
from src.llm.classify import ClassifiedCandidate,select_gpt_review_candidates

OUT=ROOT/'artifacts/review_threshold_20261215'
BASE=ROOT/'results/experiments'


def main(threshold=.5):
 assert .3 < threshold <= 1
 out=OUT if threshold==.5 else OUT/f'threshold_{threshold:.2f}'
 out.mkdir(parents=True,exist_ok=True)
 manifest=json.loads((BASE/'consistent_figures_20261214/inputs_manifest.json').read_text())['cases']
 corpus=pd.read_parquet(BASE/'final_run_20261214/embedding_comparison/corpus.parquet',columns=['code','vocabulary'])
 available={key(c,v) for c,v in corpus.itertuples(index=False,name=None)}
 baseline=pd.read_csv(BASE/'final_results_20261214/test_metrics.csv')
 validation=pd.read_csv(BASE/'consistent_figures_20261214/final_metrics.csv')
 rows=[];details=[]
 for branch,reviewer in [('proprietary','gpt61_sol'),('local','qwen35_9b_8bit')]:
  for split,folder in [('validation',BASE/'consistent_figures_20261214'/branch),('test',BASE/f'{branch}_test_20261214')]:
   for p in (folder/'decisions'/(branch+'_parallel')).glob('*.json'):
    name=p.stem;d=json.loads(p.read_text());r=json.loads((folder/'reviews'/reviewer/(branch+'_parallel')/p.name).read_text())
    labels,unknown=references(ROOT/manifest[name]['reference_source']);vocabs={v for _,v in labels}|{v for _,v in unknown}
    candidates=[ClassifiedCandidate(**x) for x in d['records']]
    def selected(t):return select_gpt_review_candidates(candidates,confidence_threshold=t,max_candidates=300)
    old,new=selected(.3),selected(threshold)
    oldkeys={key(c.code,c.vocabulary) for c in old};newkeys={key(c.code,c.vocabulary) for c in new}
    assert oldkeys<=newkeys and len(old)==r['reviewed']
    extra=newkeys-oldkeys
    present={key(x['code'],x['vocabulary']):x for x in r['records']}
    positives={k for k,v in labels.items() if v=='Narrow' and k in available}
    fp=fn=correct=unscored=0
    for k in sorted(extra):
     x=present[k];scored=k[1] in vocabs and k not in unknown
     is_fp=scored and x['label']=='Narrow' and k not in positives
     is_fn=scored and x['label']!='Narrow' and k in positives
     fp+=is_fp;fn+=is_fn;correct+=scored and not(is_fp or is_fn);unscored+=not scored
     details.append(dict(branch=branch,split=split,phenotype=name,code=k[0],vocabulary=k[1],description=x['description'],confidence=x['confidence'],label=x['label'],reference_label=labels.get(k,'Unlisted'),error='FP' if is_fp else 'FN' if is_fn else 'Correct' if scored else 'Unscored'))
    original=score(r['records'],labels,available,unknown)
    hypothetical=[{**x,'label':('Narrow' if key(x['code'],x['vocabulary']) in positives else 'Exclude')} if key(x['code'],x['vocabulary']) in extra else x for x in r['records']]
    best=score(hypothetical,labels,available,unknown)
    saved=(validation[validation.branch.eq(branch)&validation.topology.eq('parallel')&validation.phenotype.eq(name)].iloc[0] if split=='validation' else baseline[baseline.branch.eq(branch)&baseline.stage.eq('review')&baseline.phenotype.eq(name)].iloc[0])
    assert np.isclose(original['f1'],saved.f1),(branch,split,name)
    assert best['f1']>=original['f1']-1e-12
    rows.append(dict(branch=branch,split=split,phenotype=name,reviewed_03=len(old),reviewed_new_threshold=len(new),extra_reviews=len(new)-len(old),
       eligible_new_threshold=sum(c.confidence<threshold for c in candidates),extra_fp=fp,extra_fn=fn,extra_already_correct=correct,extra_unscored=unscored,
       baseline_recall=original['recall'],perfect_extra_review_recall=best['recall'],optimistic_recall_gain_pp=100*(best['recall']-original['recall']),
       baseline_f1=original['f1'],perfect_extra_review_f1=best['f1'],optimistic_gain_pp=100*(best['f1']-original['f1'])))
 f=pd.DataFrame(rows);assert len(f)==42
 f.to_csv(out/'per_edf.csv',index=False);pd.DataFrame(details).to_csv(out/'additional_candidates.csv',index=False)
 summary=f.groupby(['branch','split']).agg(edfs=('phenotype','size'),extra_reviews=('extra_reviews','sum'),extra_fp=('extra_fp','sum'),extra_fn=('extra_fn','sum'),extra_already_correct=('extra_already_correct','sum'),extra_unscored=('extra_unscored','sum'),baseline_recall=('baseline_recall','mean'),perfect_extra_review_recall=('perfect_extra_review_recall','mean'),optimistic_recall_gain_pp=('optimistic_recall_gain_pp','mean'),baseline_f1=('baseline_f1','mean'),perfect_extra_review_f1=('perfect_extra_review_f1','mean'),optimistic_gain_pp=('optimistic_gain_pp','mean'))
 summary.to_csv(out/'summary.csv')
 print(summary.round(4).to_string())
 print('\nGBS\n'+f[f.phenotype.eq('guillain_barre')].to_string(index=False))
 print('\nLargest potential gains\n'+f.sort_values('optimistic_gain_pp',ascending=False).head(8).to_string(index=False))
 audit={'rows':len(f),'thresholds':[.3,threshold],'cap':300,'model_calls':0,'manuscript_modified':False,
  'interpretation':'Optimistic ceiling only: newly selected decisions are corrected perfectly against frozen references, existing review outputs retained. Real reviewers may fail to correct errors or alter correct decisions; reference-negative does not establish clinical invalidity.',
  'source_manifest_sha256':sha(BASE/'consistent_figures_20261214/inputs_manifest.json')}
 (out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
 (out/'README.md').write_text(f'Confidence threshold sensitivity audit (.30 to {threshold:.2f}, strict less-than; 300 cap unchanged). Covers both final parallel pipelines on 7 validation and 14 test EDFs. No model calls or manuscript changes. New review selections use the actual selection function and baseline final F1 reproduces every saved case. Perfect-extra-review F1 is an optimistic reference-based ceiling: every additional wrong decision is fixed and no correct one is harmed. It is not an observed result at threshold {threshold:.2f}. Never-classified codes cannot be rescued; cases already using all 300 review slots gain no additional reviews.\n')

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--threshold',type=float,default=.5)
 main(parser.parse_args().threshold)
