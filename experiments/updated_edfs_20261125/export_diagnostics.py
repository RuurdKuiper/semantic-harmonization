"""Export per-code reference losses and reference-negative inclusions, without API calls."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.updated_edfs_20261125.common import ROOT,OUT,corpus,key,references


def main():
    manifest=json.loads((OUT/'manifest.json').read_text());frame,available=corpus()
    position={key(c,v):i for i,(c,v) in enumerate(frame[['code','vocabulary']].itertuples(index=False,name=None))}
    metrics_path=OUT/'new_runs/metrics.csv'
    if not metrics_path.exists():return
    metrics=pd.read_csv(metrics_path).query("stage == 'review'").set_index('phenotype')
    folder=OUT/'diagnostics';folder.mkdir(exist_ok=True);losses=[];false_positives=[]
    for name,row in metrics.iterrows():
        item=manifest['cases'][name];reference=ROOT/item['reference_source'];labels,unknown=references(reference)
        original=pd.read_csv(reference,dtype=str).fillna('')
        descriptions={key(r.code,r.coding_system):r.code_name for r in original.itertuples()}
        doc=json.loads((OUT/'new_runs/reviews/gpt6_luna/jev'/f'{name}.json').read_text())
        initial=json.loads((OUT/'new_runs/decisions/jev'/f'{name}.json').read_text())
        before={key(r['code'],r['vocabulary']):r for r in initial['records']}
        final={key(r['code'],r['vocabulary']):r for r in doc['records']}
        files=list((OUT/'new_runs/scores').glob(name+'_*.npz'))
        if len(files)!=1:raise ValueError(f'Ambiguous score cache for {name}')
        with np.load(files[0]) as scores:order=np.argsort(-np.round(.35*scores['lexical']+.65*scores['embedding'],6),kind='stable')
        ranks=np.empty(len(frame),dtype=np.int32);ranks[order]=np.arange(1,len(frame)+1)
        categories={}
        for pair,label in labels.items():
            if label!='Narrow':continue
            prediction=final.get(pair);old=before.get(pair)
            category='unavailable' if pair not in available else 'never_classified' if prediction is None else 'included' if prediction['label']=='Narrow' else 'classified_non_narrow'
            categories[category]=categories.get(category,0)+1
            losses.append({'phenotype':name,'code':pair[0],'vocabulary':pair[1],'reference_description':descriptions.get(pair,''),
                           'category':category,'rank':int(ranks[position[pair]]) if pair in position else None,
                           'initial_label':old['label'] if old else None,'final_label':prediction['label'] if prediction else None,
                           'final_confidence':prediction['confidence'] if prediction else None,
                           'final_explanation':prediction['explanation'] if prediction else None})
        expected={'included':row.tp,'never_classified':row.fn_unclassified,'classified_non_narrow':row.fn_classified,'unavailable':row.unavailable_narrow}
        if any(categories.get(k,0)!=v for k,v in expected.items()):raise ValueError(f'Per-code loss counts do not reconcile: {name}')
        vocabs={v for _,v in labels}|{v for _,v in unknown}
        case_fp=[]
        for pair,prediction in final.items():
            if prediction['label']!='Narrow' or pair[1] not in vocabs or pair in unknown or labels.get(pair)=='Narrow':continue
            case_fp.append({'phenotype':name,**prediction,'reference_label':labels.get(pair,'not_in_reference')})
        if len(case_fp)!=row.fp:raise ValueError(f'False-positive export does not reconcile: {name}')
        false_positives.extend(case_fp)
    pd.DataFrame(losses).to_csv(folder/'reference_narrow_outcomes.csv',index=False)
    pd.DataFrame(false_positives).to_csv(folder/'reference_negative_inclusions.csv',index=False)
    print(f'Exported {len(losses)} reference-positive outcomes and {len(false_positives)} reference-negative inclusions from {len(metrics)} completed EDFs.')

if __name__=='__main__':main()
