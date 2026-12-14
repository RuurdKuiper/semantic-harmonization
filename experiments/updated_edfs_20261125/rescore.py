"""Rescore saved predictions only, against original and updated reference sets."""
import json
from pathlib import Path
import pandas as pd
from experiments.updated_edfs_20261125.common import ROOT,OUT,STUDY,EXT,corpus,references,score,sha,save_json


def main():
    manifest=json.loads((OUT/'manifest.json').read_text());frame,available=corpus();rows=[];inputs={}
    sources=[]
    pilot=ROOT/'results/experiments/codemapper_edfs'
    for name,item in manifest['cases'].items():
        if item['is_new']:continue
        for stage in ['jev','gpt','codemapper']:
            path=pilot/name/f'{stage}.json'
            if path.exists():sources.append(('pilot',stage,name,path))
        for path in STUDY.glob(f'decisions/*/{name}.json'):
            if path.parent.name=='laya':continue
            sources.append(('study',f'initial/{path.parent.name}',name,path))
        for path in STUDY.glob(f'reviews/*/*/{name}.json'):
            sources.append(('study',f'review/{path.parent.name}/{path.parent.parent.name}',name,path))
        for path in STUDY.glob(f'mapping/*/{name}.json'):
            sources.append(('study',f'mapping/{path.parent.name}',name,path))
        for path in EXT.glob(f'pipelines/*/decisions/jev/{name}.json'):
            sources.append(('embedding_extension',f'{path.parents[2].name}/initial',name,path))
        for path in EXT.glob(f'pipelines/*/reviews/gpt6_luna/jev/{name}.json'):
            sources.append(('embedding_extension',f'{path.parents[3].name}/review',name,path))
    for experiment,stage,name,path in sources:
        data=json.loads(path.read_text())
        if isinstance(data,dict) and not data.get('complete',True):continue
        records=data if isinstance(data,list) else data['records']
        item=manifest['cases'][name];old=ROOT/item['old_reference'];new=ROOT/item['reference_source']
        original,ou=references(old);updated,nu=references(new)
        before=score(records,original,available,ou);after=score(records,updated,available,nu)
        row={'experiment':experiment,'stage':stage,'phenotype':name,'prediction_source':str(path.relative_to(ROOT)),
             'prediction_sha256':sha(path),'old_reference_sha256':sha(old),'new_reference_sha256':sha(new)}
        row.update({f'old_{k}':v for k,v in before.items()});row.update({f'new_{k}':v for k,v in after.items()})
        row.update({f'delta_{k}':after[k]-before[k] for k in ['recall','precision','f1','tp','fp','fn','available_narrow','unavailable_narrow']})
        rows.append(row);inputs[str(path.relative_to(ROOT))]=sha(path)
    out=OUT/'rescoring';out.mkdir(exist_ok=True)
    result=pd.DataFrame(rows);result.to_csv(out/'paired_metrics.csv',index=False)
    summaries=[]
    for (experiment,stage),group in result.groupby(['experiment','stage'],sort=False):
        row={'experiment':experiment,'stage':stage,'n_edfs':len(group)}
        for metric in ['recall','precision','f1']:
            row.update({f'old_mean_{metric}':group[f'old_{metric}'].mean(),f'new_mean_{metric}':group[f'new_{metric}'].mean(),f'mean_delta_{metric}':group[f'delta_{metric}'].mean()})
        row.update(improved=int((group.delta_f1>1e-12).sum()),worsened=int((group.delta_f1<-1e-12).sum()),unchanged=int((group.delta_f1.abs()<=1e-12).sum()))
        summaries.append(row)
    pd.DataFrame(summaries).to_csv(out/'summary.csv',index=False)
    save_json(out/'provenance.json',{'prediction_hashes':inputs,'corpus_sha256':sha(EXT/'corpus.parquet'),
                                    'predictions_unchanged':True,'model_calls':0,'note':'Metrics change due to reference revision only; original corpus and predictions retained.'})
    print(f'Rescored {len(result)} saved stage/case outputs, {len(summaries)} experiment/stage groups, {result.phenotype.nunique()} EDFs.',flush=True)
    print(pd.DataFrame(summaries)[['experiment','stage','n_edfs','old_mean_f1','new_mean_f1','improved','worsened','unchanged']].to_string(index=False),flush=True)

if __name__=='__main__':main()
