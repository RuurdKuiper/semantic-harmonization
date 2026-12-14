"""Run isolated OpenAI 35:65 -> pinned Jev -> GPT-6 Luna on new EDFs only."""
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime,timezone
import json
import os
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter

from dotenv import load_dotenv
import numpy as np
import pandas as pd
import yaml

from experiments.updated_edfs_20261125.common import ROOT,OUT,STUDY,EXT,corpus,references,score,sha,save_json
from experiments.pipeline_design.study import Study,fingerprint,normalize,ranking_metrics
from experiments.pipeline_design.embedding_cache import cached_queries,cosine_scores,atomic_npz
from src.retrieval.lexical import build_lexical_index,score_lexical
from src.utils.config import load_config


def now():return datetime.now(timezone.utc).isoformat()


class NewStudy(Study):
    def source_signature(self,name):
        return fingerprint({'corpus':self.corpus_hash,'edf':asdict(self.edf(name)),
                            'retrieval':self.config['retrieval'],'runner_sha256':sha(__file__)})

    def scores(self,name):
        cache=self.output/'scores'/f'{name}_{self.source_signature(name)}.npz'
        if cache.exists():
            with np.load(cache) as d:return d['lexical'],d['embedding']
        if self.lexical_indexes is None:
            self.lexical_indexes={v:build_lexical_index(self.corpus[self.corpus.vocabulary==v]) for v in self.base.retrieval.vocabularies}
        edf=self.edf(name);lexical=np.zeros(len(self.corpus));lexical_query=edf.to_lexical_query()
        for v,index in self.lexical_indexes.items():
            mask=self.corpus.vocabulary==v
            lexical[mask]=score_lexical(lexical_query,index,int(mask.sum()))
        query=cached_queries({name:edf.to_embedding_query()},OUT/'new_runs/queries',self.embedding_settings,self.embedding_client)
        embedding=cosine_scores(self.vector_folders,query)[:,0]
        lexical,embedding=normalize(lexical),normalize(embedding)
        atomic_npz(cache,lexical=lexical,embedding=embedding)
        return lexical,embedding


def install_audit(worker):
    """Archive provider model IDs/usage, without changing shared implementation files."""
    import openai
    import src.llm.client as clients
    import src.llm.classify as classification
    api_dir=OUT/'new_runs/api_audit';api_dir.mkdir(parents=True,exist_ok=True)
    counter=len(list(api_dir.glob('*.json')))
    def record(provider,requested,response):
        nonlocal counter
        counter+=1
        model=response.get('model') if isinstance(response,dict) else getattr(response,'model',None)
        usage=response.get('usage') if isinstance(response,dict) else getattr(response,'usage',None)
        if hasattr(usage,'model_dump'):usage=usage.model_dump()
        save_json(api_dir/f'{counter:06d}.json',{'timestamp_utc':now(),'phenotype':worker.current_case,
                  'provider':provider,'requested_model':requested,'returned_model':model,'usage':usage,
                  'request_id':response.get('request_id') if isinstance(response,dict) else getattr(response,'_request_id',None)})
    original=classification.call_jev_decisions
    def jev(*args,**kwargs):
        response=original(*args,**kwargs);record('jev',kwargs.get('model'),response)
        return response
    classification.call_jev_decisions=jev
    client=openai.OpenAI(timeout=120.,max_retries=2)
    def create(*args,**kwargs):
        response=client.chat.completions.create(*args,**kwargs);record('openai',kwargs.get('model'),response)
        return response
    proxy=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    clients._get_openai_client=lambda:proxy


def validate_records(records,requested):
    expected={(r['code'],r['vocabulary']) for r in requested}
    actual=[(r['code'],r['vocabulary']) for r in records]
    if len(actual)!=len(expected) or set(actual)!=expected:raise ValueError('Provider decisions do not match candidates exactly.')
    if any(r['label'] not in {'Narrow','Exclude'} or r.get('explanation','').startswith('No classification returned') for r in records):
        raise ValueError('Provider returned missing/invalid decisions; do not count synthetic fallbacks as real predictions.')


def main():
    load_dotenv(ROOT/'.env')
    os.environ.setdefault('MPLCONFIGDIR',str(OUT/'plot_cache'))
    manifest=json.loads((OUT/'manifest.json').read_text())
    cases={k:v for k,v in manifest['cases'].items() if v['is_new']}
    frozen=json.loads((STUDY/'frozen_pipelines.json').read_text())
    cfg=yaml.safe_load((ROOT/'experiments/pipeline_design/config.yaml').read_text())
    cfg.update(output_dir=str((OUT/'new_runs').relative_to(ROOT)),validation_edfs=list(cases),test_edfs=[])
    cfg['classification']=frozen['classification'];cfg['review']=frozen['review']
    cfg['retrieval']=deepcopy(frozen['retrieval_selection']['retrieval'])
    cfg['retrieval'].update(embedding_provider='openai',embedding_model='text-embedding-3-large',embedding_dimensions=3072,lexical_weights=[.35])
    cfg['execution']['max_requests']=10000
    base=yaml.safe_load((ROOT/'configs/codemapper_experiment.yaml').read_text())
    base['paths']['edf_dir']=str((OUT/'inputs/edfs').relative_to(ROOT))
    base['paths']['results_dir']=str((OUT/'new_runs').relative_to(ROOT))
    base['paths']['aesi_datasets']={k:v['reference_source'] for k,v in cases.items()}
    base['codemapper']['enabled']=False
    base_path=OUT/'inputs/pipeline.yaml';base_path.write_text(yaml.safe_dump(base,sort_keys=False))
    cfg['base_pipeline_config']=str(base_path.relative_to(ROOT))
    cfg_path=OUT/'inputs/study.yaml';cfg_path.write_text(yaml.safe_dump(cfg,sort_keys=False))
    worker=NewStudy(cfg);worker.corpus,available=corpus();worker.corpus_hash=manifest['corpus_sha256']
    worker.current_case=None
    worker.embedding_settings=yaml.safe_load((ROOT/'experiments/pipeline_design/embedding_comparison.yaml').read_text())['embedding']
    worker.vector_folders=[]
    cache_root=ROOT/'data/codes/embeddings/openai_text-embedding-3-large_3072_resumable'
    for vocabulary in worker.base.retrieval.vocabularies:
        folder=cache_root/vocabulary;state=json.loads((folder/'state.json').read_text())
        frame=pd.read_parquet(folder/'rows.parquet');expected=worker.corpus[worker.corpus.vocabulary==vocabulary]
        if not state['complete'] or state['dimensions']!=3072 or list(frame[['code','vocabulary','description']].itertuples(index=False,name=None))!=list(expected[['code','vocabulary','description']].itertuples(index=False,name=None)):
            raise ValueError(f'Cached terminology embeddings mismatch: {vocabulary}; no corpus re-embedding authorized.')
        worker.vector_folders.append(folder)
    import openai
    worker.embedding_client=openai.OpenAI(timeout=120.,max_retries=2)
    install_audit(worker)
    decision_model={'name':'jev','provider':'jev','model':'jev-1.14.0','branch':'proprietary'}
    reviewer={'name':'gpt6_luna','provider':'openai','model':'gpt-6-luna','branch':'proprietary'}
    protocol={'started_utc':now(),'cases':list(cases),'retrieval':worker.config['retrieval'],'lexical_weight':.35,'embedding_weight':.65,
              'classification':cfg['classification'],'review':cfg['review'],'classifier':decision_model,'reviewer':reviewer,
              'mapping_enabled':False,'corpus_rows':len(worker.corpus),'corpus_sha256':worker.corpus_hash,
              'frozen_study_sha256':sha(STUDY/'frozen_pipelines.json'),'edf_source_hashes':manifest['source_hashes'],
              'notes':manifest['notes'],'runner_sha256':sha(__file__)}
    p=worker.output/'protocol.json'
    if not p.exists():save_json(p,protocol)
    metrics=[];retrieval=[];errors=[]
    # Re-read completed cases on resume; checkpoints prevent repeated successful model calls.
    for name,item in cases.items():
        worker.current_case=name;started=perf_counter()
        save_json(worker.output/'status.json',{'status':'running','phenotype':name,'updated_utc':now(),'completed_cases':len(metrics)//2})
        try:
            print(f'CASE {name}: ranking and initial decisions',flush=True)
            decision=worker.classify(name,decision_model,.35)
            validate_records(decision['records'],decision['records'])
            reviewed=worker.review_case(name,reviewer,decision)
            validate_records(reviewed['records'],decision['records'])
            labels,unknown=references(ROOT/item['reference_source'])
            for stage,result in [('initial',decision),('review',reviewed)]:
                metrics.append({'phenotype':name,'display_name':item['folder'],'stage':stage,'reviewed':reviewed['reviewed'] if stage=='review' else 0,
                                'labels_changed':reviewed['labels_changed'] if stage=='review' else 0,
                                'stop_reason':decision['stop_reason'],'candidate_ceiling_hit':decision['candidate_ceiling_hit'],
                                'provisional':bool(unknown),**score(result['records'],labels,available,unknown)})
                pd.DataFrame(result['records']).to_csv(worker.output/f'{name}_{stage}_decisions.csv',index=False)
            lexical,embedding=worker.scores(name);order=np.argsort(-np.round(.35*lexical+.65*embedding,6),kind='stable')
            pos={k for k,v in labels.items() if v=='Narrow'}
            mask=np.array([(c,v) in pos for c,v in worker.corpus[['code','vocabulary']].itertuples(index=False,name=None)])
            retrieval.append({'phenotype':name,**ranking_metrics(order,mask,[100,1000,10000])})
            pd.DataFrame(metrics).to_csv(worker.output/'metrics.csv',index=False)
            pd.DataFrame(retrieval).to_csv(worker.output/'retrieval_metrics.csv',index=False)
            print(f'COMPLETE {name}: {len(decision["records"])} classified; {reviewed["reviewed"]} reviewed; {perf_counter()-started:.1f}s',flush=True)
        except Exception as exc:
            # No raw provider error bodies or keys in shared reports.
            errors.append({'phenotype':name,'error_type':type(exc).__name__,'message':str(exc)[:250]})
            save_json(worker.output/'errors.json',errors)
            print(f'INCOMPLETE {name}: {type(exc).__name__}',flush=True)
            # Network/auth failures are shared blockers, not a reason to charge every EDF.
            if any(token in str(exc).lower() for token in ['connection','resolve','401','403','quota','billing','402']):break
    save_json(worker.output/'status.json',{'status':'complete' if len(metrics)==2*len(cases) else 'incomplete',
               'completed_cases':len(metrics)//2,'total_cases':len(cases),'updated_utc':now(),'errors':errors})
    if errors:raise RuntimeError(f'{len(errors)} cases incomplete; inspect isolated errors.json and resume checkpoints.')

if __name__=='__main__':main()
