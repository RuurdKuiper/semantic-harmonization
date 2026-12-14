"""Run branch-consistent validation, model selection and paired topology arms."""
import argparse
from copy import deepcopy
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')

import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv

from experiments.pipeline_design import study as module
from experiments.pipeline_design.study import Study,fingerprint,save_json,choose_winner
from experiments.pipeline_design.parallel_benchmark import locked,redact
from experiments.final_run_20261214 import run as previous
from experiments.final_run_20261214.prepare import ROOT,immutable_text
from experiments.updated_edfs_20261125.common import references,score,key,sha
from experiments.pipeline_topology_20261126.run import TopologyStudy
from src.llm.classify import ClassifiedCandidate,select_gpt_review_candidates
from src.llm.model_paths import release_local_models

OUT=ROOT/'results/experiments/consistent_figures_20261214'
REFRESH=ROOT/'results/experiments/final_run_20261214'
EXT=REFRESH/'embedding_comparison'
TOPOLOGY=ROOT/'results/experiments/pipeline_topology_20261126'
FIG6=ROOT/'results/experiments/figure6_parallel_20261214'
SOURCE=ROOT/'manuscript/jamia_open_parallel_20261214'
PAPER=ROOT/'manuscript/jamia_open_consistent_20261214'
CASES=yaml.safe_load((ROOT/'experiments/pipeline_design/config.yaml').read_text())['validation_edfs']
LOCAL_REVISIONS={'kirp/jpt-4b':'78312f855b8bebf83ae7e9e8f05b5a0f73f519a9',
                 'mlx-community/Qwen3.5-9B-8bit':'16daa4818c54ce5f5436f929d52542eb65bbed9d'}
MODELS={m['name']:m for group in ['decision_models','review_models'] for m in
        yaml.safe_load((ROOT/'experiments/pipeline_design/config.yaml').read_text())[group]}
MODELS['jev']={**MODELS['jev'],'model':'jev-1.14.0'}
WEIGHTS={'proprietary':.45,'local':.3}
ACTIVE={'branch':None,'case':None,'stage':None}


def prepare():
    manifest=json.loads((REFRESH/'manifest.json').read_text())
    for path,expected in manifest['source_hashes'].items():
        if sha(ROOT/path)!=expected:raise ValueError(f'Updated source changed; rebuild its snapshot before running: {path}')
    base=yaml.safe_load((REFRESH/'inputs/base.yaml').read_text())
    base['paths']['edf_dir']=str((OUT/'inputs/edfs').relative_to(ROOT))
    base['paths']['aesi_datasets']={}
    for name,item in manifest['cases'].items():
        for field,dest in [('normalized_edf',OUT/'inputs/edfs'/f'{name}.yaml'),
                           ('reference_snapshot',OUT/'inputs/references'/f'{name}.csv')]:
            immutable_text(dest,(ROOT/item[field]).read_text())
        base['paths']['aesi_datasets'][name]=str((OUT/'inputs/references'/f'{name}.csv').relative_to(ROOT))
    immutable_text(OUT/'inputs/base.yaml',yaml.safe_dump(base,sort_keys=False))
    immutable_text(OUT/'inputs_manifest.json',json.dumps(manifest,indent=2))
    locks=json.loads((REFRESH/'model_lock.json').read_text())
    locks['local_models']=locks.pop('deferred_local_models')
    assert locks['local_models']==LOCAL_REVISIONS
    receipt=json.loads((ROOT/'.model-cache/model_revisions.json').read_text())
    for repo,revision in LOCAL_REVISIONS.items():
        assert receipt[repo]['revision']==revision and Path(receipt[repo]['path']).is_dir()
    immutable_text(OUT/'model_lock.json',json.dumps(locks,indent=2))
    paths=[REFRESH/'manifest.json',REFRESH/'model_lock.json',EXT/'corpus.parquet',EXT/'retrieval.csv',
           EXT/'retrieval_selection.json',OUT/'inputs/base.yaml',OUT/'model_lock.json',Path(__file__),
           ROOT/'experiments/pipeline_design/study.py',ROOT/'experiments/pipeline_topology_20261126/run.py',
           ROOT/'src/llm/classify.py',ROOT/'src/llm/local.py',ROOT/'src/llm/jpt_runtime.py',
           ROOT/'src/llm/prompts.py',ROOT/'src/llm/client.py',ROOT/'src/llm/decisions.py']
    paths += [Path(__file__).with_name('publish.py'),ROOT/'experiments/final_run_20261214/run.py',
              ROOT/'experiments/pipeline_topology_20261126/review_identifiers.py']
    old_manifest=json.loads((TOPOLOGY/'manifest.json').read_text())
    for name in CASES:
        assert yaml.safe_load((ROOT/old_manifest['cases'][name]['normalized_edf']).read_text())==yaml.safe_load((OUT/'inputs/edfs'/f'{name}.yaml').read_text())
        paths += [TOPOLOGY/'codemapper'/f'{name}.json',OUT/'inputs/edfs'/f'{name}.yaml',OUT/'inputs/references'/f'{name}.csv']
        for provider in ['local','openai']:
            matches=list((EXT/'rankings'/provider/'scores').glob(name+'_*.npz'))
            assert len(matches)==1
            paths += matches
    paths += [TOPOLOGY/'codemapper/service_metadata.json']
    protocol={'cases':CASES,'models':MODELS,'weights':WEIGHTS,
        'classification':yaml.safe_load((REFRESH/'study.yaml').read_text())['classification'],
        'review':yaml.safe_load((REFRESH/'study.yaml').read_text())['review'],
        'review_comparison':'All reviewers on the selected proprietary preliminary outputs; Qwen also reviews JPT for the local branch.',
        'selection':'Encoder weights by AP within each branch; proprietary classifier and proprietary reviewer by equal-EDF F1. No test-set selection.',
        'codemapper':'Fixed shared cached name/synonym recognition and one narrower round, added before classification/review.',
        'local_model_catalog_verified_utc_date':'2026-12-14',
        'source_hashes':{str(p.relative_to(ROOT)):sha(p) for p in paths}}
    immutable_text(OUT/'protocol.json',json.dumps(protocol,indent=2))
    if not PAPER.exists():
        shutil.copytree(SOURCE,PAPER)
        for name in ['main.pdf','review.pdf']:
            (PAPER/name).unlink(missing_ok=True)
        (PAPER/'CONSISTENCY_REFRESH_PENDING.md').write_text('Figures 1–6 are being regenerated from one consistent protocol. PDFs are built automatically only after all required grids and audits complete. The preceding manuscript is preserved in ../jamia_open_parallel_20261214/.\n')
        save_json(OUT/'manuscript_source_hashes.json',{str(p.relative_to(SOURCE)):sha(p) for p in SOURCE.rglob('*') if p.is_file()})
    return protocol


class Worker(Study):
    def __init__(self,branch,protocol):
        cfg=yaml.safe_load((REFRESH/'study.yaml').read_text())
        cfg['output_dir']=str((OUT/branch).relative_to(ROOT));cfg['base_pipeline_config']=str((OUT/'inputs/base.yaml').relative_to(ROOT))
        cfg['validation_edfs']=CASES;cfg['test_edfs']=[]
        cfg['retrieval'].update(embedding_provider='openai' if branch=='proprietary' else 'local',
            embedding_model='text-embedding-3-large' if branch=='proprietary' else 'sentence-transformers/all-MiniLM-L6-v2',
            embedding_dimensions=3072 if branch=='proprietary' else None)
        super().__init__(cfg)
        self.branch=branch;self.protocol=protocol
        self.score_provider='openai' if branch=='proprietary' else 'local'
        self.corpus=pd.read_parquet(EXT/'corpus.parquet')
        self.available={key(c,v) for c,v in self.corpus[['code','vocabulary']].itertuples(index=False,name=None)}
        self.row_by_key={key(c,v):i for i,(c,v) in enumerate(self.corpus[['code','vocabulary']].itertuples(index=False,name=None))}
    def source_signature(self,name):
        return fingerprint({'edf':asdict(self.edf(name)),'retrieval':self.config['retrieval'],
            'protocol':sha(OUT/'protocol.json'),'branch':self.branch})
    def scores(self,name):
        provider=self.score_provider
        paths=list((EXT/'rankings'/provider/'scores').glob(name+'_*.npz'))
        if len(paths)!=1:raise ValueError('Ambiguous exact ranking arrays')
        with np.load(paths[0]) as a:return a['lexical'],a['embedding']
    def classify(self,name,competitor,weight):
        ACTIVE.update(branch=self.branch,case=name,stage='decision')
        previous.CONTEXT.update(phenotype=name,stage=f'{self.branch}/decision',output=str(self.output))
        return super().classify(name,competitor,weight)
    def review_case(self,name,competitor,decision):
        ACTIVE.update(branch=self.branch,case=name,stage='review')
        previous.CONTEXT.update(phenotype=name,stage=f'{self.branch}/review',output=str(self.output))
        return super().review_case(name,competitor,decision)


def adopt_decisions(worker,model,source=None,weight=.45):
    if model['name']!='openai_decisions':return
    source=source or EXT/'pipelines/openai_w0.45'
    old_cfg=json.loads(next((source/'config_snapshots').glob('*.json')).read_text())
    old=previous.FinalStudy(old_cfg)
    for name in CASES:
        dest=worker.output/'decisions'/model['name']/f'{name}.json'
        if dest.exists():continue
        path=source/'decisions'/model['name']/f'{name}.json';d=json.loads(path.read_text())
        prior_out=previous.OUT
        try:
            previous.OUT=REFRESH
            old_signature=old.source_signature(name)
        finally:previous.OUT=prior_out
        expected=fingerprint({'source':old_signature,'competitor':model,'weight':weight,'stopping':worker.config['classification']})
        assert d['complete'] and d['signature']==expected
        assert asdict(old.edf(name))==asdict(worker.edf(name))
        d={**d,'signature':fingerprint({'source':worker.source_signature(name),'competitor':model,'weight':weight,'stopping':worker.config['classification']}),
           'adopted_from':str(path.relative_to(ROOT)),'adopted_sha256':sha(path),'original_signature':d['signature']}
        save_json(dest,d)


def adopt_review(worker,name,reviewer,decision,source):
    src=source/'reviews'/reviewer['name']/decision['competitor']['name']/f'{name}.json'
    dest=worker.output/'reviews'/reviewer['name']/decision['competitor']['name']/f'{name}.json'
    if dest.exists() or not src.exists() or not decision.get('adopted_from'):return
    saved=json.loads(src.read_text())
    settings={k:v for k,v in worker.config['review'].items() if k!='qwen_thinking_budget' or reviewer['provider']=='mlx'}
    expected=fingerprint({'decision':decision['original_signature'],'competitor':reviewer,'review':settings})
    if not saved['complete'] or saved['signature']!=expected:raise ValueError('Incompatible historical review')
    saved={**saved,'signature':fingerprint({'decision':decision['signature'],'competitor':reviewer,'review':settings}),
           'adopted_from':str(src.relative_to(ROOT)),'adopted_sha256':sha(src),'original_signature':saved['signature']}
    save_json(dest,saved)


def seed_review_cache(worker,name,reviewer,decision,result):
    settings=worker.config['review']
    kwargs={'provider':reviewer['provider'],'model':reviewer['model'],'batch_size':settings['batch_size'],
            'reasoning_effort':settings['reasoning_effort'],'thinking_budget':settings['qwen_thinking_budget'] if reviewer['provider']=='mlx' else None}
    selected=select_gpt_review_candidates([ClassifiedCandidate(**r) for r in decision['records']],
        confidence_threshold=settings['confidence_threshold'],max_candidates=settings['max_candidates'])
    for start in range(0,len(selected),settings['batch_size']):
        candidates=selected[start:start+settings['batch_size']]
        identity={'edf':asdict(worker.edf(name)),'candidates':[asdict(c) for c in candidates],'settings':kwargs,
                  'model_lock':sha(OUT/'model_lock.json'),'implementation':sha(Path(__file__))}
        path=OUT/'exact_request_cache'/f'{fingerprint(identity)}.json'
        records=result['replacements'][start:start+len(candidates)]
        assert len(records)==len(candidates)
        if not path.exists():save_json(path,{'identity':identity,'records':records,'source_review_signature':result['signature']})


def install_runtime(protocol):
    import src.llm.model_paths as model_paths
    receipt=json.loads((ROOT/'.model-cache/model_revisions.json').read_text())
    def pinned(repo):
        if repo not in LOCAL_REVISIONS:raise ValueError('Unpinned local model requested')
        info=receipt[repo]
        if info['revision']!=LOCAL_REVISIONS[repo] or not Path(info['path']).is_dir():raise ValueError('Pinned local snapshot changed')
        return info['path']
    model_paths.prepared_model_path=pinned
    os.environ['LOCAL_RESPONSE_DIR']=str(OUT/'local_responses')
    # Keep audit output isolated. The old source-signature verifier is used
    # before this adapter is installed, so old immutable outputs remain valid.
    previous.OUT=OUT
    previous.install_audit()
    import src.llm.local as local
    from experiments.pipeline_topology_20261126.review_identifiers import restore_read_padding
    original_validate=local.validate_candidates
    def validate(response,prompt):
        parts=local.candidate_parts(prompt)
        if parts:
            expected=[]
            for line in parts[1]:
                code,voc,_=line.removeprefix('- code: ').split(' | ',2)
                expected.append((code,voc.removeprefix('vocabulary: ')))
            changes=restore_read_padding(response,expected)
            if changes:
                with (OUT/'read_padding_corrections.jsonl').open('a') as log:log.write(json.dumps({'context':ACTIVE.copy(),'corrections':changes})+'\n')
        return original_validate(response,prompt)
    local.validate_candidates=validate
    original=module.llm_classify
    cache=OUT/'exact_request_cache';cache.mkdir(exist_ok=True)
    def cached(candidates,edf,**kwargs):
        identity={'edf':asdict(edf),'candidates':[asdict(c) for c in candidates],'settings':kwargs,
                  'model_lock':sha(OUT/'model_lock.json'),'implementation':sha(Path(__file__))}
        path=cache/f'{fingerprint(identity)}.json'
        if path.exists():
            value=json.loads(path.read_text())
            assert value['identity']==identity
            with (OUT/'request_reuse.jsonl').open('a') as log:log.write(json.dumps({'context':ACTIVE.copy(),'cache':path.name,'count':len(candidates)})+'\n')
            return [ClassifiedCandidate(**r) for r in value['records']]
        for attempt in range(3):
            try:result=original(candidates,edf,**kwargs);break
            except ValueError as exc:
                if 'missing/invalid decisions' not in str(exc) or attempt==2:raise
                print(f'[retry incomplete batch] {ACTIVE}, attempt {attempt+2}',flush=True)
        save_json(path,{'identity':identity,'records':[asdict(r) for r in result]})
        return result
    module.llm_classify=cached


def scored(worker,phenotype,result,**extra):
    labels,unknown=references(OUT/'inputs/references'/f'{phenotype}.csv')
    return {'phenotype':phenotype,**extra,'classified':len(result['records']),**score(result['records'],labels,worker.available,unknown)}


def execute(protocol):
    workers={b:Worker(b,protocol) for b in WEIGHTS}
    adopt_decisions(workers['proprietary'],MODELS['openai_decisions'])
    install_runtime(protocol)
    decisions=[]
    for branch,names in [('proprietary',['jev','openai_decisions']),('local',['jpt4b'])]:
        worker=workers[branch]
        for model in names:
            for name in CASES:
                status('decisions',branch=branch,model=model,phenotype=name)
                result=worker.classify(name,MODELS[model],WEIGHTS[branch])
                decisions.append(scored(worker,name,result,name=model,branch=branch))
                pd.DataFrame(decisions).to_csv(OUT/'decision_metrics.partial.csv',index=False)
            release_local_models()
    pd.DataFrame(decisions).to_csv(OUT/'decision_metrics.csv',index=False)
    chosen={b:choose_winner([r for r in decisions if r['branch']==b],CASES) for b in WEIGHTS}
    save_json(OUT/'decision_selection.json',chosen)
    reviews=[]
    # Shared proprietary inputs make the reviewer comparison controlled.
    # The local branch additionally receives its own compatible Qwen review.
    for branch,reviewers in [('proprietary',['gpt6_luna','gpt61_sol','qwen35_9b_8bit']),('local',['qwen35_9b_8bit'])]:
        worker=workers[branch];model=chosen[branch]['name']
        for reviewer in reviewers:
            for name in CASES:
                status('review',branch=branch,model=reviewer,phenotype=name)
                d=json.loads((worker.output/'decisions'/model/f'{name}.json').read_text())
                adopt_review(worker,name,MODELS[reviewer],d,EXT/'pipelines/openai_w0.45')
                result=worker.review_case(name,MODELS[reviewer],d)
                seed_review_cache(worker,name,MODELS[reviewer],d,result)
                reviews.append(scored(worker,name,result,name=reviewer,branch=branch,decision_name=model,
                    reviewed=result['reviewed'],eligible=result['eligible']))
                pd.DataFrame(reviews).to_csv(OUT/'review_metrics.partial.csv',index=False)
            release_local_models()
    pd.DataFrame(reviews).to_csv(OUT/'review_metrics.csv',index=False)
    review_choices={b:choose_winner([r for r in reviews if r['branch']==b and
        (b=='local' or MODELS[r['name']]['provider']=='openai')],CASES) for b in WEIGHTS}
    save_json(OUT/'review_selection.json',review_choices)
    # Apply the newly selected proprietary model/reviewer to every encoder
    # condition so the embedding appendix uses the same model versions too.
    ablation=[]
    for provider,branch,weights in [('local','local',[.5,.3]),('openai','proprietary',[.5,.45])]:
        for weight in weights:
            worker=Worker(branch,protocol)
            worker.output=OUT/'embedding_ablation'/f'{provider}_w{weight:.2f}';worker.output.mkdir(parents=True,exist_ok=True)
            worker.config['output_dir']=str(worker.output.relative_to(ROOT))
            source=EXT/'pipelines'/f'{provider}_w{weight:.2f}'
            model=chosen['proprietary']['name'];reviewer=review_choices['proprietary']['name']
            adopt_decisions(worker,MODELS[model],source=source,weight=weight)
            for name in CASES:
                status('embedding_ablation',branch=branch,weight=weight,phenotype=name)
                d=worker.classify(name,MODELS[model],weight)
                adopt_review(worker,name,MODELS[reviewer],d,source)
                r=worker.review_case(name,MODELS[reviewer],d)
                for stage,value in [('decision',d),('review',r)]:
                    ablation.append(scored(worker,name,value,embedder=provider,lexical_weight=weight,stage=stage,reviewed=r['reviewed']))
                pd.DataFrame(ablation).to_csv(OUT/'embedding_metrics.partial.csv',index=False)
    pd.DataFrame(ablation).to_csv(OUT/'embedding_metrics.csv',index=False)
    final_rows=[]
    for branch in WEIGHTS:
        worker=workers[branch];model=chosen[branch]['name'];reviewer=review_choices[branch]['name']
        for name in CASES:
            status('parallel',branch=branch,model=model,phenotype=name)
            baseline=json.loads((worker.output/'decisions'/model/f'{name}.json').read_text())
            reviewed=json.loads((worker.output/'reviews'/reviewer/model/f'{name}.json').read_text())
            ACTIVE.update(branch=branch,case=name,stage='parallel_extra_decision')
            previous.CONTEXT.update(phenotype=name,stage=f'{branch}/parallel_extra_decision',output=str(worker.output))
            parallel=TopologyStudy.parallel_decisions(worker,name,baseline,WEIGHTS[branch])
            result=worker.review_case(name,MODELS[reviewer],parallel)
            for arm,value in [('linear',reviewed),('parallel',result)]:
                final_rows.append(scored(worker,name,value,branch=branch,topology=arm,
                    reviewed=value['reviewed'],decision_name=model,reviewer=reviewer))
            pd.DataFrame(final_rows).to_csv(OUT/'final_metrics.partial.csv',index=False)
        release_local_models()
    pd.DataFrame(final_rows).to_csv(OUT/'final_metrics.csv',index=False)
    assert len(decisions)==21 and len(reviews)==28 and len(final_rows)==28
    save_json(OUT/'selections.json',{'weights':WEIGHTS,'decisions':chosen,'reviewers':review_choices,
                                   'selection_data':'same seven updated validation EDF/reference pairs'})
    status('results_complete',status_value='complete')
    from experiments.consistent_figures_20261214.publish import publish
    publish()
    status('published',status_value='complete')


def status(phase,status_value='running',**fields):
    save_json(OUT/'status.json',{'status':status_value,'phase':phase,'pid':os.getpid(),'updated_at':previous.now(),**fields})
    print(f'[{phase}] {fields}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true');parser.add_argument('--detach',action='store_true')
    args=parser.parse_args();load_dotenv(ROOT/'.env')
    protocol=prepare()
    if args.prepare:print('Prepared coherent protocol for both branches and',len(CASES),'validation diseases');return
    if args.detach:
        with locked(OUT/'launch.lock',blocking=False):
            with locked(OUT/'worker.lock',blocking=False):pass
            marker=OUT/'worker.json'
            if marker.exists():
                try:os.kill(json.loads(marker.read_text())['pid'],0)
                except ProcessLookupError:pass
                else:raise RuntimeError('A coherent-refresh worker is already active')
            with (OUT/'run.log').open('a') as log:
                p=subprocess.Popen([sys.executable,'-u','-m','experiments.consistent_figures_20261214.run'],cwd=ROOT,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            save_json(marker,{'pid':p.pid});print('Worker PID',p.pid)
        return
    with locked(OUT/'worker.lock',blocking=False):
        try:execute(protocol)
        except Exception as exc:
            status('interrupted',status_value='incomplete',error_type=type(exc).__name__,error=redact(str(exc))[:1000],context=ACTIVE.copy())
            raise


if __name__=='__main__':main()
