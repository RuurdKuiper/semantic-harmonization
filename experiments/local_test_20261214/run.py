"""Fresh JPT/Qwen test predictions, fixed validation settings, cached discovery."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS','2')

import numpy as np
import pandas as pd
import yaml

from experiments.final_run_20261214.prepare import ROOT,immutable_text
from experiments.final_run_20261214 import run as historical
from experiments.consistent_figures_20261214 import run as validation
from experiments.pipeline_design import study as study_module
from experiments.pipeline_design.study import Study,fingerprint
from experiments.pipeline_design.parallel_benchmark import locked,atomic_json,redact
from experiments.pipeline_topology_20261126 import run as topology
from experiments.pipeline_topology_20261126.common import concept_text,normalize_peregrine
from experiments.pipeline_topology_20261126.review_identifiers import restore_read_padding
from experiments.updated_edfs_20261125.common import references,score,key,sha
from experiments.updated_edfs_20261125.run_new import validate_records
from src.llm.classify import ClassifiedCandidate
from src.llm.model_paths import release_local_models

OUT=ROOT/'results/experiments/local_test_20261214'
VALIDATION=validation.OUT
PROPRIETARY=ROOT/'results/experiments/proprietary_test_20261214'
REFRESH=ROOT/'results/experiments/final_run_20261214'
WEIGHT=.30
CURRENT={'phenotype':None,'phase':None}


def verify_hashes(mapping):
    for path,expected in mapping.items():
        if sha(ROOT/path)!=expected:raise ValueError(f'Frozen input or implementation changed: {path}')


def validate_discovery(record,edf,available):
    if record['text']!=normalize_peregrine(concept_text(edf)):
        raise ValueError('Cached CodeMapper discovery uses a different EDF name/synonyms')
    seen=set()
    for candidate in record['candidates']:
        k=key(candidate['code'],candidate['vocabulary'])
        if k in seen:raise ValueError('Duplicate CodeMapper code--vocabulary candidate')
        seen.add(k)
        if candidate['available']!=(k in available):raise ValueError('CodeMapper corpus availability changed')


def validate_scores(lexical,embedding,size):
    for values in [lexical,embedding]:
        if values.shape!=(size,) or not np.isfinite(values).all():raise ValueError('Invalid ranking score array')
        if values.min() < -1e-12 or values.max()>1+1e-12:raise ValueError('Ranking scores are not globally normalised')


class Worker(Study):
    def source_signature(self,name):
        return fingerprint({'edf':asdict(self.edf(name)),'retrieval':self.config['retrieval'],
            'protocol':sha(OUT/'protocol.json')})
    def scores(self,name):
        path=OUT/'scores'/f'{name}.npz'
        if sha(path)!=self.protocol['source_hashes'][str(path.relative_to(ROOT))]:raise ValueError('Ranking cache changed')
        with np.load(path) as arrays:lexical,embedding=arrays['lexical'],arrays['embedding']
        validate_scores(lexical,embedding,len(self.corpus))
        return lexical,embedding


def prepare():
    state=json.loads((VALIDATION/'status.json').read_text())
    if state['status']!='complete':raise ValueError('Validation must be complete before local testing')
    vp=json.loads((VALIDATION/'protocol.json').read_text());verify_hashes(vp['source_hashes'])
    selection=json.loads((VALIDATION/'selections.json').read_text())
    if selection['weights']['local']!=WEIGHT:raise ValueError('Local selected retrieval weight changed')
    model=vp['models'][selection['decisions']['local']['name']]
    reviewer=vp['models'][selection['reviewers']['local']['name']]
    if model['provider']!='jpt' or reviewer['provider']!='mlx':raise ValueError('Unexpected local model providers')
    if json.loads((PROPRIETARY/'status.json').read_text())['status']!='complete':raise ValueError('Discovery source run must be complete')
    manifest=json.loads((REFRESH/'manifest.json').read_text());verify_hashes(manifest['source_hashes'])
    cases=manifest['test_edfs']
    if len(cases)!=14 or set(cases)&set(vp['cases']):raise ValueError('Test/validation split mismatch')
    lock=json.loads((VALIDATION/'model_lock.json').read_text())
    receipt=json.loads((ROOT/'.model-cache/model_revisions.json').read_text())
    for repo,revision in lock['local_models'].items():
        if receipt[repo]['revision']!=revision or not Path(receipt[repo]['path']).is_dir():raise ValueError('Pinned local model snapshot unavailable')
    immutable_text(OUT/'model_lock.json',json.dumps(lock,indent=2))
    corpus_path=REFRESH/'embedding_comparison/corpus.parquet';corpus=pd.read_parquet(corpus_path)
    base=yaml.safe_load((VALIDATION/'inputs/base.yaml').read_text())
    base['paths'].update(edf_dir=str((OUT/'inputs/edfs').relative_to(ROOT)),results_dir=str(OUT.relative_to(ROOT)),aesi_datasets={})
    inputs=[]
    for name in cases:
        for kind,suffix in [('edfs','yaml'),('references','csv')]:
            source=VALIDATION/'inputs'/kind/f'{name}.{suffix}';dest=OUT/'inputs'/kind/f'{name}.{suffix}'
            immutable_text(dest,source.read_text());inputs.extend([source,dest])
        base['paths']['aesi_datasets'][name]=str((OUT/'inputs/references'/f'{name}.csv').relative_to(ROOT))
    immutable_text(OUT/'inputs/base.yaml',yaml.safe_dump(base,sort_keys=False))
    cfg=yaml.safe_load((REFRESH/'study.yaml').read_text())
    cfg.update(base_pipeline_config=str((OUT/'inputs/base.yaml').relative_to(ROOT)),output_dir=str(OUT.relative_to(ROOT)),
        validation_edfs=vp['cases'],test_edfs=cases,classification=vp['classification'],review=vp['review'],
        decision_models=[model],review_models=[reviewer])
    cfg['retrieval'].update(embedding_provider='local',embedding_model=historical.MINILM,embedding_dimensions=None,lexical_weights=[WEIGHT])
    immutable_text(OUT/'study.yaml',yaml.safe_dump(cfg,sort_keys=False))
    worker=Worker(cfg);worker.branch='local';worker.corpus=corpus
    worker.available={key(c,v) for c,v in corpus[['code','vocabulary']].itertuples(index=False,name=None)}
    worker.row_by_key={key(c,v):i for i,(c,v) in enumerate(corpus[['code','vocabulary']].itertuples(index=False,name=None))}
    old_configs=list((REFRESH/'primary/config_snapshots').glob('*.json'))
    if len(old_configs)!=1:raise ValueError('Ambiguous source MiniLM ranking configuration')
    old_cfg=json.loads(old_configs[0].read_text());old=historical.FinalStudy(old_cfg)
    expected_retrieval={k:v for k,v in cfg['retrieval'].items() if k!='lexical_weights'}
    if {k:v for k,v in old_cfg['retrieval'].items() if k!='lexical_weights'}!=expected_retrieval:
        raise ValueError('Source MiniLM score settings differ from selected local retrieval')
    columns=['code','vocabulary','description']
    if not old.load_corpus()[columns].reset_index(drop=True).equals(corpus[columns].reset_index(drop=True)):
        raise ValueError('Source ranking corpus differs from current corpus')
    paths=[Path(__file__),Path(study_module.__file__),Path(topology.__file__),Path(historical.__file__),
        ROOT/'src/llm/classify.py',ROOT/'src/llm/local.py',ROOT/'src/llm/client.py',ROOT/'src/llm/decisions.py',
        ROOT/'src/llm/prompts.py',ROOT/'src/llm/jpt_runtime.py',ROOT/'src/llm/model_paths.py',
        ROOT/'experiments/pipeline_topology_20261126/review_identifiers.py',ROOT/'.model-cache/model_revisions.json',
        VALIDATION/'protocol.json',VALIDATION/'selections.json',VALIDATION/'model_lock.json',
        PROPRIETARY/'protocol.json',PROPRIETARY/'completion_audit.json',REFRESH/'manifest.json',
        corpus_path,*old_configs,OUT/'study.yaml',OUT/'inputs/base.yaml',OUT/'model_lock.json',*inputs]
    reuse=[]
    for name in cases:
        if asdict(old.edf(name))!=asdict(worker.edf(name)):raise ValueError('MiniLM source EDF mismatch')
        source=old.output/'scores'/f'{name}_{old.source_signature(name)}.npz'
        if not source.exists():raise ValueError('Missing exact current-EDF MiniLM score cache')
        with np.load(source) as arrays:validate_scores(arrays['lexical'],arrays['embedding'],len(corpus))
        dest=OUT/'scores'/f'{name}.npz';dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists() and sha(dest)!=sha(source):raise ValueError('Copied MiniLM scores changed')
        if not dest.exists():shutil.copyfile(source,dest)
        discovery=PROPRIETARY/'codemapper'/f'{name}.json'
        record=json.loads(discovery.read_text());validate_discovery(record,worker.edf(name),worker.available)
        cm=OUT/'codemapper'/f'{name}.json';immutable_text(cm,discovery.read_text())
        paths.extend([source,dest,discovery,cm])
        reuse.append({'phenotype':name,'scores_source':str(source.relative_to(ROOT)),'source_sha256':sha(source),
            'checks':'Exact original score signature, EDF fields, ordered corpus, retrieval encoder/settings; only lexical mixing weight changes.'})
    cm_metadata=PROPRIETARY/'codemapper/service_metadata.json'
    immutable_text(OUT/'codemapper/service_metadata.json',cm_metadata.read_text());paths.extend([cm_metadata,OUT/'codemapper/service_metadata.json'])
    # Confirm the local validation answers underlying the selected branch exist.
    for name in vp['cases']:
        for path in [VALIDATION/'local/decisions'/model['name']/f'{name}.json',
                     VALIDATION/'local/reviews'/reviewer['name']/model['name']/f'{name}.json']:
            if not json.loads(path.read_text()).get('complete'):raise ValueError('Incomplete selected local validation output')
            paths.append(path)
    protocol={'cases':cases,'validation_cases':vp['cases'],'decision':model,'reviewer':reviewer,
        'lexical_weight':WEIGHT,'semantic_weight':1-WEIGHT,'classification':cfg['classification'],'review':cfg['review'],
        'selection_data':'Completed seven-EDF validation only; test outcomes never select settings.',
        'topology':'Ranked adaptive prefix union all corpus-available CodeMapper candidates; one narrower round, no automatic promotion.',
        'test_status':'Retrospective; prior developmental/exploratory exposure.',
        'inference':'All JPT classifications first, then all Qwen reviews; pinned offline snapshots, no hosted model calls.',
        'reused_rankings':reuse,'source_hashes':{str(p.relative_to(ROOT)):sha(p) for p in paths}}
    immutable_text(OUT/'protocol.json',json.dumps(protocol,indent=2));worker.protocol=protocol
    return worker,protocol


def update(phase,completed=0,**details):
    CURRENT.update(phase=phase,phenotype=details.get('phenotype'))
    atomic_json(OUT/'status.json',{'status':'running','phase':phase,'pid':os.getpid(),'updated_at':historical.now(),
        'completed_cases':completed,'total_cases':14,**details})


def install_runtime():
    import src.llm.model_paths as paths
    import src.llm.local as local
    lock=json.loads((OUT/'model_lock.json').read_text())
    receipt=json.loads((ROOT/'.model-cache/model_revisions.json').read_text())
    def pinned(repo):
        if repo not in lock['local_models'] or receipt[repo]['revision']!=lock['local_models'][repo]:raise ValueError('Unpinned model requested')
        path=receipt[repo]['path']
        if not Path(path).is_dir():raise ValueError('Pinned model snapshot missing')
        return path
    paths.prepared_model_path=pinned
    os.environ['LOCAL_RESPONSE_DIR']=str(OUT/'local_responses')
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
                with (OUT/'read_padding_corrections.jsonl').open('a') as log:log.write(json.dumps({'context':CURRENT.copy(),'corrections':changes})+'\n')
        return original_validate(response,prompt)
    local.validate_candidates=validate
    original=study_module.llm_classify
    def complete(candidates,edf,**settings):
        identity={'edf':asdict(edf),'candidates':[asdict(c) for c in candidates],'settings':settings,
            'model_lock':sha(OUT/'model_lock.json'),'implementation':sha(Path(__file__))}
        cache=OUT/'exact_request_cache'/f'{fingerprint(identity)}.json'
        if cache.exists():
            value=json.loads(cache.read_text())
            if value['identity']!=identity:raise ValueError('Request cache identity mismatch')
            validate_records(value['records'],[asdict(c) for c in candidates])
            return [ClassifiedCandidate(**r) for r in value['records']]
        for attempt in range(3):
            try:
                result=original(candidates,edf,**settings)
                validate_records([asdict(r) for r in result],[asdict(c) for c in candidates]);break
            except ValueError as exc:
                if 'missing/invalid decisions' not in str(exc) or attempt==2:raise
                print('[retry incomplete batch]',CURRENT,attempt+2,flush=True)
        atomic_json(cache,{'identity':identity,'records':[asdict(r) for r in result]})
        return result
    study_module.llm_classify=complete


def execute():
    update('preparing');worker,protocol=prepare();verify_hashes(protocol['source_hashes']);install_runtime()
    topology.OUT=OUT;model=protocol['decision'];reviewer=protocol['reviewer'];metrics=[]
    for index,name in enumerate(protocol['cases']):
        update('ranked_classification',phenotype=name,completed_decisions=index)
        baseline=worker.classify(name,model,WEIGHT)
        update('parallel_classification',phenotype=name,completed_decisions=index)
        parallel=topology.TopologyStudy.parallel_decisions(worker,name,baseline,WEIGHT)
        labels,unknown=references(OUT/'inputs/references'/f'{name}.csv')
        metrics.append({'phenotype':name,'branch':'local','topology':'parallel','stage':'decision',
            'codemapper_extra':parallel['codemapper_extra'],**score(parallel['records'],labels,worker.available,unknown)})
        pd.DataFrame(metrics).to_csv(OUT/'metrics.csv',index=False)
    release_local_models()
    for index,name in enumerate(protocol['cases']):
        update('selective_review',completed=index,phenotype=name,completed_decisions=14)
        decision=json.loads((OUT/'decisions/local_parallel'/f'{name}.json').read_text())
        result=worker.review_case(name,reviewer,decision)
        labels,unknown=references(OUT/'inputs/references'/f'{name}.csv')
        metrics.append({'phenotype':name,'branch':'local','topology':'parallel','stage':'review',
            'codemapper_extra':decision['codemapper_extra'],'reviewed':result['reviewed'],
            **score(result['records'],labels,worker.available,unknown)})
        pd.DataFrame(metrics).to_csv(OUT/'metrics.csv',index=False)
        print('COMPLETE',name,'classified',len(result['records']),'reviewed',result['reviewed'],flush=True)
    release_local_models();verify_hashes(protocol['source_hashes'])
    if len(metrics)!=28:raise ValueError('Incomplete local test grid')
    atomic_json(OUT/'completion_audit.json',{'status':'complete','cases':14,'stages':2,'protocol_sha256':sha(OUT/'protocol.json'),
        'test_set_tuning':False,'manuscript_updated':False,'completed_at':historical.now()})
    atomic_json(OUT/'status.json',{'status':'complete','phase':'complete','completed_cases':14,'total_cases':14,'updated_at':historical.now()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true');parser.add_argument('--detach',action='store_true')
    args=parser.parse_args()
    if args.prepare:
        _,p=prepare();print('Prepared',len(p['cases']),'local parallel test cases; no model inference');return
    if args.detach:
        with locked(OUT/'launch.lock',blocking=False):
            with locked(OUT/'worker.lock',blocking=False):pass
            marker=OUT/'worker.json'
            if marker.exists():
                try:os.kill(json.loads(marker.read_text())['pid'],0)
                except ProcessLookupError:pass
                else:raise RuntimeError('Local test worker is already active')
            with (OUT/'run.log').open('a') as log:
                process=subprocess.Popen([sys.executable,'-u','-m','experiments.local_test_20261214.run'],cwd=ROOT,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            atomic_json(marker,{'pid':process.pid});print('Local test worker PID',process.pid)
        return
    with locked(OUT/'worker.lock',blocking=False),locked(ROOT/'results/experiments/local_model_gpu.lock',blocking=False):
        try:execute()
        except Exception as exc:
            atomic_json(OUT/'status.json',{'status':'incomplete','error_type':type(exc).__name__,'error':redact(str(exc))[:1000],'updated_at':historical.now()})
            raise


if __name__=='__main__':main()
