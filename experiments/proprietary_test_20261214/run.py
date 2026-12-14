"""Isolated, resumable proprietary test run; no selection on test outcomes."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS','2')

import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv

from experiments.final_run_20261214.prepare import ROOT,immutable_text
from experiments.final_run_20261214 import run as audited
from experiments.pipeline_design import study as study_module
from experiments.pipeline_design.study import Study,fingerprint,choose_winner
from experiments.pipeline_design.parallel_benchmark import locked,atomic_json,redact
from experiments.pipeline_topology_20261126 import run as topology
from experiments.pipeline_topology_20261126 import collect_concepts as discovery
from experiments.updated_edfs_20261125.common import references,score,key,sha

OUT=ROOT/'results/experiments/proprietary_test_20261214'
VALIDATION=ROOT/'results/experiments/consistent_figures_20261214'
REFRESH=ROOT/'results/experiments/final_run_20261214'
CM_SOURCE=ROOT/'results/experiments/pipeline_topology_20261126/codemapper/service_metadata.json'
WEIGHT=.45


def verify_hashes(mapping):
    for path,expected in mapping.items():
        if sha(ROOT/path)!=expected:raise ValueError(f'Frozen source changed: {path}')


def select_from_validation(corpus,protocol):
    """Recompute selection solely from completed, fixed validation predictions."""
    cases=protocol['cases'];models=protocol['models']
    available={key(c,v) for c,v in corpus[['code','vocabulary']].itertuples(index=False,name=None)}
    rows=[];paths=[]
    def metric(name,result,model):
        if not result.get('complete'):raise ValueError('Validation selection is not complete')
        ref=VALIDATION/'inputs/references'/f'{name}.csv'
        labels,unknown=references(ref);paths.append(ref)
        return {'phenotype':name,'name':model,**score(result['records'],labels,available,unknown)}
    for model in ['jev','openai_decisions']:
        for name in cases:
            path=VALIDATION/'proprietary/decisions'/model/f'{name}.json';paths.append(path)
            rows.append(metric(name,json.loads(path.read_text()),model))
    chosen=choose_winner(rows,cases);review_rows=[]
    for reviewer in ['gpt6_luna','gpt61_sol']:
        for name in cases:
            path=VALIDATION/'proprietary/reviews'/reviewer/chosen['name']/f'{name}.json';paths.append(path)
            result=json.loads(path.read_text())
            if result['reviewer']!=models[reviewer]:raise ValueError('Reviewer model identity mismatch')
            review_rows.append(metric(name,result,reviewer))
    reviewer=choose_winner(review_rows,cases)
    return {'decision':models[chosen['name']],'reviewer':models[reviewer['name']],
        'decision_selection':chosen,'review_selection':reviewer,'selection_data':'seven validation EDFs only',
        'decision_metrics':rows,'review_metrics':review_rows},paths


def prepare():
    protocol=json.loads((VALIDATION/'protocol.json').read_text());verify_hashes(protocol['source_hashes'])
    manifest=json.loads((REFRESH/'manifest.json').read_text());verify_hashes(manifest['source_hashes'])
    cases=manifest['test_edfs']
    if len(cases)!=14 or set(cases)&set(protocol['cases']):raise ValueError('Test/validation split mismatch')
    corpus_path=REFRESH/'embedding_comparison/corpus.parquet'
    corpus=pd.read_parquet(corpus_path)
    selected,selection_paths=select_from_validation(corpus,protocol)
    immutable_text(OUT/'selection.json',json.dumps(selected,indent=2))
    immutable_text(OUT/'model_lock.json',(VALIDATION/'model_lock.json').read_text())
    base=yaml.safe_load((VALIDATION/'inputs/base.yaml').read_text())
    base['paths'].update(edf_dir=str((OUT/'inputs/edfs').relative_to(ROOT)),
        results_dir=str(OUT.relative_to(ROOT)),aesi_datasets={})
    inputs=[]
    for name in cases:
        for kind,suffix in [('edfs','yaml'),('references','csv')]:
            source=VALIDATION/'inputs'/kind/f'{name}.{suffix}'
            target=OUT/'inputs'/kind/f'{name}.{suffix}'
            immutable_text(target,source.read_text());inputs.extend([source,target])
        base['paths']['aesi_datasets'][name]=str((OUT/'inputs/references'/f'{name}.csv').relative_to(ROOT))
    immutable_text(OUT/'inputs/base.yaml',yaml.safe_dump(base,sort_keys=False))
    cfg=yaml.safe_load((REFRESH/'study.yaml').read_text())
    cfg.update(base_pipeline_config=str((OUT/'inputs/base.yaml').relative_to(ROOT)),
        output_dir=str(OUT.relative_to(ROOT)),validation_edfs=protocol['cases'],test_edfs=cases)
    cfg['retrieval'].update(embedding_provider='openai',embedding_model='text-embedding-3-large',
        embedding_dimensions=3072,lexical_weights=[WEIGHT])
    cfg['classification']=protocol['classification'];cfg['review']=protocol['review']
    cfg['decision_models']=[selected['decision']];cfg['review_models']=[selected['reviewer']]
    immutable_text(OUT/'study.yaml',yaml.safe_dump(cfg,sort_keys=False))
    worker=Worker(cfg);worker.corpus=corpus;worker.branch='proprietary'
    worker.available={key(c,v) for c,v in corpus[['code','vocabulary']].itertuples(index=False,name=None)}
    worker.row_by_key={key(c,v):i for i,(c,v) in enumerate(corpus[['code','vocabulary']].itertuples(index=False,name=None))}
    worker.embedding_settings=yaml.safe_load((ROOT/'experiments/pipeline_design/embedding_comparison.yaml').read_text())['embedding']
    worker.vector_folders=[];vectors={};vector_sources=[]
    columns=['code','vocabulary','description']
    for vocabulary in worker.base.retrieval.vocabularies:
        folder=ROOT/'data/codes/embeddings/openai_text-embedding-3-large_3072_resumable'/vocabulary
        state=json.loads((folder/'state.json').read_text());rows=pd.read_parquet(folder/'rows.parquet')
        expected=corpus[corpus.vocabulary.eq(vocabulary)]
        if not state['complete'] or state['dimensions']!=3072 or state['model']!='text-embedding-3-large' or not rows[columns].reset_index(drop=True).equals(expected[columns].reset_index(drop=True)):
            raise ValueError('Corpus embeddings do not match validation corpus')
        matrix=np.load(folder/'vectors.npy',mmap_mode='r')
        if matrix.shape!=(len(expected),3072):raise ValueError('Vector shape mismatch')
        path=folder/'vectors.npy';stat=path.stat()
        vectors[str(path.relative_to(ROOT))]={'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns}
        vector_sources.extend([folder/'state.json',folder/'rows.parquet']);worker.vector_folders.append(folder)
    paths=[Path(__file__),Path(Study.__module__.replace('.','/')+'.py'),
        ROOT/'experiments/pipeline_topology_20261126/run.py',ROOT/'experiments/pipeline_topology_20261126/collect_concepts.py',
        ROOT/'experiments/pipeline_topology_20261126/common.py',ROOT/'experiments/final_run_20261214/run.py',
        ROOT/'experiments/pipeline_design/embedding_cache.py',ROOT/'src/llm/classify.py',ROOT/'src/llm/client.py',
        ROOT/'src/llm/decisions.py',ROOT/'src/llm/prompts.py',ROOT/'src/mapping/codemapper.py',
        VALIDATION/'protocol.json',REFRESH/'manifest.json',CM_SOURCE,corpus_path,
        OUT/'selection.json',OUT/'model_lock.json',OUT/'study.yaml',OUT/'inputs/base.yaml',*inputs,*selection_paths,*vector_sources]
    paths=[p if p.is_absolute() else ROOT/p for p in paths]
    frozen={'cases':cases,'validation_cases':protocol['cases'],'proprietary':selected,
        'lexical_weight':WEIGHT,'semantic_weight':1-WEIGHT,'classification':cfg['classification'],'review':cfg['review'],
        'topology':'Ranked adaptive prefix plus all corpus-available CodeMapper candidates; one narrower round, then common classification and selective review.',
        'test_status':'Retrospective; prior developmental/exploratory exposure. No test-set tuning.',
        'vector_files':vectors,'source_hashes':{str(p.relative_to(ROOT)):sha(p) for p in paths}}
    immutable_text(OUT/'protocol.json',json.dumps(frozen,indent=2))
    worker.protocol=frozen
    # Validate query bounds before any service call; never silently truncate.
    from experiments.pipeline_design.embedding_cache import input_batches
    for name in cases:list(input_batches([worker.edf(name).to_embedding_query()],0,worker.embedding_settings))
    return worker,manifest,frozen


class Worker(topology.TopologyStudy):
    def source_signature(self,name):
        return fingerprint({'edf':asdict(self.edf(name)),'retrieval':self.config['retrieval'],
            'protocol':sha(OUT/'protocol.json')})


def update(phase,completed=0,**details):
    atomic_json(OUT/'status.json',{'status':'running','phase':phase,'pid':os.getpid(),
        'updated_at':audited.now(),'completed_cases':completed,'total_cases':14,**details})


def verify_protocol(frozen):
    verify_hashes(frozen['source_hashes'])
    for name,expected in frozen['vector_files'].items():
        stat=(ROOT/name).stat()
        if {'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns}!=expected:raise ValueError('Frozen embedding matrix changed')


def collect(worker,manifest,frozen):
    discovery.OUT=OUT;discovery.CASES=frozen['cases']
    discovery.prepare=lambda:manifest
    discovery.corpus=lambda:(worker.corpus,worker.available)
    discovery.collect()
    current=json.loads((OUT/'codemapper/service_metadata.json').read_text())
    expected=json.loads(CM_SOURCE.read_text())
    if current['server_info']!=expected['server_info'] or current['vocabularies']!=expected['vocabularies']:
        raise ValueError('CodeMapper service metadata differs from validation; no model classification started')
    atomic_json(OUT/'codemapper/discovery_lock.json',{'service_metadata_sha256':sha(OUT/'codemapper/service_metadata.json'),
        'candidate_hashes':{name:sha(OUT/'codemapper'/f'{name}.json') for name in frozen['cases']}})


def execute():
    load_dotenv(ROOT/'.env');update('preparing')
    worker,manifest,frozen=prepare();verify_protocol(frozen)
    update('codemapper_discovery');collect(worker,manifest,frozen)
    import openai
    worker.embedding_client=openai.OpenAI(timeout=120.,max_retries=2)
    # These module adapters are confined to this new process and output folder.
    topology.OUT=OUT;audited.OUT=OUT;audited.install_audit()
    original=study_module.llm_classify
    def complete(candidates,edf,**settings):
        for attempt in range(3):
            try:return original(candidates,edf,**settings)
            except ValueError as exc:
                if 'missing/invalid decisions' not in str(exc) or attempt==2:raise
                print('[retry incomplete batch]',edf.name,attempt+2,flush=True)
    study_module.llm_classify=complete
    metrics=[];model=frozen['proprietary']['decision'];reviewer=frozen['proprietary']['reviewer']
    discovery_lock=json.loads((OUT/'codemapper/discovery_lock.json').read_text())
    for index,name in enumerate(frozen['cases']):
        verify_protocol(frozen)
        if sha(OUT/'codemapper'/f'{name}.json')!=discovery_lock['candidate_hashes'][name]:raise ValueError('Discovery candidates changed')
        def phase(value):
            update(value,index,phenotype=name)
            audited.CONTEXT.update(phenotype=name,stage=value,output=str(OUT))
        phase('ranked_classification');baseline=worker.classify(name,model,WEIGHT)
        phase('parallel_classification');parallel=worker.parallel_decisions(name,baseline,WEIGHT)
        phase('selective_review');result=worker.review_case(name,reviewer,parallel)
        labels,unknown=references(OUT/'inputs/references'/f'{name}.csv')
        for stage,value in [('decision',parallel),('review',result)]:
            metrics.append({'phenotype':name,'branch':'proprietary','topology':'parallel','stage':stage,
                'classified':len(value['records']),'codemapper_extra':parallel['codemapper_extra'],
                'reviewed':value.get('reviewed',0),**score(value['records'],labels,worker.available,unknown)})
        pd.DataFrame(metrics).to_csv(OUT/'metrics.csv',index=False)
        print('COMPLETE',name,'classified',len(result['records']),'CodeMapper extra',parallel['codemapper_extra'],flush=True)
    verify_protocol(frozen)
    if len(metrics)!=28:raise ValueError('Incomplete test grid')
    atomic_json(OUT/'completion_audit.json',{'status':'complete','cases':14,'stages':2,'protocol_sha256':sha(OUT/'protocol.json'),
        'test_set_tuning':False,'manuscript_updated':False,'completed_at':audited.now()})
    atomic_json(OUT/'status.json',{'status':'complete','phase':'complete','completed_cases':14,'total_cases':14,'updated_at':audited.now()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true');parser.add_argument('--detach',action='store_true')
    args=parser.parse_args()
    if args.prepare:
        _,_,protocol=prepare();print('Prepared',len(protocol['cases']),'frozen proprietary parallel test runs');return
    if args.detach:
        with locked(OUT/'launch.lock',blocking=False):
            with locked(OUT/'worker.lock',blocking=False):pass
            marker=OUT/'worker.json'
            if marker.exists():
                try:os.kill(json.loads(marker.read_text())['pid'],0)
                except ProcessLookupError:pass
                else:raise RuntimeError('Test worker is already active')
            with (OUT/'run.log').open('a') as log:
                process=subprocess.Popen([sys.executable,'-u','-m','experiments.proprietary_test_20261214.run'],
                    cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            atomic_json(marker,{'pid':process.pid});print('Test worker PID',process.pid)
        return
    with locked(OUT/'worker.lock',blocking=False):
        try:execute()
        except Exception as exc:
            atomic_json(OUT/'status.json',{'status':'incomplete','error_type':type(exc).__name__,
                'error':redact(str(exc))[:1000],'updated_at':audited.now()})
            raise


if __name__=='__main__':main()
