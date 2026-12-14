"""Refresh CPRD benchmark with current branch encoders/models and parallel retrieval."""
import argparse
from dataclasses import asdict
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS','2')

import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv

from experiments.final_run_20261214.prepare import ROOT,immutable_text
from experiments.final_run_20261214 import run as historical
from experiments.consistent_figures_20261214 import run as validation
from experiments.local_test_20261214 import run as local_runtime
from experiments.pipeline_design import study as study_module
from experiments.pipeline_design.study import Study,fingerprint,normalize
from experiments.pipeline_design.parallel_benchmark import locked,atomic_json,redact
from experiments.pipeline_design.embedding_cache import build_cache,cached_queries,cosine_scores,atomic_npz
from experiments.pipeline_design.cprd_mapping import browser_aliases
from experiments.pipeline_design.published_baselines import rescore
from experiments.pipeline_topology_20261126 import run as topology
from experiments.pipeline_topology_20261126 import collect_concepts as discovery
from experiments.updated_edfs_20261125.common import sha,key as native_key
from experiments.matthewman_2026.experiment import (PHENOTYPES,load_cprd_browser,load_reference_codelists,
    scope_reference_to_corpus,build_classification_edf,score_whole_codelist,score_as_dict)
from src.llm.model_paths import release_local_models

OUT=ROOT/'results/experiments/benchmark_refresh_20261214'
VALIDATION=validation.OUT
REFRESH=ROOT/'results/experiments/final_run_20261214'
SUBSETS=['full','read']


def now():return datetime.now(timezone.utc).isoformat()


def verify_hashes(mapping):
    for path,expected in mapping.items():
        if sha(ROOT/path)!=expected:raise ValueError(f'Benchmark frozen input changed: {path}')


def browser_key(code,vocabulary):
    """Browser identifiers are case-sensitive; never use native-code uppercasing."""
    return str(code).strip(),str(vocabulary).strip()


def project_candidates(candidates,aliases,corpus):
    reverse={}
    for browser,keys in aliases.items():
        for code,vocabulary in keys:reverse.setdefault(native_key(code,vocabulary),set()).add(browser)
    provenance={}
    for candidate in candidates:
        if not candidate['available']:continue
        for browser in reverse.get(native_key(candidate['code'],candidate['vocabulary']),set()):
            provenance.setdefault(browser,[]).append({'native_code':candidate['code'],'native_vocabulary':candidate['vocabulary'],
                'concept_provenance':candidate.get('provenance',[])})
    eligible=set(corpus.code);vocabulary=corpus.vocabulary.iloc[0]
    return [{'code':code,'vocabulary':vocabulary,'available':True,'provenance':items}
        for code,items in sorted(provenance.items()) if code in eligible]


def prepare():
    vp=json.loads((VALIDATION/'protocol.json').read_text());verify_hashes(vp['source_hashes'])
    selected=json.loads((VALIDATION/'selections.json').read_text())
    cfg=yaml.safe_load((REFRESH/'study.yaml').read_text())
    full,read=load_cprd_browser(ROOT/cfg['benchmark']['browser']);corpora={'full':full,'read':read}
    paths=[Path(__file__),Path(study_module.__file__),Path(topology.__file__),Path(discovery.__file__),
        ROOT/'experiments/pipeline_design/cprd_mapping.py',ROOT/'experiments/pipeline_design/embedding_cache.py',
        ROOT/'experiments/pipeline_design/published_baselines.py',ROOT/'experiments/matthewman_2026/experiment.py',
        ROOT/'experiments/local_test_20261214/run.py',ROOT/'experiments/final_run_20261214/run.py',
        ROOT/'src/llm/classify.py',ROOT/'src/llm/local.py',ROOT/'src/llm/jpt_runtime.py',ROOT/'src/llm/client.py',
        ROOT/'src/llm/decisions.py',ROOT/'src/llm/prompts.py',ROOT/'src/data/loaders.py',
        ROOT/'src/mapping/codemapper.py',ROOT/'experiments/pipeline_design/embedding_comparison.yaml',
        ROOT/'data/codes/parquet/codes_RCD2.parquet',ROOT/'data/codes/parquet/codes_SNOMEDCT_US.parquet',
        validation.TOPOLOGY/'codemapper/service_metadata.json',
        VALIDATION/'protocol.json',VALIDATION/'selections.json',VALIDATION/'model_lock.json',
        ROOT/cfg['benchmark']['browser']]
    paths.extend((ROOT/cfg['benchmark']['references']/'codelists').glob('*.csv'))
    native_path=REFRESH/'embedding_comparison/corpus.parquet';paths.append(native_path)
    native=pd.read_parquet(native_path)
    edfs={name:build_classification_edf(name,preferred,cfg['benchmark']['policy']) for name,(preferred,_) in PHENOTYPES.items()}
    for name,edf in edfs.items():
        path=OUT/'native_discovery/inputs/edfs'/f'{name}.yaml'
        fields=asdict(edf);fields.pop('name') # load_edf supplies the name argument.
        immutable_text(path,yaml.safe_dump(fields,sort_keys=False));paths.append(path)
    # Validate legacy MiniLM score signatures before reusing only retrieval arrays.
    for subset,corpus in corpora.items():
        path=OUT/'inputs'/f'{subset}.parquet';path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():assert pd.read_parquet(path).equals(corpus)
        else:corpus.to_parquet(path,index=False)
        paths.append(path)
        configs=list((REFRESH/'primary/benchmark'/subset/'config_snapshots').glob('*.json'))
        if len(configs)!=1:raise ValueError('Ambiguous original CPRD score configuration')
        old_cfg=json.loads(configs[0].read_text());old=historical.FinalStudy(old_cfg)
        old.external_edfs=edfs;old.external_source={'browser':sha(ROOT/cfg['benchmark']['browser']),'subset':subset}
        old.corpus=corpus;paths.extend(configs)
        for name in PHENOTYPES:
            source=old.output/'scores'/f'{name}_{old.source_signature(name)}.npz'
            if not source.exists():raise ValueError('Missing exact fixed-policy CPRD MiniLM score cache')
            dest=OUT/'scores/local'/subset/f'{name}.npz';dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists() and sha(dest)!=sha(source):raise ValueError('Copied local scores changed')
            if not dest.exists():shutil.copyfile(source,dest)
            with np.load(dest) as a:
                for field in ['lexical','embedding']:
                    if a[field].shape!=(len(corpus),) or not np.isfinite(a[field]).all():raise ValueError('Invalid local score cache')
            paths.extend([source,dest])
    immutable_text(OUT/'model_lock.json',(VALIDATION/'model_lock.json').read_text());paths.append(OUT/'model_lock.json')
    immutable_text(OUT/'settings.yaml',yaml.safe_dump(cfg,sort_keys=False));paths.append(OUT/'settings.yaml')
    protocol={'cases':list(PHENOTYPES),'subsets':SUBSETS,'selected':selected,'models':vp['models'],
        'classification':vp['classification'],'review':vp['review'],'policy':cfg['benchmark']['policy'],
        'retrieval_queries':'Phenotype preferred name only, preserving the original benchmark spelling.',
        'topology':'Parallel name-based CodeMapper recognition plus one narrower round, projected via explicit browser aliases; all candidates classified then selectively reviewed.',
        'browser_identity':'Original browser identifiers and case are preserved; aliases use explicit Read/SNOMED columns and native corpus membership.',
        'selection_data':'Internal validation only; no benchmark tuning. Strongest published comparator chosen by overall mean F1, not per phenotype.',
        'source_hashes':{str(p.relative_to(ROOT)):sha(p) for p in paths}}
    immutable_text(OUT/'protocol.json',json.dumps(protocol,indent=2))
    return cfg,protocol,corpora,edfs,native


def update(branch,phase,**details):
    atomic_json(OUT/f'status.{branch}.json',{'status':'running','phase':phase,'pid':os.getpid(),'updated_at':now(),**details})


def collect_candidates(cfg,protocol,corpora,native):
    with locked(OUT/'discovery.lock'):
        ready=OUT/'discovery_receipt.json'
        if ready.exists():verify_hashes(json.loads(ready.read_text())['hashes']);return
        discovery.OUT=OUT/'native_discovery';discovery.CASES=list(PHENOTYPES)
        discovery.prepare=lambda:{}
        available={native_key(c,v) for c,v in native[['code','vocabulary']].itertuples(index=False,name=None)}
        discovery.corpus=lambda:(native,available)
        discovery.collect()
        expected=json.loads((validation.TOPOLOGY/'codemapper/service_metadata.json').read_text())
        found=json.loads((discovery.OUT/'codemapper/service_metadata.json').read_text())
        if found['server_info']!=expected['server_info'] or found['vocabularies']!=expected['vocabularies']:
            raise ValueError('CodeMapper service changed from validation')
        browser=pd.read_csv(ROOT/cfg['benchmark']['browser'],sep='\t',dtype=str,keep_default_na=False)
        native_aliases=pd.concat([pd.read_parquet(ROOT/'data/codes/parquet'/f'codes_{v}.parquet') for v in ['RCD2','SNOMEDCT_US']],ignore_index=True)
        paths=[discovery.OUT/'codemapper/service_metadata.json']
        for subset,corpus in corpora.items():
            aliases,_,coverage=browser_aliases(browser,corpus,native_aliases)
            atomic_json(OUT/'discovery'/subset/'identifier_coverage.json',coverage)
            for name in PHENOTYPES:
                raw=discovery.OUT/'codemapper'/f'{name}.json';record=json.loads(raw.read_text())
                dest=OUT/'discovery'/subset/'codemapper'/f'{name}.json'
                atomic_json(dest,{'candidates':project_candidates(record['candidates'],aliases,corpus),
                    'projection':'Explicit browser Read/SNOMED aliases; no post-review promotion','native_source_sha256':sha(raw)})
                paths.extend([raw,dest])
        atomic_json(ready,{'hashes':{str(p.relative_to(ROOT)):sha(p) for p in paths}})


def remote_scores(corpora,edfs):
    import openai
    client=openai.OpenAI(timeout=120.,max_retries=2)
    settings=yaml.safe_load((ROOT/'experiments/pipeline_design/embedding_comparison.yaml').read_text())['embedding']
    folder=OUT/'embedding_cache/full'
    build_cache(corpora['full'],folder,settings,client)
    queries=cached_queries({n:e.preferred_name for n,e in edfs.items()},OUT/'embedding_cache/queries',settings,client)
    raw=cosine_scores([folder],queries)
    positions={code:i for i,code in enumerate(corpora['full'].code)}
    paths=[]
    for subset,corpus in corpora.items():
        indexes=[positions[c] for c in corpus.code]
        for i,name in enumerate(PHENOTYPES):
            path=OUT/'scores/proprietary'/subset/f'{name}.npz'
            if not path.exists():
                with np.load(OUT/'scores/local'/subset/f'{name}.npz') as arrays:lexical=arrays['lexical']
                atomic_npz(path,lexical=lexical,embedding=normalize(raw[indexes,i]))
            paths.append(path)
    atomic_json(OUT/'scores/proprietary/receipt.json',{'hashes':{str(p.relative_to(ROOT)):sha(p) for p in paths},
        'embedding_state_sha256':sha(folder/'state.json'),'model':settings['model'],'dimensions':settings['dimensions']})


class Worker(Study):
    def source_signature(self,name):
        return fingerprint({'protocol':sha(OUT/'protocol.json'),'subset':self.subset,'branch':self.branch,'edf':asdict(self.edf(name))})
    def scores(self,name):
        with np.load(OUT/'scores'/self.branch/self.subset/f'{name}.npz') as a:return a['lexical'],a['embedding']


def workers_for(branch,cfg,protocol,corpora,edfs):
    workers={}
    for subset,corpus in corpora.items():
        config=json.loads(json.dumps(cfg));config.update(output_dir=str((OUT/branch/subset).relative_to(ROOT)),validation_edfs=[],test_edfs=list(PHENOTYPES),
            classification=protocol['classification'],review=protocol['review'])
        config['retrieval'].update(embedding_provider='local' if branch=='local' else 'openai',
            embedding_model=historical.MINILM if branch=='local' else 'text-embedding-3-large',
            embedding_dimensions=None if branch=='local' else 3072,lexical_weights=[protocol['selected']['weights'][branch]])
        worker=Worker(config);worker.branch=branch;worker.subset=subset;worker.corpus=corpus
        worker.external_edfs=edfs;worker.row_by_key={browser_key(c,v):i for i,(c,v) in enumerate(corpus[['code','vocabulary']].itertuples(index=False,name=None))}
        workers[subset]=worker
    return workers


def execute(branch):
    load_dotenv(ROOT/'.env');update(branch,'preparing')
    cfg,protocol,corpora,edfs,native=prepare();verify_hashes(protocol['source_hashes'])
    # Only the proprietary worker contacts discovery and embedding services.
    if branch=='proprietary':
        update(branch,'codemapper_discovery');collect_candidates(cfg,protocol,corpora,native)
        update(branch,'corpus_embeddings');remote_scores(corpora,edfs)
        rescore(ROOT,OUT,cfg)
    else:
        update(branch,'waiting_for_local_test_and_discovery')
        while True:
            state=json.loads((ROOT/'results/experiments/local_test_20261214/status.json').read_text())
            if state['status']=='incomplete':raise ValueError('Local test run stopped; resume it before the benchmark')
            if state['status']=='complete' and (OUT/'discovery_receipt.json').exists():break
            remote=OUT/'status.proprietary.json'
            if remote.exists() and json.loads(remote.read_text())['status']=='incomplete':raise ValueError('Proprietary benchmark preparation stopped')
            time.sleep(20)
    verify_hashes(json.loads((OUT/'discovery_receipt.json').read_text())['hashes'])
    workers=workers_for(branch,cfg,protocol,corpora,edfs)
    runtime_output=OUT/branch
    immutable_text(runtime_output/'model_lock.json',(OUT/'model_lock.json').read_text())
    if branch=='proprietary':
        historical.OUT=runtime_output;historical.install_audit()
    else:
        local_runtime.OUT=runtime_output;local_runtime.install_runtime()
    # Only this process's candidate-union helper switches to exact browser keys.
    topology.key=browser_key
    model=protocol['models'][protocol['selected']['decisions'][branch]['name']]
    reviewer=protocol['models'][protocol['selected']['reviewers'][branch]['name']]
    weight=protocol['selected']['weights'][branch]
    def context(phase,subset,name):
        update(branch,phase,subset=subset,phenotype=name)
        historical.CONTEXT.update(phenotype=name,stage=f'{branch}/{subset}/{phase}',output=str(runtime_output))
        local_runtime.CURRENT.update(phase=phase,phenotype=name)
    def run_models():
        for subset,worker in workers.items():
            topology.OUT=OUT/'discovery'/subset
            for name in PHENOTYPES:
                context('ranked_classification',subset,name);baseline=worker.classify(name,model,weight)
                context('parallel_classification',subset,name);topology.TopologyStudy.parallel_decisions(worker,name,baseline,weight)
        release_local_models()
        rows=[];refs=load_reference_codelists(ROOT/cfg['benchmark']['references'])
        for subset,worker in workers.items():
            for name in PHENOTYPES:
                context('selective_review',subset,name)
                decision=json.loads((worker.output/'decisions'/f'{branch}_parallel'/f'{name}.json').read_text())
                result=worker.review_case(name,reviewer,decision)
                reference=scope_reference_to_corpus(refs[name],worker.corpus)
                predicted=[r['code'] for r in result['records'] if r['label']=='Narrow']
                metrics=score_as_dict(score_whole_codelist(reference,worker.corpus.code,predicted,[r['code'] for r in decision['records']]))
                recall=metrics['final_required_recall'];precision=metrics['final_acceptable_precision']
                rows.append({'branch':branch,'subset':subset,'phenotype':name,'recall':recall,'precision':precision,
                    'f1':2*recall*precision/(recall+precision) if recall+precision else 0.,**metrics})
                pd.DataFrame(rows).to_csv(OUT/f'metrics.{branch}.csv',index=False)
        release_local_models()
        if len(rows)!=14:raise ValueError('Incomplete benchmark branch')
    if branch=='local':
        with locked(ROOT/'results/experiments/local_model_gpu.lock'):run_models()
    else:run_models()
    verify_hashes(protocol['source_hashes'])
    atomic_json(OUT/f'status.{branch}.json',{'status':'complete','phase':'complete','completed_cases':14,'updated_at':now()})


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--branch',choices=['proprietary','local'])
    parser.add_argument('--prepare',action='store_true');parser.add_argument('--detach',action='store_true');args=parser.parse_args()
    if args.prepare:
        _,p,*_=prepare();print('Prepared',len(p['cases'])*len(p['subsets']),'cases per branch');return
    if not args.branch:parser.error('--branch is required')
    branch=args.branch
    if args.detach:
        with locked(OUT/f'launch.{branch}.lock',blocking=False):
            with locked(OUT/f'worker.{branch}.lock',blocking=False):pass
            marker=OUT/f'worker.{branch}.json'
            if marker.exists():
                try:os.kill(json.loads(marker.read_text())['pid'],0)
                except ProcessLookupError:pass
                else:raise RuntimeError('Benchmark branch worker already active')
            with (OUT/f'run.{branch}.log').open('a') as log:
                command=[sys.executable,'-u','-m','experiments.benchmark_refresh_20261214.run','--branch',branch]
                p=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            atomic_json(marker,{'pid':p.pid});print('Benchmark',branch,'PID',p.pid)
        return
    with locked(OUT/f'worker.{branch}.lock',blocking=False):
        try:execute(branch)
        except Exception as exc:
            atomic_json(OUT/f'status.{branch}.json',{'status':'incomplete','error_type':type(exc).__name__,'error':redact(str(exc))[:1000],'updated_at':now()})
            raise


if __name__=='__main__':main()
