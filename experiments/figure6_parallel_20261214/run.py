"""Add cached CodeMapper candidates to the selected 45:55 proprietary pipeline.

No retrieval queries, terminology embedding or local model inference is run.
"""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv

from experiments.final_run_20261214.prepare import ROOT, immutable_text
from experiments.final_run_20261214 import run as final
from experiments.pipeline_design.study import fingerprint, save_json
from experiments.pipeline_design.parallel_benchmark import locked, redact
from experiments.pipeline_topology_20261126.run import TopologyStudy
from experiments.updated_edfs_20261125.common import references, score, key, sha
from src.llm.classify import ClassifiedCandidate, select_gpt_review_candidates

OUT=ROOT/'results/experiments/figure6_parallel_20261214'
REFRESH=ROOT/'results/experiments/final_run_20261214'
BASELINE=REFRESH/'embedding_comparison/pipelines/openai_w0.45'
TOPOLOGY=ROOT/'results/experiments/pipeline_topology_20261126'


class Worker(final.FinalStudy):
    def scores(self,name):
        path=BASELINE/'scores'/f'{name}_{self.source_signature(name)}.npz'
        if not path.exists():raise ValueError('Missing exact selected-pipeline ranking cache')
        with np.load(path) as arrays:return arrays['lexical'],arrays['embedding']


def prepare():
    snapshots=list((BASELINE/'config_snapshots').glob('*.json'))
    if len(snapshots)!=1:raise ValueError('Ambiguous source configuration')
    config=json.loads(snapshots[0].read_text());config['output_dir']=str(OUT.relative_to(ROOT))
    worker=Worker(config)
    worker.corpus=pd.read_parquet(REFRESH/'embedding_comparison/corpus.parquet')
    worker.available={key(c,v) for c,v in worker.corpus[['code','vocabulary']].itertuples(index=False,name=None)}
    worker.row_by_key={key(c,v):i for i,(c,v) in enumerate(worker.corpus[['code','vocabulary']].itertuples(index=False,name=None))}
    worker.branch='proprietary'
    manifest=json.loads((REFRESH/'manifest.json').read_text())
    old_manifest=json.loads((TOPOLOGY/'manifest.json').read_text())
    frozen=json.loads((REFRESH/'primary/frozen_pipelines.json').read_text())
    models=frozen['branches']['proprietary']
    sources={str(snapshots[0].relative_to(ROOT)):sha(snapshots[0])}
    cases=config['validation_edfs']
    for name in cases:
        item=manifest['cases'][name];old=old_manifest['cases'][name]
        if yaml.safe_load((ROOT/item['normalized_edf']).read_text())!=yaml.safe_load((ROOT/old['normalized_edf']).read_text()):
            raise ValueError('Changed EDF: cached discovery must not be reused')
        if references(ROOT/item['reference_snapshot'])!=references(ROOT/old['reference_source']):
            raise ValueError('Local comparison uses different references')
        decision=BASELINE/'decisions'/models['decision']['name']/f'{name}.json'
        review=BASELINE/'reviews'/models['reviewer']['name']/models['decision']['name']/f'{name}.json'
        d=json.loads(decision.read_text());r=json.loads(review.read_text())
        expected=fingerprint({'source':worker.source_signature(name),'competitor':models['decision'],
                              'weight':.45,'stopping':config['classification']})
        if not d['complete'] or d['signature']!=expected or not r['complete'] or r['reviewer']!=models['reviewer']:
            raise ValueError('Baseline is not the selected complete proprietary pipeline')
        expected_review=fingerprint({'decision':expected,'competitor':models['reviewer'],
            'review':{k:v for k,v in config['review'].items() if k!='qwen_thinking_budget'}})
        if r['signature']!=expected_review:raise ValueError('Baseline review settings changed')
        cm=TOPOLOGY/'codemapper'/f'{name}.json'
        for path in [decision,review,cm,ROOT/item['normalized_edf'],ROOT/item['reference_snapshot'],
                     BASELINE/'scores'/f'{name}_{worker.source_signature(name)}.npz']:
            sources[str(path.relative_to(ROOT))]=sha(path)
    sources.update({str(p.relative_to(ROOT)):sha(p) for p in [
        REFRESH/'model_lock.json',TOPOLOGY/'codemapper/service_metadata.json',
        ROOT/'experiments/pipeline_topology_20261126/run.py',Path(__file__)]})
    protocol={'cases':cases,'baseline':str(BASELINE.relative_to(ROOT)),
        'proprietary':models,'lexical_weight':.45,'semantic_weight':.55,
        'classification':config['classification'],'review':config['review'],
        'local_comparison':'Existing updated-EDF MiniLM 50:50 / JPT-4B / Qwen comparison, explicitly retained at the user\'s request.',
        'codemapper':'Cached name/synonym recognition and one narrower round; intersected with same study corpus. No post-review promotion.',
        'source_hashes':sources,'corpus_sha256':sha(REFRESH/'embedding_comparison/corpus.parquet')}
    immutable_text(OUT/'protocol.json',json.dumps(protocol,indent=2))
    return worker,manifest,models


def install_review_cache(worker,models):
    """Hold exactly identical review batches fixed across the paired arms."""
    settings=worker.config['review'];reviewer=models['reviewer']
    kwargs={'provider':reviewer['provider'],'model':reviewer['model'],'batch_size':settings['batch_size'],
            'reasoning_effort':settings['reasoning_effort'],'thinking_budget':None}
    cache=OUT/'review_cache';cache.mkdir(exist_ok=True)
    def identity(candidates,edf,options):
        return fingerprint({'candidates':[asdict(c) for c in candidates],'edf':asdict(edf),'options':options})
    for name in worker.config['validation_edfs']:
        d=json.loads((BASELINE/'decisions'/models['decision']['name']/f'{name}.json').read_text())
        p=BASELINE/'reviews'/reviewer['name']/models['decision']['name']/f'{name}.json'
        r=json.loads(p.read_text())
        selected=select_gpt_review_candidates([ClassifiedCandidate(**v) for v in d['records']],
            confidence_threshold=settings['confidence_threshold'],max_candidates=settings['max_candidates'])
        for start in range(0,len(selected),settings['batch_size']):
            candidates=selected[start:start+settings['batch_size']]
            result=r['replacements'][start:start+len(candidates)]
            if len(result)!=len(candidates):raise ValueError('Incomplete original review batch')
            path=cache/f'{identity(candidates,worker.edf(name),kwargs)}.json'
            if not path.exists():save_json(path,{'records':result,'source':str(p.relative_to(ROOT)),'source_sha256':sha(p),'offset':start})
    original=final.module.llm_classify
    def classify(candidates,edf,**options):
        path=cache/f'{identity(candidates,edf,options)}.json'
        if options==kwargs and path.exists():
            value=json.loads(path.read_text())
            with (OUT/'review_cache_reuse.jsonl').open('a') as log:
                log.write(json.dumps({'timestamp':final.now(),'phenotype':edf.name,'cache':path.name,'codes':len(candidates)})+'\n')
            return [ClassifiedCandidate(**r) for r in value['records']]
        for attempt in range(3):
            try:result=original(candidates,edf,**options);break
            except ValueError as exc:
                if 'missing/invalid decisions' not in str(exc) or attempt==2:raise
                print(f'[retry incomplete response] {edf.name}, attempt {attempt+2}',flush=True)
        if options==kwargs and not path.exists():save_json(path,{'records':[asdict(r) for r in result],'source':'fresh matched parallel review'})
        return result
    final.module.llm_classify=classify


def execute():
    load_dotenv(ROOT/'.env')
    worker,manifest,models=prepare()
    final.install_audit()
    install_review_cache(worker,models)
    metrics=[]
    for name in worker.config['validation_edfs']:
        save_json(OUT/'status.json',{'status':'running','phenotype':name,'completed_cases':len(metrics)//2,'pid':os.getpid(),'updated_at':final.now()})
        baseline=json.loads((BASELINE/'decisions'/models['decision']['name']/f'{name}.json').read_text())
        review=json.loads((BASELINE/'reviews'/models['reviewer']['name']/models['decision']['name']/f'{name}.json').read_text())
        final.CONTEXT.update(phenotype=name,stage='parallel_extra_decision',output=str(OUT))
        parallel=TopologyStudy.parallel_decisions(worker,name,baseline,.45)
        reviewed=worker.review_case(name,models['reviewer'],parallel)
        labels,unknown=references(ROOT/manifest['cases'][name]['reference_snapshot'])
        for arm,result in [('linear',review),('parallel',reviewed)]:
            metrics.append({'branch':'proprietary','topology':arm,'phenotype':name,'stage':'review',
                'classified_total':len(result['records']),'reviewed':result['reviewed'],
                **score(result['records'],labels,worker.available,unknown)})
        pd.DataFrame(metrics).to_csv(OUT/'metrics.csv',index=False)
        print(f'COMPLETE {name}: {parallel["codemapper_extra"]} additional candidates, {reviewed["reviewed"]} reviewed',flush=True)
    save_json(OUT/'status.json',{'status':'complete','completed_cases':7,'updated_at':final.now()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--detach',action='store_true')
    args=parser.parse_args()
    if args.prepare:
        worker,_,_=prepare();print('Prepared matched comparison for',len(worker.config['validation_edfs']),'EDFs');return
    if args.detach:
        with locked(OUT/'launch.lock',blocking=False):
            with locked(OUT/'worker.lock',blocking=False):pass
            marker=OUT/'worker.json'
            if marker.exists():
                try:os.kill(json.loads(marker.read_text())['pid'],0)
                except ProcessLookupError:pass
                else:raise RuntimeError('A comparison worker is already active')
            command=[sys.executable,'-u','-m','experiments.figure6_parallel_20261214.run']
            with (OUT/'run.log').open('a') as log:
                p=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            save_json(marker,{'pid':p.pid,'command':command});print('Worker PID',p.pid)
        return
    with locked(OUT/'worker.lock',blocking=False):
        try:execute()
        except Exception as exc:
            save_json(OUT/'status.json',{'status':'incomplete','error':redact(str(exc))[:1000],'updated_at':final.now()})
            raise


if __name__=='__main__':main()
