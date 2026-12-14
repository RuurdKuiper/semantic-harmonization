"""Proprietary follow-up: the same parallel pipeline with three CM rounds."""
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

from experiments.pipeline_topology_20261126.common import ROOT,OUT as ORIGINAL,CASES,corpus,key,sha,save_json,references,score
from experiments.pipeline_topology_20261126.collect_concepts import BASE,DiscoveryClient,eligible
from experiments.pipeline_topology_20261126.run import TopologyStudy,install_audit,install_strict_classification,validate_records
import experiments.pipeline_design.study as study_module
from experiments.pipeline_design.study import fingerprint
from src.utils.config import CodeMapperConfig
from src.retrieval.hybrid import HybridCandidate
from src.llm.classify import ClassifiedCandidate,select_gpt_review_candidates
from src.data.loaders import load_edf

OUT=ORIGINAL/'proprietary_three_rounds'


def now():return datetime.now(timezone.utc).isoformat()


def freeze_ranking_scores(manifest):
    cfg=yaml.safe_load((ORIGINAL/'inputs/proprietary_study.yaml').read_text())
    worker=SimpleNamespace(corpus_hash=manifest['corpus_sha256'],config=cfg,
        edf=lambda name:load_edf(name,ORIGINAL/'inputs/edfs'))
    hashes={}
    for name in CASES:
        signature=TopologyStudy.source_signature(worker,name)
        path=ORIGINAL/'proprietary/scores'/f'{name}_{signature}.npz'
        hashes[str(path.relative_to(ROOT))]=sha(path)
    path=OUT/'ranking_score_hashes.json'
    if path.exists() and json.loads(path.read_text())!=hashes:
        raise ValueError('Frozen ranking scores changed')
    save_json(path,hashes)


def freeze():
    if json.loads((ORIGINAL/'verification.json').read_text())['status']!='passed':
        raise ValueError('Complete and verify the original comparison first')
    manifest=json.loads((ORIGINAL/'manifest.json').read_text())
    protected=[ORIGINAL/p for p in ['manifest.json','verification.json','all_metrics.csv','summary.csv','report.md']]
    protected+=list((ORIGINAL/'proprietary/decisions').rglob('*.json'))
    protected+=list((ORIGINAL/'proprietary/reviews').rglob('*.json'))
    hashes={str(p.relative_to(ROOT)):sha(p) for p in protected}
    value={'original_outputs':hashes,'inputs':manifest['source_hashes'],
           'protected_files':manifest['protected_hashes'],'corpus_sha256':manifest['corpus_sha256'],
           'cases':CASES,'runner_sha256':sha(__file__),
           'protocol':'Same proprietary ranking/decision/review settings and ranked prefixes; accumulate initial concepts and three narrower-concept expansion rounds; expand only new CUIs each round; no Jev concept-selection loop.'}
    path=OUT/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=value:raise ValueError('Changed follow-up inputs')
    freeze_ranking_scores(manifest)
    save_json(path,value)
    return manifest


def next_frontier(concepts,seen):
    return sorted({c['cui'] for c in concepts}-seen)


def collect():
    manifest=freeze();frame,available=corpus()
    original_meta=json.loads((ORIGINAL/'codemapper/service_metadata.json').read_text())
    original_info=original_meta['server_info']
    client=DiscoveryClient(CodeMapperConfig(base_url=BASE,cache_dir=str(OUT/'codemapper/cache'),timeout_seconds=120))
    summaries=[]
    try:
        info=client.cached('/code-mapper/server-info',method='GET')
        for field in ['umlsVersion','defaultIgnoreSemanticTypes','defaultIgnoreTermTypes']:
            if info[field]!=original_info[field]:raise ValueError('CodeMapper release/defaults changed')
        client._login();vocs=client.cached('/code-mapper/coding-systems',method='GET')
        versions=lambda rows:{v['abbreviation']:v['version'] for v in rows}
        if versions(vocs)!=versions(original_meta['vocabularies']):raise ValueError('CodeMapper vocabulary versions changed')
        save_json(OUT/'codemapper/service_metadata.json',{'base_url':BASE,'server_info':info,'vocabularies':vocs})
        targets=list(frame.vocabulary.drop_duplicates())
        for name in CASES:
            dest=OUT/'codemapper'/f'{name}.json'
            if dest.exists():summaries.append(json.loads(dest.read_text())['summary']);continue
            original=json.loads((ORIGINAL/'codemapper'/f'{name}.json').read_text())
            seeds=set(original['retained_seed_cuis'])
            children=eligible(original['expanded_concepts'],info['defaultIgnoreSemanticTypes'])
            seen=seeds|{c['cui'] for c in children}
            frontier=next_frontier(children,seeds)
            # Preserve every original candidate and its exact release-intersected key.
            provenance={key(r['code'],r['vocabulary']):{(0 if p['origin']=='text_concept' else 1,p['cui']) for p in r['provenance']}
                        for r in original['candidates']}
            rounds=[]
            for depth in [2,3]:
                response=client.cached('/code-mapper/narrower-concepts',{
                    'cuis':frontier,'codingSystems':targets,'ignoreTermTypes':info['defaultIgnoreTermTypes']}) if frontier else []
                retained=eligible(response,info['defaultIgnoreSemanticTypes'])
                new=next_frontier(retained,seen)
                for concept in retained:
                    for source in concept['sourceConcepts']:
                        if source['codingSystem'] in targets:
                            provenance.setdefault(key(source['id'],source['codingSystem']),set()).add((depth,concept['cui']))
                rounds.append({'depth':depth,'frontier_cuis':frontier,'response':response,'new_cuis':new,
                    'retained_concepts':len(retained),'cumulative_available_codes':sum(k in available for k in provenance)})
                seen.update(c['cui'] for c in retained);frontier=new
            candidates=[{'code':c,'vocabulary':v,'available':(c,v) in available,
                'first_round':min(d for d,_ in origins),'provenance':[{'round':d,'cui':u} for d,u in sorted(origins)]}
                for (c,v),origins in sorted(provenance.items())]
            summary={'phenotype':name,'one_round_available':original['summary']['available_codes'],
                'three_round_available':sum(c['available'] for c in candidates),
                'added_available':sum(c['available'] and c['first_round']>=2 for c in candidates),
                'unique_codes':len(candidates),'unavailable_codes':sum(not c['available'] for c in candidates),
                'new_cuis_round_2':len(rounds[0]['new_cuis']),'new_cuis_round_3':len(rounds[1]['new_cuis'])}
            save_json(dest,{'original_one_round_sha256':sha(ORIGINAL/'codemapper'/f'{name}.json'),
                'rounds':rounds,'candidates':candidates,'summary':summary})
            summaries.append(summary);print('EXPANSION',json.dumps(summary),flush=True)
        save_json(OUT/'codemapper/summary.json',summaries)
    finally:
        client.close();save_json(OUT/'codemapper/calls.json',client.calls)


class ExpandedStudy(TopologyStudy):
    def scores(self,name):
        path=ORIGINAL/'proprietary/scores'/f'{name}_{self.source_signature(name)}.npz'
        if not path.exists():raise ValueError('Missing frozen ranking scores; do not re-embed')
        with np.load(path) as arrays:return arrays['lexical'],arrays['embedding']


def build():
    cfg=yaml.safe_load((ORIGINAL/'inputs/proprietary_study.yaml').read_text())
    cfg['output_dir']=str(OUT.relative_to(ROOT))
    worker=ExpandedStudy(cfg);worker.branch='proprietary'
    worker.corpus,worker.available=corpus()
    worker.corpus_hash=json.loads((ORIGINAL/'manifest.json').read_text())['corpus_sha256']
    worker.row_by_key={key(c,v):i for i,(c,v) in enumerate(worker.corpus[['code','vocabulary']].itertuples(index=False,name=None))}
    worker.current_case=None;worker.current_stage=None
    install_audit(worker);install_strict_classification()
    return worker


def decide(worker,name):
    prior=json.loads((ORIGINAL/'proprietary/decisions/proprietary_parallel'/f'{name}.json').read_text())
    cm=json.loads((OUT/'codemapper'/f'{name}.json').read_text())
    cmkeys={key(c['code'],c['vocabulary']) for c in cm['candidates'] if c['available']}
    previous_keys={key(r['code'],r['vocabulary']) for r in prior['records']}
    order,scores,lexical,embedding=worker.ordered_candidates(name,.35)
    ranks=np.empty(len(order),dtype=int);ranks[order]=np.arange(1,len(order)+1)
    indexes=sorted((worker.row_by_key[k] for k in cmkeys-previous_keys),key=lambda i:ranks[i])
    candidates=[HybridCandidate(rank=int(ranks[i]),code=worker.corpus.iloc[i].code,vocabulary=worker.corpus.iloc[i].vocabulary,
        description=worker.corpus.iloc[i].description,score=float(scores[i]),lexical_score=float(lexical[i]),embedding_score=float(embedding[i])) for i in indexes]
    signature=fingerprint({'one_round':prior['signature'],'three_round_cm':sha(OUT/'codemapper'/f'{name}.json'),
        'runner_sha256':sha(__file__),'classification':worker.config['classification']})
    path=OUT/'decisions/proprietary_three_rounds'/f'{name}.json'
    saved=json.loads(path.read_text()) if path.exists() else {}
    if saved and saved['signature']!=signature:raise ValueError('Changed expanded decision inputs')
    if saved.get('complete'):return saved
    records=saved.get('extra_records',[]);timings=saved.get('extra_batch_seconds',[]);size=worker.config['classification']['batch_size']
    for start in range(len(records),len(candidates),size):
        batch=candidates[start:start+size];worker._request();began=perf_counter()
        print(f'CLASSIFY {name}: {start+1}--{start+len(batch)} of {len(candidates)} new codes',flush=True)
        results=study_module.llm_classify(batch,worker.edf(name),provider='jev',model='jev-1.14.0',batch_size=size,max_retries=3,use_possible_category=False)
        records.extend(asdict(r) for r in results);timings.append(perf_counter()-began)
        save_json(path,{'signature':signature,'extra_records':records,'extra_batch_seconds':timings,'complete':False})
    merged=deepcopy(prior['records'])+records
    if {key(r['code'],r['vocabulary']) for r in merged} != previous_keys|cmkeys:raise ValueError('Expanded candidate union mismatch')
    result={**prior,'signature':signature,'records':merged,'extra_records':records,'extra_batch_seconds':timings,
        'complete':True,'competitor':{**prior['competitor'],'name':'proprietary_three_rounds'},
        'extra_depth_2_3_candidates':len(candidates),'model_seconds':prior['model_seconds']+sum(timings)}
    save_json(path,result);return result


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--collect-only',action='store_true');args=parser.parse_args()
    load_dotenv(ROOT/'.env');OUT.mkdir(parents=True,exist_ok=True)
    collect()
    if args.collect_only:return
    worker=build();manifest=json.loads((ORIGINAL/'manifest.json').read_text())
    reviewer=json.loads((ORIGINAL/'proprietary/protocol.json').read_text())['reviewer']
    save_json(OUT/'protocol.json',{'cases':CASES,'expansion_rounds':3,'additional_rounds':2,
        'classifier':{'provider':'jev','model':'jev-1.14.0'},'reviewer':reviewer,
        'classification':worker.config['classification'],'review':worker.config['review'],
        'ranking':'Reuse frozen OpenAI/BM25 35:65 scores and ranked prefixes; no new embeddings',
        'reuse':'Reuse original one-round preliminary answers for shared codes; fresh Jev decisions for new codes only.',
        'runner_sha256':sha(__file__)})
    metrics=[]
    try:
        for name in CASES:
            worker.current_case=name;worker.current_stage='depth_2_3_classification'
            save_json(OUT/'status.json',{'status':'running','phenotype':name,'phase':worker.current_stage,'updated_utc':now()})
            decision=decide(worker,name)
            worker.current_stage='review';reviewed=worker.review_case(name,reviewer,decision)
            labels,unknown=references(ROOT/manifest['cases'][name]['reference_source'])
            for stage,result in [('initial',decision),('review',reviewed)]:
                validate_records(result['records'],decision['records'])
                metrics.append({'phenotype':name,'stage':stage,'topology':'parallel_three_rounds',
                    'reviewed':result.get('reviewed',0),'labels_changed':result.get('labels_changed',0),
                    'classified_total':len(result['records']),**score(result['records'],labels,worker.available,unknown)})
                folder=OUT/'exports';folder.mkdir(exist_ok=True)
                pd.DataFrame(result['records']).to_csv(folder/f'{name}_{stage}.csv',index=False)
            pd.DataFrame(metrics).to_csv(OUT/'metrics.csv',index=False)
        save_json(OUT/'status.json',{'status':'complete','metric_rows':len(metrics),'updated_utc':now()})
    except Exception as exc:
        save_json(OUT/'status.json',{'status':'incomplete','phenotype':worker.current_case,'phase':worker.current_stage,
            'error_type':type(exc).__name__,'updated_utc':now()});raise


if __name__=='__main__':main()
