"""Fail closed on incomplete runs, changed inputs, or candidate/score mismatch."""
import json
from collections import Counter
import pandas as pd
from experiments.pipeline_topology_20261126.common import ROOT, OUT, CASES, sha, corpus, key, references, score, save_json


def main():
    manifest = json.loads((OUT/'manifest.json').read_text())
    checks = 0
    for group in ['source_hashes','protected_hashes']:
        for path, digest in manifest[group].items():
            if sha(ROOT/path) != digest: raise ValueError(f'Changed {group}: {path}')
            checks += 1
    if sha(ROOT/manifest['corpus_source']) != manifest['corpus_sha256']: raise ValueError('Changed corpus')
    preparation=OUT/'local/score_preparation/receipt.json'
    if preparation.exists():
        receipt=json.loads(preparation.read_text())
        if receipt['helper_sha256'] != sha(ROOT/'experiments/pipeline_topology_20261126/prepare_local_scores.py'):
            raise ValueError('Ranking preparation helper changed')
        for item in receipt['prepared']:
            if sha(ROOT/item['score_file']) != item['sha256']: raise ValueError('Prepared ranking scores changed')
    earlier_manifest = json.loads((ROOT/'results/experiments/updated_edfs_20261125/manifest.json').read_text())
    for path, digest in earlier_manifest['protected_hashes'].items():
        if sha(ROOT/path) != digest: raise ValueError(f'Changed original protected output: {path}')
        checks += 1
    _, available = corpus(); runs = []; metrics = pd.read_csv(OUT/'all_metrics.csv')
    for branch,cname,rname in [('local','jpt4b','qwen35_9b_8bit'),('proprietary','jev','gpt6_luna')]:
        status = json.loads((OUT/branch/'status.json').read_text())
        if status['status'] != 'complete': raise ValueError('Branch incomplete')
        protocol = json.loads((OUT/branch/'protocol.json').read_text())
        if protocol['cases'] != CASES: raise ValueError('Wrong EDF cohort')
        if protocol['runner_sha256'] != sha(ROOT/'experiments/pipeline_topology_20261126/run.py'): raise ValueError('Runner changed')
        for name in CASES:
            cm = json.loads((OUT/'codemapper'/f'{name}.json').read_text())
            cmkeys = {key(r['code'],r['vocabulary']) for r in cm['candidates'] if r['available']}
            if not cmkeys <= available: raise ValueError('CM availability mismatch')
            labels, unknown = references(ROOT/manifest['cases'][name]['reference_source'])
            linear = json.loads((OUT/branch/'decisions'/cname/f'{name}.json').read_text())
            parallel = json.loads((OUT/branch/'decisions'/f'{branch}_parallel'/f'{name}.json').read_text())
            a = {key(r['code'],r['vocabulary']):r for r in linear['records']}
            b = {key(r['code'],r['vocabulary']):r for r in parallel['records']}
            if set(b) != set(a)|cmkeys: raise ValueError('Parallel candidate union not exact')
            if any(b[k] != v for k,v in a.items()): raise ValueError('Common preliminary decisions changed')
            for topology,decision in [('linear',linear),('parallel',parallel)]:
                reviewed = json.loads((OUT/branch/'reviews'/rname/decision['competitor']['name']/f'{name}.json').read_text())
                for stage,result in [('initial',decision),('review',reviewed)]:
                    if not result['complete']: raise ValueError('Incomplete checkpoint')
                    keys = [key(r['code'],r['vocabulary']) for r in result['records']]
                    if len(set(keys)) != len(keys) or not set(keys) <= available: raise ValueError('Duplicate/unavailable predictions')
                    if set(keys) != {key(r['code'],r['vocabulary']) for r in decision['records']}: raise ValueError('Review candidates mismatch')
                    if any(r['label'] not in {'Narrow','Exclude'} or r.get('explanation','').startswith('No classification returned') for r in result['records']):
                        raise ValueError('Synthetic/missing provider decision')
                    if any('choice probabilities: {}' in r.get('explanation','') or not 0 <= r['confidence'] <= 1 for r in result['records']):
                        raise ValueError('Missing choice probabilities or invalid confidence')
                    expected = score(result['records'],labels,available,unknown)
                    row = metrics[(metrics.branch==branch)&(metrics.topology==topology)&(metrics.stage==stage)&(metrics.phenotype==name)]
                    if len(row) != 1: raise ValueError('Duplicate/missing metric rows')
                    for k,v in expected.items():
                        if abs(float(row.iloc[0][k])-v) > 1e-10: raise ValueError('Score does not reconcile')
                if reviewed['reviewed'] != len(reviewed['replacements']) or reviewed['reviewed'] > 300: raise ValueError('Review cap mismatch')
                runs.append({'branch':branch,'topology':topology,'phenotype':name,'classified':len(decision['records']),'reviewed':reviewed['reviewed']})
    audits = [json.loads(p.read_text()) for p in (OUT/'proprietary/api_audit').glob('*.json')]
    model_counts = Counter((r['provider'],r['requested_model'],r['returned_model']) for r in audits)
    if any(r['requested_model'] not in {'jev-1.14.0','gpt-6-luna'} for r in audits): raise ValueError('Unexpected proprietary model')
    if any(not r['returned_model'] for r in audits): raise ValueError('Missing returned provider model ID')
    queries = list((OUT/'proprietary/queries').glob('*.json'))
    if len(queries) != 7: raise ValueError('Expected exactly seven unique query embeddings')
    from src.llm.local import first_response
    local_response_statuses=Counter()
    for path in (OUT/'local/local_response_audit').glob('*.json'):
        response=json.loads(path.read_text());local_response_statuses[response['status']]+=1
        if response['status']=='parsed':
            parsed=first_response(response['raw_response'])
            if any(r.get('label') not in {'Narrow','Exclude'} for r in parsed['classifications']):
                raise ValueError('Invalid raw local review label was normalized into a prediction')
    cache=OUT/'local/deterministic_review_cache'
    hits=[]
    if (cache/'protocol_addendum.json').exists():
        from experiments.pipeline_design.study import fingerprint
        addon=json.loads((cache/'protocol_addendum.json').read_text())
        addenda=[json.loads(p.read_text()) for p in (cache/'protocol_addenda').glob('*.json')]
        if not addenda:addenda=[addon]
        local_protocol=json.loads((OUT/'local/protocol.json').read_text())
        if addon['implementation']['model_revision']!=local_protocol['runtime']['models'][local_protocol['reviewer']['model']]:
            raise ValueError('Reused review model revision mismatch')
        if addon['helper_sha256'] != sha(ROOT/'experiments/pipeline_topology_20261126/run_cached_local.py'):
            raise ValueError('Changed deterministic review cache helper')
        for path,digest in addon['implementation']['sources'].items():
            if sha(ROOT/path)!=digest:raise ValueError('Changed cached review implementation')
        for version in addenda:
            source=cache/'helper_sources'/(version['helper_sha256']+'.py')
            if not source.exists() or sha(source)!=version['helper_sha256']:
                raise ValueError('Review helper history does not reconcile')
        if (cache/'hits.jsonl').exists():
            hits=[json.loads(line) for line in (cache/'hits.jsonl').read_text().splitlines()]
        for hit in hits:
            path=ROOT/hit['cache_file']
            if sha(path)!=hit['cache_sha256']:raise ValueError('Reused review cache changed')
            entry=json.loads(path.read_text());identity=entry['identity']
            if fingerprint(identity)!=path.stem:raise ValueError('Invalid review cache identity')
            if not any(identity['settings']==version['settings'] and identity['implementation']==version['implementation'] for version in addenda):
                raise ValueError('Reused review settings/model/implementation mismatch')
            expected={(r['code'],r['vocabulary']) for r in identity['candidates']}
            actual={(r['code'],r['vocabulary']) for r in entry['records']}
            if actual!=expected or len(actual)!=len(entry['records']):raise ValueError('Reused review candidate mismatch')
    save_json(OUT/'verification.json', {'status':'passed','protected_and_input_hashes_checked':checks,
        'pipeline_condition_runs':len(runs),'metric_rows':len(metrics),'query_embeddings':len(queries),
        'identical_local_review_batches_reused':len(hits),'identical_local_review_codes_reused':sum(h['candidates'] for h in hits),
        'local_response_statuses':dict(local_response_statuses),
        'checks':['exact seven-EDF cohort','all decisions/reviews complete','exact parallel union','shared decisions identical',
                  'no duplicate/unavailable candidates','no missing-answer fallbacks','scores recomputed from raw decisions',
                  'source and protected files unchanged','model protocol and request audit checked'],
        'provider_calls':[{'provider':p,'requested_model':m,'returned_model':r,'calls':n} for (p,m,r),n in model_counts.items()],
        'runs':runs})
    print('PASS:',len(runs),'complete pipeline-condition runs;',checks,'source/protected hashes checked')


if __name__ == '__main__': main()
