"""Check completion, isolation, provenance, and metric accounting without external calls."""
from collections import Counter
import json
from pathlib import Path
import pandas as pd
from experiments.updated_edfs_20261125.common import ROOT,OUT,sha,save_json


def main():
    manifest=json.loads((OUT/'manifest.json').read_text())
    provenance=json.loads((OUT/'rescoring/provenance.json').read_text())
    status=json.loads((OUT/'new_runs/status.json').read_text())
    metrics=pd.read_csv(OUT/'new_runs/metrics.csv')
    counts=Counter(metrics.stage)
    if status['status']!='complete' or status['completed_cases']!=13 or counts!={'initial':13,'review':13}:
        raise ValueError('New experiment is not complete for all 13 EDFs.')
    if not (metrics.available_narrow==metrics.tp+metrics.fn).all():raise ValueError('Recall denominator does not reconcile.')
    if not (metrics.fn==metrics.fn_classified+metrics.fn_unclassified).all():raise ValueError('False-negative decomposition does not reconcile.')
    hashes={**manifest['source_hashes'],**manifest['protected_hashes'],**provenance['prediction_hashes']}
    modified=[p for p,h in hashes.items() if sha(ROOT/p)!=h]
    if modified:raise ValueError(f'Protected input files changed: {modified}')
    if sha(ROOT/manifest['corpus_source'])!=manifest['corpus_sha256']:raise ValueError('Study corpus changed.')
    models=Counter();actual=Counter()
    for p in (OUT/'new_runs/api_audit').glob('*.json'):
        entry=json.loads(p.read_text());models[(entry['provider'],entry['requested_model'],entry['returned_model'])]+=1
        actual[entry['provider']]+=1
        if entry['returned_model'] and entry['requested_model']!=entry['returned_model']:
            raise ValueError('Returned model does not match requested model.')
    expected=Counter()
    for name,item in manifest['cases'].items():
        if not item['is_new']:continue
        decision=json.loads((OUT/'new_runs/decisions/jev'/f'{name}.json').read_text())
        review=json.loads((OUT/'new_runs/reviews/gpt6_luna/jev'/f'{name}.json').read_text())
        assert decision['complete'] and review['complete']
        expected['jev']+=len(decision['batch_seconds']);expected['openai']+=len(review['batch_seconds'])
        for d in [decision,review]:
            ids=[(r['code'],r['vocabulary']) for r in d['records']]
            assert len(ids)==len(set(ids))
    if expected!=actual:raise ValueError(f'Completed provider calls not fully accounted for: {expected}, {actual}')
    result={'complete_cases':13,'stage_rows':len(metrics),'rescored_outputs':len(pd.read_csv(OUT/'rescoring/paired_metrics.csv')),
            'all_input_and_protected_hashes_unchanged':True,'checked_hashes':len(hashes)+1,
            'completed_model_calls':dict(actual),'query_embedding_calls':len(list((OUT/'new_runs/queries').glob('*.json'))),
            'requested_and_returned_models':[{'provider':p,'requested':r,'returned':m,'completed_calls':n} for (p,r,m),n in models.items()],
            'all_count_identities_verified':True,'duplicate_decisions':False}
    save_json(OUT/'verification.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
