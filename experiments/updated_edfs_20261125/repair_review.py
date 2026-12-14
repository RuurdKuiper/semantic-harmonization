"""Retry a missing provider decision; retain the original failed response checkpoint."""
from dataclasses import asdict
from datetime import datetime,timezone
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from dotenv import load_dotenv
import yaml

from experiments.updated_edfs_20261125.common import ROOT,OUT,sha,save_json
from experiments.updated_edfs_20261125.run_new import install_audit,validate_records
from src.llm.classify import ClassifiedCandidate,llm_classify
from src.data.loaders import EventDefinitionForm


def main():
    load_dotenv(ROOT/'.env')
    name='respiratory_tract_infection_acute'
    path=OUT/'new_runs/reviews/gpt6_luna/jev'/f'{name}.json'
    review=json.loads(path.read_text());initial=json.loads((OUT/'new_runs/decisions/jev'/f'{name}.json').read_text())
    originals={(r['code'],r['vocabulary']):r for r in initial['records']}
    bad=[r for r in review['replacements'] if r.get('explanation','').startswith('No classification returned')]
    if not bad:
        print('No missing review decisions to repair.');return
    if len(bad)!=1:
        raise ValueError('Recovery expects exactly one missing decision; inspect different failures manually.')
    recovery=OUT/'new_runs/technical_recovery';recovery.mkdir(exist_ok=True)
    archived=recovery/f'{name}_before_missing_decision_retry.json'
    if not archived.exists():archived.write_bytes(path.read_bytes())
    install_audit(SimpleNamespace(current_case=name))
    raw=yaml.safe_load((OUT/'inputs/edfs'/f'{name}.yaml').read_text());edf=EventDefinitionForm(name=name,**raw)
    pair=(bad[0]['code'],bad[0]['vocabulary']);original=originals[pair]
    index=next(i for i,r in enumerate(review['replacements']) if (r['code'],r['vocabulary'])==pair)
    batch_records=review['replacements'][(index//10)*10:(index//10+1)*10]
    batch=[ClassifiedCandidate(**originals[(r['code'],r['vocabulary'])]) for r in batch_records]
    attempts=[];replacement=None
    for attempt in range(3):
        started=perf_counter()
        result=llm_classify(batch,edf,provider='openai',model='gpt-6-luna',
                            batch_size=10,reasoning_effort='medium',max_retries=3,use_possible_category=False)
        elapsed=perf_counter()-started;attempts.append(elapsed)
        try:validate_records([asdict(r) for r in result],[asdict(r) for r in batch])
        except ValueError:continue
        replacement=next(asdict(r) for r in result if (r.code,r.vocabulary)==pair);break
    if replacement is None:raise ValueError('Missing review decision could not be recovered after three original-batch attempts.')
    review['replacements']=[replacement if (r['code'],r['vocabulary'])==pair else r for r in review['replacements']]
    for r in review['records']:
        if (r['code'],r['vocabulary'])==pair:
            r.update(label=replacement['label'],confidence=replacement['confidence'],explanation=replacement['explanation'],
                     decision_origin='review',prior_label=original['label'],prior_confidence=original['confidence'])
    review['labels_changed']=sum(r['label']!=originals[(r['code'],r['vocabulary'])]['label'] for r in review['records'])
    review['batch_seconds']+=attempts;review['model_seconds']=sum(review['batch_seconds'])
    review['technical_recovery']={'reason':'Provider omitted one candidate; synthetic fallback rejected.',
                                  'code':pair[0],'vocabulary':pair[1],'retry_attempts':len(attempts),
                                  'original_review_sha256':sha(archived),'retry_context':'Same EDF, model, reasoning and original 10-candidate batch. Only the previously missing decision is replaced.',
                                  'timestamp_utc':datetime.now(timezone.utc).isoformat()}
    validate_records(review['records'],initial['records'])
    save_json(path,review)
    print('Recovered missing review decision:',pair,'label',replacement['label'])

if __name__=='__main__':main()
