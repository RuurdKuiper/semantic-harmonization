"""Resume the same local protocol, reusing only identical Qwen review calls.

All candidates, EDF fields, call settings, model revision and implementation
hashes enter the cache identity. This memoizes real saved answers; it neither
changes prompts nor substitutes models. The fixed-seed reviewer was already
run for identical requests, so reusing those answers also holds shared review
contexts constant. Different batches still receive fresh model inference.
"""
from dataclasses import asdict
from datetime import datetime,timezone
import json
import sys
import hashlib
from pathlib import Path

from experiments.pipeline_topology_20261126 import run
from experiments.pipeline_topology_20261126.common import ROOT,OUT,CASES,key,sha,save_json
from experiments.pipeline_design.study import fingerprint
from src.data.loaders import load_edf
from src.llm.classify import ClassifiedCandidate,select_gpt_review_candidates
from experiments.pipeline_topology_20261126.review_identifiers import restore_read_padding


def identity(candidates, edf, settings, implementation):
    return {'candidates':[asdict(c) for c in candidates],'edf':asdict(edf),
            'settings':settings,'implementation':implementation}


def main():
    if sys.argv[1:] != ['--branch','local']: raise ValueError('This cache is only for the frozen local branch')
    protocol=json.loads((OUT/'local/protocol.json').read_text())
    reviewer=protocol['reviewer'];review=protocol['review']
    settings={'provider':reviewer['provider'],'model':reviewer['model'],'batch_size':review['batch_size'],
              'reasoning_effort':review['reasoning_effort'],'thinking_budget':review['qwen_thinking_budget']}
    implementation={'model_revision':protocol['runtime']['models'][reviewer['model']],
        'sources':{p:sha(ROOT/p) for p in ['src/llm/local.py','src/llm/classify.py','src/llm/client.py',
            'experiments/pipeline_topology_20261126/review_identifiers.py']},
        'review_seed':42}
    folder=OUT/'local/deterministic_review_cache';folder.mkdir(parents=True,exist_ok=True)
    import src.llm.local as local
    original_validate=local.validate_candidates;seen=set()
    def validate(response,user_prompt):
        parts=local.candidate_parts(user_prompt)
        if parts:
            requested=[]
            for line in parts[1]:
                code,vocabulary,_=line.removeprefix('- code: ').split(' | ',2)
                requested.append((code,vocabulary.removeprefix('vocabulary: ')))
            changes=restore_read_padding(response,requested)
            digest=hashlib.sha256(user_prompt.encode()).hexdigest()
            for change in changes:
                event={'user_prompt_sha256':digest,**change};identifier=fingerprint(event)
                if identifier not in seen:
                    seen.add(identifier)
                    with (folder/'identifier_restorations.jsonl').open('a') as handle:handle.write(json.dumps(event)+'\n')
                    print(f'[Read identifier padding] {change["returned_code"]} -> {change["requested_code"]}',flush=True)
        return original_validate(response,user_prompt)
    local.validate_candidates=validate
    def store(candidates,edf,records,origin):
        run.validate_records(records,[asdict(c) for c in candidates])
        value=identity(candidates,edf,settings,implementation);path=folder/(fingerprint(value)+'.json')
        if not path.exists():save_json(path,{'identity':value,'records':records,'origin':origin})
    # Recover completed batches from existing checkpoints, including the final
    # partial-size batch when all selected candidates were already reviewed.
    paths=sorted((OUT/'local/reviews'/reviewer['name']).rglob('*.json'),key=lambda p:p.stat().st_mtime_ns)
    for path in paths:
        name=path.stem
        if name not in CASES: raise ValueError('Unexpected cached phenotype')
        saved=json.loads(path.read_text())
        decision=json.loads((OUT/'local/decisions'/path.parent.name/path.name).read_text())
        expected=fingerprint({'decision':decision['signature'],'competitor':reviewer,'review':review})
        if saved['signature'] != expected: raise ValueError('Cannot bootstrap a different review protocol')
        selected=select_gpt_review_candidates([ClassifiedCandidate(**r) for r in decision['records']],
            confidence_threshold=review['confidence_threshold'],max_candidates=review['max_candidates'])
        replacements=saved.get('replacements',[]);size=review['batch_size']
        for start in range(0,len(replacements),size):
            candidates=selected[start:start+size];records=replacements[start:start+size]
            if len(candidates)!=len(records): raise ValueError('Incomplete review batch in checkpoint')
            store(candidates,load_edf(name,OUT/'inputs/edfs'),records,
                  {'checkpoint':str(path.relative_to(ROOT)),'checkpoint_sha256_at_bootstrap':sha(path),'start':start})
    original=run.study_module.llm_classify
    def classify(candidates,edf,*args,**kwargs):
        if args or kwargs!=settings:return original(candidates,edf,*args,**kwargs)
        value=identity(candidates,edf,settings,implementation);path=folder/(fingerprint(value)+'.json')
        if path.exists():
            saved=json.loads(path.read_text())
            if saved['identity'] != value:raise ValueError('Review cache identity mismatch')
            run.validate_records(saved['records'],[asdict(c) for c in candidates])
            event={'timestamp_utc':datetime.now(timezone.utc).isoformat(),'phenotype':edf.name,
                'cache_file':str(path.relative_to(ROOT)),'cache_sha256':sha(path),'candidates':len(candidates)}
            with (folder/'hits.jsonl').open('a') as handle:handle.write(json.dumps(event)+'\n')
            print(f'[Qwen exact-input cache] Reusing {len(candidates)} previously reviewed codes for {edf.name}',flush=True)
            return [ClassifiedCandidate(**r) for r in saved['records']]
        results=original(candidates,edf,**kwargs)
        records=[asdict(r) for r in results]
        try:run.validate_records(records,[asdict(c) for c in candidates])
        except ValueError:return results  # Let the runner retry missing answers.
        store(candidates,edf,records,{'fresh_inference':True})
        return results
    run.study_module.llm_classify=classify
    addendum={'helper_sha256':sha(__file__),'settings':settings,
        'implementation':implementation,'rule':'Reuse previously generated Qwen answers only for identical complete EDF, candidate records, call settings, implementation and model revision.',
        'scope':'Local fixed-seed review only; other model calls unchanged.',
        'identifier_formatting':'Restore omitted trailing Read-v2 padding dots only when uniquely equal to a requested five-character code; retain all clinical decisions verbatim.'}
    source_dir=folder/'helper_sources';source_dir.mkdir(exist_ok=True)
    (source_dir/(addendum['helper_sha256']+'.py')).write_text(Path(__file__).read_text())
    save_json(folder/'protocol_addenda'/(fingerprint(addendum)+'.json'),addendum)
    save_json(folder/'protocol_addendum.json',addendum)
    run.main()


if __name__=='__main__':main()
