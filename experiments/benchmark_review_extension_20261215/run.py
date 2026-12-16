"""Resumable proprietary .70-threshold review extension for both CPRD scopes."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys
import time
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from experiments.final_run_20261214.prepare import ROOT,immutable_text
from experiments.pipeline_design.parallel_benchmark import atomic_json,locked,redact
from experiments.updated_edfs_20261125.common import sha
from experiments.updated_edfs_20261125.run_new import validate_records
from experiments.review_extension_20261215.run import identifier,verify,now
from experiments.pipeline_design import study as study_module
from experiments.matthewman_2026.experiment import PHENOTYPES,load_reference_codelists,scope_reference_to_corpus,score_whole_codelist,score_as_dict
from src.data.loaders import load_edf
from src.llm.classify import ClassifiedCandidate,select_gpt_review_candidates

BASE=ROOT/'results/experiments/benchmark_refresh_20261214'
OUT=ROOT/'results/experiments/benchmark_review_extension_20261215'
THRESHOLD=.70
CAP=300
BATCH=10
MODEL='gpt-6.1-sol'


def prepare():
 OUT.mkdir(parents=True,exist_ok=True)
 if (OUT/'protocol.json').exists():
  p=json.loads((OUT/'protocol.json').read_text());verify(p['source_hashes']);return p
 source_protocol=json.loads((BASE/'protocol.json').read_text());verify(source_protocol['source_hashes'])
 paths=[Path(__file__),ROOT/'experiments/review_extension_20261215/run.py',ROOT/'experiments/final_run_20261214/run.py',
  ROOT/'src/llm/classify.py',ROOT/'src/llm/client.py',ROOT/'src/llm/prompts.py',ROOT/'src/data/loaders.py',
  ROOT/'experiments/matthewman_2026/experiment.py',BASE/'protocol.json',BASE/'model_lock.json',BASE/'metrics.proprietary.csv',
  BASE/'inputs/full.parquet',BASE/'inputs/read.parquet']
 refdir=ROOT/'experiments/matthewman_2026/data/llmcodelists_public';paths.extend((refdir/'codelists').glob('*.csv'))
 cases=[];total=0
 for scope in ['full','read']:
  for name in PHENOTYPES:
   folder=BASE/'proprietary'/scope
   decision=folder/'decisions/proprietary_parallel'/f'{name}.json'
   reviewed=folder/'reviews/gpt61_sol/proprietary_parallel'/f'{name}.json'
   edf=BASE/'native_discovery/inputs/edfs'/f'{name}.yaml';paths.extend([decision,reviewed,edf])
   source=json.loads(decision.read_text());oldreview=json.loads(reviewed.read_text());assert source['complete'] and oldreview['complete']
   candidates=[ClassifiedCandidate(**x) for x in source['records']]
   selected=lambda t:select_gpt_review_candidates(candidates,confidence_threshold=t,max_candidates=CAP)
   old,new=selected(.3),selected(THRESHOLD);oldkeys={identifier(asdict(c)) for c in old}
   assert oldkeys<={identifier(asdict(c)) for c in new}
   assert oldkeys=={identifier(r) for r in oldreview['replacements']} and len(old)==oldreview['reviewed']
   added=[asdict(c) for c in new if identifier(asdict(c)) not in oldkeys];total+=len(added)
   snapshot=OUT/'inputs/edfs'/f'{name}.yaml';immutable_text(snapshot,edf.read_text());paths.append(snapshot)
   cases.append({'phenotype':name,'subset':scope,'baseline_review_source':str(reviewed.relative_to(ROOT)),
       'decision_source':str(decision.relative_to(ROOT)),'baseline_reviewed':len(old),'threshold_07_reviewed':len(new),
       'additional_count':len(added),'additional_candidates':added})
 assert len(cases)==14 and total==643
 immutable_text(OUT/'model_lock.json',(BASE/'model_lock.json').read_text());paths.append(OUT/'model_lock.json')
 protocol={'created_at':now(),'baseline_threshold':.3,'new_threshold':THRESHOLD,'review_cap':CAP,'batch_size':BATCH,
  'model':MODEL,'reasoning_effort':'medium','cases':cases,'additional_count':total,
  'reference_dir':str(refdir.relative_to(ROOT)),
  'design':'Retain all existing proprietary final review answers. Reclassify only newly selected candidates in independent batches of at most ten, using the frozen generic benchmark EDF and pinned reviewer. No retrieval, classification, local branch or Matthewman archived-submission reruns.',
  'source_hashes':{str(p.relative_to(ROOT)):sha(p) for p in set(paths)}}
 immutable_text(OUT/'protocol.json',json.dumps(protocol,indent=2))
 (OUT/'README.md').write_text('''# Proprietary CPRD benchmark review extension

Threshold .70, cap 300; 7 phenotypes x full/Read-only corpora = 14 cases.
643 additional GPT-6.1 Sol reviews (405 full; 238 Read-only). All old final answers retained.
Recall uses required references; precision accepts required or optional codes.
Browser identifier case is preserved. No changes to original results, references or manuscript.

Start/resume: `.venv-study/bin/python -m experiments.benchmark_review_extension_20261215.run --launch`

Pause after saving the in-flight batch: `.venv-study/bin/python -m experiments.benchmark_review_extension_20261215.run --pause`

Run from the repository root. Detached worker checkpoints each batch and caches exact requests.
A chat cancellation does not stop the detached worker. Abrupt shutdown may repeat an unfinished
request; completed batches remain reusable. Reissue --launch to resume.
''')
 return protocol


def progress(status,**details):
 atomic_json(OUT/'status.json',{'status':status,'pid':os.getpid(),'updated_at':now(),**details})


def metrics(reference,corpus,records,classified):
 predicted=[r['code'] for r in records if r['label']=='Narrow']
 result=score_as_dict(score_whole_codelist(reference,corpus.code,predicted,classified))
 r=result['final_required_recall'];p=result['final_acceptable_precision']
 return {'recall':r,'precision':p,'f1':2*r*p/(r+p) if r+p else 0.,**result}


def execute():
 load_dotenv(ROOT/'.env');protocol=prepare();pause=OUT/'pause_requested.json';pause.unlink(missing_ok=True)
 from experiments.final_run_20261214 import run as historical
 historical.OUT=OUT;historical.CONTEXT.update(stage='benchmark_review_threshold_07',output=str(OUT));historical.install_audit()
 refs=load_reference_codelists(ROOT/protocol['reference_dir'])
 corpora={s:pd.read_parquet(BASE/'inputs'/f'{s}.parquet') for s in ['full','read']}
 saved=pd.read_csv(BASE/'metrics.proprietary.csv');rows=[];done=0;started=time.monotonic()
 for case in protocol['cases']:
  name=case['phenotype'];scope=case['subset'];wanted=case['additional_candidates']
  path=OUT/'checkpoints'/scope/f'{name}.json'
  check=json.loads(path.read_text()) if path.exists() else {'protocol_sha256':sha(OUT/'protocol.json'),'records':[],'batch_seconds':[]}
  assert check['protocol_sha256']==sha(OUT/'protocol.json')
  validate_records(check['records'],wanted[:len(check['records'])]);done+=len(check['records'])
  edf=load_edf(name,OUT/'inputs/edfs');historical.CONTEXT.update(phenotype=name,stage='benchmark/'+scope+'/review_threshold_07')
  for offset in range(len(check['records']),len(wanted),BATCH):
   if pause.exists():progress('paused',completed_cases=len(rows),completed_additional=done,total_additional=643,subset=scope,phenotype=name);return
   batch=wanted[offset:offset+BATCH]
   progress('running',completed_cases=len(rows),completed_additional=done,total_additional=643,subset=scope,phenotype=name,batch=offset//BATCH+1)
   print(f'[{scope}] {name}: extra {offset+1}–{offset+len(batch)}/{len(wanted)}; total {done}/643',flush=True)
   request={'edf':asdict(edf),'candidates':batch,'model':MODEL,'reasoning_effort':'medium','protocol_sha256':sha(OUT/'protocol.json')}
   signature=hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest();cache=OUT/'batch_cache'/f'{signature}.json';tick=time.monotonic()
   if cache.exists():
    cached=json.loads(cache.read_text());assert cached['request']==request;records=cached['records']
   else:
    answer=study_module.llm_classify([ClassifiedCandidate(**r) for r in batch],edf,provider='openai',model=MODEL,batch_size=BATCH,reasoning_effort='medium')
    records=[asdict(r) for r in answer];validate_records(records,batch)
    atomic_json(cache,{'request':request,'records':records,'completed_at':now()})
   validate_records(records,batch);check['records'].extend(records);check['batch_seconds'].append(time.monotonic()-tick);check['updated_at']=now();atomic_json(path,check);done+=len(records)
  baseline=json.loads((ROOT/case['baseline_review_source']).read_text())
  decision=json.loads((ROOT/case['decision_source']).read_text())
  replacements={identifier(r):r for r in check['records']};merged=[]
  for original in baseline['records']:
   record=dict(original);updated=replacements.get(identifier(record))
   if updated:record.update(label=updated['label'],confidence=updated['confidence'],explanation=updated['explanation'],decision_origin='review_threshold_07',prior_label=original['label'],prior_confidence=original['confidence'])
   merged.append(record)
  ref=scope_reference_to_corpus(refs[name],corpora[scope]);classified=[r['code'] for r in decision['records']]
  old=metrics(ref,corpora[scope],baseline['records'],classified);new=metrics(ref,corpora[scope],merged,classified)
  s=saved[saved.subset.eq(scope)&saved.phenotype.eq(name)].iloc[0]
  assert all(np.isclose(old[k],s[k]) for k in ['recall','precision','f1'])
  atomic_json(OUT/'final'/scope/f'{name}.json',{'complete':True,'records':merged,'baseline_metrics':old,'metrics':new,'additional_reviewed':len(check['records']),'protocol_sha256':sha(OUT/'protocol.json')})
  rows.append({'branch':'proprietary','subset':scope,'phenotype':name,'additional_reviewed':len(check['records']),**new,
      **{'baseline_'+k:old[k] for k in ['recall','precision','f1']},**{k+'_change_pp':100*(new[k]-old[k]) for k in ['recall','precision','f1']}})
  frame=pd.DataFrame(rows);tmp=OUT/'metrics.csv.tmp';frame.to_csv(tmp,index=False);os.replace(tmp,OUT/'metrics.csv')
  frame.groupby('subset')[['recall','precision','f1','baseline_recall','baseline_precision','baseline_f1']].mean().to_csv(OUT/'summary.csv')
  print(f'COMPLETE {scope}/{name}: recall {old["recall"]:.4f} → {new["recall"]:.4f}',flush=True)
 verify(protocol['source_hashes']);progress('complete',completed_cases=len(rows),completed_additional=done,total_additional=643,elapsed_this_session_seconds=time.monotonic()-started)


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--launch',action='store_true');parser.add_argument('--pause',action='store_true');args=parser.parse_args()
 if args.prepare:print('Prepared',prepare()['additional_count'],'additional reviews across 14 cases.');return
 OUT.mkdir(parents=True,exist_ok=True)
 if args.pause:atomic_json(OUT/'pause_requested.json',{'requested_at':now()});print('Pause requested after current batch.');return
 if args.launch:
  prepare()
  try:
   with locked(OUT/'worker.lock',blocking=False):pass
  except BlockingIOError:print('Already running.');return
  command=[sys.executable,'-m','experiments.benchmark_review_extension_20261215.run']
  if Path('/usr/bin/caffeinate').exists():command=['/usr/bin/caffeinate','-i',*command]
  with (OUT/'run.log').open('a') as log:process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  atomic_json(OUT/'launcher.json',{'pid':process.pid,'command':command,'launched_at':now()});print('Launched proprietary benchmark extension PID',process.pid);return
 with locked(OUT/'worker.lock',blocking=False):
  try:execute()
  except BaseException as exc:
   old=json.loads((OUT/'status.json').read_text()) if (OUT/'status.json').exists() else {}
   for k in ['status','pid','updated_at','error','error_type']:old.pop(k,None)
   progress('paused' if isinstance(exc,KeyboardInterrupt) else 'incomplete',**old,error_type=type(exc).__name__,error=redact(str(exc))[:1000]);raise

if __name__=='__main__':main()
