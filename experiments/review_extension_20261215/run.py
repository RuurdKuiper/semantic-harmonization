"""Checkpointed .70 review extension; preserve frozen .30 decisions and answers."""
import argparse
from dataclasses import asdict
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS','2')

import pandas as pd
from dotenv import load_dotenv
from experiments.final_run_20261214.prepare import ROOT,immutable_text
from experiments.updated_edfs_20261125.common import references,score,key,sha
from experiments.pipeline_design.parallel_benchmark import locked,atomic_json,redact
from experiments.pipeline_design import study as study_module
from experiments.updated_edfs_20261125.run_new import validate_records
from src.data.loaders import load_edf
from src.llm.classify import ClassifiedCandidate,select_gpt_review_candidates

OUT=ROOT/'results/experiments/review_extension_20261215'
VALIDATION=ROOT/'results/experiments/consistent_figures_20261214'
CORPUS=ROOT/'results/experiments/final_run_20261214/embedding_comparison/corpus.parquet'
BRANCHES={'proprietary':{'name':'gpt61_sol','provider':'openai','model':'gpt-6.1-sol'},
          'local':{'name':'qwen35_9b_8bit','provider':'mlx','model':'mlx-community/Qwen3.5-9B-8bit'}}
THRESHOLD=.70
CAP=300
BATCH=10


def now():return datetime.now(timezone.utc).isoformat()
def identifier(record):return record['code'],record['vocabulary']
def verify(mapping):
 for name,value in mapping.items():
  if sha(ROOT/name)!=value:raise ValueError('Frozen source changed: '+name)


def prepare():
 OUT.mkdir(parents=True,exist_ok=True)
 target=OUT/'protocol.json'
 if target.exists():
  protocol=json.loads(target.read_text());verify(protocol['source_hashes']);return protocol
 manifest=json.loads((VALIDATION/'inputs_manifest.json').read_text())['cases']
 source_paths=[Path(__file__),CORPUS,VALIDATION/'inputs_manifest.json',VALIDATION/'model_lock.json',
   ROOT/'.model-cache/model_revisions.json',ROOT/'experiments/local_test_20261214/run.py',ROOT/'experiments/final_run_20261214/run.py',
   ROOT/'experiments/updated_edfs_20261125/common.py',ROOT/'experiments/updated_edfs_20261125/run_new.py',
   ROOT/'src/llm/classify.py',ROOT/'src/llm/client.py',ROOT/'src/llm/prompts.py',ROOT/'src/llm/local.py',
   ROOT/'src/llm/model_paths.py',ROOT/'src/data/loaders.py']
 cases=[];totals={b:0 for b in BRANCHES}
 for split in ['validation','test']:
  for name,item in sorted(manifest.items()):
   if item['split']!=split:continue
   case={'name':name,'split':split,'branches':{}}
   edf=VALIDATION/'inputs/edfs'/f'{name}.yaml';ref=ROOT/item['reference_source']
   for source,kind in [(edf,'edfs'),(ref,'references')]:
    dest=OUT/'inputs'/kind/source.name if kind=='edfs' else OUT/'inputs'/kind/f'{name}.csv'
    immutable_text(dest,source.read_text());source_paths.extend([source,dest])
   case.update(edf=str((OUT/'inputs/edfs'/f'{name}.yaml').relative_to(ROOT)),reference=str((OUT/'inputs/references'/f'{name}.csv').relative_to(ROOT)))
   for branch,reviewer in BRANCHES.items():
    base=VALIDATION/branch if split=='validation' else ROOT/'results/experiments'/f'{branch}_test_20261214'
    decision=base/'decisions'/(branch+'_parallel')/f'{name}.json'
    review=base/'reviews'/reviewer['name']/(branch+'_parallel')/f'{name}.json'
    d=json.loads(decision.read_text());r=json.loads(review.read_text());assert d['complete'] and r['complete']
    originals=[ClassifiedCandidate(**x) for x in d['records']]
    selected=lambda t:select_gpt_review_candidates(originals,confidence_threshold=t,max_candidates=CAP)
    old,new=selected(.3),selected(THRESHOLD)
    oldkeys={identifier(asdict(c)) for c in old};newkeys={identifier(asdict(c)) for c in new}
    assert oldkeys<=newkeys and len(old)==r['reviewed']
    actual_old={identifier(x) for x in r['replacements']};assert actual_old==oldkeys
    additional=[asdict(c) for c in new if identifier(asdict(c)) not in oldkeys]
    totals[branch]+=len(additional)
    case['branches'][branch]={'decision_source':str(decision.relative_to(ROOT)),'baseline_review_source':str(review.relative_to(ROOT)),
       'baseline_reviewed':len(old),'threshold_07_reviewed':len(new),'additional_count':len(additional),'additional_candidates':additional,
       'baseline_reviewer':r['reviewer']}
    source_paths.extend([decision,review])
   cases.append(case)
 assert len(cases)==21 and totals=={'proprietary':509,'local':2004},totals
 immutable_text(OUT/'model_lock.json',(VALIDATION/'model_lock.json').read_text());source_paths.append(OUT/'model_lock.json')
 protocol={'created_at':now(),'baseline_threshold':.3,'new_threshold':THRESHOLD,'review_cap':CAP,'batch_size':BATCH,
  'reviewers':BRANCHES,'reasoning_effort':'medium','qwen_thinking_budget':1024,'cases':cases,'additional_counts':totals,
  'design':'Incremental extension: retain all original final answers; review only newly selected candidates, in stable confidence order, with up to 10 candidates per batch. No new ranking or classifier calls; all their outputs are retained. Clinical inputs and generation settings unchanged.',
  'scope':'Seven validation and fourteen retrospective EDF test cases; excludes the separate Matthewman benchmark.',
  'source_hashes':{str(p.relative_to(ROOT)):sha(p) for p in set(source_paths)}}
 immutable_text(target,json.dumps(protocol,indent=2))
 (OUT/'README.md').write_text('''# Resumable confidence-threshold review extension

Threshold 0.70, cap 300; 7 validation and 14 test EDFs, both final parallel-CodeMapper pipelines.
Only 509 proprietary and 2,004 local additional decisions require review. Existing answers are fixed.
New batches are independent batches of up to ten; this is an incremental review experiment.

Each completed model request is cached, then atomically checkpointed. Completed cases are scored
and merged into branch-specific CSVs. Source hashes and pinned models are checked on resume.
Original runs, references and manuscript results remain unchanged.

Start/resume from repository root:

```
.venv-study/bin/python -m experiments.review_extension_20261215.run --launch --branch proprietary
.venv-study/bin/python -m experiments.review_extension_20261215.run --launch --branch local
```

Pause safely after the in-flight batch completes:

```
.venv-study/bin/python -m experiments.review_extension_20261215.run --pause --branch proprietary
.venv-study/bin/python -m experiments.review_extension_20261215.run --pause --branch local
```

Reissue the launch command to resume. Workers are detached from the chat/terminal, with logs,
status, completed batch checkpoints and exact-request caches under each branch. Cancelling a
chat response alone does not stop these detached workers; use --pause to stop them safely.
Abrupt shutdown may require repeating the unfinished request, but completed batches are retained.
The local branch uses the shared GPU lock; idle sleep is inhibited while a worker is running.
''')
 return protocol


def progress(branch,status,**details):
 atomic_json(OUT/branch/'status.json',{'status':status,'pid':os.getpid(),'updated_at':now(),**details})


def score_case(case,branch,check,available):
 info=case['branches'][branch]
 baseline=json.loads((ROOT/info['baseline_review_source']).read_text())
 originals=baseline['records'];replacements={identifier(x):x for x in check['records']}
 merged=[]
 for original in originals:
  record=dict(original);updated=replacements.get(identifier(record))
  if updated:
   record.update(label=updated['label'],confidence=updated['confidence'],explanation=updated['explanation'],
      decision_origin='review_threshold_07',prior_label=original['label'],prior_confidence=original['confidence'])
  merged.append(record)
 labels,unknown=references(ROOT/case['reference'])
 old=score(originals,labels,available,unknown);new=score(merged,labels,available,unknown)
 result={'complete':True,'branch':branch,'phenotype':case['name'],'split':case['split'],
  'baseline_threshold':.3,'confidence_threshold':THRESHOLD,'review_cap':CAP,'additional_reviewed':len(check['records']),
  'baseline_reviewed':info['baseline_reviewed'],'total_reviewed':info['threshold_07_reviewed'],
  'labels_changed':sum(x['label']!=replacements[identifier(x)]['label'] for x in originals if identifier(x) in replacements),
  'baseline_metrics':old,'metrics':new,'records':merged,'protocol_sha256':sha(OUT/'protocol.json')}
 atomic_json(OUT/branch/'final'/f'{case["name"]}.json',result)
 return {'branch':branch,'split':case['split'],'phenotype':case['name'],'additional_reviewed':len(check['records']),
   **new,**{'baseline_'+k:old[k] for k in ['recall','precision','f1']},
   **{k+'_change_pp':100*(new[k]-old[k]) for k in ['recall','precision','f1']}}


def publish_metrics(branch,rows):
 frame=pd.DataFrame(rows);path=OUT/branch/'metrics.csv';tmp=path.with_suffix('.csv.tmp');frame.to_csv(tmp,index=False);os.replace(tmp,path)
 means=frame.groupby('split')[['recall','precision','f1','baseline_recall','baseline_precision','baseline_f1']].mean()
 means.to_csv(OUT/branch/'summary.csv')


def execute(branch):
 load_dotenv(ROOT/'.env');protocol=prepare();root=OUT/branch;root.mkdir(exist_ok=True)
 pause=root/'pause_requested.json';pause.unlink(missing_ok=True)
 from experiments.final_run_20261214 import run as historical
 historical.OUT=root;historical.CONTEXT.update(stage='review_threshold_07',output=str(root))
 if branch=='proprietary':historical.install_audit()
 else:
  from experiments.local_test_20261214 import run as local_runtime
  local_runtime.OUT=root;immutable_text(root/'model_lock.json',(OUT/'model_lock.json').read_text());local_runtime.install_runtime()
 corpus=pd.read_parquet(CORPUS,columns=['code','vocabulary']);available={key(c,v) for c,v in corpus.itertuples(index=False,name=None)}
 rows=[];done=0;started=time.monotonic();total=protocol['additional_counts'][branch]
 for case in protocol['cases']:
  name=case['name'];info=case['branches'][branch];wanted=info['additional_candidates']
  path=root/'checkpoints'/f'{name}.json';check=json.loads(path.read_text()) if path.exists() else {'protocol_sha256':sha(OUT/'protocol.json'),'records':[],'batch_seconds':[]}
  if check['protocol_sha256']!=sha(OUT/'protocol.json'):raise ValueError('Checkpoint protocol mismatch')
  prior=check['records'];expected=wanted[:len(prior)];validate_records(prior,expected)
  done+=len(prior)
  edf=load_edf(name,OUT/'inputs/edfs');historical.CONTEXT.update(phenotype=name)
  if branch=='local':local_runtime.CURRENT.update(phase='review_threshold_07',phenotype=name)
  for offset in range(len(prior),len(wanted),BATCH):
   if pause.exists():
    progress(branch,'paused',completed_cases=len(rows),completed_additional=done,total_additional=total,phenotype=name);return
   batch=wanted[offset:offset+BATCH];number=offset//BATCH
   progress(branch,'running',phase='additional_review',completed_cases=len(rows),completed_additional=done,total_additional=total,phenotype=name,batch=number+1)
   print(f'[{branch}] {name}: extra {offset+1}–{offset+len(batch)}/{len(wanted)}; total {done}/{total}',flush=True)
   request={'edf':asdict(edf),'candidates':batch,'reviewer':BRANCHES[branch],
      'reasoning_effort':'medium','thinking_budget':1024 if branch=='local' else None,'protocol_sha256':sha(OUT/'protocol.json')}
   import hashlib
   signature=hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()
   cache=root/'batch_cache'/f'{signature}.json';tick=time.monotonic()
   if cache.exists():
    response=json.loads(cache.read_text());assert response['request']==request;records=response['records']
   else:
    settings={'provider':BRANCHES[branch]['provider'],'model':BRANCHES[branch]['model'],'batch_size':BATCH,'reasoning_effort':'medium'}
    if branch=='local':settings['thinking_budget']=1024
    answer=study_module.llm_classify([ClassifiedCandidate(**x) for x in batch],edf,**settings)
    records=[asdict(x) for x in answer];validate_records(records,batch)
    atomic_json(cache,{'request':request,'records':records,'completed_at':now()})
   validate_records(records,batch);check['records'].extend(records);check['batch_seconds'].append(time.monotonic()-tick)
   check['updated_at']=now();atomic_json(path,check);done+=len(records)
  assert len(check['records'])==len(wanted)
  row=score_case(case,branch,check,available);rows.append(row);publish_metrics(branch,rows)
  print(f'[{branch}] COMPLETE {name}: recall {row["baseline_recall"]:.4f} → {row["recall"]:.4f}',flush=True)
 verify(protocol['source_hashes'])
 progress(branch,'complete',completed_cases=len(rows),completed_additional=done,total_additional=total,elapsed_this_session_seconds=time.monotonic()-started)
 if branch=='local':
  from src.llm.model_paths import release_local_models
  release_local_models()


def worker(branch):
 root=OUT/branch;root.mkdir(parents=True,exist_ok=True)
 with locked(root/'worker.lock',blocking=False):
  try:
   if branch=='local':
    progress(branch,'waiting_for_gpu',completed_additional=0,total_additional=2004)
    with locked(ROOT/'results/experiments/local_model_gpu.lock'):execute(branch)
   else:execute(branch)
  except BaseException as exc:
   previous=json.loads((root/'status.json').read_text()) if (root/'status.json').exists() else {}
   previous.pop('status',None);previous.pop('pid',None);previous.pop('updated_at',None);previous.pop('error',None);previous.pop('error_type',None)
   progress(branch,'paused' if isinstance(exc,KeyboardInterrupt) else 'incomplete',**previous,error_type=type(exc).__name__,error=redact(str(exc))[:1000])
   raise


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--branch',choices=list(BRANCHES));parser.add_argument('--launch',action='store_true');parser.add_argument('--pause',action='store_true');parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
 if args.prepare:
  p=prepare();print('Prepared review extension:',p['additional_counts']);return
 if not args.branch:parser.error('--branch is required')
 root=OUT/args.branch;root.mkdir(parents=True,exist_ok=True)
 if args.pause:
  atomic_json(root/'pause_requested.json',{'requested_at':now()});print('Pause requested; worker will finish and save the current batch.');return
 if args.launch:
  prepare()
  try:
   with locked(root/'worker.lock',blocking=False):pass
  except BlockingIOError:
   print('Branch is already running:',args.branch);return
  command=[sys.executable,'-m','experiments.review_extension_20261215.run','--branch',args.branch]
  if Path('/usr/bin/caffeinate').exists():command=['/usr/bin/caffeinate','-i',*command]
  with (root/'run.log').open('a') as log:
   process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  atomic_json(root/'launcher.json',{'pid':process.pid,'command':command,'launched_at':now()});print('Launched',args.branch,'PID',process.pid);return
 worker(args.branch)

if __name__=='__main__':main()
