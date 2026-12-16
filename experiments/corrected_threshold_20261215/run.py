"""Complete corrected-threshold component reviews and local CPRD benchmark."""
import argparse
from dataclasses import asdict
import hashlib,json,os
from pathlib import Path
import subprocess,sys,time
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS','2')
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from experiments.final_run_20261214.prepare import ROOT,immutable_text
from experiments.review_extension_20261215.run import identifier,verify,now
from experiments.pipeline_design.parallel_benchmark import atomic_json,locked,redact
from experiments.updated_edfs_20261125.common import references,score,key,sha
from experiments.updated_edfs_20261125.run_new import validate_records
from experiments.pipeline_design import study as study_module
from experiments.matthewman_2026.experiment import load_reference_codelists,scope_reference_to_corpus,score_whole_codelist,score_as_dict
from src.data.loaders import load_edf
from src.llm.classify import ClassifiedCandidate,select_gpt_review_candidates

OUT=ROOT/'results/experiments/corrected_threshold_20261215'
VALIDATION=ROOT/'results/experiments/consistent_figures_20261214'
BENCH=ROOT/'results/experiments/benchmark_refresh_20261214'
CORPUS=ROOT/'results/experiments/final_run_20261214/embedding_comparison/corpus.parquet'


def prepare():
 OUT.mkdir(parents=True,exist_ok=True)
 if (OUT/'protocol.json').exists():
  p=json.loads((OUT/'protocol.json').read_text());verify(p['source_hashes']);return p
 tasks=[];seen=set();paths=[Path(__file__),CORPUS,VALIDATION/'model_lock.json',ROOT/'.model-cache/model_revisions.json',
 ROOT/'src/llm/classify.py',ROOT/'src/llm/client.py',ROOT/'src/llm/local.py',ROOT/'src/llm/prompts.py',ROOT/'src/data/loaders.py',
 ROOT/'experiments/local_test_20261214/run.py',ROOT/'experiments/final_run_20261214/run.py']
 def add(review,decision,edf,name,scope='edf'):
  if review in seen:return
  seen.add(review);r=json.loads(review.read_text());d=json.loads(decision.read_text());assert r['complete'] and d['complete']
  model=r['reviewer'];branch='local' if model['provider']=='mlx' else 'proprietary'
  candidates=[ClassifiedCandidate(**x) for x in d['records']]
  select=lambda t:select_gpt_review_candidates(candidates,confidence_threshold=t,max_candidates=300)
  old,new=select(.3),select(.7);oldkeys={identifier(asdict(c)) for c in old}
  assert oldkeys=={identifier(x) for x in r['replacements']} and len(old)==r['reviewed']
  extra=[asdict(c) for c in new if identifier(asdict(c)) not in oldkeys]
  tid=hashlib.sha256(str(review.relative_to(ROOT)).encode()).hexdigest()[:20]
  task={'id':tid,'branch':branch,'name':name,'scope':scope,'reviewer':model,'baseline_review':str(review.relative_to(ROOT)),
    'decision':str(decision.relative_to(ROOT)),'edf':str(edf.relative_to(ROOT)),'additional':extra,'baseline_reviewed':len(old),'total_reviewed':len(new)}
  if scope=='edf':task['reference']=str((VALIDATION/'inputs/references'/f'{name}.csv').relative_to(ROOT));paths.append(ROOT/task['reference'])
  tasks.append(task);paths.extend([review,decision,edf])
 # Reviewer comparison and both linear branches.
 for row in pd.read_csv(VALIDATION/'review_metrics.csv').itertuples():
  folder=VALIDATION/row.branch
  add(folder/'reviews'/row.name/row.decision_name/f'{row.phenotype}.json',folder/'decisions'/row.decision_name/f'{row.phenotype}.json',VALIDATION/'inputs/edfs'/f'{row.phenotype}.yaml',row.phenotype)
 # Encoder comparison, keeping its selected decision/reviewer models fixed.
 for row in pd.read_csv(VALIDATION/'embedding_metrics.csv').query('stage == "review"').itertuples():
  folder=VALIDATION/'embedding_ablation'/f'{row.embedder}_w{row.lexical_weight:.2f}'
  add(folder/'reviews/gpt61_sol/openai_decisions'/f'{row.phenotype}.json',folder/'decisions/openai_decisions'/f'{row.phenotype}.json',VALIDATION/'inputs/edfs'/f'{row.phenotype}.yaml',row.phenotype)
 # Local benchmark; the proprietary counterpart is already complete separately.
 for scope in ['full','read']:
  folder=BENCH/'local'/scope
  for review in (folder/'reviews/qwen35_9b_8bit/local_parallel').glob('*.json'):
   add(review,folder/'decisions/local_parallel'/review.name,BENCH/'native_discovery/inputs/edfs'/f'{review.stem}.yaml',review.stem,scope)
  paths.append(BENCH/'inputs'/f'{scope}.parquet')
 paths.extend((ROOT/'experiments/matthewman_2026/data/llmcodelists_public/codelists').glob('*.csv'))
 immutable_text(OUT/'model_lock.json',(VALIDATION/'model_lock.json').read_text());paths.append(OUT/'model_lock.json')
 p={'created_at':now(),'threshold':.7,'cap':300,'batch_size':10,'tasks':tasks,
    'author_confirmation':'The author confirmed that confidence below 0.70 was the intended review criterion; 0.30 was an inverse-threshold implementation error. The correction is primary, not a threshold selected by maximising these results.',
    'design':'Retain initial outputs and previous reviews; classify only additionally selected candidates. Original model/encoder choices are retained without tuning against test or benchmark outcomes.',
    'source_hashes':{str(x.relative_to(ROOT)):sha(x) for x in set(paths)}}
 immutable_text(OUT/'protocol.json',json.dumps(p,indent=2));return p


def status(branch,state,**kw):atomic_json(OUT/branch/'status.json',{'status':state,'pid':os.getpid(),'updated_at':now(),**kw})
def request_id(edf,batch,reviewer):
 return hashlib.sha256(json.dumps({'system':'binary','edf':asdict(edf),'codes':[{k:r[k] for k in ['code','vocabulary','description']} for r in batch],
   'model':reviewer['model'],'reasoning_effort':'medium','thinking_budget':1024 if reviewer['provider']=='mlx' else None},sort_keys=True).encode()).hexdigest()


def import_cache():
 folder=OUT/'shared_cache';folder.mkdir(exist_ok=True)
 for source in [ROOT/'results/experiments/review_extension_20261215/proprietary',ROOT/'results/experiments/review_extension_20261215/local',ROOT/'results/experiments/benchmark_review_extension_20261215']:
  for p in (source/'batch_cache').glob('*.json'):
   d=json.loads(p.read_text());r=d['request'];reviewer=r.get('reviewer') or {'model':r['model'],'provider':'openai'}
   from src.data.loaders import EventDefinitionForm
   signature=request_id(EventDefinitionForm(**r['edf']),r['candidates'],reviewer)
   target=folder/f'{signature}.json'
   if not target.exists():atomic_json(target,{'records':d['records'],'reused_from':str(p.relative_to(ROOT)),'source_sha256':sha(p)})


def execute(branch):
 load_dotenv(ROOT/'.env');protocol=prepare();root=OUT/branch;root.mkdir(exist_ok=True)
 (root/'pause_requested.json').unlink(missing_ok=True)
 from experiments.final_run_20261214 import run as historical
 historical.OUT=root;historical.CONTEXT.update(stage='corrected_threshold_primary',output=str(root))
 if branch=='proprietary':historical.install_audit()
 else:
  from experiments.local_test_20261214 import run as local_runtime
  local_runtime.OUT=root;immutable_text(root/'model_lock.json',(OUT/'model_lock.json').read_text());local_runtime.install_runtime()
 import_cache()
 corpus=pd.read_parquet(CORPUS,columns=['code','vocabulary']);available={key(c,v) for c,v in corpus.itertuples(index=False,name=None)}
 corpora={s:pd.read_parquet(BENCH/'inputs'/f'{s}.parquet') for s in ['full','read']}
 refs=load_reference_codelists(ROOT/'experiments/matthewman_2026/data/llmcodelists_public')
 tasks=[t for t in protocol['tasks'] if t['branch']==branch];total=sum(len(t['additional']) for t in tasks);done=0;rows=[]
 for task in tasks:
  name=task['name'];wanted=task['additional'];checkpoint=root/'checkpoints'/f'{task["id"]}.json'
  check=json.loads(checkpoint.read_text()) if checkpoint.exists() else {'protocol_sha256':sha(OUT/'protocol.json'),'records':[],'batch_seconds':[]}
  assert check['protocol_sha256']==sha(OUT/'protocol.json');validate_records(check['records'],wanted[:len(check['records'])]);done+=len(check['records'])
  edf=load_edf(name,(ROOT/task['edf']).parent);historical.CONTEXT.update(phenotype=name)
  if branch=='local':local_runtime.CURRENT.update(phase='corrected_threshold_primary',phenotype=name)
  for offset in range(len(check['records']),len(wanted),10):
   if (root/'pause_requested.json').exists():status(branch,'paused',completed_tasks=len(rows),completed_additional=done,total_additional=total);return
   batch=wanted[offset:offset+10];signature=request_id(edf,batch,task['reviewer']);cache=OUT/'shared_cache'/f'{signature}.json';tick=time.monotonic()
   status(branch,'running',completed_tasks=len(rows),total_tasks=len(tasks),completed_additional=done,total_additional=total,phenotype=name,reviewer=task['reviewer']['name'],scope=task['scope'])
   print(f'[{branch}] {name}/{task["scope"]}/{task["reviewer"]["name"]}: {offset+1}–{offset+len(batch)}/{len(wanted)}; {done}/{total}',flush=True)
   if cache.exists():answer=json.loads(cache.read_text())['records']
   else:
    settings={'provider':task['reviewer']['provider'],'model':task['reviewer']['model'],'batch_size':10,'reasoning_effort':'medium'}
    if branch=='local':settings['thinking_budget']=1024
    answer=[asdict(x) for x in study_module.llm_classify([ClassifiedCandidate(**r) for r in batch],edf,**settings)]
    validate_records(answer,batch);atomic_json(cache,{'records':answer,'completed_at':now()})
   validate_records(answer,batch);check['records'].extend(answer);check['batch_seconds'].append(time.monotonic()-tick);atomic_json(checkpoint,check);done+=len(answer)
  old=json.loads((ROOT/task['baseline_review']).read_text());replacement={identifier(r):r for r in check['records']};merged=[]
  for original in old['records']:
   r=dict(original);updated=replacement.get(identifier(r))
   if updated:r.update(label=updated['label'],confidence=updated['confidence'],explanation=updated['explanation'],decision_origin='review_threshold_07',prior_label=original['label'],prior_confidence=original['confidence'])
   merged.append(r)
  if task['scope']=='edf':
   labels,unknown=references(ROOT/task['reference']);metric=score(merged,labels,available,unknown)
  else:
   scope=task['scope'];reference=scope_reference_to_corpus(refs[name],corpora[scope])
   decision=json.loads((ROOT/task['decision']).read_text())
   metric=score_as_dict(score_whole_codelist(reference,corpora[scope].code,[r['code'] for r in merged if r['label']=='Narrow'],[r['code'] for r in decision['records']]))
   r=metric['final_required_recall'];p=metric['final_acceptable_precision'];metric.update(recall=r,precision=p,f1=2*r*p/(r+p) if r+p else 0.)
  result={'complete':True,'task':task,'records':merged,'metrics':metric,'additional_reviewed':len(check['records']),'reviewed':task['total_reviewed']}
  atomic_json(root/'final'/f'{task["id"]}.json',result)
  rows.append({'task_id':task['id'],'branch':branch,'phenotype':name,'scope':task['scope'],'reviewer':task['reviewer']['name'],**metric})
  pd.DataFrame(rows).to_csv(root/'metrics.csv',index=False)
  print('COMPLETE',task['id'],name,'F1',metric['f1'],flush=True)
 verify(protocol['source_hashes']);status(branch,'complete',completed_tasks=len(rows),total_tasks=len(tasks),completed_additional=done,total_additional=total)


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--branch',choices=['proprietary','local']);parser.add_argument('--launch',action='store_true');parser.add_argument('--pause',action='store_true');parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
 if args.prepare:
  p=prepare()
  for branch in ['proprietary','local']:
   tasks=[t for t in p['tasks'] if t['branch']==branch];print(branch,len(tasks),'tasks;',sum(len(t['additional']) for t in tasks),'additional candidates before exact-batch reuse')
  return
 if not args.branch:parser.error('--branch required')
 root=OUT/args.branch;root.mkdir(parents=True,exist_ok=True)
 if args.pause:atomic_json(root/'pause_requested.json',{'requested_at':now()});return
 if args.launch:
  prepare()
  try:
   with locked(root/'worker.lock',blocking=False):pass
  except BlockingIOError:print('Already running');return
  command=[sys.executable,'-m','experiments.corrected_threshold_20261215.run','--branch',args.branch]
  if Path('/usr/bin/caffeinate').exists():command=['/usr/bin/caffeinate','-i',*command]
  with (root/'run.log').open('a') as log:p=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  atomic_json(root/'launcher.json',{'pid':p.pid,'launched_at':now(),'command':command});print('Launched',args.branch,p.pid);return
 with locked(root/'worker.lock',blocking=False):
  try:
   if args.branch=='local':
    status('local','waiting_for_gpu',note='Existing EDF extension has priority.')
    with locked(ROOT/'results/experiments/local_model_gpu.lock'):execute('local')
   else:execute('proprietary')
  except BaseException as exc:
   status(args.branch,'paused' if isinstance(exc,KeyboardInterrupt) else 'incomplete',error_type=type(exc).__name__,error=redact(str(exc))[:1000]);raise

if __name__=='__main__':main()
