"""Compare paired reference versions; distinguish new codes from relabelling."""
import json,re
from pathlib import Path
import pandas as pd
from experiments.updated_edfs_20261125.common import ROOT,references,key,sha

OUT=ROOT/'artifacts/reference_growth_20261215'

def version(path):
 s=path.stem.lower().replace(' ','')
 if re.search(r'v\.?0?1\b',s):return 1
 if re.search(r'v\.?0?2\b|v0\.2\b',s):return 2
 return None


def main():
 OUT.mkdir(parents=True,exist_ok=True)
 corpus=pd.read_parquet(ROOT/'results/experiments/final_run_20261214/embedding_comparison/corpus.parquet',columns=['code','vocabulary'])
 available={key(c,v) for c,v in corpus.itertuples(index=False,name=None)}
 manifest=json.loads((ROOT/'results/experiments/consistent_figures_20261214/inputs_manifest.json').read_text())['cases']
 folders={v['folder']:(n,v) for n,v in manifest.items()}
 rows=[];changes=[];skips=[];hashes={}
 for folder in sorted((ROOT/'data/updated edfs').iterdir()):
  if not folder.is_dir():continue
  versions={n:[p for p in folder.glob('*.csv') if version(p)==n] for n in [1,2]}
  if not all(len(versions[n])==1 for n in [1,2]):
   skips.append({'edf':folder.name,'v01_files':[p.name for p in versions[1]],'v02_files':[p.name for p in versions[2]],'reason':'Requires exactly one identifiable CSV for each version'});continue
  paths=[versions[n][0] for n in [1,2]]
  maps=[]
  for p in paths:
   labels,unknown=references(p);maps.append({**labels,**{k:'Unlabelled' for k in unknown}})
   hashes[str(p.relative_to(ROOT))]=sha(p)
  old,new=maps
  name,case=folders[folder.name]
  assert Path(case['reference_source'])==paths[1].relative_to(ROOT)
  row={'phenotype':name,'edf':folder.name,'split':case['split'],'v01_file':paths[0].name,'v02_file':paths[1].name}
  for scope,allowed in [('all',None),('evaluated',available)]:
   a={k:v for k,v in old.items() if allowed is None or k in allowed};b={k:v for k,v in new.items() if allowed is None or k in allowed}
   ak,bk=set(a),set(b);an={k for k,v in a.items() if v=='Narrow'};bn={k for k,v in b.items() if v=='Narrow'}
   results={'codes_v01':len(a),'codes_v02':len(b),'codes_added':len(bk-ak),'codes_removed':len(ak-bk),
    'narrow_v01':len(an),'narrow_v02':len(bn),'new_codes_narrow':len((bk-ak)&bn),
    'existing_promoted_narrow':len((bn&ak)-an),'narrow_codes_removed':len(an-bk),
    'existing_demoted_narrow':len((an&bk)-bn),'narrow_net_change':len(bn)-len(an),
    'labels_changed':sum(a[k]!=b[k] for k in ak&bk)}
   assert results['narrow_net_change']==results['new_codes_narrow']+results['existing_promoted_narrow']-results['narrow_codes_removed']-results['existing_demoted_narrow']
   assert len(b)-len(a)==results['codes_added']-results['codes_removed']
   row.update({scope+'_'+k:v for k,v in results.items()})
  for k in sorted(set(old)|set(new)):
   before=old.get(k,'Absent');after=new.get(k,'Absent')
   if before==after:continue
   changes.append({'phenotype':name,'code':k[0],'vocabulary':k[1],'v01_label':before,'v02_label':after,'present_in_corpus':k in available,
      'change':'added' if before=='Absent' else 'removed' if after=='Absent' else 'relabelled'})
  rows.append(row)
 frame=pd.DataFrame(rows);frame.to_csv(OUT/'reference_growth_by_edf.csv',index=False)
 pd.DataFrame(changes).to_csv(OUT/'code_level_changes.csv',index=False)
 pd.DataFrame(skips).to_csv(OUT/'skipped_folders.csv',index=False)
 totals=frame.select_dtypes('number').sum().astype(int).to_dict()
 audit={'paired_edfs':len(frame),'splits':frame.split.value_counts().to_dict(),'totals':totals,'source_sha256':hashes,
  'normalization':'Same standardized code–vocabulary keys and reference parser as frozen EDF evaluation; duplicates collapsed; conflicting labels rejected.',
  'caveat':'Version changes do not establish which codes were suggested by an LLM or independently adjudicated. Counts are summed per EDF, not globally unique across phenotypes.',
  'model_calls':0,'manuscript_results_changed':False}
 (OUT/'summary.json').write_text(json.dumps(audit,indent=2)+'\n')
 (OUT/'README.md').write_text('Reference v.01–v.02 comparison. Per-EDF pairs are deduplicated and normalized using frozen-scoring helpers. All-reference and corpus-present counts are reported separately. New codes and relabelled existing codes are distinguished; Narrow additions minus removals/demotions equal the net Narrow change. Version deltas do not establish LLM discovery or expert adjudication provenance. No inference and no changes to scientific inputs or manuscript results.\n')
 cols=['edf','split','evaluated_codes_added','evaluated_new_codes_narrow','evaluated_existing_promoted_narrow','evaluated_narrow_v01','evaluated_narrow_v02','evaluated_narrow_net_change']
 print(frame[cols].to_string(index=False));print('\nPaired EDFs:',len(frame));print('TOTALS',json.dumps(totals))

if __name__=='__main__':main()
