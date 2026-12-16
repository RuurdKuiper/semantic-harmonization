"""Check actual final predictions and saved metrics against corpus-present references."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from experiments.updated_edfs_20261125.common import references,score,key
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'results/experiments';PAPER=ROOT/'manuscript/preprint_corrected_threshold_20261215'
def main():
 corpus_path=BASE/'final_run_20261214/embedding_comparison/corpus.parquet'
 corpus=pd.read_parquet(corpus_path);available={key(c,v) for c,v in corpus[['code','vocabulary']].itertuples(index=False,name=None)}
 assert len(available)==619527
 rows=[]
 for branch in ['proprietary','local']:
  for p in sorted((BASE/'review_extension_20261215'/branch/'final').glob('*.json')):
   data=json.loads(p.read_text());name=data['phenotype'];validation=data['split']=='validation'
   ref=(BASE/'consistent_figures_20261214' if validation else BASE/f'{branch}_test_20261214')/'inputs/references'/f'{name}.csv'
   labels,unknown=references(ref)
   assert all(key(r['code'],r['vocabulary']) in available for r in data['records'])
   actual=score(data['records'],labels,available,unknown)
   for metric in ['tp','fp','fn','tn','available_narrow','unavailable_narrow','recall','precision','f1']:
    assert np.isclose(actual[metric],data['metrics'][metric],rtol=0,atol=1e-12),(branch,name,metric)
   assert actual['tp']+actual['fn']==actual['available_narrow']
   rows.append({'branch':branch,'phenotype':name,'split':data['split'],'available_narrow':actual['available_narrow'],'unavailable_narrow':actual['unavailable_narrow'],'recall_denominator':actual['tp']+actual['fn'],'recall':actual['recall'],'precision':actual['precision'],'f1':actual['f1']})
 assert len(rows)==42
 frame=pd.DataFrame(rows);unique=frame.drop_duplicates('phenotype');assert len(unique)==21 and unique.available_narrow.sum()==7000
 assert frame.unavailable_narrow.gt(0).any()
 checked=0
 for n in ['decision','review','final','embedding','test']:
  d=pd.read_csv(BASE/'corrected_threshold_20261215'/f'{n}_metrics.csv')
  assert (d.tp+d.fn).eq(d.available_narrow).all()
  assert np.allclose(d.recall,d.tp/d.available_narrow)
  assert np.allclose(d.precision,np.where(d.tp+d.fp>0,d.tp/(d.tp+d.fp),0))
  assert np.allclose(d.f1,2*d.tp/(2*d.tp+d.fp+d.fn))
  checked+=len(d)
 # The external benchmark also scopes its required/optional reference sets to each corpus.
 from experiments.matthewman_2026.experiment import load_cprd_browser,load_reference_codelists,scope_reference_to_corpus
 full,read=load_cprd_browser(ROOT/'experiments/matthewman_2026/data/CPRDAurumMedical.txt')
 refs=load_reference_codelists(ROOT/'experiments/matthewman_2026/data/llmcodelists_public');bench=pd.read_csv(BASE/'corrected_threshold_20261215/benchmark_metrics.csv')
 for row in bench.itertuples():
  ref=scope_reference_to_corpus(refs[row.phenotype],full if row.subset=='full' else read)
  assert ref.required.eq(1).sum()==row.required_total
  assert np.isclose(row.recall,row.required_predicted/row.required_total)
 admin=PAPER/'legacy/internal_administration';admin.mkdir(parents=True,exist_ok=True)
 frame.to_csv(admin/'corpus_present_metric_verification.csv',index=False)
 report={'status':'passed','corpus_entries':len(available),'final_pipelines_rescored':42,'unique_edfs':21,'evaluated_narrow_memberships':7000,'saved_edf_metric_rows_checked':checked,'benchmark_rows_checked':len(bench),'denominator':'Only reference positives present in the evaluated corpus. Unavailable reference codes excluded. Available positives never classified still count as FN.','all_final_candidate_codes_in_corpus':True,'raw_predictions_and_scientific_inputs_changed':False,'corpus_sha256':hashlib.sha256(corpus_path.read_bytes()).hexdigest()}
 (admin/'metric_denominator_verification.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report))
if __name__=='__main__':main()
