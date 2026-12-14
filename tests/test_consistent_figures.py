"""Protect condition identity and reference scoring in the coherent refresh."""
import json
from types import SimpleNamespace

import pytest

from experiments.consistent_figures_20261214 import run
from experiments.pipeline_design.study import fingerprint


def test_scoring_retains_phenotype_and_model_as_distinct_fields(tmp_path,monkeypatch):
    monkeypatch.setattr(run,'OUT',tmp_path)
    folder=tmp_path/'inputs/references';folder.mkdir(parents=True)
    (folder/'condition.csv').write_text('code,code_name,coding_system,tags\n1,first,MDR,Narrow\n2,second,MDR,Narrow\n')
    worker=SimpleNamespace(available={('1','MDR'),('2','MDR')})
    result=run.scored(worker,'condition',{'records':[{'code':'1','vocabulary':'MDR','label':'Narrow'}]},name='jev',branch='proprietary')
    assert result['phenotype']=='condition' and result['name']=='jev'
    assert result['tp']==1 and result['fn_unclassified']==1


def review_fixture(tmp_path,threshold):
    source=tmp_path/'old';worker=SimpleNamespace(output=tmp_path/'new',config={'review':{
        'confidence_threshold':threshold,'max_candidates':300,'batch_size':10,'reasoning_effort':'medium','qwen_thinking_budget':1024}})
    reviewer={'name':'sol','provider':'openai','model':'gpt-6.1-sol'}
    decision={'signature':'new-input','original_signature':'old-input','adopted_from':'old/decision.json','competitor':{'name':'decision'}}
    settings={**worker.config['review'],'confidence_threshold':.3};settings.pop('qwen_thinking_budget')
    path=source/'reviews/sol/decision/condition.json';path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'complete':True,'signature':fingerprint({'decision':'old-input','competitor':reviewer,'review':settings}),
        'reviewer':reviewer,'records':[],'replacements':[]}))
    return worker,source,reviewer,decision


def test_review_reuse_rejects_changed_selection_threshold(tmp_path,monkeypatch):
    monkeypatch.setattr(run,'ROOT',tmp_path)
    worker,source,reviewer,decision=review_fixture(tmp_path,.4)
    with pytest.raises(ValueError,match='Incompatible'):
        run.adopt_review(worker,'condition',reviewer,decision,source)
    assert not list(worker.output.rglob('*.json'))


def test_identical_review_reuse_retains_source_hash_and_original_identity(tmp_path,monkeypatch):
    monkeypatch.setattr(run,'ROOT',tmp_path)
    worker,source,reviewer,decision=review_fixture(tmp_path,.3)
    run.adopt_review(worker,'condition',reviewer,decision,source)
    result=json.loads((worker.output/'reviews/sol/decision/condition.json').read_text())
    assert result['signature']!=result['original_signature']
    assert result['adopted_from']=='old/reviews/sol/decision/condition.json'
    assert len(result['adopted_sha256'])==64
