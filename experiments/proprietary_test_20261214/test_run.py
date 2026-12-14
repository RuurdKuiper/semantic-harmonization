import json

import pandas as pd
import pytest

from experiments.proprietary_test_20261214 import run


def fixture_predictions(tmp_path,monkeypatch):
    monkeypatch.setattr(run,'VALIDATION',tmp_path)
    cases=['validation_a','validation_b']
    models={name:{'name':name,'model':name+'-fixed'} for name in ['jev','openai_decisions','gpt6_luna','gpt61_sol']}
    labels={('A','MDR'):'Narrow',('B','MDR'):'Exclude'}
    def reference(path):
        assert path.stem in cases,'A test phenotype entered model selection'
        return labels,set()
    monkeypatch.setattr(run,'references',reference)
    good=[{'code':'A','vocabulary':'MDR','label':'Narrow'}, {'code':'B','vocabulary':'MDR','label':'Exclude'}]
    bad=[{'code':'A','vocabulary':'MDR','label':'Exclude'}, {'code':'B','vocabulary':'MDR','label':'Narrow'}]
    def write(path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
    for case in cases:
        for model,records in [('jev',bad),('openai_decisions',good)]:
            write(tmp_path/'proprietary/decisions'/model/f'{case}.json',{'complete':True,'records':records})
        for reviewer,records in [('gpt6_luna',bad),('gpt61_sol',good)]:
            write(tmp_path/'proprietary/reviews'/reviewer/'openai_decisions'/f'{case}.json',
                {'complete':True,'records':records,'reviewer':models[reviewer]})
    corpus=pd.DataFrame({'code':['A','B'],'vocabulary':['MDR','MDR']})
    return corpus,{'cases':cases,'models':models}


def test_selection_recomputed_from_validation_predictions_not_summary_scores(tmp_path,monkeypatch):
    corpus,protocol=fixture_predictions(tmp_path,monkeypatch)
    # A misleading summary and unrelated test file cannot affect the choice.
    (tmp_path/'decision_selection.json').write_text('{"proprietary":{"name":"jev","score":999}}')
    (tmp_path/'test_results.json').write_text('{"favourite":"gpt6_luna"}')
    selected,_=run.select_from_validation(corpus,protocol)
    assert selected['decision']['name']=='openai_decisions'
    assert selected['reviewer']['name']=='gpt61_sol'


def test_incomplete_validation_prevents_freezing(tmp_path,monkeypatch):
    corpus,protocol=fixture_predictions(tmp_path,monkeypatch)
    path=tmp_path/'proprietary/reviews/gpt61_sol/openai_decisions/validation_b.json'
    value=json.loads(path.read_text());value['complete']=False;path.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='not complete'):run.select_from_validation(corpus,protocol)


def test_model_identity_change_prevents_freezing(tmp_path,monkeypatch):
    corpus,protocol=fixture_predictions(tmp_path,monkeypatch)
    path=tmp_path/'proprietary/reviews/gpt61_sol/openai_decisions/validation_b.json'
    value=json.loads(path.read_text());value['reviewer']['model']='moving-alias';path.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='identity mismatch'):run.select_from_validation(corpus,protocol)
