import pandas as pd
import pytest

from experiments.final_results_20261214.publish import select_comparator,f1_from_rp
from experiments.matthewman_2026.experiment import PHENOTYPES


def grid():
    rows=[]
    for model in ['a','b','c','d']:
        for subset in ['full','read']:
            for phenotype in PHENOTYPES:
                for epoch in [1,2,3]:
                    value=.8 if model=='a' else .2
                    if model=='b' and phenotype=='atopic_eczema':value=.99
                    rows.append({'model':model,'subset':subset,'phenotype':phenotype,'epoch':epoch,
                        'final_required_recall':value,'final_acceptable_precision':value})
    return pd.DataFrame(rows)


def test_comparator_selected_once_globally_not_per_phenotype():
    chosen,scores=select_comparator(grid())
    assert chosen=='a'
    assert scores['a']==pytest.approx(.8)


def test_f1_is_calculated_per_run_before_averaging():
    frame=pd.DataFrame({'final_required_recall':[.9,.1],'final_acceptable_precision':[.1,.9]})
    assert f1_from_rp(frame).f1.mean()==pytest.approx(.18)
    assert f1_from_rp(frame).f1.mean()!=pytest.approx(.5)


def test_incomplete_or_duplicate_published_grid_cannot_choose_comparator():
    frame=grid()
    with pytest.raises(ValueError,match='Incomplete'):select_comparator(frame.iloc[:-1])
    with pytest.raises(ValueError,match='Duplicate'):select_comparator(pd.concat([frame,frame.iloc[:1]]))
