"""Final-study input selection and reference-only rescoring safeguards."""
from pathlib import Path

import pandas as pd
import pytest

from experiments.final_run_20261214.prepare import latest, version
from experiments.final_run_20261214.run import load_reference, metrics


@pytest.mark.parametrize('name', ['Ref-set-V0.2.csv', 'Ref-set V.02.csv', 'EDF_V02.docx', 'EDF v.02.docx'])
def test_version_two_spellings(name):
    assert version(Path(name)) == 2


def test_latest_rejects_ambiguous_source_and_accepts_unversioned_reference():
    assert latest([Path('Ref set.csv')]) == Path('Ref set.csv')
    assert latest([Path('Ref V.01.csv'), Path('Ref V0.2.csv')]) == Path('Ref V0.2.csv')
    with pytest.raises(ValueError, match='Ambiguous'):
        latest([Path('Ref V.02.csv'), Path('Other V02.csv')])


def test_reference_only_change_rescores_same_outputs_and_ignores_unlabeled_codes(tmp_path):
    reference = tmp_path/'reference.csv'
    reference.write_text('code,code_name,coding_system,tags\nA,first,MDR,Narrow\nB,unknown,MDR,\nC,third,MDR,Exclude\n')
    corpus = pd.DataFrame({'code': ['A', 'B', 'C'], 'vocabulary': ['MDR']*3, 'description': ['a', 'b', 'c']})
    records = [{'code': 'A', 'vocabulary': 'MDR', 'label': 'Narrow'},
               {'code': 'B', 'vocabulary': 'MDR', 'label': 'Narrow'},
               {'code': 'C', 'vocabulary': 'MDR', 'label': 'Exclude'}]
    _, gold = load_reference(reference)
    result = metrics(records, gold, corpus)
    assert result['tp'] == 1 and result['fp'] == 0
    assert result['unknown_predicted_narrow'] == 1
    reference.write_text(reference.read_text().replace('C,third,MDR,Exclude', 'C,third,MDR,Narrow'))
    _, revised_gold = load_reference(reference)
    revised = metrics(records, revised_gold, corpus)
    assert revised['tp'] == 1 and revised['fn'] == 1
    assert revised['fn_classified'] == 1 and revised['unknown_predicted_narrow'] == 1
