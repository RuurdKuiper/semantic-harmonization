from experiments.updated_edfs_20261125.common import key, score, parse_word, ROOT


def test_unknown_reference_codes_are_unscored_and_unavailable_gold_is_separate():
    labels={key('A','MDR'):'Narrow',key('B','MDR'):'Narrow',key('C','MDR'):'Exclude',key('X','MDR'):'Narrow'}
    unknown={key('U','MDR')};available={key(c,'MDR') for c in ['A','B','C','U']}
    records=[{'code':c,'vocabulary':'MDR','label':label} for c,label in [('A','Narrow'),('C','Narrow'),('U','Narrow')]]
    result=score(records,labels,available,unknown)
    assert (result['tp'],result['fp'],result['fn'])==(1,1,1)
    assert result['unavailable_narrow']==1 and result['fn_unclassified']==1
    assert result['unknown_predicted_narrow']==1
    assert result['precision']==.5 and result['recall']==.5


def test_word_parser_preserves_scope_and_handles_missing_colon():
    path=ROOT/'data/updated edfs/Single Organ Cutaneous Vasculitis (SOCV)/SOCV V.02.docx'
    values,metadata=parse_word(path)
    assert values['exclude_decision_rules'][0].startswith('EXCLUDE explicitly systemic')
    assert 'cryoglobulinemic' in values['exclude_decision_rules'][0]
    assert values['administrative_context']=='Variable role: Incident outcome'
    assert 'DO NOT infer the target condition' in values['exclude_decision_rules'][-1]


def test_new_leukemia_header_typo_is_normalized_without_rewriting_scope():
    values,_=parse_word(ROOT/'data/updated edfs/Leukemia/Leukemia V.02.docx')
    assert values['preferred_name']=='Leukemia'
    assert 'Prevalent outcome' in values['administrative_context']
    assert 'remission' in values['temporal_characteristics']
