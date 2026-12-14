import pandas as pd

from experiments.benchmark_refresh_20261214.run import project_candidates,browser_key


def test_browser_case_is_preserved_in_parallel_candidate_identity():
    assert browser_key('H33..','CPRD')!=browser_key('h33..','CPRD')


def test_projection_requires_available_native_alias_and_corpus_membership():
    corpus=pd.DataFrame({'code':['H33..','^ESCT1'],'vocabulary':['CPRD','CPRD']})
    aliases={'H33..':[('H33..','RCD2')],'^ESCT1':[('123','SNOMEDCT_US')],
        'not-in-scope':[('123','SNOMEDCT_US')]}
    candidates=[{'code':'H33..','vocabulary':'RCD2','available':True},
        {'code':'123','vocabulary':'SNOMEDCT_US','available':False}]
    found=project_candidates(candidates,aliases,corpus)
    assert [r['code'] for r in found]==['H33..']
    candidates[1]['available']=True
    found=project_candidates(candidates,aliases,corpus)
    assert {r['code'] for r in found}=={'H33..','^ESCT1'}
    assert all(r['available'] for r in found)


def test_two_browser_identifiers_for_one_native_concept_are_both_candidates():
    corpus=pd.DataFrame({'code':['ABC','abc'],'vocabulary':['CPRD','CPRD']})
    aliases={'ABC':[('123','SNOMEDCT_US')],'abc':[('123','SNOMEDCT_US')]}
    found=project_candidates([{'code':'123','vocabulary':'SNOMEDCT_US','available':True}],aliases,corpus)
    assert {r['code'] for r in found}=={'ABC','abc'}
    assert all('label' not in r for r in found),'Links must never assign a clinical label'
