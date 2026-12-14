from types import SimpleNamespace

import numpy as np
import pytest

from experiments.local_test_20261214.run import validate_discovery,validate_scores


def test_changed_edf_cannot_reuse_proprietary_discovery():
    edf=SimpleNamespace(preferred_name='Updated definition',synonyms=[])
    with pytest.raises(ValueError,match='different EDF'):
        validate_discovery({'text':'Old definition','candidates':[]},edf,set())


def test_changed_corpus_membership_cannot_reuse_discovery():
    edf=SimpleNamespace(preferred_name='Example',synonyms=[])
    record={'text':'Example','candidates':[{'code':'A','vocabulary':'MDR','available':True}]}
    with pytest.raises(ValueError,match='availability changed'):validate_discovery(record,edf,set())


def test_duplicate_discovery_candidates_rejected_before_inference():
    edf=SimpleNamespace(preferred_name='Example',synonyms=[])
    candidate={'code':'A','vocabulary':'MDR','available':True}
    with pytest.raises(ValueError,match='Duplicate'):
        validate_discovery({'text':'Example','candidates':[candidate,candidate]},edf,{('A','MDR')})


@pytest.mark.parametrize('bad',[np.array([np.nan,1.]),np.array([0.,2.]),np.array([0.])])
def test_corrupt_or_incompatible_score_arrays_rejected(bad):
    with pytest.raises(ValueError):validate_scores(np.array([0.,1.]),bad,2)


def test_verified_discovery_and_score_arrays_accepted():
    edf=SimpleNamespace(preferred_name='Example',synonyms=['Alternative'])
    validate_discovery({'text':'Example Alternative','candidates':[
        {'code':'A','vocabulary':'MDR','available':True},
        {'code':'B','vocabulary':'MDR','available':False}]},edf,{('A','MDR')})
    validate_scores(np.array([0.,1.]),np.array([.25,.75]),2)
