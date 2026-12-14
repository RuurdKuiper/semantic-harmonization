import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
from dataclasses import asdict
import json
import numpy as np
import pandas as pd
from experiments.pipeline_topology_20261126.common import cui_of_id, normalize_peregrine, concept_text, key, score
from experiments.pipeline_topology_20261126.collect_concepts import eligible
from src.data.loaders import EventDefinitionForm


class ProtocolTests(unittest.TestCase):
    def test_read_padding_restoration_never_maps_unrelated_identifiers(self):
        from experiments.pipeline_topology_20261126.review_identifiers import restore_read_padding
        response={'classifications':[{'code':'G384','vocabulary':'RCD2','label':'Exclude'},
            {'code':'G384X','vocabulary':'RCD2','label':'Narrow'},
            {'code':'410.x2','vocabulary':'ICD9CM','label':'Narrow'}]}
        changes=restore_read_padding(response,[('G384.','RCD2'),('415.11','ICD9CM')])
        self.assertEqual(len(changes),1)
        self.assertEqual([r['code'] for r in response['classifications']],['G384.','G384X','410.x2'])
        self.assertEqual([r['label'] for r in response['classifications']],['Exclude','Narrow','Narrow'])
        exact={'classifications':[{'code':'G384','vocabulary':'RCD2'}]}
        self.assertEqual(restore_read_padding(exact,[('G384','RCD2'),('G384.','RCD2')]),[])

    def test_review_cache_changes_with_definition_candidate_or_model(self):
        from copy import deepcopy
        from experiments.pipeline_topology_20261126.run_cached_local import identity
        from experiments.pipeline_design.study import fingerprint
        from src.llm.classify import ClassifiedCandidate
        edf=EventDefinitionForm(name='x',preferred_name='Myocarditis',definition='Acute disease only')
        batch=[ClassifiedCandidate('I51.4','Myocarditis','ICD10CM','Narrow',.2,'initial')]
        settings={'model':'qwen','thinking_budget':1024};implementation={'model_revision':'pinned'}
        original=fingerprint(identity(batch,edf,settings,implementation))
        self.assertEqual(original,fingerprint(identity(deepcopy(batch),deepcopy(edf),dict(settings),dict(implementation))))
        changed=deepcopy(edf);changed.definition='Acute and chronic disease'
        self.assertNotEqual(original,fingerprint(identity(batch,changed,settings,implementation)))
        changed_batch=deepcopy(batch);changed_batch[0].description='History of myocarditis'
        self.assertNotEqual(original,fingerprint(identity(changed_batch,edf,settings,implementation)))
        self.assertNotEqual(original,fingerprint(identity(batch,edf,settings,{'model_revision':'new'})))

    def test_discovery_does_not_leak_reference_or_anchor_codes(self):
        edf = EventDefinitionForm(name='x', preferred_name='Myocarditis', synonyms=['Myocarditis','Carditis'],
            definition='Includes disease X', exclude_decision_rules=['Exclude cancer'], candidate_anchor_codes=['I51.4'])
        self.assertEqual(concept_text(edf), 'Myocarditis\nCarditis')
        self.assertEqual(cui_of_id('27059'), 'C0027059')
        self.assertEqual(normalize_peregrine('Guillain–Barré\nsyndrome'), 'Guillain-Barre syndrome')

    def test_frontend_semantic_type_filter(self):
        concepts = [{'cui':'a','semanticTypes':['T170']}, {'cui':'b','semanticTypes':['T170','T047']}, {'cui':'c','semanticTypes':[]}]
        self.assertEqual([c['cui'] for c in eligible(concepts, ['T170'])], ['b'])

    def test_available_recall_and_missing_candidate_split(self):
        a,b,c,d = [(x,'ICD10CM') for x in ['A1','A2','A3','A4']]
        labels = {a:'Narrow', b:'Narrow', c:'Narrow', d:'Narrow'}
        results = [dict(code='A1', vocabulary='ICD10CM', label='Narrow'), dict(code='A2', vocabulary='ICD10CM', label='Exclude')]
        metrics = score(results, labels, {a,b,c})
        self.assertEqual(metrics['available_narrow'], 3)
        self.assertEqual(metrics['unavailable_narrow'], 1)
        self.assertAlmostEqual(metrics['recall'], 1/3)
        self.assertEqual((metrics['fn_classified'],metrics['fn_unclassified']), (1,1))

    def test_union_classifies_all_extra_codes_past_ranking_stop_once(self):
        from experiments.pipeline_topology_20261126 import run
        from src.llm.classify import ClassifiedCandidate
        with TemporaryDirectory() as directory:
            root=Path(directory); (root/'codemapper').mkdir()
            (root/'codemapper/x.json').write_text(json.dumps({'candidates':[
                {'code':'A1','vocabulary':'ICD10CM','available':True},
                {'code':'A3','vocabulary':'ICD10CM','available':True},
                {'code':'A3','vocabulary':'ICD10CM','available':True},
                {'code':'A4','vocabulary':'ICD10CM','available':False}]}))
            first=asdict(ClassifiedCandidate('A1','first','ICD10CM','Narrow',.9,'ok'))
            baseline={'signature':'fixed','records':[first],'competitor':{'name':'test','provider':'jpt','model':'test'},
                'model_seconds':1.,'stop_reason':'adaptive_zero_narrow'}
            frame=pd.DataFrame({'code':['A1','A2','A3'],'description':['first','second','third'],'vocabulary':['ICD10CM']*3})
            worker=SimpleNamespace(output=root/'local',branch='local',corpus=frame,
                row_by_key={(c,'ICD10CM'):i for i,c in enumerate(frame.code)},config={'classification':{'batch_size':20}},
                ordered_candidates=lambda *a:(np.arange(3),np.array([1.,.5,.1]),np.ones(3),np.ones(3)),
                _request=lambda:None,edf=lambda *a:None)
            def classify(batch,*a,**k):
                return [ClassifiedCandidate(x.code,x.description,x.vocabulary,'Exclude',.8,'ok') for x in batch]
            with patch.object(run,'OUT',root), patch.object(run.study_module,'llm_classify',side_effect=classify) as call:
                result=run.TopologyStudy.parallel_decisions(worker,'x',baseline,.5)
            self.assertEqual([r['code'] for r in result['records']],['A1','A3'])
            self.assertEqual(result['records'][0],first)
            self.assertEqual(result['codemapper_extra'],1)
            self.assertEqual(call.call_count,1)


if __name__ == '__main__': unittest.main()
