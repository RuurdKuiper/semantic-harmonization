import unittest
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import yaml
from experiments.pipeline_topology_20261126 import three_rounds
from src.data.loaders import EventDefinitionForm
from experiments.pipeline_topology_20261126.three_rounds import next_frontier
from experiments.pipeline_topology_20261126.collect_concepts import eligible


class ExpansionTests(unittest.TestCase):
    def test_ranking_hashes_are_created_and_preserved_on_resume(self):
        with TemporaryDirectory() as directory:
            root=Path(directory);original=root/'original';output=root/'followup'
            (original/'inputs').mkdir(parents=True)
            cfg={'retrieval':{'lexical_weights':[.35]}}
            (original/'inputs/proprietary_study.yaml').write_text(yaml.safe_dump(cfg))
            manifest={'corpus_sha256':'fixed-corpus'}
            edf=EventDefinitionForm(name='case',preferred_name='Myocarditis')
            worker=SimpleNamespace(config=cfg,corpus_hash=manifest['corpus_sha256'],edf=lambda name:edf)
            signature=three_rounds.TopologyStudy.source_signature(worker,'case')
            score=original/'proprietary/scores'/f'case_{signature}.npz'
            score.parent.mkdir(parents=True);score.write_bytes(b'frozen ranking')
            with patch.multiple(three_rounds,ROOT=root,ORIGINAL=original,OUT=output,CASES=['case']), \
                    patch.object(three_rounds,'load_edf',return_value=edf):
                three_rounds.freeze_ranking_scores(manifest)
                path=output/'ranking_score_hashes.json';saved=path.read_bytes()
                self.assertEqual(json.loads(saved),{str(score.relative_to(root)):three_rounds.sha(score)})
                three_rounds.freeze_ranking_scores(manifest)
                self.assertEqual(path.read_bytes(),saved)
                score.write_bytes(b'changed ranking')
                with self.assertRaisesRegex(ValueError,'Frozen ranking scores changed'):
                    three_rounds.freeze_ranking_scores(manifest)
                self.assertEqual(path.read_bytes(),saved)
                score.unlink()
                with self.assertRaises(FileNotFoundError):
                    three_rounds.freeze_ranking_scores(manifest)
                self.assertEqual(path.read_bytes(),saved)

    def test_frontier_deduplicates_and_does_not_reexpand_cycles(self):
        response=[{'cui':'C1'},{'cui':'C2'},{'cui':'C2'},{'cui':'C3'}]
        self.assertEqual(next_frontier(response,{'C1','C2'}),['C3'])
        self.assertEqual(next_frontier(response,{'C1','C2','C3'}),[])

    def test_unavailable_intermediate_concept_can_still_lead_to_children(self):
        response=[{'cui':'C2','semanticTypes':['T047'],'sourceConcepts':[]}]
        kept=eligible(response,['T170'])
        self.assertEqual(next_frontier(kept,{'C1'}),['C2'])


if __name__=='__main__':unittest.main()
