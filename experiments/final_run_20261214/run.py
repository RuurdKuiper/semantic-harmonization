"""Resumable proprietary-only refresh using the historical scientific implementation."""
import argparse
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from types import SimpleNamespace
import uuid

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')

import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv

from experiments.final_run_20261214.prepare import ROOT, OUT, immutable_text, prepare
from experiments.pipeline_design import study as module
from experiments.pipeline_design.study import Study, fingerprint, save_json
from experiments.pipeline_design.parallel_benchmark import locked, redact
from experiments.updated_edfs_20261125.common import references, score, sha, key
from experiments.updated_edfs_20261125.run_new import validate_records

PHASES = ('retrieval', 'decisions', 'review', 'mapping', 'freeze', 'test', 'benchmark')
CONTEXT = {'phenotype': None, 'stage': None, 'output': None}
BASE_LOADER = module.load_aesi_dataset
BASE_ENCODER = module.create_embedding_model
MINILM = 'sentence-transformers/all-MiniLM-L6-v2'
MINILM_REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'


def now():
    return datetime.now(timezone.utc).isoformat()


def load_reference(path):
    codes, gold = BASE_LOADER(path)
    labels, unknown = references(path)
    gold.attrs.update(labels=labels, unknown=unknown)
    return codes, gold


def metrics(records, gold, corpus):
    labels = gold.attrs.get('labels')
    if labels is None:
        labels = {key(r.code, r.vocabulary): r.label for r in gold.itertuples()}
    available = {key(c, v) for c, v in corpus[['code', 'vocabulary']].itertuples(index=False, name=None)}
    return score(records, labels, available, gold.attrs.get('unknown', set()))


def encoder(provider, model, **kwargs):
    if provider == 'local' and model == MINILM:
        path = ROOT/'.model-cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots'/MINILM_REVISION
        if not path.is_dir():
            raise ValueError('Pinned MiniLM snapshot missing; do not silently download a moving revision.')
        return BASE_ENCODER(provider, str(path), **kwargs)
    return BASE_ENCODER(provider, model, **kwargs)


class FinalStudy(Study):
    def source_signature(self, name):
        return fingerprint({'original': super().source_signature(name),
                            'refresh_runner_sha256': sha(__file__),
                            'model_lock_sha256': sha(OUT/'model_lock.json')})

    def scores(self, name):
        if hasattr(self, 'external_source'):
            return super().scores(name)
        # Reuse updated-EDF retrieval scores only when the exact original
        # signature, wording and ordered corpus match. No labels are reused.
        target = self.output/'scores'/f'{name}_{self.source_signature(name)}.npz'
        if target.exists():
            with np.load(target) as arrays:
                return arrays['lexical'], arrays['embedding']
        topology = ROOT/'results/experiments/pipeline_topology_20261126'
        manifest_path = topology/'manifest.json'
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            item = manifest['cases'].get(name)
            if item:
                old_edf = ROOT/item['normalized_edf']
                cfg = yaml.safe_load((topology/'inputs/local_study.yaml').read_text())
                same_edf = yaml.safe_load(old_edf.read_text()) == yaml.safe_load(
                    (ROOT/self.base.paths.edf_dir/f'{name}.yaml').read_text())
                old_corpus = pd.read_parquet(ROOT/manifest['corpus_source'])
                columns = ['code', 'vocabulary', 'description']
                same_corpus = old_corpus[columns].reset_index(drop=True).equals(
                    self.load_corpus()[columns].reset_index(drop=True))
                old_signature = fingerprint({'corpus': manifest['corpus_sha256'],
                    'edf': asdict(self.edf(name)), 'retrieval': cfg['retrieval'],
                    'runner_sha256': sha(ROOT/'experiments/pipeline_topology_20261126/run.py')})
                source = topology/'local/scores'/f'{name}_{old_signature}.npz'
                if same_edf and same_corpus and source.exists():
                    import shutil
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
                    save_json(target.with_suffix('.reuse.json'), {
                        'source': str(source.relative_to(ROOT)), 'sha256': sha(source),
                        'checks': 'Exact EDF fields, corpus order/descriptions and source signature'})
                    print(f'[scores] Reused verified updated-EDF MiniLM/BM25 scores: {name}', flush=True)
                    with np.load(target) as arrays:
                        return arrays['lexical'], arrays['embedding']
        return super().scores(name)

    def classify(self, name, competitor, weight):
        if competitor['provider'] not in {'jev', 'openai_decisions'}:
            raise ValueError('This refresh is proprietary-only; local inference is deferred.')
        CONTEXT.update(phenotype=name, stage='decision', output=str(self.output))
        return super().classify(name, competitor, weight)

    def review_case(self, name, competitor, decision):
        if competitor['provider'] != 'openai':
            raise ValueError('Local review is deferred.')
        CONTEXT.update(phenotype=name, stage='review', output=str(self.output))
        return super().review_case(name, competitor, decision)


def install_audit():
    import openai
    import src.llm.client as clients
    import src.llm.classify as classification
    import src.llm.decisions as decisions

    def record(provider, requested, response):
        returned = response.get('model') if isinstance(response, dict) else getattr(response, 'model', None)
        usage = response.get('usage') if isinstance(response, dict) else getattr(response, 'usage', None)
        if hasattr(usage, 'model_dump'):
            usage = usage.model_dump()
        save_json(OUT/'api_audit'/f'{uuid.uuid4().hex}.json', {
            'timestamp_utc': now(), **CONTEXT, 'provider': provider,
            'requested_model': requested, 'returned_model': returned, 'usage': usage,
            'request_id': response.get('request_id') if isinstance(response, dict) else getattr(response, '_request_id', None),
            'system_fingerprint': getattr(response, 'system_fingerprint', None)})
        if returned and returned != requested:
            raise ValueError(f'Provider model changed: requested {requested}, returned {returned}; review lock before resuming.')
        if provider == 'jev' and not returned:
            raise ValueError('Jev did not report a resolved model ID; cannot verify pin.')

    original_jev = classification.call_jev_decisions
    def jev(*args, **kwargs):
        response = original_jev(*args, **kwargs)
        record('jev', kwargs.get('model'), response)
        return response
    classification.call_jev_decisions = jev

    client = openai.OpenAI(timeout=120., max_retries=2)
    class AuditedClient:
        def __init__(self, base):
            self.base = base
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        def create(self, **kwargs):
            response = self.base.chat.completions.create(**kwargs)
            record('openai', kwargs['model'], response)
            return response
        def with_options(self, **kwargs):
            return AuditedClient(self.base.with_options(**kwargs))
        def post(self, path, **kwargs):
            response = self.base.post(path, **kwargs)
            record('openai_decisions', kwargs['body']['model'], response)
            return response
    clients._get_openai_client = lambda: AuditedClient(client)
    decisions._get_openai_client = clients._get_openai_client
    original_classify = module.llm_classify
    def strict(candidates, *args, **kwargs):
        result = original_classify(candidates, *args, **kwargs)
        validate_records([asdict(r) for r in result], [asdict(c) for c in candidates])
        return result
    module.llm_classify = strict


def lock_models():
    receipt = json.loads((ROOT/'.model-cache/model_revisions.json').read_text())
    value = {
        'verified_date': '2026-12-14', 'jev': 'jev-1.14.0',
        'openai_decision': 'gpt-6-luna', 'openai_reviewers': ['gpt-6-luna', 'gpt-6.1-sol'],
        'openai_snapshot_note': 'Provider model catalog and model documentation expose these IDs; no dated replacement ID was listed. Returned IDs and system fingerprints are archived. Hosted weight immutability cannot be independently guaranteed.',
        'minilm': {'repository': MINILM, 'revision': MINILM_REVISION},
        'deferred_local_models': {k: v['revision'] for k, v in receipt.items() if k in {'kirp/jpt-4b', 'mlx-community/Qwen3.5-9B-8bit'}},
        'embedding_extension': 'text-embedding-3-large',
        'sources': ['https://docs.typesafe.ai/models', 'https://docs.typesafe.ai/changelog',
                    'https://developers.openai.com/api/docs/models/gpt-6-luna',
                    'https://developers.openai.com/api/docs/models/gpt-6.1-sol']}
    immutable_text(OUT/'model_lock.json', json.dumps(value, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=(*PHASES, 'all'), default='all')
    args = parser.parse_args()
    load_dotenv(ROOT/'.env')
    os.environ.setdefault('HF_HOME', str(ROOT/'.model-cache/huggingface'))
    prepare()
    lock_models()
    protocol = {'runner_sha256': sha(__file__), 'study_sha256': sha(module.__file__),
                'manifest_sha256': sha(OUT/'manifest.json'), 'config_sha256': sha(OUT/'study.yaml'),
                'model_lock_sha256': sha(OUT/'model_lock.json'), 'scope': 'proprietary_only'}
    immutable_text(OUT/'protocol.json', json.dumps(protocol, indent=2))
    module.BRANCHES = ('proprietary',)
    module.Study = FinalStudy
    module.load_aesi_dataset = load_reference
    module.confusion_metrics = metrics
    module.create_embedding_model = encoder
    install_audit()
    with locked(OUT/'worker.lock', blocking=False):
        config = yaml.safe_load((OUT/'study.yaml').read_text())
        worker = FinalStudy(config)
        for phase in PHASES if args.phase == 'all' else (args.phase,):
            save_json(OUT/'status.json', {'status': 'running', 'phase': phase, 'pid': os.getpid(), 'updated_at': now()})
            print(f'=== Final proprietary refresh: {phase} ===', flush=True)
            try:
                if phase == 'freeze' and (worker.output/'frozen_pipelines.json').exists():
                    worker.frozen()
                else:
                    getattr(worker, phase)()
            except Exception as exc:
                save_json(OUT/'status.json', {'status': 'incomplete', 'phase': phase,
                    'error_type': type(exc).__name__, 'error': redact(str(exc))[:1000], 'updated_at': now()})
                raise
            save_json(OUT/'status.json', {'status': 'complete', 'phase': phase, 'updated_at': now()})


if __name__ == '__main__':
    main()
