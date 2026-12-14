"""Resumable 2x2 comparison; never invokes manuscript/selection generators."""
import argparse
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from types import SimpleNamespace
from time import perf_counter

from dotenv import load_dotenv
import numpy as np
import pandas as pd
import yaml

import experiments.pipeline_design.study as study_module
from experiments.pipeline_design.study import Study, fingerprint, normalize, runtime_manifest
from experiments.pipeline_design.embedding_cache import cached_queries, cosine_scores, atomic_npz
from experiments.pipeline_topology_20261126.common import (
    ROOT, OUT, CASES, STUDY, prepare, corpus, key, references, score, sha, save_json,
)
from experiments.updated_edfs_20261125.run_new import validate_records
from src.retrieval.lexical import build_lexical_index, score_lexical
from src.retrieval.hybrid import HybridCandidate
from src.llm.model_paths import release_local_models


def now(): return datetime.now(timezone.utc).isoformat()


class TopologyStudy(Study):
    def source_signature(self, name):
        return fingerprint({'corpus': self.corpus_hash, 'edf': asdict(self.edf(name)),
            'retrieval': self.config['retrieval'], 'runner_sha256': sha(__file__)})

    def scores(self, name):
        if self.branch == 'local': return super().scores(name)
        path = self.output/'scores'/f'{name}_{self.source_signature(name)}.npz'
        if path.exists():
            with np.load(path) as d: return d['lexical'], d['embedding']
        if self.lexical_indexes is None:
            self.lexical_indexes = {v: build_lexical_index(self.corpus[self.corpus.vocabulary == v])
                for v in self.base.retrieval.vocabularies}
        edf = self.edf(name); lexical = np.zeros(len(self.corpus))
        for v, index in self.lexical_indexes.items():
            mask = self.corpus.vocabulary == v
            lexical[mask] = score_lexical(edf.to_lexical_query(), index, int(mask.sum()))
        queries = cached_queries({name: edf.to_embedding_query()}, self.output/'queries',
            self.embedding_settings, self.embedding_client)
        embedding = cosine_scores(self.vector_folders, queries)[:, 0]
        lexical, embedding = normalize(lexical), normalize(embedding)
        atomic_npz(path, lexical=lexical, embedding=embedding)
        return lexical, embedding

    def parallel_decisions(self, name, baseline, weight):
        """Same ranked prefix + every available CodeMapper code, once each.

        The ranking stream keeps its own stopping rule. CodeMapper candidates
        never reset it or get dropped at that boundary. Common candidate labels
        are reused to hold the decision stage constant across architectures.
        """
        cm = json.loads((OUT/'codemapper'/f'{name}.json').read_text())
        path = self.output/'decisions'/f'{self.branch}_parallel'/f'{name}.json'
        signature = fingerprint({'baseline': baseline['signature'], 'codemapper': sha(OUT/'codemapper'/f'{name}.json'),
            'rule': 'ranked-prefix-union-all-available-cm-v1'})
        previous = json.loads(path.read_text()) if path.exists() else {}
        if previous and previous['signature'] != signature: raise ValueError('Changed parallel inputs')
        if previous.get('complete'): return previous
        common = {key(r['code'], r['vocabulary']) for r in baseline['records']}
        cm_keys = {key(r['code'], r['vocabulary']) for r in cm['candidates'] if r['available']}
        extras = cm_keys-common
        order, scores, lexical, embedding = self.ordered_candidates(name, weight)
        ranks = np.empty(len(order), dtype=int); ranks[order] = np.arange(1, len(order)+1)
        indexes = sorted((self.row_by_key[k] for k in extras), key=lambda i: ranks[i])
        candidates = [HybridCandidate(rank=int(ranks[i]), code=self.corpus.iloc[i].code,
            vocabulary=self.corpus.iloc[i].vocabulary, description=self.corpus.iloc[i].description,
            score=float(scores[i]), lexical_score=float(lexical[i]), embedding_score=float(embedding[i])) for i in indexes]
        records = previous.get('extra_records', []); timings = previous.get('extra_batch_seconds', [])
        size = self.config['classification']['batch_size']
        for start in range(len(records), len(candidates), size):
            batch = candidates[start:start+size]; self._request(); began = perf_counter()
            print(f'[parallel/{self.branch}] {name}: extra {start+1}--{start+len(batch)} of {len(candidates)}', flush=True)
            results = study_module.llm_classify(batch, self.edf(name), provider=baseline['competitor']['provider'],
                model=baseline['competitor']['model'], batch_size=size, max_retries=3, use_possible_category=False)
            records += [asdict(r) for r in results]; timings.append(perf_counter()-began)
            save_json(path, {'signature': signature, 'extra_records': records, 'extra_batch_seconds': timings, 'complete': False})
        merged = deepcopy(baseline['records']) + records
        if {key(r['code'], r['vocabulary']) for r in merged} != common|cm_keys:
            raise ValueError('Parallel candidate union mismatch')
        result = {**baseline, 'signature': signature, 'records': merged, 'extra_records': records,
            'extra_batch_seconds': timings, 'complete': True,
            'competitor': {**baseline['competitor'], 'name': self.branch+'_parallel'},
            'codemapper_available': len(cm_keys), 'codemapper_overlap': len(common & cm_keys),
            'codemapper_extra': len(extras), 'model_seconds': baseline['model_seconds']+sum(timings),
            'ranking_stop_reason': baseline['stop_reason'], 'stop_reason': 'ranking_prefix_plus_all_codemapper'}
        save_json(path, result)
        return result


def install_strict_classification():
    original = study_module.llm_classify
    def strict(candidates, *args, **kwargs):
        requested = [asdict(r) for r in candidates]
        results = original(candidates, *args, **kwargs)
        # Preserve successful answers if a provider omitted a code. Retry the
        # original batch context; never turn a synthetic fallback into a label.
        good = {(r.code,r.vocabulary): r for r in results
            if r.label in {'Narrow','Exclude'} and not r.explanation.startswith('No classification returned')}
        expected = {(r.code,r.vocabulary) for r in candidates}
        for _ in range(2):
            if set(good) == expected: break
            for r in original(candidates, *args, **kwargs):
                if (r.code,r.vocabulary) not in good and r.label in {'Narrow','Exclude'} and not r.explanation.startswith('No classification returned'):
                    good[(r.code,r.vocabulary)] = r
        ordered = [good[(r.code,r.vocabulary)] for r in candidates if (r.code,r.vocabulary) in good]
        validate_records([asdict(r) for r in ordered], requested)
        return ordered
    study_module.llm_classify = strict


def install_audit(worker):
    import openai
    import src.llm.client as clients
    import src.llm.classify as classification
    folder = worker.output/'api_audit'; folder.mkdir(parents=True, exist_ok=True)
    counter = len(list(folder.glob('*.json')))
    def record(provider, requested, response):
        nonlocal counter
        counter += 1
        model = response.get('model') if isinstance(response, dict) else getattr(response, 'model', None)
        usage = response.get('usage') if isinstance(response, dict) else getattr(response, 'usage', None)
        if hasattr(usage, 'model_dump'): usage = usage.model_dump()
        save_json(folder/f'{counter:06d}.json', {'timestamp_utc': now(), 'phenotype': worker.current_case,
            'stage': worker.current_stage, 'provider': provider, 'requested_model': requested, 'returned_model': model,
            'usage': usage, 'request_id': response.get('request_id') if isinstance(response,dict) else getattr(response,'_request_id',None)})
    original = classification.call_jev_decisions
    def jev(*args, **kwargs):
        response = original(*args, **kwargs); record('jev', kwargs.get('model'), response); return response
    classification.call_jev_decisions = jev
    client = openai.OpenAI(timeout=120., max_retries=2)
    def create(*args, **kwargs):
        response = client.chat.completions.create(*args, **kwargs); record('openai', kwargs.get('model'), response); return response
    clients._get_openai_client = lambda: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def build_worker(branch, manifest):
    frozen = json.loads((STUDY/'frozen_pipelines.json').read_text())
    cfg = yaml.safe_load((ROOT/'experiments/pipeline_design/config.yaml').read_text())
    output = OUT/branch
    cfg.update(output_dir=str(output.relative_to(ROOT)), validation_edfs=CASES, test_edfs=[])
    cfg['classification'] = frozen['classification']; cfg['review'] = frozen['review']
    cfg['retrieval'] = deepcopy(frozen['retrieval_selection']['retrieval'])
    weight = .5 if branch == 'local' else .35
    if branch == 'proprietary':
        cfg['retrieval'].update(embedding_provider='openai', embedding_model='text-embedding-3-large', embedding_dimensions=3072)
    cfg['retrieval']['lexical_weights'] = [weight]
    base = yaml.safe_load((ROOT/'configs/codemapper_experiment.yaml').read_text())
    base['paths']['edf_dir'] = str((OUT/'inputs/edfs').relative_to(ROOT))
    base['paths']['results_dir'] = str(output.relative_to(ROOT))
    base['paths']['aesi_datasets'] = {k:v['reference_source'] for k,v in manifest['cases'].items()}
    base['codemapper']['enabled'] = False
    path = OUT/'inputs'/f'{branch}_pipeline.yaml'; path.write_text(yaml.safe_dump(base, sort_keys=False))
    cfg['base_pipeline_config'] = str(path.relative_to(ROOT))
    (OUT/'inputs'/f'{branch}_study.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    worker = TopologyStudy(cfg); worker.branch = branch
    worker.corpus, worker.available = corpus(); worker.corpus_hash = manifest['corpus_sha256']
    worker.row_by_key = {key(c,v): i for i,(c,v) in enumerate(worker.corpus[['code','vocabulary']].itertuples(index=False,name=None))}
    worker.current_case = None; worker.current_stage = None
    if branch == 'proprietary':
        worker.embedding_settings = yaml.safe_load((ROOT/'experiments/pipeline_design/embedding_comparison.yaml').read_text())['embedding']
        worker.vector_folders = []
        for v in worker.base.retrieval.vocabularies:
            folder = ROOT/'data/codes/embeddings/openai_text-embedding-3-large_3072_resumable'/v
            state = json.loads((folder/'state.json').read_text()); rows = pd.read_parquet(folder/'rows.parquet')
            expected = worker.corpus[worker.corpus.vocabulary == v]
            if not state['complete'] or state['dimensions'] != 3072 or state['model'] != 'text-embedding-3-large' or list(rows[['code','vocabulary','description']].itertuples(index=False,name=None)) != list(expected[['code','vocabulary','description']].itertuples(index=False,name=None)):
                raise ValueError('Cached corpus embeddings mismatch; no re-embedding')
            worker.vector_folders.append(folder)
        import openai
        worker.embedding_client = openai.OpenAI(timeout=120., max_retries=2)
        install_audit(worker)
    return worker, weight


def export_metrics(worker, manifest, classifier, reviewer):
    metrics = []; coverage = []
    for name in CASES:
        p = worker.output/'decisions'/classifier['name']/f'{name}.json'
        q = worker.output/'decisions'/f'{worker.branch}_parallel'/f'{name}.json'
        if not p.exists() or not q.exists(): continue
        linear = json.loads(p.read_text()); parallel = json.loads(q.read_text())
        labels, unknown = references(ROOT/manifest['cases'][name]['reference_source'])
        positives = {k for k,v in labels.items() if v == 'Narrow'} & worker.available
        cm = json.loads((OUT/'codemapper'/f'{name}.json').read_text())
        cmkeys = {key(r['code'],r['vocabulary']) for r in cm['candidates'] if r['available']}
        ranked = {key(r['code'],r['vocabulary']) for r in linear['records']}
        coverage.append({'phenotype': name, 'branch': worker.branch, 'available_narrow': len(positives),
            'ranking_candidates': len(ranked), 'codemapper_candidates': len(cmkeys), 'overlap_candidates': len(ranked&cmkeys),
            'extra_candidates': len(cmkeys-ranked), 'ranking_retrieved_narrow': len(ranked&positives),
            'codemapper_retrieved_narrow': len(cmkeys&positives), 'extra_retrieved_narrow': len((cmkeys-ranked)&positives),
            'union_retrieved_narrow': len((cmkeys|ranked)&positives), 'ranking_stop_reason': linear['stop_reason']})
        for topology, decision in [('linear',linear),('parallel',parallel)]:
            if not decision.get('complete'): continue
            for stage in ['initial','review']:
                if stage == 'review':
                    path = worker.output/'reviews'/reviewer['name']/decision['competitor']['name']/f'{name}.json'
                    if not path.exists(): continue
                    result = json.loads(path.read_text())
                    if not result.get('complete'): continue
                else: result = decision
                validate_records(result['records'], decision['records'])
                metrics.append({'phenotype': name, 'branch': worker.branch, 'topology': topology, 'stage': stage,
                    'reviewed': result.get('reviewed',0), 'labels_changed': result.get('labels_changed',0),
                    'decision_seconds': decision['model_seconds'], 'review_seconds': result.get('model_seconds',0) if stage == 'review' else 0,
                    **score(result['records'], labels, worker.available, unknown)})
                folder = worker.output/'exports'; folder.mkdir(exist_ok=True)
                pd.DataFrame(result['records']).to_csv(folder/f'{name}_{topology}_{stage}.csv', index=False)
    if metrics: pd.DataFrame(metrics).to_csv(worker.output/'metrics.csv', index=False)
    if coverage: pd.DataFrame(coverage).to_csv(worker.output/'candidate_coverage.csv', index=False)
    return metrics


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--branch', choices=['local','proprietary'], required=True)
    args = parser.parse_args(); load_dotenv(ROOT/'.env')
    # Ensure local inference uses prepared weights, never an env-provided JPT server.
    if args.branch == 'local':
        os.environ.pop('JPT_API_URL', None)
        os.environ['LOCAL_RESPONSE_DIR'] = str(OUT/'local/local_response_audit')
    os.environ.setdefault('HF_HOME', str(ROOT/'.model-cache/huggingface'))
    os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
    manifest = prepare()
    for name in CASES:
        if not (OUT/'codemapper'/f'{name}.json').exists(): raise ValueError('Collect actual CodeMapper candidates first')
    worker, weight = build_worker(args.branch, manifest)
    classifier = {'name':'jpt4b','provider':'jpt','model':'kirp/jpt-4b','branch':'local'} if args.branch == 'local' else {
        'name':'jev','provider':'jev','model':'jev-1.14.0','branch':'proprietary'}
    reviewer = {'name':'qwen35_9b_8bit','provider':'mlx','model':'mlx-community/Qwen3.5-9B-8bit','branch':'local'} if args.branch == 'local' else {
        'name':'gpt6_luna','provider':'openai','model':'gpt-6-luna','branch':'proprietary'}
    protocol = {'cases': CASES, 'classifier': classifier, 'reviewer': reviewer, 'lexical_weight': weight,
        'retrieval': worker.config['retrieval'], 'classification': worker.config['classification'], 'review':worker.config['review'],
        'corpus_sha256': worker.corpus_hash, 'runner_sha256':sha(__file__), 'runtime':runtime_manifest(),
        'discovery': 'Peregrine over names/synonyms; all retained CUIs; one narrower-concept round; no manual selection or Jev loop',
        'merge': 'Same baseline ranked prefix, union all available CodeMapper codes; deduplicate and reuse common preliminary decisions',
        'review_policy': 'Independently select up to 300 lowest-confidence candidates in each union; same settings',
        'evaluation': 'Updated reference sets, Narrow positives available in original study dictionary; no selection on outcomes',
        'hosted_dependency': 'Both parallel arms use hosted VAC4EU CodeMapper; local denotes the three model steps only'}
    path = worker.output/'protocol.json'
    if path.exists() and json.loads(path.read_text()) != protocol: raise ValueError('Changed protocol; use new outputs')
    save_json(path, protocol)
    install_strict_classification()
    try:
        # All decisions before loading the larger reviewer avoids competing GPU weights.
        for name in CASES:
            worker.current_case = name; worker.current_stage = 'decisions'
            save_json(worker.output/'status.json', {'status':'running','phase':'decisions','phenotype':name,'updated_utc':now()})
            decision = worker.classify(name, classifier, weight)
            worker.current_stage = 'parallel_extra_decisions'
            worker.parallel_decisions(name, decision, weight)
            export_metrics(worker, manifest, classifier, reviewer)
        worker.encoder = None; worker.index = None
        release_local_models()
        for name in CASES:
            worker.current_case = name
            for topology, cname in [('linear',classifier['name']),('parallel',args.branch+'_parallel')]:
                folder = worker.output/'decisions'/cname/f'{name}.json'
                decision = json.loads(folder.read_text()); worker.current_stage = topology+'_review'
                save_json(worker.output/'status.json', {'status':'running','phase':worker.current_stage,'phenotype':name,'updated_utc':now()})
                worker.review_case(name, reviewer, decision)
                export_metrics(worker, manifest, classifier, reviewer)
        metrics = export_metrics(worker, manifest, classifier, reviewer)
        if len(metrics) != 28: raise ValueError('Incomplete 7 x 2 x 2 results')
        save_json(worker.output/'status.json', {'status':'complete','metric_rows':len(metrics),'updated_utc':now()})
    except Exception as exc:
        save_json(worker.output/'status.json', {'status':'incomplete','phase':worker.current_stage,
            'phenotype':worker.current_case,'error_type':type(exc).__name__,'updated_utc':now()})
        raise
    finally: release_local_models()


if __name__ == '__main__': main()
