"""Actual CodeMapper/Peregrine discovery and one narrower-concept round.

The production frontend uses /api/v0, not the release-pinned testing API used
by our earlier post-review mappings. Raw responses and service versions are
archived. Codes are intersected with the frozen study corpus before inference.
"""
from dataclasses import replace
import json
import os
from dotenv import load_dotenv
from src.mapping.codemapper import CodeMapperClient, CodeMapperError
from src.utils.config import CodeMapperConfig
from src.data.loaders import load_edf
from experiments.pipeline_topology_20261126.common import (
    ROOT, OUT, CASES, prepare, corpus, key, save_json, concept_text, normalize_peregrine, cui_of_id,
)

BASE = 'https://codemapper.vac4eu.org/api/v0'
PEREGRINE = 'https://codemapper.vac4eu.org/api/peregrine'


class DiscoveryClient(CodeMapperClient):
    def _login(self):
        if self.logged_in: return
        response = self._request('/authentification/login', form={
            'username': os.environ['CODEMAPPER_USERNAME'], 'password': os.environ['CODEMAPPER_PASSWORD']})
        if not isinstance(response, dict) or response.get('success') is not True:
            raise CodeMapperError('Production CodeMapper login unsuccessful')
        self.logged_in = True

    def close(self):
        if self.logged_in:
            # This endpoint returns an empty body, accepted by the shared client.
            try: self._request('/authentification/logout', form={})
            except CodeMapperError: pass
            self.logged_in = False

    def cached(self, path, form=None, method='POST'):
        identity = [path, method, form]
        cached = self._load('discovery', identity)
        if cached is not None: return cached
        result = self._request(path, method=method, form=form)
        self._save('discovery', identity, result)
        return result


def eligible(concepts, ignored_types):
    # Mirrors frontend isRelevant: at least one nonignored semantic type.
    return [c for c in concepts if any(t not in ignored_types for t in c.get('semanticTypes', []))]


def collect():
    load_dotenv(ROOT/'.env'); manifest = prepare(); frame, available = corpus()
    config = CodeMapperConfig(base_url=BASE, cache_dir=str(OUT/'codemapper/cache'), max_retries=3, timeout_seconds=120)
    client = DiscoveryClient(config)
    peregrine = DiscoveryClient(replace(config, base_url=PEREGRINE))
    summary = []
    try:
        info = client.cached('/code-mapper/server-info', method='GET')
        client._login()
        vocs = client.cached('/code-mapper/coding-systems', method='GET')
        save_json(OUT/'codemapper/service_metadata.json', {'base_url': BASE, 'peregrine_url': PEREGRINE,
            'server_info': info, 'vocabularies': vocs,
            'source_commit': 'a0547d18b0f41a8486dd63aa7d94f4a65234a007'})
        targets = list(frame.vocabulary.drop_duplicates())
        if not set(targets) <= {v['abbreviation'] for v in vocs}: raise ValueError('Missing CodeMapper vocabulary')
        for name in CASES:
            dest = OUT/'codemapper'/f'{name}.json'
            if dest.exists():
                summary.append(json.loads(dest.read_text())['summary']); continue
            edf = load_edf(name, OUT/'inputs/edfs'); text = normalize_peregrine(concept_text(edf))
            indexed = peregrine.cached('/index', {'text': text})
            if indexed.get('status') != 0: raise ValueError('Peregrine indexing failed')
            cuis = sorted({cui_of_id(s['id']) for s in indexed['spans']})
            form = {'cuis': cuis, 'codingSystems': targets, 'ignoreTermTypes': info['defaultIgnoreTermTypes']}
            initial = client.cached('/code-mapper/umls-concepts', form) if cuis else []
            seeds = eligible(initial, info['defaultIgnoreSemanticTypes'])
            seeds = [c for c in seeds if any(s['codingSystem'] in targets for s in c['sourceConcepts'])]
            seed_cuis = sorted({c['cui'] for c in seeds})
            expanded = client.cached('/code-mapper/narrower-concepts', {**form, 'cuis': seed_cuis}) if seeds else []
            children = eligible(expanded, info['defaultIgnoreSemanticTypes'])
            provenance = {}
            for origin, concepts in [('text_concept', seeds), ('narrower_one_round', children)]:
                for concept in concepts:
                    for source in concept['sourceConcepts']:
                        if source['codingSystem'] not in targets: continue
                        k = key(source['id'], source['codingSystem'])
                        provenance.setdefault(k, set()).add((origin, concept['cui']))
            candidates = [{'code': c, 'vocabulary': v, 'available': (c,v) in available,
                'provenance': [{'origin': o, 'cui': cui} for o,cui in sorted(origins)]}
                for (c,v), origins in sorted(provenance.items())]
            counts = dict(phenotype=name, text_spans=len(indexed['spans']), identified_cuis=len(cuis),
                retained_seed_concepts=len(seeds), expanded_concepts=len(children),
                unique_codes=len(candidates), available_codes=sum(c['available'] for c in candidates),
                unavailable_codes=sum(not c['available'] for c in candidates))
            save_json(dest, {'text': text, 'index_response': indexed, 'initial_concepts': initial,
                'retained_seed_cuis': seed_cuis, 'expanded_concepts': expanded,
                'candidates': candidates, 'summary': counts})
            summary.append(counts); print(json.dumps(counts), flush=True)
        save_json(OUT/'codemapper/summary.json', summary)
    finally:
        client.close()
        save_json(OUT/'codemapper/calls.json', {'code_mapper': client.calls, 'peregrine': peregrine.calls})


if __name__ == '__main__': collect()
