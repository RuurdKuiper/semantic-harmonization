"""Inputs and scoring for the isolated seven-EDF architecture experiment."""
import json
from pathlib import Path
import yaml
from experiments.updated_edfs_20261125.common import (
    ROOT, OLD, AUDIT, STUDY, EXT, parse_word, references, score, corpus, key, sha, save_json,
)

OUT = ROOT/'results/experiments/pipeline_topology_20261126'
CASES = ['acute_disseminated_encephalomyelitis', 'acute_myocardial_infarction',
         'eczema_vaccinatum', 'erythema_multiforme', 'guillain_barre', 'kidney_disease', 'myocarditis']


def prepare():
    inventory = json.loads(AUDIT.read_text())['phenotypes']
    manifest = {'cases': {}, 'source_hashes': {}, 'protected_hashes': {}}
    folders = {v: k for k, v in OLD.items()}
    for name in CASES:
        folder = folders[name]; entry = inventory[folder]
        doc = ROOT/entry['folder']/entry['latest_edf']
        ref = ROOT/entry['folder']/entry['latest_reference']
        values, metadata = parse_word(doc)
        dest = OUT/'inputs/edfs'/f'{name}.yaml'; dest.parent.mkdir(parents=True, exist_ok=True)
        text = yaml.safe_dump(values, sort_keys=False, allow_unicode=True)
        if dest.exists() and dest.read_text() != text: raise ValueError('Changed normalized EDF')
        dest.write_text(text)
        labels, unknown = references(ref)
        if unknown: raise ValueError('Unexpected unlabelled reference codes')
        manifest['cases'][name] = dict(folder=folder, edf_source=str(doc.relative_to(ROOT)),
            reference_source=str(ref.relative_to(ROOT)), normalized_edf=str(dest.relative_to(ROOT)), normalization=metadata)
        manifest['source_hashes'].update({str(p.relative_to(ROOT)): sha(p) for p in [doc, ref, dest]})
    protected = [ROOT/'configs/default.yaml', ROOT/'configs/codemapper_experiment.yaml',
        ROOT/'experiments/pipeline_design/config.yaml', STUDY/'frozen_pipelines.json']
    protected += list((ROOT/'data/edfs/yamls').glob('*.yaml'))
    for directory in ['jamia_open', 'jamia_open_colleague_merged']:
        protected += [ROOT/'manuscript'/directory/f for f in ['main.tex', 'main.pdf', 'review.pdf', 'study_results.tex']]
    manifest['protected_hashes'] = {str(p.relative_to(ROOT)): sha(p) for p in protected if p.exists()}
    manifest['corpus_source'] = str((EXT/'corpus.parquet').relative_to(ROOT))
    manifest['corpus_sha256'] = sha(EXT/'corpus.parquet')
    path = OUT/'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest: raise ValueError('Changed experiment inputs')
    save_json(path, manifest)
    return manifest


def concept_text(edf):
    """Recognize phenotype names/synonyms without incidental definition concepts.

    Definition and decision rules still inform every code classification. No
    reference identifiers, manual CUI selection, or ranking seeds enter retrieval.
    """
    return '\n'.join(dict.fromkeys([edf.preferred_name, *edf.synonyms]))


def normalize_peregrine(text):
    """Same text normalization as CodeMapper's official frontend."""
    import re
    text = re.sub(r'\s', ' ', text)
    return text.translate(str.maketrans({'„':'"', '“':'"', '”':'"', '‚':"'", '‘':"'", '’':"'", '`':"'",
        '–':'-', '—':'-', '≥':'>', '≤':'<', '•':'*', 'è':'e', 'é':'e', 'à':'e', 'á':'e'}))


def cui_of_id(value):
    value = str(value)
    if value.startswith('C') and value[1:].isdigit(): return value
    if value.isdigit(): return 'C'+value.zfill(7)
    raise ValueError('Unexpected Peregrine concept identifier')


if __name__ == '__main__':
    print('Prepared', len(prepare()['cases']), 'updated original EDFs')
