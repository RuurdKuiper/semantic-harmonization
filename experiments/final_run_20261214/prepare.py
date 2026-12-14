"""Inventory current source files and snapshot the latest EDF/reference pairs."""
import json
import re
from pathlib import Path

import yaml

from experiments.updated_edfs_20261125.common import ROOT, OLD, parse_word, references, sha
from experiments.pipeline_design.study import save_json

HERE = Path(__file__).resolve().parent
OUT = ROOT / 'results/experiments/final_run_20261214'
VALIDATION = [name for name in OLD.values() if name != 'type_1_diabetes']


def version(path):
    # Covers V.02, V02, v.02, and AMI's V0.2 spelling.
    match = re.search(r'v\s*\.?\s*(\d+)(?:\.(\d+))?', path.stem, re.I)
    if not match:
        return 0
    return int(''.join(x for x in match.groups() if x is not None))


def latest(paths):
    paths = list(paths)
    if not paths:
        return None
    highest = max(version(p) for p in paths)
    selected = [p for p in paths if version(p) == highest]
    if len(selected) != 1:
        raise ValueError(f'Ambiguous latest source: {selected}')
    return selected[0]


def immutable_text(path, text):
    if path.exists() and path.read_text() != text:
        raise ValueError(f'Prepared input changed: {path}; start a new run directory.')
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(text)


def prepare():
    source = ROOT / 'data/updated edfs'
    manifest = {'cases': {}, 'skipped': [], 'source_hashes': {},
                'validation_edfs': VALIDATION, 'test_edfs': []}
    base = yaml.safe_load((ROOT/'configs/codemapper_experiment.yaml').read_text())
    base['paths']['edf_dir'] = str((OUT/'inputs/edfs').relative_to(ROOT))
    base['paths']['results_dir'] = str(OUT.relative_to(ROOT))
    base['paths']['aesi_datasets'] = {}
    for folder in sorted(p for p in source.iterdir() if p.is_dir()):
        ref = latest(folder.glob('*.csv'))
        if ref is None:
            manifest['skipped'].append({'folder': folder.name, 'reason': 'No reference CSV'})
            continue
        doc = latest(p for p in folder.glob('*.docx') if 'notes' not in p.name.lower())
        if doc is None:
            raise ValueError(f'No EDF Word source: {folder}')
        name = OLD.get(folder.name) or re.sub(r'[^a-z0-9]+', '_', folder.name.lower()).strip('_')
        if name in manifest['cases']:
            raise ValueError(f'Duplicate phenotype ID: {name}')
        values, normalization = parse_word(doc)
        edf = OUT/'inputs/edfs'/f'{name}.yaml'
        immutable_text(edf, yaml.safe_dump(values, sort_keys=False, allow_unicode=True))
        # Snapshot CSV bytes through text without dropping unlabeled reference rows.
        reference = OUT/'inputs/references'/f'{name}.csv'
        immutable_text(reference, ref.read_text())
        labels, unknown = references(reference)
        split = 'validation' if name in VALIDATION else 'test'
        if split == 'test':
            manifest['test_edfs'].append(name)
        manifest['cases'][name] = {
            'folder': folder.name, 'split': split,
            'edf_source': str(doc.relative_to(ROOT)), 'reference_source': str(ref.relative_to(ROOT)),
            'normalized_edf': str(edf.relative_to(ROOT)), 'reference_snapshot': str(reference.relative_to(ROOT)),
            'edf_version': version(doc), 'reference_version': version(ref),
            'unlabeled_codes': [list(k) for k in sorted(unknown)],
            'reference_narrow': sum(v == 'Narrow' for v in labels.values()),
            'test_status': 'previously_used_in_development_or_exploration' if split == 'test' else 'development',
            'normalization': normalization,
        }
        for path in (doc, ref, edf, reference):
            manifest['source_hashes'][str(path.relative_to(ROOT))] = sha(path)
        base['paths']['aesi_datasets'][name] = str(reference.relative_to(ROOT))
    if set(VALIDATION) - manifest['cases'].keys():
        raise ValueError('Missing one of the seven validation EDF/reference pairs')
    immutable_text(OUT/'inputs/base.yaml', yaml.safe_dump(base, sort_keys=False))
    immutable_text(OUT/'manifest.json', json.dumps(manifest, indent=2, ensure_ascii=False))
    cfg = yaml.safe_load((ROOT/'experiments/pipeline_design/config.yaml').read_text())
    cfg.update(base_pipeline_config=str((OUT/'inputs/base.yaml').relative_to(ROOT)),
               output_dir=str((OUT/'primary').relative_to(ROOT)),
               validation_edfs=VALIDATION, test_edfs=manifest['test_edfs'],
               test_status='retrospective_previously_explored')
    cfg['decision_models'] = [m for m in cfg['decision_models'] if m['branch'] == 'proprietary']
    cfg['decision_models'][0]['model'] = 'jev-1.14.0'
    cfg['review_models'] = [m for m in cfg['review_models'] if m['branch'] == 'proprietary']
    immutable_text(OUT/'study.yaml', yaml.safe_dump(cfg, sort_keys=False))
    return manifest


if __name__ == '__main__':
    result = prepare()
    print(f"Prepared {len(result['validation_edfs'])} validation, {len(result['test_edfs'])} test; "
          f"skipped {len(result['skipped'])} folders without references.")
    print('Unlabeled references:', {k: v['unlabeled_codes'] for k, v in result['cases'].items() if v['unlabeled_codes']})
