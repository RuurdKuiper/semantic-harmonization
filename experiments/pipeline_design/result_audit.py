"""Refresh model provenance and recall accounting from saved results, without model calls.

Historical alias inferences apply only to the checkpoint hashes audited in 2026.
A replaced checkpoint must identify its model explicitly or is reported unresolved.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HISTORY = Path(__file__).with_name('historical_model_audit.json')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_evidence(path, history):
    data = json.loads(path.read_text())
    requested = data.get('competitor', {}).get('model', 'unrecorded')
    resolved = data.get('resolved_model')
    if resolved:
        return str(resolved), 'provider-recorded'
    if requested != 'unrecorded' and not requested.endswith(('-latest', '-preview')):
        return requested, 'requested ID; provider resolution not archived'
    key = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    prior = history.get('checkpoints', {}).get(key)
    if prior and prior['sha256'] == digest(path):
        return prior['inferred_model'], 'date-inferred; provider resolution not archived'
    return requested, 'unresolved alias; update provenance before interpreting a model revision'


def collect_models(output, extension=None, history=None):
    history = history if history is not None else json.loads(HISTORY.read_text())
    groups = [('Early validation', list((output/'decisions/jev').glob('*.json'))),
              ('Published benchmark', list((output/'benchmark').glob('*/decisions/jev/*.json')))]
    # Diabetes is a separate later run; do not infer it from its directory name.
    early = groups[0][1]
    test = [p for p in early if p.stem == 'type_1_diabetes']
    groups[0] = ('Early validation', [p for p in early if p not in test])
    groups.insert(1, ('Provisional diabetes test', test))
    if extension:
        groups.append(('OpenAI embedding extension', list((extension/'pipelines').glob('openai_*/decisions/jev/*.json'))))
    result = []
    for label, files in groups:
        if not files:
            continue
        models = sorted({model_evidence(p, history) for p in files})
        result.append({'cohort': label, 'models': [{'model': m, 'evidence': e} for m, e in models],
                       'inputs': {str(p): digest(p) for p in sorted(files)}})
    review_paths = list(output.glob('reviews/*/jev/*.json'))
    if extension:
        review_paths += list(extension.glob('pipelines/openai_*/reviews/*/jev/*.json'))
    reviewers = sorted({json.loads(p.read_text()).get('reviewer', {}).get('model', 'unrecorded')
                        for p in review_paths})
    return {'cohorts': result, 'reviewer_requested_ids': reviewers}


def tex(value):
    return str(value).replace('_', r'\_').replace('%', r'\%').replace('&', r'\&')


def render_models(audit):
    parts = [r'\subsection{Model versions and execution provenance}',
             r'The historical Jev runs requested \texttt{jev-latest}; the resolved provider model ID was not archived. '
             r'The 7 October pilot and 8 October validation precede the 14 October 2026 release of Jev 1.14. '
             r'The provisional diabetes, published-benchmark and new OpenAI-ranking calls were executed on 22 October. '
             r'Comparing execution evidence with the \href{https://docs.typesafe.ai/changelog}{TypeSafe release history} '
             r'(checked 25 November 2026) indicates Jev 1.13.0 for early runs and 1.14.0 for later calls. '
             r'These are date-based inferences, not recovered response IDs. The checkpoint-specific audit below '
             r'is regenerated from saved results; historical inferences apply only to the audited checkpoint hashes.']
    for group in audit['cohorts']:
        models = '; '.join(r'\texttt{'+tex(x['model'])+'} ('+tex(x['evidence'])+')' for x in group['models'])
        parts.append(tex(group['cohort'])+': '+models+'.')
    parts.append('Selective reviewer requested IDs on saved Jev inputs: '+', '.join(
        r'\texttt{'+tex(m)+'}' for m in audit['reviewer_requested_ids'])+'. GPT review used medium reasoning effort.')
    parts.append(r'The embedding extension reused the saved MiniLM decisions and reviews but made new Jev calls '
                 r'for the OpenAI rankings. The same alias therefore did not ensure unchanged Jev weights. '
                 r'Retrieval-only ranking metrics remain independent of Jev, whereas downstream differences '
                 r'cannot be attributed solely to the embedding encoder. Future result revisions should use '
                 r'explicit model IDs and preserve returned model IDs and execution dates; unresolved aliases '
                 r'are reported as unresolved rather than inheriting a historical version.')
    return '\n\n'.join(parts)+'\n'


def recall_rows(output, extension=None):
    frame = pd.read_csv(output/'review_metrics.csv')
    frozen = json.loads((output/'frozen_pipelines.json').read_text())
    reviewer = frozen['branches']['proprietary']['reviewer']['name']
    frame = frame[(frame.name == reviewer) & (frame.branch == 'proprietary')].copy()
    frame['condition'] = 'MiniLM 50:50'
    frames = [frame]
    if extension and (extension/'pipeline_metrics.csv').exists():
        extra = pd.read_csv(extension/'pipeline_metrics.csv')
        extra = extra[(extra.embedder == 'openai') & (extra.stage == 'review')].copy()
        extra['condition'] = extra.lexical_weight.map(lambda w: f'OpenAI {100*w:.0f}:{100*(1-w):.0f}')
        frames.append(extra)
    result = pd.concat(frames, ignore_index=True)
    result['reference_narrow'] = result.available_narrow + result.unavailable_narrow
    if not (result.available_narrow == result.tp + result.fn_unclassified + result.fn_classified).all():
        raise ValueError('Recall loss accounting does not reconcile with the available reference denominator.')
    return result[['condition','phenotype','reference_narrow','unavailable_narrow','available_narrow',
                   'tp','fn_unclassified','fn_classified','recall']]


def refresh(output, destinations, extension=None):
    output = Path(output)
    audit = collect_models(output, extension)
    rows = recall_rows(output, extension)
    parts = [r'\section*{Table A16. Reference availability and end-to-end losses}',
             r'Counts are distinct reference Narrow code--vocabulary pairs after the selected proprietary review, '
             r'before optional mapping. U: absent from the tested terminology corpus; A: available; '
             r'TP: included; NC: available but never classified; C: classified but not Narrow. '
             r'A = TP + NC + C. Recall = TP/A; unavailable codes are excluded from this denominator. '
             r'NC combines candidate ordering with adaptive stopping or the candidate ceiling; it is not '
             r'proof of an LLM retrieval error. All corpus entries are ranked. Absence does not establish '
             r'why an identifier is unavailable. Conditions may span date-inferred Jev versions, as noted in Methods.',
             r'\begingroup\small\setlength{\tabcolsep}{3pt}',
             r'\begin{longtable}{p{0.18\textwidth}p{0.27\textwidth}rrrrrr}',
             r'\toprule Condition & EDF & U & A & TP & NC & C & Recall \\ \midrule\endhead']
    names = {'acute_disseminated_encephalomyelitis':'ADEM','acute_myocardial_infarction':'Acute myocardial infarction',
             'eczema_vaccinatum':'Eczema vaccinatum','erythema_multiforme':'Erythema multiforme',
             'guillain_barre':'Guillain--Barr\'e syndrome','kidney_disease':'Kidney disease','myocarditis':'Myocarditis'}
    for row in rows.itertuples():
        parts.append(' & '.join([tex(row.condition), names.get(row.phenotype, tex(row.phenotype)),
                     *(str(int(getattr(row, k))) for k in ('unavailable_narrow','available_narrow','tp','fn_unclassified','fn_classified')),
                     f'{100*row.recall:.1f}'+r'\%'])+r' \\')
    parts.extend([r'\bottomrule\end{longtable}\endgroup',
                  'Counts should be interpreted per EDF; pooling is dominated by kidney disease. '
                  'These counts concern the saved study terminology corpus.'])
    for destination in destinations:
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        (destination/'study_model_provenance.tex').write_text(render_models(audit))
        (destination/'study_model_provenance.json').write_text(json.dumps(audit, indent=2)+'\n')
        rows.to_csv(destination/'recall_loss_audit.csv', index=False)
        (destination/'study_recall_losses.tex').write_text('\n'.join(parts)+'\n')
    return audit


if __name__ == '__main__':
    import argparse
    import yaml
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='experiments/pipeline_design/config.yaml')
    args = parser.parse_args()
    config = yaml.safe_load((ROOT/args.config).read_text())
    extension_config = yaml.safe_load(Path(__file__).with_name('embedding_comparison.yaml').read_text())
    extension = ROOT/extension_config['output_dir']
    output = ROOT/config['output_dir']
    protocol = extension/'protocol.json'
    if not protocol.exists() or (ROOT/json.loads(protocol.read_text())['source_config']['output_dir']).resolve() != output.resolve():
        extension = None
    refresh(output, [ROOT/'manuscript/jamia_open', ROOT/'manuscript/jamia_open_colleague_merged'], extension)
