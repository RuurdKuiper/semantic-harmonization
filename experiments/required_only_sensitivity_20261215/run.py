"""Rescore archived Figure 8 runs; no inference or manuscript changes."""
import os
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/required_only_sensitivity_mpl')
os.environ.setdefault('XDG_CACHE_HOME', '/tmp/required_only_sensitivity_cache')
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'results/experiments/final_results_20261214'
OUT = ROOT / 'artifacts/required_only_sensitivity_20261215'
NAMES = {'atopic_eczema':'Atopic eczema', 'vascular_dementia':'Vascular dementia',
'eosinophilic_esophagitis':'Eosinophilic esophagitis', 'psoriasis':'Psoriasis',
'hidradenitis_suppurativa':'Hidradenitis suppurativa', 'myocardial_infarction':'Myocardial infarction',
'wrist_fracture':'Wrist fracture'}
COLORS = ['#2566a5', '#c55b13', '#3b8c6e']
CHOSEN = 'gemini-3-pro-preview'

def rescore(frame):
    frame = frame.copy()
    tp, total, required = frame.required_predicted, frame.predicted_total, frame.required_total
    assert ((tp >= 0) & (total >= tp) & (required >= tp) & (required > 0)).all()
    frame['optional_predicted'] = total - tp - frame.irrelevant_predicted_count
    assert (frame.optional_predicted >= 0).all()
    frame['strict_tp'] = tp
    frame['strict_fp'] = total - tp
    frame['strict_fn'] = required - tp
    frame['strict_recall'] = tp / required
    frame['strict_precision'] = np.divide(tp, total, out=np.zeros(len(frame)), where=total.to_numpy() > 0)
    frame['strict_f1'] = 2 * tp / (total + required)
    assert np.allclose(frame.strict_recall, frame.final_required_recall)
    assert (frame.strict_precision <= frame.final_acceptable_precision + 1e-12).all()
    assert (frame.strict_f1 <= frame.f1 + 1e-12).all()
    denominator = frame.final_required_recall + frame.final_acceptable_precision
    expected = np.divide(2 * frame.final_required_recall * frame.final_acceptable_precision,
        denominator, out=np.zeros(len(frame)), where=denominator.to_numpy() > 0)
    assert np.allclose(frame.f1, expected)
    return frame


def draw(ours, published, metrics, filename):
    fig, axes = plt.subplots(2, len(metrics), figsize=(8.4 * len(metrics), 6.3), squeeze=False, sharey=True)
    categories = [*NAMES, '__average__']
    x = np.arange(len(categories)); width = .8 / 3
    for col, metric in enumerate(metrics):
        best = published[published.model.eq(CHOSEN)].groupby(['subset','phenotype'])[metric].mean()
        for row, subset in enumerate(['full','read']):
            ax = axes[row,col]
            series = [(branch.title()+' + CodeMapper', ours[ours.branch.eq(branch)&ours.subset.eq(subset)].set_index('phenotype')[metric])
                for branch in ['proprietary','local']]
            series.append(('Gemini 3 Pro (Matthewman)', best.loc[subset]))
            for i, ((label, values), color) in enumerate(zip(series, COLORS)):
                values = values.reindex(list(NAMES))
                ax.bar(x+(i-1)*width, np.r_[values.to_numpy(), values.mean()]*100, width, color=color, label=label)
            title = ('Full CPRD corpus' if subset=='full' else 'Read-only corpus')
            title += ' — ' + {'strict_recall':'required-code recall', 'strict_f1':'required-only F1',
                'f1':'F1: required recall, required-or-optional precision',
                'final_acceptable_precision':'required-or-optional precision'}[metric]
            ax.set(title=title, ylabel='Recall (%)' if metric=='strict_recall' else 'Precision (%)' if metric=='final_acceptable_precision' else 'F1 (%)', ylim=(0,105), xticks=x,
                xticklabels=[*NAMES.values(),'Average'])
            plt.setp(ax.get_xticklabels(), rotation=25, ha='right', fontsize=8)
            ax.axvline(6.5,color='.55',linestyle=':',linewidth=.8)
            ax.grid(axis='y',alpha=.2)
        axes[0,col].legend(ncol=3,fontsize=7.5,loc='lower center',bbox_to_anchor=(.5,1.12))
    fig.tight_layout()
    for suffix in ['png','pdf','svg']:
        fig.savefig(OUT/f'{filename}.{suffix}', dpi=220)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    ours = rescore(pd.read_csv(SOURCE/'benchmark_metrics.csv'))
    published = rescore(pd.read_csv(SOURCE/'published_metrics.csv'))
    assert len(ours)==28 and len(published)==168
    assert not ours.duplicated(['branch','subset','phenotype']).any()
    assert not published.duplicated(['model','subset','phenotype','epoch']).any()
    ours.to_csv(OUT/'our_rescored_runs.csv',index=False)
    published.to_csv(OUT/'published_rescored_runs.csv',index=False)
    columns=['f1','strict_f1','final_required_recall','final_acceptable_precision','strict_precision','optional_predicted']
    summaries=[]
    for column, frame in [('branch',ours),('model',published)]:
        # Equal phenotype weights, after averaging each published phenotype's three runs.
        means=frame.groupby([column,'subset','phenotype'])[columns].mean().groupby([column,'subset']).mean().reset_index().rename(columns={column:'system'})
        summaries.append(means)
    summary=pd.concat(summaries,ignore_index=True)
    summary['f1_change_pp']=100*(summary.strict_f1-summary.f1)
    summary.to_csv(OUT/'summary.csv',index=False)
    ranks=published.groupby(['model','subset','phenotype'])[['f1','strict_f1']].mean().groupby('model').mean().sort_values('strict_f1',ascending=False)
    ranks.to_csv(OUT/'comparator_ranking.csv')
    draw(ours,published,['final_acceptable_precision'],'figure8_required_optional_precision')
    draw(ours,published,['strict_recall'],'figure8_required_recall')
    draw(ours,published,['strict_f1'],'figure8_required_only')
    draw(ours,published,['f1','strict_f1'],'figure8_scoring_comparison')
    hashes={str((SOURCE/name).relative_to(ROOT)):hashlib.sha256((SOURCE/name).read_bytes()).hexdigest()
        for name in ['benchmark_metrics.csv','published_metrics.csv']}
    audit={'source_sha256':hashes,'our_runs':len(ours),'published_runs':len(published),
        'plot_comparator':CHOSEN,'strict_best_comparator':ranks.index[0],
        'formula':'TP = predicted required; FP = all other predictions, including optional; FN = missing required; F1 = 2*TP/(predicted_total+required_total)',
        'averaging':'F1 per run, then mean across repeats, then equally across phenotypes and corpus scopes.',
        'checks':'Counts valid; recall unchanged; strict precision and F1 never increase; original F1 reproduced.',
        'model_calls':0,'manuscript_modified':False}
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    (OUT/'README.md').write_text('''# Required-only benchmark sensitivity analysis

Archived final predictions are rescored without new inference or manuscript changes.
Recall still uses required reference codes. Precision now accepts only required codes;
included optional codes count as false positives. Unknown/irrelevant predictions remain false positives.
Corpus scope, normalization, references and predicted lists are unchanged.

F1 is calculated per run before averaging three published repeats, then equally across
seven phenotypes. The existing Figure 8 comparator, Gemini 3 Pro, is retained to isolate
the scoring change; comparator_ranking.csv also checks all four archived models under both definitions.
Required/optional reference labels are retained as provided; this is a scoring sensitivity
analysis, not a clinical reclassification of those codes as Narrow/Possible.

figure8_required_optional_precision shows precision accepting required or optional reference codes.
figure8_required_recall shows recall using required reference codes only (unchanged by the precision definition).
figure8_required_only is the alternative Figure 8. figure8_scoring_comparison places
current and required-only scores side by side. summary.csv includes per-scope mean
precision, recall, F1 and changes in percentage points; rescored CSVs preserve run-level counts.

Reproduce: .venv-study/bin/python experiments/required_only_sensitivity_20261215/run.py
''')
    print(summary[['system','subset','f1','strict_f1','f1_change_pp','final_acceptable_precision','strict_precision']].to_string(index=False))
    print('\nComparator ranking:\n'+ranks.to_string())

if __name__=='__main__':main()
