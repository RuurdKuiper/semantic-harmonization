"""Standalone tables and scientific plots; no manuscript integration."""
import json
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/topology-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from experiments.pipeline_topology_20261126.common import ROOT, OUT, CASES, references, corpus, key, save_json

SHORT = ['ADEM','AMI','Eczema vaccinatum','Erythema multiforme','Guillain–Barré','Kidney disease','Myocarditis']
COLORS = {'linear':'#476b94','parallel':'#d38932'}


def markdown(frame):
    return '| '+' | '.join(frame.columns)+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'+'\n'.join(
        '| '+' | '.join(str(x) for x in row)+' |' for row in frame.itertuples(index=False,name=None))


def saveplot(fig, name):
    fig.savefig(OUT/f'{name}.png', dpi=200, bbox_inches='tight')
    fig.savefig(OUT/f'{name}.svg', bbox_inches='tight')
    plt.close(fig)


def proprietary_only():
    """Make the completed hosted-model arm reviewable during the local run."""
    data=pd.read_csv(OUT/'proprietary/metrics.csv')
    data=data[data.stage=='review']
    if len(data)!=14: raise ValueError('Proprietary arm is not complete')
    summary=data.groupby('topology')[['recall','precision','f1']].mean().reindex(['linear','parallel'])
    summary.to_csv(OUT/'proprietary_completed_summary.csv')
    fig,axes=plt.subplots(1,3,figsize=(9,3.5))
    for ax,metric,title in zip(axes,['recall','precision','f1'],['Recall','Precision','F1']):
        bars=ax.bar(['Linear','Parallel'],100*summary[metric],color=[COLORS['linear'],COLORS['parallel']],width=.6)
        ax.bar_label(bars,fmt='%.2f',padding=3)
        ax.set(ylim=(0,108),title=title);ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Mean across seven EDFs (%)')
    fig.suptitle('Completed proprietary arm: adding parallel CodeMapper retrieval',fontweight='bold')
    fig.tight_layout();saveplot(fig,'proprietary_completed_comparison')
    display=summary.reset_index().copy()
    for metric in ['recall','precision','f1']:display[metric]=display[metric].map(lambda x:f'{100*x:.2f}%')
    display.columns=['Pipeline','Mean recall','Mean precision','Mean F1']
    (OUT/'proprietary_completed_report.md').write_text('\n'.join([
        '# Completed proprietary arm — local arm still running','',
        'OpenAI/BM25 35:65 → jev-1.14.0 → GPT-6 Luna review. Same seven original conditions, updated EDFs/references, original dictionary; only available reference codes count toward recall.','',
        markdown(display),'','![Proprietary comparison](proprietary_completed_comparison.png)','',
        'Parallel CodeMapper improved F1 in four conditions and left three unchanged. Kidney disease reached the fixed 10,000-candidate ranking ceiling. This is the completed proprietary arm only; the four-configuration comparison will appear in report.md once local inference finishes.','',
        'The local pipeline, paper, and production implementation have not been changed to adopt these results.','']))
    print(display.to_string(index=False))


def main():
    tables = [pd.read_csv(OUT/b/'metrics.csv') for b in ['local','proprietary']]
    metrics = pd.concat(tables,ignore_index=True)
    expected = {(b,t,s,n) for b in ['local','proprietary'] for t in ['linear','parallel'] for s in ['initial','review'] for n in CASES}
    actual = set(metrics[['branch','topology','stage','phenotype']].itertuples(index=False,name=None))
    if len(metrics) != 56 or actual != expected: raise ValueError('Report requires all 28 pipeline-condition runs, initial and reviewed')
    metrics['classified_total'] = [len(pd.read_csv(OUT/r.branch/'exports'/f'{r.phenotype}_{r.topology}_{r.stage}.csv'))
        for r in metrics.itertuples()]
    metrics.to_csv(OUT/'all_metrics.csv',index=False)
    final = metrics[metrics.stage == 'review'].copy()
    summary = final.groupby(['branch','topology'],sort=False).agg(
        mean_recall=('recall','mean'),mean_precision=('precision','mean'),mean_f1=('f1','mean'),
        tp=('tp','sum'),fp=('fp','sum'),fn=('fn','sum'),classified=('classified_total','sum'),reviewed=('reviewed','sum')).reset_index()
    summary['micro_recall'] = summary.tp/(summary.tp+summary.fn)
    summary['micro_precision'] = summary.tp/(summary.tp+summary.fp)
    summary['micro_f1'] = 2*summary.tp/(2*summary.tp+summary.fp+summary.fn)
    summary.to_csv(OUT/'summary.csv',index=False)
    paired = []
    for branch in ['local','proprietary']:
        for name in CASES:
            a = final[(final.branch==branch)&(final.topology=='linear')&(final.phenotype==name)].iloc[0]
            b = final[(final.branch==branch)&(final.topology=='parallel')&(final.phenotype==name)].iloc[0]
            paired.append(dict(branch=branch,phenotype=name,linear_recall=a.recall,parallel_recall=b.recall,
                linear_precision=a.precision,parallel_precision=b.precision,linear_f1=a.f1,parallel_f1=b.f1,
                delta_recall_pp=100*(b.recall-a.recall),delta_precision_pp=100*(b.precision-a.precision),
                delta_f1_pp=100*(b.f1-a.f1),delta_tp=int(b.tp-a.tp),delta_fp=int(b.fp-a.fp),
                extra_classified=int(b.classified_total-a.classified_total)))
    paired = pd.DataFrame(paired); paired.to_csv(OUT/'paired_changes.csv',index=False)
    coverage = pd.concat([pd.read_csv(OUT/b/'candidate_coverage.csv') for b in ['local','proprietary']],ignore_index=True)
    coverage['ranking_recall'] = coverage.ranking_retrieved_narrow/coverage.available_narrow
    coverage['union_recall'] = coverage.union_retrieved_narrow/coverage.available_narrow
    coverage.to_csv(OUT/'candidate_coverage.csv',index=False)
    audits = [json.loads(p.read_text()) for p in (OUT/'proprietary/api_audit').glob('*.json')]
    audit_counts = pd.DataFrame(audits).groupby(['provider','requested_model','returned_model'],dropna=False).size().reset_index(name='requests')
    audit_counts.to_csv(OUT/'provider_model_audit.csv',index=False)
    manifest = json.loads((OUT/'manifest.json').read_text()); _, available = corpus()
    effects = []; misses = []
    for branch in ['local','proprietary']:
        for name in CASES:
            labels, _ = references(ROOT/manifest['cases'][name]['reference_source'])
            results = {}
            for topology in ['linear','parallel']:
                frame = pd.read_csv(OUT/branch/'exports'/f'{name}_{topology}_review.csv',dtype={'code':str,'vocabulary':str}).fillna('')
                results[topology] = {key(r.code,r.vocabulary):r for r in frame.itertuples()}
            a,b = results['linear'],results['parallel']
            for k in sorted(a.keys() | b.keys()):
                al = a[k].label if k in a else 'Not retrieved'
                bl = b[k].label if k in b else 'Not retrieved'
                if al != bl:
                    effects.append(dict(branch=branch,phenotype=name,code=k[0],vocabulary=k[1],
                        reference_label=labels.get(k,'Absent from reference'),linear_label=al,parallel_label=bl,
                        description=b[k].description if k in b else a[k].description))
            cm = json.loads((OUT/'codemapper'/f'{name}.json').read_text())
            cmkeys = {key(r['code'],r['vocabulary']) for r in cm['candidates'] if r['available']}
            for k,label in labels.items():
                if label != 'Narrow': continue
                misses.append(dict(branch=branch,phenotype=name,code=k[0],vocabulary=k[1],available=k in available,
                    codemapper_retrieved=k in cmkeys,linear_retrieved=k in a,parallel_retrieved=k in b,
                    linear_label=a[k].label if k in a else 'Not retrieved',parallel_label=b[k].label if k in b else 'Not retrieved'))
    pd.DataFrame(effects).to_csv(OUT/'per_code_changes.csv',index=False)
    pd.DataFrame(misses).to_csv(OUT/'reference_code_diagnostics.csv',index=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold'})
    fig, axes = plt.subplots(1,3,figsize=(12.8,4.3))
    for ax,metric,title in zip(axes,['mean_recall','mean_precision','mean_f1'],['Recall','Precision','F1']):
        for j,topology in enumerate(['linear','parallel']):
            subset = summary[summary.topology==topology].set_index('branch').loc[['local','proprietary']]
            bars = ax.bar(np.arange(2)+(j-.5)*.34,100*subset[metric],width=.34,color=COLORS[topology],label=topology.title())
            ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
        ax.set(xticks=[0,1],xticklabels=['Local models','Proprietary models'],ylim=(0,108),title=title)
        ax.yaxis.grid(True,alpha=.18); ax.set_axisbelow(True)
    axes[0].set_ylabel('Mean across seven EDFs (%)'); axes[-1].legend(loc='lower right')
    fig.suptitle('Linear versus parallel CodeMapper retrieval — after review',fontsize=14,fontweight='bold')
    fig.text(.5,.005,'Original seven phenotypes • updated EDFs/references • available dictionary codes only',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.035,1,.94]); saveplot(fig,'performance_comparison')
    fig, axes = plt.subplots(1,2,figsize=(12,4.8),sharey=True)
    for ax,branch in zip(axes,['local','proprietary']):
        data = paired[paired.branch==branch].set_index('phenotype').loc[CASES]
        positions=np.arange(7)
        for j,(metric,label,color) in enumerate([('delta_recall_pp','Recall','#3d8d83'),('delta_precision_pp','Precision','#9c668d'),('delta_f1_pp','F1','#d38932')]):
            ax.barh(positions+(j-1)*.23,data[metric],height=.23,color=color,label=label)
        ax.axvline(0,color='#444',lw=.8); ax.set(yticks=positions,yticklabels=SHORT,title=branch.title()+' models',xlabel='Parallel − linear (percentage points)')
        ax.xaxis.grid(True,alpha=.18);ax.set_axisbelow(True)
    axes[0].invert_yaxis();axes[1].legend(loc='best')
    fig.suptitle('What changed for each phenotype?',fontweight='bold',fontsize=14)
    fig.tight_layout();saveplot(fig,'paired_changes')
    fig, axes = plt.subplots(1,2,figsize=(12,4.8),sharey=True)
    for ax,branch in zip(axes,['local','proprietary']):
        data=coverage[coverage.branch==branch].set_index('phenotype').loc[CASES]
        ax.barh(np.arange(7),100*data.ranking_recall,color=COLORS['linear'],label='Ranking prefix')
        ax.barh(np.arange(7),100*(data.union_recall-data.ranking_recall),left=100*data.ranking_recall,color=COLORS['parallel'],label='Added by CodeMapper')
        ax.set(yticks=np.arange(7),yticklabels=SHORT,xlim=(0,105),xlabel='Available reference Narrow codes retrieved (%)',title=branch.title()+' models')
        ax.xaxis.grid(True,alpha=.18);ax.set_axisbelow(True)
    axes[0].invert_yaxis();axes[1].legend(loc='lower right')
    fig.suptitle('Candidate retrieval before classification',fontweight='bold',fontsize=14)
    fig.tight_layout();saveplot(fig,'retrieval_coverage')
    decomposition=final.copy()
    decomposition['accepted']=decomposition.tp/decomposition.available_narrow
    decomposition['rejected']=decomposition.fn_classified/decomposition.available_narrow
    decomposition['unretrieved']=decomposition.fn_unclassified/decomposition.available_narrow
    parts=decomposition.groupby(['branch','topology'],sort=False)[['accepted','rejected','unretrieved']].mean()
    parts.to_csv(OUT/'reference_outcome_breakdown.csv')
    fig,ax=plt.subplots(figsize=(10,4.5));left=np.zeros(len(parts))
    for column,label,color in [('accepted','Final Narrow','#3d8d83'),('rejected','Retrieved, rejected','#d38932'),('unretrieved','Not retrieved','#b9c0c9')]:
        values=100*parts[column].to_numpy()
        bars=ax.barh(np.arange(len(parts)),values,left=left,color=color,label=label)
        for i,value in enumerate(values):
            if value>=3:ax.text(left[i]+value/2,i,f'{value:.1f}%',ha='center',va='center',fontsize=9)
        left+=values
    ax.set(yticks=np.arange(len(parts)),yticklabels=[f'{b.title()} / {t}' for b,t in parts.index],
        xlim=(0,100),xlabel='Mean share of available reference Narrow codes (%)',title='Where reference codes are lost')
    ax.invert_yaxis();ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=3)
    fig.tight_layout();saveplot(fig,'reference_outcome_breakdown')
    display=summary[['branch','topology','mean_recall','mean_precision','mean_f1','classified','reviewed']].copy()
    for c in ['mean_recall','mean_precision','mean_f1']:display[c]=display[c].map(lambda v:f'{100*v:.2f}%')
    display.columns=['Models','Pipeline','Mean recall','Mean precision','Mean F1','Classified','Reviewed']
    percase=pd.DataFrame({'EDF':SHORT})
    for branch in ['local','proprietary']:
        for topology in ['linear','parallel']:
            values=final[(final.branch==branch)&(final.topology==topology)].set_index('phenotype').loc[CASES,'f1']
            percase[branch.title()+' '+topology+' F1']=[f'{v*100:.2f}%' for v in values]
    percase.to_csv(OUT/'per_edf_f1.csv',index=False)
    lines=['# Seven-EDF pipeline architecture comparison','',
        'Exploratory results, separate from the current implementation and paper. All four configurations completed on the same seven original validation phenotypes, using their updated EDFs and references and the original 619,527-code study corpus. No component selection was repeated.','',
        markdown(display),'','Means give equal weight to each EDF. Classified/reviewed counts are totals across seven EDFs, including candidates outside the reference vocabulary scope. Scores use only the reference vocabulary scope. The paired design reuses preliminary decisions for codes shared by the two architectures; counts describe each hypothetical pipeline, not duplicate billed calls.','',
        '![Performance comparison](performance_comparison.png)','','## Paired results','',markdown(percase),'']
    for branch in ['local','proprietary']:
        d=paired[paired.branch==branch];improved=int((d.delta_f1_pp>1e-9).sum());worsened=int((d.delta_f1_pp < -1e-9).sum())
        lines += [f'For **{branch} models**, adding CodeMapper changed mean recall by **{d.delta_recall_pp.mean():+.2f} percentage points**, precision by **{d.delta_precision_pp.mean():+.2f} points**, and F1 by **{d.delta_f1_pp.mean():+.2f} points**. F1 improved for {improved} EDFs, worsened for {worsened}, and was unchanged for {7-improved-worsened}.','']
    lines += ['![Paired changes](paired_changes.png)','','## Retrieval versus classification','',
        'The next plot measures whether an available reference code reached classification, independently of its eventual predicted label. An extra retrieved reference code may still be rejected by the classifier/reviewer.','',
        '![Candidate coverage](retrieval_coverage.png)','',
        'The final outcome plot separates available reference codes accepted as Narrow, retrieved but rejected after classification/review, and never retrieved. Each segment is averaged equally across the seven EDFs. Unavailable dictionary codes are excluded from these performance denominators.','',
        '![Reference outcome breakdown](reference_outcome_breakdown.png)','']
    covdisplay=coverage[['branch','phenotype','available_narrow','ranking_retrieved_narrow','extra_retrieved_narrow','extra_candidates']].copy()
    covdisplay.columns=['Models','EDF','Available Narrow','Found by ranking','Extra Narrow retrieved','Extra candidates classified']
    lines += [markdown(covdisplay),'','## Fixed protocol and interpretation','',
        '- Local model steps: BM25/MiniLM 50:50 → JPT-4B → Qwen3.5-9B 8-bit MLX. Proprietary model steps: BM25/OpenAI text-embedding-3-large 35:65 → jev-1.14.0 → GPT-6 Luna (medium). Exact local revisions are in each protocol; returned API model IDs and request counts are in `provider_model_audit.csv`. These counts include any response-recovery retries.','',
        '- Linear uses the existing adaptive ranking stop (10 consecutive 20-code batches with zero Narrow, minimum 3 batches, ceiling 10,000). Parallel adds every corpus-available CodeMapper code, independently of that stop; shared codes receive one preliminary decision.','',
        '- CodeMapper uses actual hosted Peregrine recognition on preferred names/synonyms, its default semantic-type filter, all retained concepts, and one automatic narrower-concept round. No manual CUI selection, reference-code seeds, broader expansion, post-review mapping, or Jev expansion loop. Full EDF wording guides classification.','',
        '- Review independently selects at most 300 codes with confidence below 0.3 per arm (10 per batch). Added candidates can change which original candidates fit that cap. Shared preliminary decisions hold initial answers constant. For the local fixed-seed reviewer, previously generated answers are reused when complete EDFs, candidate records, model revision, implementation and call settings are identical; changed inputs receive fresh inference. Reuse is audited in `local/deterministic_review_cache/`.','',
        '- Review context and selection can affect final labels; the separately called proprietary reviewer can also vary stochastically. These are single runs without repeated-run uncertainty estimates, so small final differences should not be attributed solely to retrieval.','',
        '- Local review identifier handling restores omitted trailing Read-v2 padding dots only when they uniquely match a requested five-character identifier (for example, G384 → G384.). Clinical labels, confidences and explanations are preserved. Different identifiers still fail validation and trigger the original batch-subdivision recovery. Restorations and helper versions are archived in the local review cache; shared implementation files are unchanged.','',
        '- Both parallel pipelines require hosted CodeMapper. Its production graph is UMLS 2025AB, with service vocabulary versions archived separately; retrieved identifiers are intersected with the study corpus. The graph itself is not pinned to the study releases.','',
        '- Saved timing fields are diagnostic elapsed times, including model loading and the user-requested suspension of a local batch. They are not comparable inference-latency measurements. Candidate/review counts describe computational workload without that interruption artifact.','',
        '- Recall excludes unavailable reference codes. Precision counts Narrow predictions absent from the reference as false positives and is therefore sensitive to reference completeness. These are seven previously used development phenotypes, not an independent held-out evaluation.','',
        '## Files','',
        '- `all_metrics.csv`: all initial/reviewed scores, including classified versus unretrieved false negatives.','- `summary.csv`: macro means, micro scores and counts.','- `paired_changes.csv`, `per_edf_f1.csv`: paired architecture comparisons.','- `candidate_coverage.csv`: ranking/CodeMapper overlap and additional reference codes retrieved.','- `per_code_changes.csv`: changed final labels and new-code decisions.','- `reference_code_diagnostics.csv`: availability, retrieval and final decisions for every reference Narrow code.','- `codemapper/`: raw recognition/expansion responses, provenance, release metadata and request audit.','- `local/`, `proprietary/`: resumable decisions/reviews, exact protocols, provider/model audits and CSV exports.','',
        'The active paper, current EDFs, production configuration and original study outputs were not updated. See `verification.json` for completion and protected-file checks.','']
    ceiling = coverage[coverage.ranking_stop_reason == 'candidate_ceiling']
    if len(ceiling):
        cases = '; '.join(f'{r.branch}: {r.phenotype}' for r in ceiling.itertuples())
        lines.insert(2, f'**Ranking ceiling:** {cases} reached the fixed 10,000-candidate ceiling rather than the adaptive stop. These results compare the capped pipelines; unexamined ranked candidates remain outside this experiment.\n')
    (OUT/'report.md').write_text('\n'.join(lines))
    preliminary=OUT/'proprietary_completed_report.md'
    if preliminary.exists():
        text=preliminary.read_text().replace('# Completed proprietary arm — local arm still running','# Completed proprietary arm')
        text=text.replace('This is the completed proprietary arm only; the four-configuration comparison will appear in report.md once local inference finishes.',
                          'The local arm is also complete. See the [full four-configuration comparison](report.md) for all results.')
        preliminary.write_text(text)
    print(display.to_string(index=False))


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--proprietary-only',action='store_true')
    if parser.parse_args().proprietary_only: proprietary_only()
    else: main()
