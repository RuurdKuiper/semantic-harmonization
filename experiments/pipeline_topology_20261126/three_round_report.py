"""Compare the three proprietary architectures without changing prior outputs."""
import json
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/topology-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from experiments.pipeline_topology_20261126.three_rounds import OUT,ORIGINAL
from experiments.pipeline_topology_20261126.common import ROOT,CASES,corpus,key,sha,save_json,references,score
from experiments.pipeline_topology_20261126.report import markdown,SHORT

LABELS={'linear':'Linear','parallel':'Parallel / 1 round','parallel_three_rounds':'Parallel / 3 rounds'}
COLORS=['#476b94','#d38932','#3d8d83']


def figure(fig,name):
    for extension in ['png','svg']:fig.savefig(OUT/f'{name}.{extension}',dpi=200,bbox_inches='tight')
    plt.close(fig)


def main():
    manifest=json.loads((OUT/'manifest.json').read_text());checks=0
    for group in ['original_outputs','inputs','protected_files']:
        for path,digest in manifest[group].items():
            if sha(ROOT/path)!=digest:raise ValueError(f'Changed protected follow-up input: {path}')
            checks+=1
    if manifest['runner_sha256']!=sha(ROOT/'experiments/pipeline_topology_20261126/three_rounds.py'):
        raise ValueError('Follow-up runner changed')
    for path,digest in json.loads((OUT/'ranking_score_hashes.json').read_text()).items():
        if sha(ROOT/path)!=digest:raise ValueError('Frozen ranking scores changed')
    if json.loads((OUT/'status.json').read_text())['status']!='complete':raise ValueError('Expanded experiment incomplete')
    original_protocol=json.loads((ORIGINAL/'proprietary/protocol.json').read_text())
    protocol=json.loads((OUT/'protocol.json').read_text())
    for setting in ['classification','review','reviewer']:
        if protocol[setting]!=original_protocol[setting]:raise ValueError('Changed proprietary component settings')
    frame,available=corpus()
    if sha(ROOT/json.loads((ORIGINAL/'manifest.json').read_text())['corpus_source'])!=manifest['corpus_sha256']:
        raise ValueError('Study corpus changed')
    previous=pd.read_csv(ORIGINAL/'proprietary/metrics.csv')
    previous['classified_total']=[len(json.loads((ORIGINAL/'proprietary/decisions'/('jev' if r.topology=='linear' else 'proprietary_parallel')/f'{r.phenotype}.json').read_text())['records']) for r in previous.itertuples()]
    expanded=pd.read_csv(OUT/'metrics.csv')
    expected={(n,s) for n in CASES for s in ['initial','review']}
    if len(expanded)!=14 or set(expanded[['phenotype','stage']].itertuples(index=False,name=None))!=expected:
        raise ValueError('Seven expanded cases and both stages required')
    metrics=pd.concat([previous,expanded],ignore_index=True);metrics.to_csv(OUT/'all_proprietary_metrics.csv',index=False)
    final=metrics[metrics.stage=='review']
    order=['linear','parallel','parallel_three_rounds']
    summary=final.groupby('topology').agg(mean_recall=('recall','mean'),mean_precision=('precision','mean'),mean_f1=('f1','mean'),
        tp=('tp','sum'),fp=('fp','sum'),fn=('fn','sum'),classified=('classified_total','sum'),reviewed=('reviewed','sum')).reindex(order).reset_index()
    summary.to_csv(OUT/'summary.csv',index=False)
    inputs=json.loads((ORIGINAL/'manifest.json').read_text())
    coverage=[];effects=[]
    for name in CASES:
        labels,unknown=references(ROOT/inputs['cases'][name]['reference_source'])
        positives={k for k,v in labels.items() if v=='Narrow'}&available
        a=json.loads((ORIGINAL/'proprietary/decisions/proprietary_parallel'/f'{name}.json').read_text())
        b=json.loads((OUT/'decisions/proprietary_three_rounds'/f'{name}.json').read_text())
        reviewed=json.loads((OUT/'reviews/gpt6_luna/proprietary_three_rounds'/f'{name}.json').read_text())
        cm=json.loads((OUT/'codemapper'/f'{name}.json').read_text())
        old={key(r['code'],r['vocabulary']):r for r in a['records']}
        new={key(r['code'],r['vocabulary']):r for r in b['records']}
        cmkeys={key(r['code'],r['vocabulary']) for r in cm['candidates'] if r['available']}
        if set(new)!=set(old)|cmkeys or any(new[k]!=v for k,v in old.items()):raise ValueError('Candidate union or common decisions changed')
        for stage,result in [('initial',b),('review',reviewed)]:
            if not result['complete']:raise ValueError('Incomplete expanded case')
            keys=[key(r['code'],r['vocabulary']) for r in result['records']]
            if len(keys)!=len(set(keys)) or set(keys)!=set(new) or not set(keys)<=available:raise ValueError('Duplicate, missing or unavailable expanded codes')
            if any(r['label'] not in {'Narrow','Exclude'} or r['explanation'].startswith('No classification returned') or 'choice probabilities: {}' in r['explanation'] for r in result['records']):raise ValueError('Invalid or missing model answers')
            computed=score(result['records'],labels,available,unknown)
            row=expanded[(expanded.phenotype==name)&(expanded.stage==stage)].iloc[0]
            if any(abs(float(row[k])-v)>1e-10 for k,v in computed.items()):raise ValueError('Expanded metrics do not reconcile')
        coverage.append({'phenotype':name,'available_narrow':len(positives),'one_round_union_candidates':len(old),
            'three_round_union_candidates':len(new),'extra_classified':len(new)-len(old),
            'extra_reference_narrow_retrieved':len((set(new)-set(old))&positives),
            'one_round_retrieval_recall':len(set(old)&positives)/len(positives),
            'three_round_retrieval_recall':len(set(new)&positives)/len(positives)})
        prior=json.loads((ORIGINAL/'proprietary/reviews/gpt6_luna/proprietary_parallel'/f'{name}.json').read_text())
        prior_labels={key(r['code'],r['vocabulary']):r for r in prior['records']}
        for r in reviewed['records']:
            k=key(r['code'],r['vocabulary']);before=prior_labels[k]['label'] if k in prior_labels else 'Not retrieved'
            if before!=r['label']:effects.append({'phenotype':name,'code':k[0],'vocabulary':k[1],
                'one_round_label':before,'three_round_label':r['label'],'reference_label':labels.get(k,'Absent from reference'),
                'description':r['description']})
    coverage=pd.DataFrame(coverage);coverage.to_csv(OUT/'candidate_gains.csv',index=False)
    pd.DataFrame(effects).to_csv(OUT/'per_code_changes.csv',index=False)
    percase=pd.DataFrame({'EDF':SHORT})
    for topology in order:
        data=final[final.topology==topology].set_index('phenotype').loc[CASES]
        percase[LABELS[topology]+' F1']=[f'{v*100:.2f}%' for v in data.f1]
    percase.to_csv(OUT/'per_edf_f1.csv',index=False)
    paired=[]
    for name in CASES:
        a=final[(final.phenotype==name)&(final.topology=='parallel')].iloc[0]
        b=final[(final.phenotype==name)&(final.topology=='parallel_three_rounds')].iloc[0]
        paired.append({'phenotype':name,**{f'delta_{m}_pp':100*(b[m]-a[m]) for m in ['recall','precision','f1']},
                       'delta_tp':int(b.tp-a.tp),'delta_fp':int(b.fp-a.fp)})
    paired=pd.DataFrame(paired);paired.to_csv(OUT/'paired_changes.csv',index=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(12,4.3))
    for ax,metric,title in zip(axes,['mean_recall','mean_precision','mean_f1'],['Recall','Precision','F1']):
        bars=ax.bar(np.arange(3),100*summary[metric],color=COLORS,width=.65)
        ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
        ax.set(xticks=np.arange(3),xticklabels=['Linear','Parallel\n1 round','Parallel\n3 rounds'],ylim=(0,108),title=title)
    axes[0].set_ylabel('Mean across seven EDFs (%)')
    fig.suptitle('Proprietary pipeline: does deeper CodeMapper expansion help?',fontweight='bold')
    fig.tight_layout();figure(fig,'performance_comparison')
    fig,ax=plt.subplots(figsize=(12,5))
    for j,topology in enumerate(order):
        values=final[final.topology==topology].set_index('phenotype').loc[CASES,'f1']*100
        ax.bar(np.arange(7)+(j-1)*.25,values,width=.25,color=COLORS[j],label=LABELS[topology])
    ax.set(xticks=np.arange(7),xticklabels=SHORT,ylim=(0,105),ylabel='F1 after review (%)',title='Per-EDF proprietary results')
    ax.tick_params(axis='x',rotation=20);ax.legend(ncol=3,loc='lower center')
    fig.tight_layout();figure(fig,'per_edf_comparison')
    display=summary[['topology','mean_recall','mean_precision','mean_f1','classified','reviewed']].copy()
    display.topology=display.topology.map(LABELS)
    for c in ['mean_recall','mean_precision','mean_f1']:display[c]=display[c].map(lambda v:f'{100*v:.2f}%')
    display.columns=['Pipeline','Mean recall','Mean precision','Mean F1','Classified','Reviewed']
    delta=paired[['delta_recall_pp','delta_precision_pp','delta_f1_pp']].mean()
    audit=[json.loads(p.read_text()) for p in (OUT/'api_audit').glob('*.json')]
    if any(r['requested_model'] not in {'jev-1.14.0','gpt-6-luna'} or not r['returned_model'] for r in audit):raise ValueError('Unexpected or unidentified API model')
    if any(r['provider']=='jev' and r['returned_model']!='jev-1.14.0' for r in audit):raise ValueError('Pinned Jev model mismatch')
    pd.DataFrame(audit).groupby(['provider','requested_model','returned_model']).size().reset_index(name='requests').to_csv(OUT/'provider_model_audit.csv',index=False)
    save_json(OUT/'verification.json',{'status':'passed','cases':len(CASES),'metric_rows':len(expanded),
        'protected_hashes_checked':checks,'provider_calls':len(audit),
        'checks':['original experiment outputs unchanged','source and paper hashes unchanged','exact expanded candidate unions',
                  'shared preliminary answers unchanged','no duplicate/unavailable predictions','raw decisions reconcile with metrics']})
    text=['# Proprietary pipeline: one versus three CodeMapper expansion rounds','',
        'Follow-up to the completed local/proprietary architecture experiment. Same original seven EDF phenotypes, updated EDFs/references, original study corpus, and selected proprietary models. This follow-up contains no local/Qwen runs.','',
        markdown(display),'','![Comparison](performance_comparison.png)','',markdown(percase),'',
        f'Compared with one expansion round, three rounds changed mean recall by **{delta.delta_recall_pp:+.2f} percentage points**, precision by **{delta.delta_precision_pp:+.2f} points**, and F1 by **{delta.delta_f1_pp:+.2f} points**.','',
        '![Per-EDF comparison](per_edf_comparison.png)','',
        '## Extra retrieval work','',markdown(coverage[['phenotype','extra_classified','extra_reference_narrow_retrieved']].rename(columns={
            'phenotype':'EDF','extra_classified':'Extra codes classified','extra_reference_narrow_retrieved':'Extra reference Narrow codes retrieved'})),'',
        '## Protocol and interpretation','',
        '- Three rounds means the original narrower-concept round plus two further rounds from newly discovered CUIs. All previous concepts/codes are retained; visited CUIs are not expanded repeatedly. The same CodeMapper UMLS/vocabulary releases and semantic-type defaults were verified. Unavailable intermediary concepts are not pruned before expansion.','',
        '- Ranking remains OpenAI/BM25 35:65 with the exact original adaptive prefixes and 10,000-candidate ceiling. Original one-round preliminary labels are reused for shared codes; all newly added dictionary-available codes receive Jev-1.14.0 classification. No additional Jev expansion-selection loop is introduced.','',
        '- GPT-6 Luna (medium) reviews the expanded union under the same confidence threshold below 0.3 and cap of 300 codes per EDF, in batches of 10. Review is run afresh in this follow-up, so selection/context and stochastic variation can contribute to final differences.','',
        '- Recall counts only reference Narrow codes available in the original dictionary corpus. Precision treats Narrow predictions absent from the reference as false positives. These are single runs on seven previously used development phenotypes, not held-out evidence.','',
        '- The original experiment, active implementation and paper are unchanged. `verification.json` records successful completion and checks.','',
        'Tables: `all_proprietary_metrics.csv`, `summary.csv`, `per_edf_f1.csv`, `paired_changes.csv`, `candidate_gains.csv`, and `per_code_changes.csv`. Raw expansion responses, per-code decisions, review checkpoints and provider audits are retained in this directory.','']
    unchanged=list(coverage.loc[coverage.extra_classified==0,'phenotype'])
    if unchanged:
        text.insert(2,'**Unchanged candidate unions:** '+', '.join(unchanged)+'. Any final-score differences in these cases reflect fresh GPT review variation, not additional codes reaching classification.\n')
    (OUT/'report.md').write_text('\n'.join(text));print(display.to_string(index=False))


if __name__=='__main__':main()
