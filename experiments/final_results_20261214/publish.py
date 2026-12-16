"""Audit complete renewed results and publish Figures 7–8 with consistent prose."""
import argparse
import csv
import difflib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

os.environ.setdefault('MPLBACKEND','Agg')
import numpy as np
import pandas as pd

from experiments.final_run_20261214.prepare import ROOT
from experiments.updated_edfs_20261125.common import references,score,key,sha
from experiments.pipeline_design.parallel_benchmark import locked,atomic_json,redact
from experiments.pipeline_design.report import categorical_bars
from experiments.pipeline_design.published_baselines import LABELS
from experiments.matthewman_2026.experiment import (PHENOTYPES,load_cprd_browser,load_reference_codelists,
    scope_reference_to_corpus,score_whole_codelist,score_as_dict)
from experiments.benchmark_refresh_20261214.run import verify_hashes

OUT=ROOT/'results/experiments/final_results_20261214'
BENCH=ROOT/'results/experiments/benchmark_refresh_20261214'
VALIDATION=ROOT/'results/experiments/consistent_figures_20261214'
SOURCE=ROOT/'manuscript/jamia_open_consistent_20261214'
PAPER=ROOT/'manuscript/jamia_open_final_results_20261214'
LATER=r'\subsection{Phase 2: frozen-pipeline provisional test}'
BRANCHES=['proprietary','local']
COLORS={'proprietary':'#2566a5','local':'#c55b13'}
NAMES={n:preferred.replace('Hidradentitis','Hidradenitis') for n,(preferred,_) in PHENOTYPES.items()}
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'plot_cache'))
os.environ.setdefault('XDG_CACHE_HOME',str(OUT/'font_cache'))


def tex(value):return str(value).replace('&',r'\&').replace('_',r'\_').replace('%',r'\%')
def pct(value):return f'{100*value:.1f}'+r'\%'
def stage_label(value):return 'Classified' if value=='decision' else 'Reviewed'


def sync_test_interpretation(discussion,tests):
    means=tests.query('stage == "review"').groupby('branch').f1.mean()
    paragraph=('Across the fourteen retrospective EDFs, mean F1 was '+pct(means.loc['proprietary'])+
        ' for the proprietary pipeline and '+pct(means.loc['local'])+' for the local pipeline. '
        'The ordering of the two branches therefore differed from validation. These single-run results do not identify a consistently superior branch across datasets or isolate the effects of retrieval, classification and selective review.')
    marker='Across the fourteen retrospective EDFs, mean F1 was '
    if marker in discussion:
        first=discussion.index(marker);last=discussion.index('\n\n',first)
        return discussion[:first]+paragraph+discussion[last:]
    anchor=r'\input{related_work.tex}'
    assert anchor in discussion
    return discussion.replace(anchor,paragraph+'\n\n'+anchor,1)


def replace_between(text,start,end,value):
    first=text.index(start);last=text.index(end,first)
    return text[:first]+value+text[last:]


def prepare_paper():
    if not PAPER.exists():
        shutil.copytree(SOURCE,PAPER)
        for name in ['main.pdf','review.pdf']:(PAPER/name).unlink(missing_ok=True)
        (PAPER/'RESULTS_REFRESH_PENDING.md').write_text('Figures 7–8 and their Results/Abstract/Discussion are staged for the complete renewed test and benchmark grids. Final PDFs are built only after all audited predictions finish. The preceding completed validation manuscript is preserved in ../jamia_open_consistent_20261214/.\n')
    return PAPER


def f1_from_rp(frame):
    result=frame.copy();r=result.final_required_recall;p=result.final_acceptable_precision
    result['f1']=np.where(r+p>0,2*r*p/(r+p),0.)
    return result


def select_comparator(frame):
    # Average per-run F1 within each phenotype/scope before selecting one model.
    if frame.duplicated(['model','subset','phenotype','epoch']).any():raise ValueError('Duplicate published run')
    expected=2*7*3
    if len(frame)!=168 or frame.model.nunique()!=4 or set(frame.subset)!={'full','read'} or set(frame.phenotype)!=set(PHENOTYPES):raise ValueError('Incomplete published comparator grid')
    if any(len(group)!=expected for _,group in frame.groupby('model')):raise ValueError('Incomplete published comparator grid')
    means=f1_from_rp(frame).groupby(['model','subset','phenotype']).f1.mean()
    overall=means.groupby('model').mean().sort_index().sort_values(ascending=False,kind='stable')
    return str(overall.index[0]),overall.to_dict()


def audit_tests():
    corpus=pd.read_parquet(ROOT/'results/experiments/final_run_20261214/embedding_comparison/corpus.parquet')
    available={key(c,v) for c,v in corpus[['code','vocabulary']].itertuples(index=False,name=None)}
    all_rows=[];raw_hashes={};cases=None
    for branch in BRANCHES:
        root=ROOT/'results/experiments'/f'{branch}_test_20261214'
        if json.loads((root/'status.json').read_text())['status']!='complete':raise ValueError('Test run not complete')
        protocol=json.loads((root/'protocol.json').read_text());verify_hashes(protocol['source_hashes'])
        if cases is None:cases=protocol['cases']
        if protocol['cases']!=cases or len(cases)!=14:raise ValueError('Test branch case mismatch')
        frame=pd.read_csv(root/'metrics.csv')
        if len(frame)!=28 or frame.duplicated(['phenotype','stage']).any():raise ValueError('Incomplete test metrics')
        model=protocol['proprietary']['decision'] if branch=='proprietary' else protocol['decision']
        reviewer=protocol['proprietary']['reviewer'] if branch=='proprietary' else protocol['reviewer']
        for name in cases:
            baseline=json.loads((root/'decisions'/model['name']/f'{name}.json').read_text())
            parallel_path=root/'decisions'/f'{branch}_parallel'/f'{name}.json'
            parallel=json.loads(parallel_path.read_text())
            cm=json.loads((root/'codemapper'/f'{name}.json').read_text())
            expected={key(r['code'],r['vocabulary']) for r in baseline['records']}|{key(r['code'],r['vocabulary']) for r in cm['candidates'] if r['available']}
            if {key(r['code'],r['vocabulary']) for r in parallel['records']}!=expected or len(parallel['records'])!=len(expected):raise ValueError('Test candidate union mismatch')
            labels,unknown=references(root/'inputs/references'/f'{name}.csv')
            for stage,path in [('decision',parallel_path),('review',root/'reviews'/reviewer['name']/f'{branch}_parallel'/f'{name}.json')]:
                result=json.loads(path.read_text());assert result['complete']
                found=score(result['records'],labels,available,unknown)
                saved=frame[frame.phenotype.eq(name)&frame.stage.eq(stage)].iloc[0]
                for metric in ['tp','fp','fn','recall','precision','f1']:
                    if not np.isclose(found[metric],saved[metric],atol=1e-10):raise ValueError('Test raw-score mismatch')
                all_rows.append({'branch':branch,'phenotype':name,'stage':stage,**found})
                raw_hashes[str(path.relative_to(ROOT))]=sha(path)
    return pd.DataFrame(all_rows),raw_hashes


def audit_benchmark():
    protocol=json.loads((BENCH/'protocol.json').read_text());verify_hashes(protocol['source_hashes'])
    cfg=__import__('yaml').safe_load((BENCH/'settings.yaml').read_text())
    full,read=load_cprd_browser(ROOT/cfg['benchmark']['browser']);corpora={'full':full,'read':read}
    refs=load_reference_codelists(ROOT/cfg['benchmark']['references']);rows=[];hashes={}
    verify_hashes(json.loads((BENCH/'discovery_receipt.json').read_text())['hashes'])
    verify_hashes(json.loads((BENCH/'scores/proprietary/receipt.json').read_text())['hashes'])
    for branch in BRANCHES:
        if json.loads((BENCH/f'status.{branch}.json').read_text())['status']!='complete':raise ValueError('Benchmark branch incomplete')
        saved=pd.read_csv(BENCH/f'metrics.{branch}.csv')
        if len(saved)!=14 or saved.duplicated(['subset','phenotype']).any():raise ValueError('Incomplete benchmark metrics')
        reviewer=protocol['models'][protocol['selected']['reviewers'][branch]['name']]
        for subset,corpus in corpora.items():
            available=set(corpus.code)
            for name in PHENOTYPES:
                path=BENCH/branch/subset/'reviews'/reviewer['name']/f'{branch}_parallel'/f'{name}.json'
                decision_path=BENCH/branch/subset/'decisions'/f'{branch}_parallel'/f'{name}.json'
                result=json.loads(path.read_text());decision=json.loads(decision_path.read_text())
                assert result['complete'] and decision['complete']
                if any(r['code'] not in available or r['label'] not in {'Narrow','Exclude'} for r in result['records']):raise ValueError('Invalid benchmark output')
                predicted=[r['code'] for r in result['records'] if r['label']=='Narrow']
                found=score_as_dict(score_whole_codelist(scope_reference_to_corpus(refs[name],corpus),corpus.code,predicted,[r['code'] for r in decision['records']]))
                r=found['final_required_recall'];p=found['final_acceptable_precision'];f1=2*r*p/(r+p) if r+p else 0.
                old=saved[saved.subset.eq(subset)&saved.phenotype.eq(name)].iloc[0]
                if not all(np.isclose(v,old[k]) for k,v in [('recall',r),('precision',p),('f1',f1)]):raise ValueError('Benchmark raw-score mismatch')
                rows.append({'branch':branch,'subset':subset,'phenotype':name,'recall':r,'precision':p,'f1':f1,**found})
                hashes[str(path.relative_to(ROOT))]=sha(path)
    published=pd.read_csv(BENCH/'published_baselines/metrics.csv')
    chosen,scores=select_comparator(published)
    return pd.DataFrame(rows),f1_from_rp(published),chosen,scores,hashes


def draw_figures(tests,benchmark,published,chosen,paper=PAPER):
    import matplotlib.pyplot as plt
    means=tests.groupby(['branch','stage'])[['recall','precision','f1']].mean()
    fig,ax=plt.subplots(figsize=(7.8,3.8));x=np.arange(3);width=.18
    for i,(branch,stage,color) in enumerate([('proprietary','decision','#75a9d2'),('proprietary','review','#2566a5'),('local','decision','#e5a46e'),('local','review','#c55b13')]):
        values=means.loc[(branch,stage),['recall','precision','f1']].to_numpy(dtype=float)*100
        ax.bar(x+(i-1.5)*width,values,width,label=f'{branch.title()}: {stage_label(stage).lower()}',color=color)
    ax.set(xticks=x,xticklabels=['Recall','Precision','F1'],ylabel='Mean across 14 EDFs (%)',ylim=(0,105))
    ax.grid(axis='y',alpha=.2);ax.legend(ncol=2,fontsize=8,loc='lower center',bbox_to_anchor=(.5,1.02))
    fig.tight_layout()
    for suffix in ['pdf','svg','png']:fig.savefig(paper/'figures'/f'study_provisional_test.{suffix}',dpi=220)
    plt.close(fig)
    categories=[*PHENOTYPES,'__average__'];best=published[published.model.eq(chosen)].groupby(['subset','phenotype']).f1.mean()
    fig,axes=plt.subplots(2,1,figsize=(8.4,6.1),sharey=True)
    for ax,subset,title in zip(axes,['full','read'],['Full CPRD corpus','Read-only corpus']):
        series=[]
        for branch in BRANCHES:
            data=benchmark[benchmark.branch.eq(branch)&benchmark.subset.eq(subset)].set_index('phenotype').f1
            series.append((branch.title()+' + CodeMapper',data,{'color':COLORS[branch]}))
        series.append((LABELS.get(chosen,chosen)+' (Matthewman)',best.loc[subset],{'color':'#3b8c6e'}))
        categorical_bars(ax,categories,series)
        ax.set(title=title,ylabel='F1 (%)',ylim=(0,105),xticks=range(len(categories)),
            xticklabels=[NAMES.get(n,'Average') for n in categories])
        plt.setp(ax.get_xticklabels(),rotation=25,ha='right',fontsize=8);ax.grid(axis='y',alpha=.2)
    axes[0].legend(ncol=3,fontsize=7.5,loc='lower center',bbox_to_anchor=(.5,1.12));fig.tight_layout()
    for suffix in ['pdf','svg','png']:fig.savefig(paper/'figures'/f'study_published_benchmark.{suffix}',dpi=220)
    plt.close(fig)


def figure(file,caption,label):
    return '\n'.join([r'\begin{figure*}[tbp]',r'\centering',r'\includegraphics[width=\textwidth]{'+file+'}',
        r'\caption{'+caption+'}',r'\label{'+label+'}',r'\end{figure*}'])+'\n\n'


def update_text(tests,benchmark,published,chosen):
    tm=tests.groupby(['branch','stage'])[['recall','precision','f1']].mean()
    bm=benchmark.groupby(['branch','subset'])[['recall','precision','f1']].mean()
    pm=published[published.model.eq(chosen)].groupby('subset').f1.mean();name=LABELS.get(chosen,chosen)
    final=tm.xs('review',level='stage')
    text=(PAPER/'study_results.tex').read_text();prefix=text[:text.index(r'\subsection{Phase 2:')]
    phase2=(r'\subsection{Phase 2: retrospective test across fourteen EDFs}'+'\n\n'+
        'Both frozen pipelines were evaluated on the same fourteen updated test EDF/reference pairs, including optional parallel CodeMapper retrieval. '+
        'Across EDFs, mean F1 changed from '+pct(tm.loc['proprietary','decision'].f1)+' after classification to '+pct(final.loc['proprietary'].f1)+' after review in the proprietary branch, and from '+pct(tm.loc['local','decision'].f1)+' to '+pct(final.loc['local'].f1)+' in the local branch. '+
        'Final mean recall and precision were '+pct(final.loc['proprietary'].recall)+' and '+pct(final.loc['proprietary'].precision)+' for the proprietary pipeline, and '+pct(final.loc['local'].recall)+' and '+pct(final.loc['local'].precision)+' for the local pipeline '+r'(Figure~\ref{fig:study-provisional_test}).'+'\n\n'+
        'Means weight the fourteen EDFs equally; F1 is calculated per EDF before averaging. Appendix Table A9 reports per-EDF results and confusion counts. Appendix Figure A8 shows final per-EDF recall, precision and F1 for both pipelines including parallel CodeMapper retrieval. These phenotypes had prior developmental or exploratory exposure and do not constitute an independent hold-out.\n\n'+
        figure('study_provisional_test.pdf','Phase 2: mean recall, precision and F1 across fourteen updated test EDFs after classification and selective review, including parallel CodeMapper retrieval in both branches. Each EDF receives equal weight; the figure does not pool confusion counts. These are single-run retrospective tests.','fig:study-provisional_test'))
    phase3=(r'\subsection{Phase 3: published phenotype benchmark}'+'\n\n'+
        'All 28 renewed benchmark runs were completed: two pipelines, seven phenotypes and two corpus scopes, including parallel CodeMapper retrieval. '+r'Figure~\ref{fig:study-published_benchmark} shows F1 for our pipelines and '+name+', the published model with the highest overall mean F1. Appendix Table~'+r'\ref{tab:study-benchmark}'+' retains recall, precision and whole-list grades for our runs.\n\n'+
        'On the full corpus, mean F1 was '+pct(bm.loc['proprietary','full'].f1)+' for the proprietary pipeline and '+pct(bm.loc['local','full'].f1)+' for the local pipeline, compared with '+pct(pm.loc['full'])+' for '+name+'. On the Read-only corpus, the respective values were '+pct(bm.loc['proprietary','read'].f1)+', '+pct(bm.loc['local','read'].f1)+' and '+pct(pm.loc['read'])+'.\n\n'+
        'The comparator was selected once using mean F1 across both corpus scopes and all seven phenotypes, rather than separately for each phenotype. All four published models remain in the appendix. Their 168 archived primary RAG submissions were rescored against the same fixed references; published F1 is calculated per run before averaging three runs per phenotype. Our pipelines have one run per configuration. Appendix Tables A10--A13 retain grading, reference and identifier-formatting audits.\n\n'+
        figure('study_published_benchmark.pdf','Phase 3: F1 by phenotype and corpus scope for the renewed proprietary and local pipelines, both including parallel CodeMapper retrieval, and '+name+' from Matthewman et al. The published comparator has the highest overall mean F1 among the four archived primary RAG models. Published bars average three runs; our bars show single runs. Average weights the seven phenotypes equally. Recall, precision and other published models are retained in the appendix.','fig:study-published_benchmark'))
    (PAPER/'study_results.tex').write_text(prefix+phase2+phase3)
    methods=(PAPER/'methods_merged.tex').read_text()
    methods=methods.replace('Phase 2 evaluated the frozen proprietary pipeline on fourteen updated EDF/reference pairs.',
        'Phase 2 evaluated both frozen pipelines, including parallel CodeMapper retrieval, on fourteen updated EDF/reference pairs.')
    first=methods.index('For the published benchmark, retrieval used phenotype names')
    last=methods.index(r'\subsection{Performance metrics}',first)
    paragraph=('For the published benchmark, retrieval used phenotype names and classification used a generic current-condition policy fixed before scoring. The earlier reference-aligned developmental policy was excluded. The local branch retained MiniLM 30:70 and the proprietary branch OpenAI text-embedding-3-large at 45:55. CPRD description embeddings were reused or computed with the respective encoder; the same full-corpus vectors supplied the Read subset.\n\n'
        'Parallel CodeMapper candidates were projected to corpus-available browser identifiers through explicit Read and SNOMED columns. Native identifiers had to agree with those browser fields and occur in the loaded terminology releases; ambiguous and unavailable aliases were excluded and counted. Original browser identifiers and case were preserved. Projected candidates received the same classification and selective review as ranked candidates, without automatic acceptance of linked codes. Required-code recall, acceptable-code precision and deterministic whole-list grades were retained alongside F1.\n\n')
    (PAPER/'methods_merged.tex').write_text(methods[:first]+paragraph+methods[last:])
    provenance=(PAPER/'study_model_provenance.tex').read_text();first=provenance.index('\n\n')
    body=('All validation, retrospective-test and renewed benchmark analyses use fixed model identifiers '+r'\texttt{jev-1.14.0}, \texttt{gpt-6-luna} and \texttt{gpt-6.1-sol}, with pinned revisions of JPT-4B, Qwen3.5-9B-8bit and MiniLM. '+
        'The local branch retains MiniLM 30:70 and the proprietary branch OpenAI text-embedding-3-large at 45:55. EDFs, reference files and configurations are versioned; provider-returned model identifiers and execution dates are archived. Exact revisions, checkpoint-reuse criteria and execution details are provided in the '+r'\hyperlink{app:execution-details}{appendix}.'+'\n')
    (PAPER/'study_model_provenance.tex').write_text(provenance[:first]+'\n\n'+body)
    abstract=(SOURCE/'abstract.tex').read_text()
    first=abstract.index('In earlier downstream configurations,');last=abstract.index(r'\textbf{Discussion:}',first)
    results=('Across fourteen retrospective test EDFs, final mean F1 was '+pct(final.loc['proprietary'].f1)+' and '+pct(final.loc['local'].f1)+', respectively. In the full-corpus published benchmark, mean F1 was '+pct(bm.loc['proprietary','full'].f1)+' and '+pct(bm.loc['local','full'].f1)+', compared with '+pct(pm.loc['full'])+' for '+name+'. ')
    abstract=abstract[:first]+results+abstract[last:]
    abstract=abstract.replace('Earlier downstream evaluations used a previously used type 1 diabetes definition and seven external reference codelists from Matthewman et al.',
        'Both frozen pipelines, including parallel CodeMapper retrieval, were evaluated on fourteen retrospective EDFs and seven published reference codelists from Matthewman et al.')
    abstract=abstract.replace('The small dataset and prior use of the diabetes definition limit conclusions about generalisation.',
        'The small validation dataset and prior exposure to test phenotypes limit conclusions about generalisation.')
    (PAPER/'abstract.tex').write_text(abstract)
    related=(PAPER/'related_work.tex').read_text();first=related.index('In the phenotype-name Matthewman benchmark,');last=related.index('\n\n',first)
    paragraph=('In the phenotype-name Matthewman benchmark, proprietary and local mean F1 were '+pct(bm.loc['proprietary','full'].f1)+' and '+pct(bm.loc['local','full'].f1)+' on the full corpus, versus '+pct(pm.loc['full'])+' for '+name+'. On the Read-only corpus, the corresponding values were '+pct(bm.loc['proprietary','read'].f1)+', '+pct(bm.loc['local','read'].f1)+' and '+pct(pm.loc['read'])+'. '+
        ('Lower local precision limited generalisation across branches.' if bm.loc['local','full'].precision<bm.loc['proprietary','full'].precision else 'Performance varied by pipeline and corpus scope.'))
    (PAPER/'related_work.tex').write_text(related[:first]+paragraph+related[last:])
    discussion=(PAPER/'discussion_merged.tex').read_text()
    discussion=discussion.replace('Both frozen branches share local MiniLM retrieval, while their preliminary decision and review models differ.',
        'The local branch uses MiniLM retrieval and open-weight models; the proprietary branch uses hosted OpenAI embeddings and models.')
    discussion=discussion.replace('Type 1 diabetes appeared in earlier development and is a retrospective provisional test; an independent hold-out set is unavailable.',
        'The fourteen test phenotypes had prior developmental or exploratory exposure; an independent hold-out set is unavailable.')
    discussion=discussion.replace('The later embedding extension was exploratory and did not change the frozen configurations evaluated in Phases 2 and 3.',
        'Branch-specific encoders and component choices were fixed on validation data before retrospective testing and the renewed benchmark.')
    discussion=sync_test_interpretation(discussion,tests)
    (PAPER/'discussion_merged.tex').write_text(discussion)
    main=(PAPER/'main.tex').read_text().replace('Optional parallel terminology retrieval supplies additional candidates for the same EDF-based assessment.',
        'Optional parallel terminology retrieval supplies additional candidates for the same phenotype-based assessment.')
    main=main.replace(r'\access{Colleague-merged manuscript, 28 October 2026}',
        r'\access{Renewed manuscript results, '+datetime.now(ZoneInfo('Europe/Amsterdam')).strftime('%d %B %Y')+'}')
    main=main.replace('although precision varied by phenotype and pipeline.',
        'although performance varied by phenotype, dataset and pipeline.')
    main=main.replace('predefined gold-standard codelists','fixed, expert-reviewed reference codelists')
    (PAPER/'main.tex').write_text(main)
    details=(PAPER/'execution_details_appendix.tex').read_text()
    details=details.replace('The account below applies only to the archived checkpoints and retained earlier downstream results.',
        'The account below applies only to archived historical checkpoints, which are excluded from the renewed results presented in Figures 1--8.')
    (PAPER/'execution_details_appendix.tex').write_text(details)
    return prefix


def update_tables(tests,benchmark):
    appendix=(PAPER/'appendix.tex').read_text()
    lines=[r'\section*{Table A9. Retrospective test results across fourteen EDFs}',
        'Both branches include parallel CodeMapper retrieval. R, P and F1 are percentages; each row is one EDF and stage.',
        r'\begingroup\small\setlength{\tabcolsep}{3pt}',r'\begin{longtable}{llp{0.25\textwidth}rrrrrr}',
        r'\toprule Branch & Stage & EDF & TP & FP & FN & R & P & F1 \\ \midrule\endhead']
    for row in tests.itertuples():
        lines.append(' & '.join([row.branch.title(),stage_label(row.stage),tex(row.phenotype.replace('_',' ')),
            str(row.tp),str(row.fp),str(row.fn),*[f'{100*v:.1f}' for v in [row.recall,row.precision,row.f1]]])+r' \\')
    lines.extend([r'\bottomrule\end{longtable}\endgroup',r'\clearpage',''])
    appendix=replace_between(appendix,r'\section*{Table A9.',r'\section*{Table A10.','\n'.join(lines))
    (PAPER/'appendix.tex').write_text(appendix)
    lines=[r'\clearpage\begingroup\renewcommand{\thetable}{A17}',r'\begin{table}[!htbp]',r'\centering',
        r'\setlength{\tabcolsep}{3pt}',r'\caption{Renewed published-benchmark results with parallel CodeMapper retrieval. Recall uses required references; precision accepts required or optional codes. Whole-list grades are deterministic.}',
        r'\label{tab:study-benchmark}',r'\begin{tabular}{p{0.24\textwidth}llrrrl}',
        r'\toprule Phenotype & Corpus & Branch & Required & Recall (\%) & Precision (\%) & Grade \\ \midrule']
    for row in benchmark.sort_values(['branch','subset','phenotype']).itertuples():
        lines.append(' & '.join([tex(NAMES[row.phenotype]),row.subset,row.branch.title(),str(row.required_total),f'{100*row.recall:.1f}',f'{100*row.precision:.1f}',row.grade])+r' \\')
    lines.extend([r'\bottomrule\end{tabular}',r'\end{table}\endgroup\clearpage',''])
    (PAPER/'benchmark_table_appendix.tex').write_text('\n'.join(lines))


def publish():
    prepare_paper();tests,test_hashes=audit_tests();benchmark,published,chosen,comparator_scores,bench_hashes=audit_benchmark()
    from experiments.appendix_review_20261214.update import restore_numbering,cleanup
    tests.to_csv(OUT/'test_metrics.csv',index=False);benchmark.to_csv(OUT/'benchmark_metrics.csv',index=False)
    published.to_csv(OUT/'published_metrics.csv',index=False)
    atomic_json(OUT/'comparator_selection.json',{'model':chosen,'label':LABELS.get(chosen,chosen),'mean_f1_by_model':comparator_scores,
        'rule':'Highest mean per-run F1, averaged equally over seven phenotypes and two corpus scopes; no phenotype-specific selection.'})
    before={name:(PAPER/name).read_text() for name in ['abstract.tex','methods_merged.tex','study_results.tex','discussion_merged.tex','related_work.tex']}
    restore_numbering(PAPER)
    figures={p.name:sha(p) for p in (PAPER/'figures').glob('*.pdf') if p.name not in ['study_provisional_test.pdf','study_published_benchmark.pdf']}
    draw_figures(tests,benchmark,published,chosen);prefix=update_text(tests,benchmark,published,chosen);update_tables(tests,benchmark)
    assert (PAPER/'study_results.tex').read_text().startswith(prefix),'Validation text changed'
    assert all(sha(PAPER/'figures'/name)==value for name,value in figures.items()),'A preceding figure changed'
    cleanup(PAPER,downstream_complete=True)
    from experiments.online_tool_text_20261215.update import apply as online_tool_text
    online_tool_text(PAPER)
    from experiments.figure8_summary_20261215.update import apply as figure8_summary
    figure8_summary(PAPER)
    from experiments.compact_figures_20261215.update import apply as compact_figures
    compact_figures(PAPER)
    from experiments.dataset_counts_20261215.update import apply as dataset_counts
    dataset_counts(PAPER)
    from experiments.test_appendix_figures_20261215.update import apply as test_appendix_figures
    test_appendix_figures(PAPER)
    from experiments.benchmark_discussion_20261215.update import apply as benchmark_discussion
    benchmark_discussion(PAPER)
    from experiments.figure_placement_20261215.update import apply as figure_placement
    from experiments.performance_metrics_20261215.update import apply as performance_metrics
    performance_metrics(PAPER)
    from experiments.model_prompts_20261215.update import apply as model_prompts
    model_prompts(PAPER)
    figure_placement(PAPER)
    from experiments.preprint_style_20261215.update import apply as preprint_style
    preprint_style(PAPER)
    with (PAPER/'final_results_build.log').open('w') as log:
        subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','main.tex','review.tex'],cwd=PAPER,
            stdout=log,stderr=subprocess.STDOUT,check=True)
    for filename in ['main.log','review.log']:
        log=(PAPER/filename).read_text(errors='replace')
        if any(s in log for s in ['LaTeX Error','Undefined control sequence','undefined references','undefined citations','Float too large']):raise ValueError('PDF validation failed: '+filename)
    diff=difflib.HtmlDiff(wrapcolumn=90)
    (PAPER/'final_results_before_after.html').write_text('<!doctype html><meta charset="utf-8">'+''.join('<h2>'+name+'</h2>'+diff.make_table(text.splitlines(),(PAPER/name).read_text().splitlines(),context=True,numlines=2) for name,text in before.items()))
    atomic_json(PAPER/'final_results_audit.json',{'status':'complete','test_rows':len(tests),'benchmark_rows':len(benchmark),
        'published_rows':len(published),'comparator':chosen,'test_raw_hashes':test_hashes,'benchmark_raw_hashes':bench_hashes,
        'preceding_figure_hashes_preserved':figures,'pdf_sha256':{n:sha(PAPER/n) for n in ['main.pdf','review.pdf']}})
    for filename in ['consistency_audit.json','sima_merge_audit.json']:
        path=PAPER/filename
        if path.exists():
            previous=json.loads(path.read_text());previous['pdf_sha256']={n:sha(PAPER/n) for n in ['main.pdf','review.pdf']}
            previous['subsequent_results_update']='final_results_audit.json: renewed test and benchmark results; preceding validation results retained.'
            atomic_json(path,previous)
    (PAPER/'RESULTS_REFRESH_PENDING.md').unlink(missing_ok=True)
    (PAPER/'README.md').write_text('# Renewed final results — 14 December 2026\n\nFigures 1–9 and their Results/Methods/Abstract/Discussion now use the completed pinned validation, fourteen-EDF retrospective tests and renewed CPRD benchmark. Figure 8 averages the same fourteen EDFs at classification and review, including parallel CodeMapper. Figure 9 shows mean recall, precision and F1 by corpus scope, with the strongest published comparator selected once by overall mean F1. Appendix Figures A5–A7 retain phenotype-level recall, precision and F1. All published systems and complete metrics remain in the appendix. The preceding validation manuscript remains in ../jamia_open_consistent_20261214/.\n')
    atomic_json(OUT/'status.json',{'status':'complete','manuscript':str((PAPER/'main.pdf').relative_to(ROOT))})
    from experiments.test_timings_20261214.report import main as timings
    timings()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--detach',action='store_true');parser.add_argument('--watch',action='store_true');parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.prepare:prepare_paper();print('Prepared final-results manuscript sources');return
    if args.detach:
        prepare_paper()
        with locked(OUT/'launch.lock',blocking=False):
            with locked(OUT/'worker.lock',blocking=False):pass
            marker=OUT/'worker.json'
            if marker.exists():
                try:os.kill(json.loads(marker.read_text())['pid'],0)
                except ProcessLookupError:pass
                else:raise RuntimeError('Final-results publisher already active')
            with (OUT/'publish.log').open('a') as log:
                p=subprocess.Popen([sys.executable,'-u','-m','experiments.final_results_20261214.publish','--watch'],cwd=ROOT,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            atomic_json(marker,{'pid':p.pid});print('Final-results publisher PID',p.pid)
        return
    with locked(OUT/'worker.lock',blocking=False):
        if args.watch:
            paths=[ROOT/'results/experiments'/f'{b}_test_20261214/status.json' for b in BRANCHES]+[BENCH/f'status.{b}.json' for b in BRANCHES]
            while True:
                states=[json.loads(p.read_text()) if p.exists() else {'status':'pending'} for p in paths]
                if all(s['status']=='complete' for s in states):break
                atomic_json(OUT/'status.json',{'status':'blocked' if any(s['status']=='incomplete' for s in states) else 'waiting_for_complete_results',
                    'dependencies':dict(zip([str(p.relative_to(ROOT)) for p in paths],[s['status'] for s in states]))})
                time.sleep(20)
        try:publish()
        except Exception as exc:
            atomic_json(OUT/'status.json',{'status':'incomplete','error_type':type(exc).__name__,'error':redact(str(exc))[:1000]})
            raise


if __name__=='__main__':main()
