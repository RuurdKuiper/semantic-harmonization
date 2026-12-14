"""Audit and publish a single consistent Figure 1–6 result package."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from experiments.consistent_figures_20261214.run import (
    ROOT,OUT,REFRESH,EXT,SOURCE,PAPER,CASES,WEIGHTS,MODELS,TOPOLOGY,
)
from experiments.updated_edfs_20261125.common import references,score,key,sha
from experiments.pipeline_design.report import NAMES,categorical_bars
from experiments.pipeline_design.embedding_comparison_manuscript import plot_extension,recall_at_100
from experiments.pipeline_design.manuscript_results import tex
from experiments.pipeline_design.study import save_json

LABELS={'jev':'Jev 1.14.0','openai_decisions':'OpenAI Decisions','jpt4b':'JPT-4B',
        'gpt6_luna':'GPT-6 Luna','gpt61_sol':'GPT-6.1 Sol','qwen35_9b_8bit':'Qwen3.5-9B (8-bit)'}
LATER=r'\subsection{Phase 2: frozen-pipeline provisional test}'


def get_helpers():
    path=SOURCE/'revise_components.py'
    spec=importlib.util.spec_from_file_location('component_editor',path)
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    helper.LABELS.update(LABELS)
    return helper


def bars(frame,series,filename,gap=None):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(8,7.2),sharex=True)
    categories=[*CASES,'__average__']
    for ax,metric,title in zip(axes,['recall','precision','f1'],['Recall (%)','Precision (%)','F1 (%)']):
        values=[]
        for keyvalue,label,color,hatch in series:
            data=frame[frame.series.eq(keyvalue)].set_index('phenotype')[metric]
            style={'color':color}
            if hatch:style.update(hatch=hatch,edgecolor='#55616b',linewidth=.35)
            values.append((label,data,style))
        categorical_bars(ax,categories,values,gap_after=gap)
        ax.set(ylabel=title,ylim=(0,105));ax.grid(axis='y',alpha=.2)
    axes[0].legend(ncol=1,fontsize=8,loc='lower center',bbox_to_anchor=(.5,1.02))
    axes[-1].set(xticks=range(len(categories)),xticklabels=[NAMES.get(n,'Average') for n in categories])
    plt.setp(axes[-1].get_xticklabels(),rotation=35,ha='right');fig.tight_layout()
    for suffix in ['pdf','svg','png']:fig.savefig(PAPER/'figures'/f'study_{filename}.{suffix}',dpi=220)
    plt.close(fig)


def audit_frames():
    protocol=json.loads((OUT/'protocol.json').read_text())
    for path,expected in protocol['source_hashes'].items():
        if sha(ROOT/path)!=expected:raise ValueError(f'Protocol source changed: {path}')
    frames={keyname:pd.read_csv(OUT/f'{keyname}_metrics.csv') for keyname in ['decision','review','final','embedding']}
    expected={'decision':21,'review':28,'final':28,'embedding':56}
    for name,count in expected.items():
        if len(frames[name])!=count:raise ValueError(f'Incomplete {name} grid')
    corpus=pd.read_parquet(EXT/'corpus.parquet')
    available={key(c,v) for c,v in corpus[['code','vocabulary']].itertuples(index=False,name=None)}
    raw_hashes={}
    def check(row,path):
        d=json.loads(path.read_text());assert d['complete']
        labels,unknown=references(OUT/'inputs/references'/f'{row.phenotype}.csv')
        found=score(d['records'],labels,available,unknown)
        for name in ['tp','tn','fp','fn','available_narrow','recall','precision','f1']:
            assert np.isclose(found[name],getattr(row,name),rtol=0,atol=1e-10),(path,name)
        if 'adopted_from' in d:assert sha(ROOT/d['adopted_from'])==d['adopted_sha256']
        raw_hashes[str(path.relative_to(ROOT))]=sha(path)
        return d
    choices=json.loads((OUT/'selections.json').read_text())
    for row in frames['decision'].itertuples():check(row,OUT/row.branch/'decisions'/row.name/f'{row.phenotype}.json')
    for row in frames['review'].itertuples():check(row,OUT/row.branch/'reviews'/row.name/row.decision_name/f'{row.phenotype}.json')
    for row in frames['final'].itertuples():
        model=row.decision_name if row.topology=='linear' else row.branch+'_parallel'
        final=check(row,OUT/row.branch/'reviews'/row.reviewer/model/f'{row.phenotype}.json')
        original=json.loads((OUT/row.branch/'decisions'/row.decision_name/f'{row.phenotype}.json').read_text())
        decision=json.loads((OUT/row.branch/'decisions'/model/f'{row.phenotype}.json').read_text())
        before={key(r['code'],r['vocabulary']):r for r in original['records']}
        after={key(r['code'],r['vocabulary']):r for r in decision['records']}
        assert len(after)==len(decision['records'])
        assert {key(r['code'],r['vocabulary']) for r in final['records']}==set(after)
        if row.topology=='parallel':
            cm=json.loads((TOPOLOGY/'codemapper'/f'{row.phenotype}.json').read_text())
            cmkeys={key(r['code'],r['vocabulary']) for r in cm['candidates'] if r['available']}
            assert set(after)==set(before)|cmkeys and all(after[k]==v for k,v in before.items())
    for row in frames['embedding'].itertuples():
        folder=OUT/'embedding_ablation'/f'{row.embedder}_w{row.lexical_weight:.2f}'
        model=choices['decisions']['proprietary']['name'];reviewer=choices['reviewers']['proprietary']['name']
        check(row,folder/'decisions'/model/f'{row.phenotype}.json' if row.stage=='decision' else
                  folder/'reviews'/reviewer/model/f'{row.phenotype}.json')
    save_json(OUT/'verification.json',{'status':'passed','grids':expected,'protocol_sha256':sha(OUT/'protocol.json'),
        'raw_checkpoint_hashes':raw_hashes,'paired_candidate_unions_and_shared_answers_checked':True})
    return frames,choices


def publish():
    frames,choices=audit_frames()
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.model-cache/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    h=get_helpers();decisions=frames['decision'];reviews=frames['review'];final=frames['final'];embedding=frames['embedding']
    model=choices['decisions']['proprietary']['name'];reviewer=choices['reviewers']['proprietary']['name']
    dm=decisions.groupby('name')[['recall','precision','f1']].mean()
    rm=reviews.query('branch == "proprietary"').groupby('name')[['recall','precision','f1']].mean()
    local_initial=decisions.query('branch == "local"')[['recall','precision','f1']].mean()
    local_review=reviews.query('branch == "local"')[['recall','precision','f1']].mean()
    means=final.groupby(['branch','topology'])[['recall','precision','f1']].mean()
    retrieval=pd.read_csv(EXT/'retrieval.csv');selection=json.loads((EXT/'retrieval_selection.json').read_text())
    conditions=[(p,w,f'{label} {100*w:.0f}:{100*(1-w):.0f}'+(' (AP optimum)' if w==WEIGHTS[branch] else ''))
        for p,branch,label in [('local','local','MiniLM'),('openai','proprietary','OpenAI')] for w in [.5,WEIGHTS[branch]]]
    extra,_=recall_at_100(EXT,json.loads((EXT/'protocol.json').read_text()),conditions,retrieval)
    retrieval=retrieval.merge(extra,on=['embedder','lexical_weight','phenotype'],how='left',validate='one_to_one')
    extension={'output':OUT,'cases':CASES,'selection':selection,'conditions':conditions,'retrieval':retrieval,'pipeline':embedding}
    plot_extension(extension,PAPER/'component_figures',plt)
    for name in ['retrieval','retrieval_weight_sweeps','embedding_recall','embedding_review']:
        for suffix in ['pdf','png']:shutil.copyfile(PAPER/'component_figures'/f'{name}.{suffix}',PAPER/'figures'/f'study_{name}.{suffix}')
    bars(decisions.assign(series=decisions.name),[(n,LABELS[n],c,None) for n,c in
        [('jev','#2566a5'),('openai_decisions','#79a7d1'),('jpt4b','#c55b13')]],'decision_models',gap=2)
    shared=reviews.query('branch == "proprietary"')
    bars(shared.assign(series=shared.name),[(n,LABELS[n],c,None) for n,c in
        [('gpt6_luna','#2566a5'),('gpt61_sol','#79a7d1'),('qwen35_9b_8bit','#c55b13')]],'review_overall')
    local=pd.concat([decisions.query('branch == "local"').assign(series='initial'),
                     reviews.query('branch == "local"').assign(series='review')])
    bars(local,[('initial','JPT-4B preliminary','#c55b13',None),('review','Qwen reviewed','#e5a46e',None)],'review_open_weight')
    final_series=[('proprietary_linear','Proprietary: full pipeline','#2566a5',None),
        ('proprietary_parallel','Proprietary: full pipeline + CodeMapper','#79a7d1','//'),
        ('local_linear','Local: full pipeline','#c55b13',None),('local_parallel','Local: full pipeline + CodeMapper','#e5a46e','//')]
    bars(final.assign(series=final.branch+'_'+final.topology),final_series,'mapping_branches',gap=2)
    for suffix in ['pdf','svg','png']:shutil.copyfile(PAPER/'figures'/f'study_mapping_branches.{suffix}',PAPER/'figures'/f'study_parallel_branches.{suffix}')
    text=(SOURCE/'study_results.tex').read_text();later=text[text.index(LATER):]
    def ap(p,w):return retrieval.query('embedder == @p and lexical_weight == @w').average_precision.mean()
    post=embedding.query('stage == "review"').groupby(['embedder','lexical_weight']).f1.mean()
    rank=r'\subsubsection{Ranking}'+'\n\n'+(
        f'MiniLM selected 30:70 lexical/semantic weighting by equally weighted mean validation average precision ({ap("local",.3):.3f}); '
        f'OpenAI embeddings selected 45:55 ({ap("openai",.45):.3f}). At 50:50, mean AP was {ap("local",.5):.3f} for MiniLM and {ap("openai",.5):.3f} for OpenAI '+
        r'(Figure~\ref{fig:study-retrieval}). Both encoders used the same updated EDF query strings, reference lists and corpus. Appendix Figures A1 and A2 report the weight sweeps and retrieval recall.'+'\n\n'+
        f'Using the same selected {LABELS[model]} preliminary model and {LABELS[reviewer]} reviewer, mean post-review F1 was '+
        ', '.join(f'{100*post.loc[p,w]:.1f}'+r'\%'+' with '+label.replace(' (AP optimum)','') for p,w,label in conditions)+'. '+
        r'Appendix Figure A4 and Tables A14--A15 give the controlled embedding comparison. The local branch retains MiniLM 30:70, and the proprietary branch uses OpenAI 45:55 throughout the component and final-pipeline comparisons.'+'\n\n'+
        h.figure('retrieval','Phase 1: average precision for MiniLM and OpenAI embeddings on the same seven updated validation EDF/reference pairs and corpus. Weights are BM25:semantic; AP optimum denotes selection from the same 21 tested weights. Average weights EDFs equally.'))
    text=h.section(text,r'\subsubsection{Ranking}',r'\subsubsection{Preliminary decisions}',rank)
    preliminary=r'\subsubsection{Preliminary decisions}'+'\n\n'+(
        'Mean EDF F1 was '+', '.join(f'{100*dm.loc[n,"f1"]:.2f}'+r'\%'+' for '+LABELS[n] for n in ['jev','openai_decisions','jpt4b'])+
        r' (Figure~\ref{fig:study-decision_models}). '+LABELS[model]+' was selected for the proprietary branch; JPT-4B supplies the local branch. '+
        'Jev and OpenAI Decisions used the same OpenAI 45:55 ranking; JPT-4B used the local MiniLM 30:70 ranking. All models used the same seven updated EDFs, reference lists, corpus and stopping rules. '+
        r'Appendix Table A8 gives the per-EDF metrics. Laya remains excluded from selection.'+'\n\n'+
        h.figure('decision_models','Phase 1, preliminary decisions: recall, precision and F1 on the same updated validation data. The proprietary comparison uses OpenAI embeddings at 45:55 for both Jev 1.14.0 and GPT-6 Luna Decisions. JPT-4B uses MiniLM 30:70, matching the fully local branch. Average weights EDFs equally; the encoders intentionally differ by branch.'))
    text=h.section(text,r'\subsubsection{Preliminary decisions}',r'\subsubsection{Selective review}',preliminary)
    review=r'\subsubsection{Selective review}'+'\n\n'+(
        'Reviewing the same selected '+LABELS[model]+' outputs yielded mean F1 values of '+', '.join(
        f'{100*rm.loc[n,"f1"]:.1f}'+r'\%'+' for '+LABELS[n] for n in ['gpt6_luna','gpt61_sol','qwen35_9b_8bit'])+
        r' (Figure~\ref{fig:study-review_overall}). '+LABELS[reviewer]+' was selected among proprietary reviewers. '+
        'For the local pipeline, Qwen reviewed JPT-4B decisions under the same MiniLM 30:70 configuration used in Figures 4 and 6. '+
        f'Mean F1 changed from {100*local_initial.f1:.1f}'+r'\% to '+f'{100*local_review.f1:.1f}'+r'\%. '+
        r'Appendix Figure A3 shows this branch-compatible review comparison; Tables A6--A7 give metrics and confusion counts.'+'\n\n'+
        h.figure('review_overall','Phase 1, selective review: all three reviewers assess the same selected proprietary preliminary outputs, ranked with OpenAI embeddings at 45:55. The separate branch-compatible Qwen review of JPT-4B uses MiniLM 30:70 (Appendix Figure A3). All comparisons use the same seven updated validation EDF/reference pairs. Review uses confidence below 0.3, at most 300 candidates per EDF and reasoning enabled.'))
    text=h.section(text,r'\subsubsection{Selective review}',r'\subsubsection{Final pipelines and optional parallel retrieval}',review)
    def pct(b,a,m):return f'{100*means.loc[(b,a),m]:.2f}'+r'\%'
    f6=r'\subsubsection{Final pipelines and optional parallel retrieval}'+'\n\n'+(
        r'Figure~\ref{fig:study-mapping_branches} compares each selected full pipeline with the same pipeline plus optional parallel CodeMapper retrieval. '+
        f'The proprietary pipeline uses OpenAI 45:55, {LABELS[model]} and {LABELS[reviewer]}; the fully local model steps use MiniLM 30:70, JPT-4B and Qwen3.5-9B. '+
        'These are the same branch-specific inputs, model revisions and settings used in the preceding component figures.\n\n'+
        'With parallel CodeMapper retrieval, proprietary mean recall changed from '+pct('proprietary','linear','recall')+' to '+pct('proprietary','parallel','recall')+
        ', precision from '+pct('proprietary','linear','precision')+' to '+pct('proprietary','parallel','precision')+', and F1 from '+pct('proprietary','linear','f1')+' to '+pct('proprietary','parallel','f1')+'. '+
        'For the local pipeline, recall changed from '+pct('local','linear','recall')+' to '+pct('local','parallel','recall')+', precision from '+pct('local','linear','precision')+' to '+pct('local','parallel','precision')+', and F1 from '+pct('local','linear','f1')+' to '+pct('local','parallel','f1')+'.\n\n'+
        'Shared preliminary decisions are held fixed, and identical complete review requests reuse saved answers. Additional candidates receive full EDF-based classification and the same selective-review policy. These single-run development comparisons do not quantify repeated-run uncertainty.\n\n'+
        h.figure('mapping_branches','Phase 1: selected final pipelines with and without optional parallel CodeMapper retrieval. The proprietary pipeline uses OpenAI embeddings (45:55 BM25:semantic), '+LABELS[model]+' and '+LABELS[reviewer]+'. The local pipeline uses MiniLM 30:70, JPT-4B and Qwen3.5-9B. All four series use the same updated validation EDFs, reference lists and study corpus. Hatched bars add name/synonym CodeMapper recognition and one narrower-concept round before classification/review. Local describes model execution; optional CodeMapper is hosted. Average weights the seven EDFs equally.'))
    text=h.section(text,r'\subsubsection{Final pipelines and optional parallel retrieval}',LATER,f6)
    assert text[text.index(LATER):]==later
    (PAPER/'study_results.tex').write_text(text)
    methods=(SOURCE/'methods_merged.tex').read_text()
    methods=methods.replace('The local branch retains earlier inputs pending refresh.','Both branches use the same revised EDFs and reference lists.')
    methods=methods.replace('The local refresh is pending.','Both branches use the updated validation inputs.')
    methods=methods.replace('Terminology descriptions and semantic queries were encoded with sentence-transformers/all-MiniLM-L6-v2.',
        'Terminology descriptions and semantic queries were encoded with sentence-transformers/all-MiniLM-L6-v2 for the local branch and OpenAI text-embedding-3-large (3,072 dimensions) for the proprietary branch.')
    start=r'After the primary pipeline freeze, a validation-only extension'
    if start in methods:
        first=methods.index(start);last=methods.index(r'\subsubsection{LLM-assisted code classification}',first)
        methods=methods[:first]+('A controlled validation comparison evaluated both encoders at 50:50 weighting and at their AP-selected weights. The same selected proprietary preliminary model and reviewer were used across all four encoder/weight conditions. Model and reviewer selection were sequential; each branch retained its own selected encoder and weight throughout preliminary classification, review and the final parallel-pathway comparison.\n\n')+methods[last:]
    methods=methods.replace('Local results retain earlier inputs pending refresh.','JPT-4B uses the selected MiniLM 30:70 ranking; both proprietary classifiers use OpenAI 45:55.')
    first=methods.index('GPT-6 Luna and GPT-6.1 Sol were compared on the same refreshed')
    last=methods.index('Review used the complete EDF',first)
    methods=methods[:first]+('GPT-6 Luna, GPT-6.1 Sol and Qwen3.5-9B were compared on the same selected proprietary preliminary outputs. Qwen additionally reviewed JPT-4B outputs to form the fully local branch. ')+methods[last:]
    methods=methods.replace('the local refresh remains pending.','both branches use revised validation inputs.')
    methods=methods.replace('while the local refresh remains pending.','with both branches using revised validation inputs.')
    (PAPER/'methods_merged.tex').write_text(methods)
    intro=(SOURCE/'introduction_merged.tex').read_text().replace('and optionally applies direct cross-terminology mapping.',
        'and optionally adds parallel CodeMapper retrieval before classification and review.')
    (PAPER/'introduction_merged.tex').write_text(intro)
    # Figure 1 is conceptual and carries no measured/model-specific results.
    # Figure 2 retains its layout but names the now branch-specific ranking.
    ns='http://www.w3.org/2000/svg';ET.register_namespace('',ns)
    svg=PAPER/'figures/study_workflows.svg';root=ET.parse(svg)
    for element in root.findall('.//{'+ns+'}text'):
        if element.text=='MiniLM ranking':element.text='Branch-specific ranking'
    root.write(svg,encoding='unicode')
    for suffix in ['pdf','png']:subprocess.run(['rsvg-convert','-f',suffix,'-o',str(svg.with_suffix('.'+suffix)),str(svg)],check=True)
    provenance=(r'\subsection{Model versions and execution provenance}'+'\n\n'+
        r'The coherent validation refresh uses the same seven revised EDF/reference pairs and the fixed 619,527-code corpus throughout Figures 1--6. EDF version 02 and reference version 02 were selected where available. The local branch uses MiniLM 30:70, JPT-4B and Qwen3.5-9B; the proprietary branch uses OpenAI text-embedding-3-large at 45:55 with validation-selected preliminary and review models. '+
        r'Jev is requested as \texttt{jev-1.14.0}; OpenAI IDs are \texttt{gpt-6-luna} and \texttt{gpt-6.1-sol}. Provider-returned IDs and UTC execution times are archived. '+
        r'Local revisions are MiniLM \texttt{1110a243fdf4706b3f48f1d95db1a4f5529b4d41}, JPT-4B \texttt{78312f855b8bebf83ae7e9e8f05b5a0f73f519a9} and Qwen \texttt{16daa4818c54ce5f5436f929d52542eb65bbed9d}. '+
        'Input, model, configuration, score-array and implementation hashes are frozen before execution. Existing outputs are reused only when complete input and setting identities are verified; reused checkpoints retain their source hashes and original signatures.\n')
    (PAPER/'study_model_provenance.tex').write_text(provenance)
    shutil.copyfile(OUT/'model_lock.json',PAPER/'study_model_provenance.json')
    appendix=(SOURCE/'appendix.tex').read_text()
    a6=(r'\subsection*{Table A6. Phase 1: selective-review metrics}'+'\n'+
        'All three reviewers use the same selected proprietary preliminary outputs and updated validation inputs. Local branch-compatible Qwen review is shown separately.\n'+h.table(shared,['gpt6_luna','gpt61_sol','qwen35_9b_8bit'])+'\n\n'+r'\clearpage'+'\n')
    appendix=h.section(appendix,r'\subsection*{Table A6.',r'\section*{Table A7.',a6)
    a7=r'\subsection*{Preliminary decisions}'+'\n'+h.counts(decisions,['jev','openai_decisions','jpt4b'])+'\n'+r'\subsection*{Reviewer comparisons}'+'\n'+h.counts(shared,['gpt6_luna','gpt61_sol','qwen35_9b_8bit'])+'\n'
    appendix=h.section(appendix,r'\subsection*{Preliminary decisions}',r'\subsection*{Local-pipeline reviews}',a7)
    a7local=r'\subsection*{Local-pipeline reviews}'+'\n'+h.counts(reviews.query('branch == "local"'),['qwen35_9b_8bit'])+'\n'
    appendix=h.section(appendix,r'\subsection*{Local-pipeline reviews}',r'\subsection*{Final pipelines with and without parallel CodeMapper}',a7local)
    lines=[r'\subsection*{Final pipelines with and without parallel CodeMapper}',r'\begin{longtable}{p{0.25\textwidth}p{0.31\textwidth}rrrr}',
        r'\toprule',r'EDF & Pipeline & TP & TN & FP & FN \\',r'\midrule',r'\endhead']
    for row in final.itertuples():
        label=('Proprietary' if row.branch=='proprietary' else 'Local')+(' + CodeMapper' if row.topology=='parallel' else '')
        lines.append(tex(NAMES[row.phenotype])+' & '+tex(label)+' & '+' & '.join(str(int(getattr(row,k))) for k in ['tp','tn','fp','fn'])+r' \\')
    lines += [r'\bottomrule',r'\end{longtable}']
    appendix=h.section(appendix,r'\subsection*{Final pipelines with and without parallel CodeMapper}',r'\subsection*{Provisional diabetes test}','\n'.join(lines))
    a8=r'\section*{Table A8. Phase 1: preliminary-model results}'+'\n'+'All results use current EDFs, references and pinned model revisions; rankings are selected within each branch.\n'+h.table(decisions,['jev','openai_decisions','jpt4b'])+'\n'+r'\clearpage'+'\n'
    appendix=h.section(appendix,r'\section*{Table A8.',r'\section*{Table A9.',a8)
    # Replace the embedding tables, including all four complete conditions.
    lines=[r'\section*{Table A14. Controlled embedding comparison by validation EDF}',
        'All conditions use '+tex(LABELS[model])+' and '+tex(LABELS[reviewer])+'. AP is average precision; R/P/F1 are post-review percentages.',
        r'\begin{center}',r'\begin{tabular}{p{0.25\textwidth}'+r'p{0.15\textwidth}'*4+'}',r'\toprule',
        'EDF & '+' & '.join(tex(label.replace(' (AP optimum)','')) for _,_,label in conditions)+r' \\',r'\midrule']
    for case in CASES:
        cells=[]
        for p,w,_ in conditions:
            ap_row=retrieval.query('embedder == @p and lexical_weight == @w and phenotype == @case').iloc[0]
            row=embedding.query('embedder == @p and lexical_weight == @w and phenotype == @case and stage == "review"').iloc[0]
            cells.append(h.metrics_cell(row).replace('{','{AP '+f'{ap_row.average_precision:.3f}'+r'\\',1))
        lines.append(tex(NAMES[case])+' & '+' & '.join(cells)+r' \\[4pt]')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{center}',r'\clearpage',r'\section*{Table A15. Controlled embedding comparison: confusion counts}',
        r'\begingroup\small\setlength{\tabcolsep}{3pt}',r'\begin{longtable}{p{0.23\textwidth}p{0.18\textwidth}lrrrrrr}',r'\toprule',
        r'EDF & Embeddings & Stage & TP & TN & FP & FN & N & Reviewed \\',r'\midrule',r'\endhead']
    for row in embedding.itertuples():
        label=('MiniLM' if row.embedder=='local' else 'OpenAI')+f' {100*row.lexical_weight:.0f}:{100*(1-row.lexical_weight):.0f}'
        vals=[int(getattr(row,k)) for k in ['tp','tn','fp','fn','classified']]+[int(row.reviewed) if row.stage=='review' else 0]
        lines.append(tex(NAMES[row.phenotype])+' & '+tex(label)+' & '+row.stage+' & '+' & '.join(map(str,vals))+r' \\')
    lines += [r'\bottomrule',r'\end{longtable}',r'\endgroup',r'\clearpage']
    appendix=h.section(appendix,r'\section*{Table A14.',r'\input{study_recall_losses.tex}','\n'.join(lines))
    appendix=appendix.replace('after the same GPT-6 Luna Decisions and GPT-6.1 Sol review procedure',
        'after the same selected '+LABELS[model]+' and '+LABELS[reviewer]+' procedure')
    appendix=appendix.replace('Historical local pipeline: Qwen reviews JPT-4B decisions using earlier EDFs, references and 50:50 ranking; refresh is pending.',
        'Qwen reviews JPT-4B decisions on updated EDFs/references with MiniLM 30:70, matching the local branch throughout Figures 4--6.')
    (PAPER/'appendix.tex').write_text(appendix)
    loss=[r'\subsection*{Table A16. Available reference-code outcomes}',
          'Available positives equal included, never classified and classified non-Narrow counts. Unavailable positives remain outside the recall denominator.',
          r'\begingroup\small\begin{longtable}{p{0.18\textwidth}p{0.23\textwidth}rrrrr}',r'\toprule',
          r'Pipeline & EDF & Unavailable & Available & Included & Unclassified & Non-Narrow \\',r'\midrule',r'\endhead']
    for row in final.itertuples():
        assert row.available_narrow==row.tp+row.fn_unclassified+row.fn_classified
        label=row.branch+(' + CodeMapper' if row.topology=='parallel' else '')
        loss.append(tex(label)+' & '+tex(NAMES[row.phenotype])+' & '+' & '.join(str(int(getattr(row,k))) for k in
            ['unavailable_narrow','available_narrow','tp','fn_unclassified','fn_classified'])+r' \\')
    loss += [r'\bottomrule\end{longtable}\endgroup']
    (PAPER/'study_recall_losses.tex').write_text('\n'.join(loss)+'\n')
    # Verify the explicit scope boundary before publishing PDFs.
    assert (PAPER/'study_results.tex').read_text().split(LATER,1)[1]==(SOURCE/'study_results.tex').read_text().split(LATER,1)[1]
    for filename in ['study_provisional_test.pdf','study_published_benchmark.pdf','study_goal.pdf']:
        assert sha(PAPER/'figures'/filename)==sha(SOURCE/'figures'/filename)
    source_hashes=json.loads((OUT/'manuscript_source_hashes.json').read_text())
    assert all(sha(SOURCE/p)==hsh for p,hsh in source_hashes.items()),'Source snapshot changed'
    (PAPER/'README.md').write_text('# Consistent validation manuscript — 14 December 2026\n\nFigures 1–6 and their supporting component/embedding/recall tables use one pinned protocol: seven updated validation EDF/reference pairs, the same study corpus, MiniLM 30:70 throughout the local branch and OpenAI 45:55 throughout the proprietary branch. All local results have been refreshed; there are no historical local substitutions in these figures.\n\nFigures 7 onward and the accompanying retrospective/benchmark interpretation remain from the preceding version pending the next pass. The abstract and later-stage discussion have not yet been rewritten around these validation results.\n\nThe preceding version remains in ../jamia_open_parallel_20261214/. Experiment inputs, exact checkpoint reuse, model pins and raw-output audits are in results/experiments/consistent_figures_20261214/. Regenerate this version with the repository Python: `python -m experiments.consistent_figures_20261214.publish`. Inherited earlier revision scripts are historical and should not be used to overwrite this version.\n')
    with (PAPER/'consistency_build.log').open('w') as log:
        subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','main.tex','review.tex'],cwd=PAPER,stdout=log,stderr=subprocess.STDOUT,check=True)
    (PAPER/'CONSISTENCY_REFRESH_PENDING.md').unlink(missing_ok=True)
    save_json(PAPER/'consistency_audit.json',{'status':'complete','protocol_sha256':sha(OUT/'protocol.json'),
        'selections':choices,'metric_grids':{k:len(v) for k,v in frames.items()},
        'source_version_preserved':True,'figure7_onward_preserved':True,'figure1_model_agnostic_illustration_preserved':True,
        'pdf_sha256':{name:sha(PAPER/name) for name in ['main.pdf','review.pdf']}})
    print('Published consistent Figures 1–6:',PAPER/'main.pdf',flush=True)


if __name__=='__main__':publish()
