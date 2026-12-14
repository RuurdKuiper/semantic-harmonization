"""Finish manuscript consistency edits after audited model results publish.

This editorial pass is separate from the immutable inference protocol. It
changes no predictions, scoring inputs, selections or later-stage result grids.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import pandas as pd
from experiments.consistent_figures_20261214.run import ROOT,OUT,PAPER,SOURCE
from experiments.pipeline_design.study import save_json
from experiments.pipeline_design.parallel_benchmark import locked
from experiments.updated_edfs_20261125.common import sha


def finish():
    audit=json.loads((PAPER/'consistency_audit.json').read_text())
    assert audit['status']=='complete'
    selection=audit['selections']
    decisions=pd.read_csv(OUT/'decision_metrics.csv')
    reviews=pd.read_csv(OUT/'review_metrics.csv')
    finals=pd.read_csv(OUT/'final_metrics.csv')
    chosen=selection['decisions']['proprietary']['name'];reviewer=selection['reviewers']['proprietary']['name']
    d=decisions.groupby('name').f1.mean()
    r=reviews.groupby(['branch','name']).f1.mean()
    f=finals.groupby(['branch','topology']).f1.mean()
    def pct(value):return f'{100*value:.1f}'+r'\%'
    methods=(PAPER/'methods_merged.tex').read_text()
    methods=methods.replace('The embedding extension did not replace the primary frozen MiniLM configuration.',
        'Each branch retains its selected encoder and lexical/semantic weight throughout the validation analyses.')
    methods=methods.replace('followed by preliminary model selection, selective-review comparisons and the optional mapping assessment using mean validation F1.',
        'followed by preliminary model selection and selective-review comparisons using mean validation F1. The optional parallel pathway was evaluated afterward without reselecting components.')
    methods=methods.replace('Selected retrieval, stopping, decision, review, and mapping settings are frozen',
        'Selected retrieval, stopping, decision and review settings are frozen')
    (PAPER/'methods_merged.tex').write_text(methods)
    abstract=(SOURCE/'abstract.tex').read_text()
    first=abstract.index('Across the seven validation events,');last=abstract.index('Diabetes F1-scores',first)
    linear=finals.query('topology == "linear"')
    cells=[]
    for branch,label in [('proprietary','proprietary'),('local','open-weight')]:
        values=linear[linear.branch.eq(branch)].f1
        cells.append(pct(values.min())+' to '+pct(values.max())+' for the '+label+' pipeline (mean '+pct(values.mean())+')')
    validation='Across the seven updated validation events, F1-scores ranged from '+' and '.join(cells)+'. '
    validation+='Parallel CodeMapper retrieval changed mean F1 to '+pct(f.loc['proprietary','parallel'])+' and '+pct(f.loc['local','parallel'])+', respectively. In earlier downstream configurations, '
    abstract=abstract[:first]+validation+abstract[last:]
    abstract=abstract.replace('Cross-terminology mapping increased recall but reduced validation F1, so it was omitted from both selected pipelines.','')
    abstract=abstract.replace('Proprietary and locally run open-weight pipelines were then evaluated on a previously used type 1 diabetes definition and seven external reference codelists from Matthewman et al.',
        'Proprietary and locally run open-weight pipelines used the same updated validation data and pinned models. Earlier downstream evaluations used a previously used type 1 diabetes definition and seven external reference codelists from Matthewman et al.')
    (PAPER/'abstract.tex').write_text(abstract)
    discussion=(SOURCE/'discussion_merged.tex').read_text()
    discussion=discussion.replace('Selective review improved mean validation F1 in both branches, whereas direct cross-terminology mapping increased recall but reduced F1 and was therefore excluded from the selected configurations.',
        'Selective review and optional parallel CodeMapper retrieval were evaluated using the same updated validation inputs and pinned branch-specific configurations.')
    start=discussion.index('The later controlled embedding extension reinforces this interaction:')
    end=discussion.index('\n\n',start)
    discussion=discussion[:start]+('The controlled embedding comparison evaluates retrieval average precision and post-review F1 while holding the selected preliminary and review model versions fixed. Optimising retrieval alone may therefore miss downstream effects on classification coverage and selective review.')+discussion[end:]
    start=discussion.index('Selective review improved mean validation F1 from')
    end=discussion.index(' However,',start)
    review_text='Selective review changed mean validation F1 from '+pct(d.loc[chosen])+' to '+pct(r.loc['proprietary',reviewer])+' in the proprietary branch and from '+pct(d.loc['jpt4b'])+' to '+pct(r.loc['local','qwen35_9b_8bit'])+' in the open-weight branch.'
    discussion=discussion[:start]+review_text+discussion[end:]
    start=discussion.index('Direct mapping illustrates a different limitation:');end=discussion.index(r'\input{related_work.tex}',start)
    paragraph=('Parallel CodeMapper retrieval supplies additional candidates for EDF-based assessment rather than accepting linked codes automatically. A shared UMLS concept can connect codes that differ in specificity or compatibility with inclusion and exclusion rules. With the optional pathway, mean F1 changed from '+pct(f.loc['proprietary','linear'])+' to '+pct(f.loc['proprietary','parallel'])+' in the proprietary branch and from '+pct(f.loc['local','linear'])+' to '+pct(f.loc['local','parallel'])+' in the open-weight branch. '+
        r'CodeMapper\textquotesingle s original sensitivity analysis used broader concept expansion,\cite{becker2017} and TrialCode Agent evaluated expansion in a different clinical task.\cite{habibdoust2026} These results support reporting reference-code recovery and reference-negative additions separately.\n\n').replace(r'\n\n','\n\n')
    discussion=discussion[:start]+paragraph+discussion[end:]
    discussion=discussion.replace('separately assessed direct mapping','separately assessed parallel concept retrieval')
    (PAPER/'discussion_merged.tex').write_text(discussion)
    main=(PAPER/'main.tex').read_text().replace('Direct cross-terminology mapping was not retained because it reduced validation F1.',
        'Optional parallel terminology retrieval supplies additional candidates for the same EDF-based assessment.')
    (PAPER/'main.tex').write_text(main)
    intro=(PAPER/'introduction_merged.tex').read_text().replace('Phase 2 evaluates these configurations on a previously used type 1 diabetes definition.',
        'Subsequent phases evaluate frozen configurations on retrospective EDF tests.')
    (PAPER/'introduction_merged.tex').write_text(intro)
    later=r'\subsection{Phase 2: frozen-pipeline provisional test}'
    assert (PAPER/'study_results.tex').read_text().split(later,1)[1]==(SOURCE/'study_results.tex').read_text().split(later,1)[1]
    # The PDF and textual checks precede the final completion marker.
    with (PAPER/'editorial_consistency_build.log').open('w') as log:
        subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','main.tex','review.tex'],cwd=PAPER,stdout=log,stderr=subprocess.STDOUT,check=True)
    for filename in ['main.log','review.log']:
        text=(PAPER/filename).read_text(errors='replace')
        assert all(word not in text for word in ['Undefined control sequence','LaTeX Error','undefined references','Float too large'])
    for filename in ['study_results.tex','methods_merged.tex','study_model_provenance.tex']:
        prefix=(PAPER/filename).read_text().split(later,1)[0]
        assert 'earlier inputs pending refresh' not in prefix
        assert '50:50 ranking pending' not in prefix
    readme=(PAPER/'README.md').read_text().replace('The abstract and later-stage discussion have not yet been rewritten around these validation results.',
        'Validation statements in the abstract and Discussion have been updated; retained downstream test/benchmark results are explicitly earlier configurations pending the next pass.')
    (PAPER/'README.md').write_text(readme)
    audit['editorial_consistency_pass']='complete'
    audit['pdf_sha256']={name:sha(PAPER/name) for name in ['main.pdf','review.pdf']}
    save_json(PAPER/'consistency_audit.json',audit)
    save_json(OUT/'editorial_status.json',{'status':'complete','manuscript':str((PAPER/'main.pdf').relative_to(ROOT)),
        'protocol_unchanged':True,'figure7_onward_results_unchanged':True,'editorial_script_sha256':sha(__file__)})


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--detach',action='store_true')
    args=parser.parse_args()
    if args.detach:
        with locked(OUT/'editorial_launch.lock',blocking=False):
            marker=OUT/'editorial_worker.json'
            if marker.exists():
                try:os.kill(json.loads(marker.read_text())['pid'],0)
                except ProcessLookupError:pass
                else:raise RuntimeError('Editorial completion worker is active')
            with (OUT/'editorial.log').open('a') as log:
                p=subprocess.Popen([sys.executable,'-u','-m','experiments.consistent_figures_20261214.finish'],cwd=ROOT,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            save_json(marker,{'pid':p.pid});print('Editorial worker PID',p.pid)
        return
    with locked(OUT/'editorial_worker.lock',blocking=False):
        while True:
            state=json.loads((OUT/'status.json').read_text())
            if state['status']=='incomplete':
                save_json(OUT/'editorial_status.json',{'status':'blocked','reason':'Experiment worker stopped before publishing; resolve and resume inference first.'});return
            if state.get('phase')=='published' and state['status']=='complete':break
            save_json(OUT/'editorial_status.json',{'status':'waiting_for_results','phase':state['phase']})
            time.sleep(20)
        try:finish()
        except Exception as exc:
            save_json(OUT/'editorial_status.json',{'status':'incomplete','error_type':type(exc).__name__,'error':str(exc)[:700]})
            raise


if __name__=='__main__':main()
