"""Summarise Figure 8 and retain phenotype-level metrics in Appendix Figures A5–A7."""
import os
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/figure8_summary_mpl')
os.environ.setdefault('XDG_CACHE_HOME', '/tmp/figure8_summary_cache')
import json
import re
from pathlib import Path
import shutil
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from experiments.final_run_20261214.prepare import ROOT
from experiments.updated_edfs_20261125.common import sha
from experiments.appendix_review_20261214.update import inventory
from experiments.required_only_sensitivity_20261215.run import NAMES, COLORS

PAPER = ROOT/'manuscript/preprint_corrected_threshold_20261215'
SOURCE = ROOT/'results/experiments/corrected_threshold_20261215'
METRICS = ['recall', 'precision', 'f1']
LABELS = ['Proprietary + CodeMapper', 'Local + CodeMapper', 'Gemini 3 Pro (Matthewman)']
TITLES = ['Full CPRD corpus', 'Read-only corpus']


def data():
    ours = pd.read_csv(SOURCE/'benchmark_metrics.csv')
    published = pd.read_csv(SOURCE/'published_metrics.csv')
    chosen = json.loads((SOURCE/'comparator_selection.json').read_text())['model']
    assert chosen == 'gemini-3-pro-preview'
    selected = published[published.model.eq(chosen)].rename(columns={
        'final_required_recall':'recall', 'final_acceptable_precision':'precision'})
    assert len(ours)==28 and len(selected)==42
    assert set(ours.phenotype)==set(selected.phenotype)==set(NAMES)
    frames = [ours[ours.branch.eq(branch)].set_index(['subset','phenotype'])[METRICS]
        for branch in ['proprietary','local']]
    frames.append(selected.groupby(['subset','phenotype'])[METRICS].mean())
    for frame in frames:
        assert len(frame)==14 and not frame.index.duplicated().any()
    return frames


def save(fig, target, name):
    fig.tight_layout()
    for suffix in ['pdf','png','svg']:
        fig.savefig(target/'figures'/f'{name}.{suffix}', dpi=220)
    plt.close(fig)


def figures(target, frames):
    fig, axes=plt.subplots(2,1,figsize=(7.8,6.1),sharey=True)
    x=np.arange(3);width=.24
    rows=[]
    for ax,scope,title in zip(axes,['full','read'],TITLES):
        for i,(label,color,frame) in enumerate(zip(LABELS,COLORS,frames)):
            means=frame.loc[scope].reindex(list(NAMES)).mean()
            rows.append({'system':label,'subset':scope,**means.to_dict()})
            ax.bar(x+(i-1)*width,means.to_numpy()*100,width,color=color,label=label)
        ax.set(title=title,xticks=x,xticklabels=['Recall','Precision','F1'],
            ylabel='Mean across 7 phenotypes (%)',ylim=(0,105))
        ax.grid(axis='y',alpha=.2)
    axes[0].legend(ncol=3,fontsize=7.5,loc='lower center',bbox_to_anchor=(.5,1.12))
    save(fig,target,'study_published_benchmark')
    for metric in METRICS:
        fig,axes=plt.subplots(2,1,figsize=(8.4,6.1),sharey=True)
        x=np.arange(8);width=.8/3
        for ax,scope,title in zip(axes,['full','read'],TITLES):
            for i,(label,color,frame) in enumerate(zip(LABELS,COLORS,frames)):
                values=frame.loc[scope,metric].reindex(list(NAMES))
                ax.bar(x+(i-1)*width,np.r_[values.to_numpy(),values.mean()]*100,width,color=color,label=label)
            ax.set(title=title,ylabel=f'{metric.title() if metric != "f1" else "F1"} (%)',
                ylim=(0,105),xticks=x,xticklabels=[*NAMES.values(),'Average'])
            plt.setp(ax.get_xticklabels(),rotation=25,ha='right',fontsize=8)
            ax.axvline(6.5,color='.55',linestyle=':',linewidth=.8)
            ax.grid(axis='y',alpha=.2)
        axes[0].legend(ncol=3,fontsize=7.5,loc='lower center',bbox_to_anchor=(.5,1.12))
        save(fig,target,f'study_published_benchmark_{metric}')
    pd.DataFrame(rows).to_csv(target/'figure8_summary_metrics.csv',index=False)
    return rows


def apply(target=PAPER):
    archive=target/'figure8_summary_before_20261215';archive.mkdir(exist_ok=True)
    for name in ['study_results.tex','appendix.tex','main.tex','README.md']:
        if not (archive/name).exists():shutil.copyfile(target/name,archive/name)
    old=target/'figures/study_published_benchmark.pdf'
    if not (archive/old.name).exists():shutil.copyfile(old,archive/old.name)
    frames=data();rows=figures(target,frames)
    path=target/'study_results.tex';text=path.read_text()
    start=text.index('Figure~'+r'\ref{fig:study-published_benchmark} shows ')
    end=text.index(' Appendix Table~',start)
    text=text[:start]+('Figure~'+r'\ref{fig:study-published_benchmark} shows mean recall, precision and F1 across the seven phenotypes for each corpus scope, comparing our pipelines with Gemini 3 Pro, the published model with the highest overall mean F1. '+
        'Recall uses required reference codes; precision accepts required or optional codes. Appendix Figures A5--A7 show the phenotype-level recall, precision and F1 results, respectively.')+text[end:]
    figure=text.index(r'\includegraphics[width=\textwidth]{study_published_benchmark.pdf}')
    first=text.index(r'\caption{',figure);last=text.index('\n'+r'\label',first)
    text=text[:first]+(r'\caption{Phase 3: mean recall, precision and F1 across seven published benchmark phenotypes, separately for the full CPRD and Read-only corpora. Recall uses required reference codes; precision accepts required or optional codes. Each phenotype receives equal weight; F1 is calculated per run before averaging. Gemini 3 Pro was selected once by overall mean F1 across both scopes. Its metrics average three runs per phenotype; our pipelines have one run per configuration. Phenotype-level results appear in Appendix Figures A5--A7.}')+text[last:]
    path.write_text(text)
    path=target/'appendix.tex';text=path.read_text()
    old='Figure 8 shows the arithmetic mean of each triplet after accepting verified formatting variants.'
    new='Appendix Figures A5--A7 show phenotype-level means across runs after accepting verified formatting variants; Figure 8 averages these values across phenotypes.'
    text=text.replace(old,new)
    for number in [5,6,7]:
        text=re.sub(r'\\clearpage\s*\\section\*\{Figure A'+str(number)+r'\.[^}]*\}.*?\\end\{center\}\s*','',text,flags=re.S)
    captions={
        'recall':'Recall is the proportion of corpus-available required reference codes included in the final codelist; optional reference codes do not enter its denominator.',
        'precision':'Precision is the proportion of predicted codes present in the required or optional reference sets; other predicted codes remain in the denominator.',
        'f1':'F1 is the harmonic mean of required-code recall and precision accepting required or optional reference codes, calculated per run before averaging.'}
    blocks=[]
    for number,metric in enumerate(METRICS,5):
        title=metric.title() if metric!='f1' else 'F1'
        blocks.extend([r'\clearpage',r'\section*{Figure A'+str(number)+'. Published benchmark: phenotype-level '+title+'}',
            captions[metric]+' Both corpus scopes are shown for our two pipelines and Gemini 3 Pro. Published bars average three runs; our bars show single runs. Average weights the seven phenotypes equally.',
            r'\begin{center}\includegraphics[width=\textwidth]{figures/study_published_benchmark_'+metric+r'.pdf}\end{center}',''])
    anchor=(r'\clearpage'+'\n'+r'\section*{Figure A8.') if r'\section*{Figure A8.' in text else (r'\input{model_prompts_appendix.tex}' if r'\input{model_prompts_appendix.tex}' in text else r'\input{execution_details_appendix.tex}')
    assert text.count(anchor)==1
    path.write_text(text.replace(anchor,'\n'.join(blocks)+'\n'+anchor))
    path=target/'main.tex';path.write_text(path.read_text().replace('Figures A1--A4','Figures A1--A7'))
    path=target/'README.md';path.write_text(path.read_text().replace('Figure 8 shows F1 only, with the strongest published comparator selected once by overall mean F1.',
        'Figure 8 shows mean recall, precision and F1 by corpus scope, with the strongest published comparator selected once by overall mean F1. Appendix Figures A5–A7 retain phenotype-level recall, precision and F1.'))
    report=inventory(target)
    assert not report['unreferenced_elements'] and not report['references_to_absent_elements'],report
    (target/'appendix_reference_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    audit={'status':'complete','summary':rows,'definitions':{'recall':'required references only','precision':'required or optional references','f1':'per-run harmonic mean before averaging'},
        'source_sha256':{name:sha(SOURCE/name) for name in ['benchmark_metrics.csv','published_metrics.csv','comparator_selection.json']},
        'appendix_figures':{'A5':'recall','A6':'precision','A7':'f1'},'new_model_calls':0}
    (target/'figure8_summary_audit_20261215.json').write_text(json.dumps(audit,indent=2)+'\n')
    return audit


def main():
    before={p.name:sha(p) for p in (PAPER/'figures').glob('*.pdf') if p.name!='study_published_benchmark.pdf'}
    audit=apply()
    with (PAPER/'figure8_summary_build.log').open('w') as log:
        subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','main.tex','review.tex'],cwd=PAPER,stdout=log,stderr=subprocess.STDOUT,check=True)
    for filename in ['main.log','review.log']:
        text=(PAPER/filename).read_text(errors='replace')
        assert not any(s in text for s in ['LaTeX Error','Undefined control sequence','undefined references','undefined citations','Float too large']),filename
    assert all(sha(PAPER/'figures'/name)==value for name,value in before.items())
    hashes={name:sha(PAPER/name) for name in ['main.pdf','review.pdf']}
    for name in ['final_results_audit.json','consistency_audit.json','sima_merge_audit.json']:
        path=PAPER/name;value=json.loads(path.read_text());value['pdf_sha256']=hashes
        value['figure8_summary_update']='figure8_summary_audit_20261215.json';path.write_text(json.dumps(value,indent=2)+'\n')
    audit['pdf_sha256']=hashes;audit['preceding_figures_unchanged']=before
    (PAPER/'figure8_summary_audit_20261215.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('Figure 8 summarised; Appendix Figures A5–A7 added and cited; both PDFs rebuilt.')

if __name__=='__main__':main()
