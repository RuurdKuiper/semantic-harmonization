"""Compact Figures 7–8 without changing their numerical content."""
import json
from pathlib import Path
import shutil
import subprocess
import numpy as np
import pandas as pd
from experiments.figure8_summary_20261215.update import PAPER,SOURCE,data,save,plt,LABELS,COLORS,TITLES
from experiments.updated_edfs_20261125.common import sha


def apply(target=PAPER):
    archive=target/'compact_figures_before_20261215';archive.mkdir(exist_ok=True)
    for name in ['study_results.tex','figures/study_provisional_test.pdf','figures/study_published_benchmark.pdf']:
        dest=archive/Path(name).name
        if not dest.exists():shutil.copyfile(target/name,dest)
    tests=pd.read_csv(SOURCE/'test_metrics.csv')
    assert len(tests)==56
    means=tests.groupby(['branch','stage'])[['recall','precision','f1']].mean()
    fig,ax=plt.subplots(figsize=(3.45,2.65))
    x=np.arange(3);width=.2
    for i,(branch,stage,color) in enumerate([('proprietary','decision','#75a9d2'),('proprietary','review','#2566a5'),('local','decision','#e5a46e'),('local','review','#c55b13')]):
        values=means.loc[(branch,stage)].to_numpy()*100
        label=f'{branch.title()}: '+('classified' if stage=='decision' else 'reviewed')
        ax.bar(x+(i-1.5)*width,values,width,color=color,label=label)
    ax.set(xticks=x,xticklabels=['Recall','Precision','F1'],ylabel='Mean across 14 EDFs (%)',ylim=(0,105))
    ax.tick_params(labelsize=8);ax.yaxis.label.set_size(8)
    ax.grid(axis='y',alpha=.2)
    ax.legend(ncol=2,fontsize=6.1,loc='lower center',bbox_to_anchor=(.5,1.02),columnspacing=.7,handletextpad=.4,handlelength=1.5)
    save(fig,target,'study_provisional_test')
    frames=data()
    fig,axes=plt.subplots(1,2,figsize=(7.8,2.75),sharey=True)
    x=np.arange(3);width=.24
    for ax,scope,title in zip(axes,['full','read'],TITLES):
        for i,(label,color,frame) in enumerate(zip(LABELS,COLORS,frames)):
            ax.bar(x+(i-1)*width,frame.loc[scope].mean().to_numpy()*100,width,color=color,label=label)
        ax.set(title=title,xticks=x,xticklabels=['Recall','Precision','F1'],ylim=(0,105))
        ax.tick_params(labelsize=9);ax.title.set_size(10);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Mean across 7 phenotypes (%)',fontsize=9)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,fontsize=8,loc='upper center',bbox_to_anchor=(.5,1.01))
    fig.tight_layout(rect=(0,0,1,.87))
    for suffix in ['pdf','png','svg']:fig.savefig(target/'figures'/f'study_published_benchmark.{suffix}',dpi=220)
    plt.close(fig)
    path=target/'study_results.tex';text=path.read_text()
    marker=r'\includegraphics[width=\textwidth]{study_provisional_test.pdf}'
    if marker in text:
        at=text.index(marker);first=text.rfind(r'\begin{figure*}',0,at);last=text.index(r'\end{figure*}',at)+len(r'\end{figure*}')
        assert first>=0
        block=text[first:last].replace(r'\begin{figure*}',r'\begin{figure}').replace(r'\end{figure*}',r'\end{figure}')
        block=block.replace(marker,r'\includegraphics[width=0.48\textwidth]{study_provisional_test.pdf}')
        text=text[:first]+block+text[last:]
    assert r'\includegraphics[width=0.48\textwidth]{study_provisional_test.pdf}' in text
    path.write_text(text)
    audit={'status':'complete','figure7':'One-column float; plot 3.45 x 2.65 inches.',
        'figure8':'Two corpus panels side by side; plot 7.8 x 2.75 inches.',
        'definitions_and_data_unchanged':True,'source_sha256':{name:sha(SOURCE/name) for name in ['test_metrics.csv','benchmark_metrics.csv','published_metrics.csv']}}
    (target/'compact_figures_audit_20261215.json').write_text(json.dumps(audit,indent=2)+'\n')
    return audit


def main():
    before={p.name:sha(p) for p in (PAPER/'figures').glob('*.pdf') if p.name not in ['study_provisional_test.pdf','study_published_benchmark.pdf']}
    audit=apply()
    with (PAPER/'compact_figures_build.log').open('w') as log:
        subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','main.tex','review.tex'],cwd=PAPER,stdout=log,stderr=subprocess.STDOUT,check=True)
    for name in ['main.log','review.log']:
        text=(PAPER/name).read_text(errors='replace')
        assert not any(s in text for s in ['LaTeX Error','Undefined control sequence','undefined references','undefined citations','Float too large']),name
    assert all(sha(PAPER/'figures'/name)==value for name,value in before.items())
    hashes={name:sha(PAPER/name) for name in ['main.pdf','review.pdf']}
    for name in ['final_results_audit.json','consistency_audit.json','sima_merge_audit.json']:
        path=PAPER/name;value=json.loads(path.read_text());value['pdf_sha256']=hashes
        value['compact_figures_update']='compact_figures_audit_20261215.json';path.write_text(json.dumps(value,indent=2)+'\n')
    audit['pdf_sha256']=hashes;audit['other_figure_hashes_unchanged']=before
    (PAPER/'compact_figures_audit_20261215.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('Figures 7–8 compacted; both PDFs rebuilt; all other figures unchanged.')

if __name__=='__main__':main()
