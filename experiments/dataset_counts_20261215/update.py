"""Replace dataset Table 1 with evaluated Narrow-code counts on a log scale."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import numpy as np
import pandas as pd
from experiments.figure8_summary_20261215.update import PAPER,SOURCE,save,plt
from experiments.updated_edfs_20261125.common import sha
from experiments.appendix_review_20261214.update import inventory


def counts(target):
    archive=target/'dataset_counts_before_20261215'
    source=target/'supporting_data/reference_counts_original.tex'
    if not source.exists():source=archive/'study_results.tex'
    text=source.read_text()
    rows=[]
    for line in text.splitlines():
        if ' & validation & ' in line or ' & test & ' in line:
            parts=[p.strip() for p in line.split('&')]
            rows.append({'edf':parts[0],'split':parts[1],'reference_narrow':int(parts[3]),'evaluated_narrow':int(parts[4])})
    assert len(rows)==21
    frame=pd.DataFrame(rows)
    validation=pd.read_csv(SOURCE.parent/'consistent_figures_20261214/final_metrics.csv')
    tests=pd.read_csv(SOURCE/'test_metrics.csv')
    assert sorted(frame.query('split == "validation"').evaluated_narrow)==sorted(validation.drop_duplicates('phenotype').available_narrow)
    assert sorted(frame.query('split == "test"').evaluated_narrow)==sorted(tests.drop_duplicates('phenotype').available_narrow)
    assert frame.evaluated_narrow.sum()==7000 and frame.evaluated_narrow.min()==3 and frame.evaluated_narrow.max()==2585
    return frame


def plot(target,frame):
    fig,ax=plt.subplots(figsize=(7.8,5.5))
    y=np.r_[np.arange(7),np.arange(14)+8.7]
    values=frame.evaluated_narrow.to_numpy()
    ax.hlines(y,2,values,color='#999999',linewidth=.65,zorder=2)
    ax.scatter(values,y,s=25,color='#444444',zorder=3)
    for value,position in zip(values,y):
        ax.annotate(f'{value:,}',(value,position),xytext=(6,0),textcoords='offset points',va='center',fontsize=8)
    ax.set_xscale('log')
    ticks=[3,10,30,100,300,1000,3000]
    ax.set(yticks=y,yticklabels=frame.edf,xlim=(2,4500),ylim=(23.0,-1.7),
        xticks=ticks,xticklabels=['3','10','30','100','300','1,000','3,000'],
        xlabel='Evaluated Narrow reference codes (logarithmic scale)')
    ax.tick_params(axis='y',length=0,labelsize=8);ax.tick_params(axis='x',labelsize=8)
    ax.xaxis.label.set_size(9)
    ax.text(2,-1,'Validation set (7 EDFs)',fontsize=9,fontweight='bold',va='center')
    ax.text(2,7.7,'Retrospective test set (14 EDFs)',fontsize=9,fontweight='bold',va='center')
    ax.axhline(7.0,color='.75',linewidth=.6)
    ax.grid(axis='x',which='major',alpha=.2,zorder=0)
    for edge in ['top','right','left']:ax.spines[edge].set_visible(False)
    save(fig,target,'study_dataset_counts')


def apply(target=PAPER):
    archive=target/'dataset_counts_before_20261215';archive.mkdir(exist_ok=True)
    files=['study_results.tex','methods_merged.tex','discussion_merged.tex','appendix.tex','main.tex','README.md']
    for name in files:
        if not (archive/name).exists():shutil.copyfile(target/name,archive/name)
    frame=counts(target);plot(target,frame)
    frame[['edf','split','evaluated_narrow']].to_csv(target/'dataset_evaluated_narrow_counts.csv',index=False)
    path=target/'study_results.tex';text=path.read_text()
    first=text.index(r'\subsection{Dataset}');last=text.index(r'\subsection{Phase 1:',first)
    section=(r'\subsection{Dataset}'+'\n\n'+
        'The terminology corpus contains 619,527 codes across six terminologies. The 21 updated EDF/reference pairs comprise seven validation and fourteen retrospective test EDFs. Together they contain 7,000 evaluated Narrow reference codes, ranging from 3 to 2,585 per EDF '+r'(Figure~\ref{fig:study-dataset}). '+
        'These corpus-present reference codes define the recall denominator, including codes never classified. EDF and reference version 02 were selected where available; folders without reference CSVs were skipped.\n\n'+
        r'\begin{figure*}[tbp]'+'\n'+r'\centering'+'\n'+r'\includegraphics[width=\textwidth]{study_dataset_counts.pdf}'+'\n'+
        r'\caption{Evaluated Narrow reference-code counts for the seven validation and fourteen retrospective test EDFs. Counts are deduplicated code--vocabulary pairs present in the study terminology corpus. The horizontal axis is logarithmic; labels give exact counts.}'+'\n'+r'\label{fig:study-dataset}'+'\n'+r'\end{figure*}'+'\n\n')
    text=text[:first]+section+text[last:]
    text=text.replace('used in Figures 4 and 6','used in Figures~'+r'\ref{fig:study-decision_models} and~\ref{fig:study-mapping_branches}')
    path.write_text(text)
    path=target/'methods_merged.tex';text=path.read_text()
    text=text.replace(r'Table~\ref{tab:study-dataset} reports the EDF allocations and reference-code availability.',r'Figure~\ref{fig:study-dataset} shows evaluated Narrow reference-code counts by EDF and dataset split.')
    text=text.replace('AP used the full ranking before classification stopping or the 10,000-candidate ceiling; unavailable reference codes were excluded and reported separately.','AP used the full ranking before classification stopping or the 10,000-candidate ceiling.')
    text=text.replace(' Unavailable reference positives are reported separately.','')
    old='Unavailable codes are excluded from this denominator but retained as a separate coverage count. Appendix Table A12 partitions every reference Narrow code into unavailable, included, available but never classified, or classified non-Narrow categories. The last two categories sum to end-to-end FN.'
    new='Appendix Table A12 reports the reference-code audit, including evaluated positives that were included, never classified, or classified non-Narrow. The last two categories sum to end-to-end FN.'
    text=text.replace(old,new)
    text=text.replace(' Absence from the supplied corpus alone does not distinguish release mismatch, terminology scope, identifier-format differences, or an incomplete export.','')
    text=text.replace(r'\subsubsection{Code validity and reference availability}',r'\subsubsection{Code validity}')
    text=text.replace(' Reference codelists were checked against the same loaded terminology versions. Unavailable reference positives were excluded from the recall denominator and reported separately, without presuming that absence alone proved an earlier release or a hallucination.',' Reference codelists were evaluated within the same loaded terminology versions.')
    text=text.replace('ambiguous and unavailable aliases were excluded and counted.','only unambiguous aliases present in the corpus were retained.')
    path.write_text(text)
    path=target/'discussion_merged.tex';text=path.read_text().replace('Missing terminology entries restrict the recall denominator, and incomplete references may label clinically valid additions as false positives.','Incomplete references may label clinically valid additions as false positives.')
    path.write_text(text)
    path=target/'appendix.tex';text=path.read_text().replace('Figure 8 averages these values across phenotypes.',r'Figure~\ref{fig:study-published_benchmark} averages these values across phenotypes.')
    text=text.replace('matching the local branch throughout Figures 4--6.',r'matching the local branch throughout Figures~\ref{fig:study-decision_models}--\ref{fig:study-mapping_branches}.')
    path.write_text(text)
    report=inventory(target)
    assert not report['unreferenced_elements'] and not report['references_to_absent_elements']
    (target/'appendix_reference_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    audit={'status':'complete','definition':'Deduplicated Narrow reference code–vocabulary pairs present in the evaluated corpus.',
        'total':int(frame.evaluated_narrow.sum()),'minimum':int(frame.evaluated_narrow.min()),'maximum':int(frame.evaluated_narrow.max()),
        'validation_edfs':7,'test_edfs':14,'scientific_results_unchanged':True,'figure_numbering':'Dataset figure inserted as Figure 3; later figures increment automatically.',
        'source_metrics_sha256':{str(p.relative_to(SOURCE.parent.parent.parent)):sha(p) for p in [SOURCE/'test_metrics.csv',SOURCE.parent/'consistent_figures_20261214/final_metrics.csv']}}
    (target/'dataset_counts_audit_20261215.json').write_text(json.dumps(audit,indent=2)+'\n')
    return audit


def main():
    figures={p.name:sha(p) for p in (PAPER/'figures').glob('*.pdf')}
    audit=apply()
    with (PAPER/'dataset_counts_build.log').open('w') as log:
        subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','main.tex','review.tex'],cwd=PAPER,stdout=log,stderr=subprocess.STDOUT,check=True)
    for name in ['main.log','review.log']:
        text=(PAPER/name).read_text(errors='replace')
        assert not any(s in text for s in ['LaTeX Error','Undefined control sequence','undefined references','undefined citations','Float too large']),name
    assert all(sha(PAPER/'figures'/name)==value for name,value in figures.items())
    hashes={name:sha(PAPER/name) for name in ['main.pdf','review.pdf']}
    for name in ['final_results_audit.json','consistency_audit.json','sima_merge_audit.json']:
        path=PAPER/name;value=json.loads(path.read_text());value['pdf_sha256']=hashes
        value['dataset_counts_update']='dataset_counts_audit_20261215.json';path.write_text(json.dumps(value,indent=2)+'\n')
    audit['pdf_sha256']=hashes
    (PAPER/'dataset_counts_audit_20261215.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('Dataset table replaced with log-scale evaluated Narrow counts; main-text availability discussion shortened; PDFs rebuilt.')

if __name__=='__main__':main()
