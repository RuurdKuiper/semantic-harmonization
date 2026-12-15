"""Add per-EDF final test metrics for the two complete parallel-retrieval pipelines."""
import json
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
from experiments.figure8_summary_20261215.update import PAPER,SOURCE,save,plt
from experiments.updated_edfs_20261125.common import sha
from experiments.appendix_review_20261214.update import inventory

NAMES={
'acute_heart_failure':'Acute heart failure',
'acute_respiratory_distress_syndrome_ards':'Acute respiratory distress syndrome',
'anaphylaxis':'Anaphylaxis','bell_s_palsy':"Bell's palsy",'depressive_disorder':'Depressive disorder',
'fever':'Fever','gestational_diabetes':'Gestational diabetes','gout':'Gout','ischemic_stroke':'Ischemic stroke',
'leukemia':'Leukemia','pulmonary_embolism_pe':'Pulmonary embolism',
'respiratory_tract_infection_acute':'Respiratory tract infection (acute)',
'single_organ_cutaneous_vasculitis_socv':'Single organ cutaneous vasculitis','type_1_diabetes':'Type 1 diabetes'}


def apply(target=PAPER):
    source=SOURCE/'test_metrics.csv';frame=pd.read_csv(source);final=frame[frame.stage.eq('review')].copy()
    assert len(final)==28 and not final.duplicated(['branch','phenotype']).any()
    assert set(final.branch)=={'proprietary','local'} and set(final.phenotype)==set(NAMES)
    fig,axes=plt.subplots(3,1,figsize=(8.4,7.8),sharex=True,sharey=True)
    cases=list(NAMES);x=np.arange(len(cases)+1);width=.36
    for ax,metric,panel in zip(axes,['recall','precision','f1'],['A','B','C']):
        for i,(branch,color) in enumerate([('proprietary','#2566a5'),('local','#c55b13')]):
            values=final[final.branch.eq(branch)].set_index('phenotype').loc[cases,metric]
            ax.bar(x+(i-.5)*width,np.r_[values.to_numpy(),values.mean()]*100,width,color=color,label=branch.title()+' + CodeMapper')
        title='F1' if metric=='f1' else metric.title()
        ax.set(ylim=(0,105),ylabel=title+' (%)',title=f'({panel}) {title}')
        ax.title.set_size(10);ax.tick_params(axis='y',labelsize=9);ax.grid(axis='y',alpha=.2)
        ax.axvline(len(cases)-.5,color='.55',linestyle=':',linewidth=.8)
    axes[-1].set_xticks(x,labels=[*[NAMES[n] for n in cases],'Average'])
    plt.setp(axes[-1].get_xticklabels(),rotation=55,ha='right',fontsize=7.5)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=2,fontsize=9,loc='upper center',bbox_to_anchor=(.5,1))
    fig.tight_layout(rect=(0,0,1,.95),h_pad=1.1)
    for suffix in ['pdf','png','svg']:
        fig.savefig(target/'figures'/f'study_test_edf_summary.{suffix}',dpi=220)
    plt.close(fig)
    final[['branch','phenotype','recall','precision','f1']].to_csv(target/'test_appendix_figure_metrics.csv',index=False)
    path=target/'appendix.tex';text=path.read_text()
    if r'\section*{Figure A8.' in text:
        first=text.index('\\clearpage\n\\section*{Figure A8.')
        last=text.index(r'\input{execution_details_appendix.tex}',first)
        text=text[:first]+text[last:]
    blocks=[r'\clearpage',r'\section*{Figure A8. Retrospective test: per-EDF recall, precision and F1}',
        'Final reviewed results for all fourteen test EDFs: (A) recall, (B) precision and (C) F1. Each EDF has two bars, for the proprietary and local pipelines including parallel CodeMapper retrieval. Recall uses evaluated Narrow references; precision accepts Narrow references, with Possible, Exclude and unlisted codes treated as negative within the evaluated scope. F1 is calculated per EDF. Each pipeline has one run per EDF. Average weights the fourteen EDFs equally; F1 is calculated per EDF before averaging.',
        r'\begin{center}\includegraphics[width=\textwidth]{figures/study_test_edf_summary.pdf}\end{center}','']
    anchor=r'\input{execution_details_appendix.tex}';assert text.count(anchor)==1
    path.write_text(text.replace(anchor,'\n'.join(blocks)+'\n'+anchor))
    path=target/'study_results.tex';text=path.read_text()
    sentence='Appendix Figure A8 shows final per-EDF recall, precision and F1 for both pipelines including parallel CodeMapper retrieval.'
    text=text.replace('Appendix Figures A8--A10 show final per-EDF recall, precision and F1, respectively, for both pipelines including parallel CodeMapper retrieval.',sentence)
    if sentence not in text:
        anchor='Appendix Table A5 reports per-EDF results and confusion counts.';assert text.count(anchor)==1
        text=text.replace(anchor,anchor+' '+sentence,1)
    path.write_text(text)
    path=target/'main.tex';text=path.read_text().replace('Figures A1--A7','Figures A1--A8').replace('Figures A1--A10','Figures A1--A8');path.write_text(text)
    report=inventory(target)
    assert not report['unreferenced_elements'] and not report['references_to_absent_elements'],report
    (target/'appendix_reference_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    audit={'status':'complete','source_sha256':sha(source),'source_rows':len(frame),'plotted_final_rows':len(final),
        'stage':'review','topology':'parallel CodeMapper','appendix_figures':{'A8':'Three panels: recall, precision and F1, all 14 EDFs per panel'},
        'averaging':'Equal-weight arithmetic mean across 14 EDFs; F1 per EDF before averaging.',
        'new_model_calls':0,'scientific_results_unchanged':True}
    (target/'test_appendix_figures_audit_20261215.json').write_text(json.dumps(audit,indent=2)+'\n')
    return audit


def main():
    before={p.name:sha(p) for p in (PAPER/'figures').glob('*.pdf') if not p.name.startswith('study_test_edf_')}
    audit=apply()
    from experiments.figure_placement_20261215.update import apply as placement
    placement(PAPER,redraw_counts=False)
    with (PAPER/'test_appendix_figures_build.log').open('w') as log:
        subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','main.tex','review.tex'],cwd=PAPER,stdout=log,stderr=subprocess.STDOUT,check=True)
    for name in ['main.log','review.log']:
        text=(PAPER/name).read_text(errors='replace')
        assert not any(s in text for s in ['LaTeX Error','Undefined control sequence','undefined references','undefined citations','Float too large']),name
    assert all(sha(PAPER/'figures'/name)==value for name,value in before.items())
    hashes={name:sha(PAPER/name) for name in ['main.pdf','review.pdf']}
    for name in ['final_results_audit.json','consistency_audit.json','sima_merge_audit.json']:
        path=PAPER/name;value=json.loads(path.read_text());value['pdf_sha256']=hashes
        value['test_appendix_figures_update']='test_appendix_figures_audit_20261215.json';path.write_text(json.dumps(value,indent=2)+'\n')
    audit['pdf_sha256']=hashes;audit['existing_figures_unchanged']=True
    (PAPER/'test_appendix_figures_audit_20261215.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('Appendix Figure A8 combines all three metrics on one page; final reviewed results for all 14 EDFs; both PDFs rebuilt.')

if __name__=='__main__':main()
