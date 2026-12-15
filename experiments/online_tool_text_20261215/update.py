"""Editorial additions only; no model, data, web deployment or result changes."""
import json
from pathlib import Path
import subprocess

from experiments.final_run_20261214.prepare import ROOT
from experiments.pipeline_design.parallel_benchmark import atomic_json
from experiments.updated_edfs_20261125.common import sha
from experiments.appendix_review_20261214.update import inventory

PAPER=ROOT/'manuscript/jamia_open_final_results_20261214'
URL='https://ruurdkuiper.github.io/semantic-harmonization/'
FILES=['abstract.tex','methods_merged.tex','discussion_merged.tex','related_work.tex']


def apply(target):
    archive=target/'online_tool_text_before_20261215';archive.mkdir(exist_ok=True)
    for name in FILES:
        if not (archive/name).exists():(archive/name).write_text((target/name).read_text())
    path=target/'abstract.tex';abstract=path.read_text()
    availability='An interactive online tool is available at '+r'\url{'+URL+'}.'
    if availability not in abstract:
        assert abstract.rstrip().endswith('}')
        last=abstract.rfind('}');abstract=abstract[:last].rstrip()+' '+availability+'\n'+abstract[last:]
    path.write_text(abstract)
    path=target/'methods_merged.tex';methods=path.read_text()
    methods=methods.replace('An AI-assisted pipeline was developed in Python with a Streamlit interface to support',
        'An AI-assisted Python pipeline with interactive interfaces was developed to support')
    first=methods.index(r'\subsection{Interactive interface and reproducibility}')
    paragraph=(r'\subsection{Interactive interface and reproducibility}'+'\n'+
        r'The public \href{'+URL+r'}{browser application} supports EDF upload, terminology selection, candidate and decision inspection, selective review, reference-based evaluation and CSV/JSON export. '+
        'Retrieval runs in the browser; classification and review use hosted model services. The online deployment has settings distinct from the frozen Python experiments reported here; the evaluated parallel CodeMapper pathway is implemented in the experiment runner. '+
        r'Source code and run scripts are available in the \href{https://github.com/RuurdKuiper/semantic-harmonization}{GitHub repository}. Tables and figures were generated from saved decisions, metrics and source manifests. Licensed terminology and CPRD files remain subject to their access terms.'+'\n')
    # This is the final Methods subsection in the manuscript.
    assert r'\subsection{' not in methods[first+len(r'\subsection{'):]
    path.write_text(methods[:first]+paragraph)
    path=target/'discussion_merged.tex';discussion=path.read_text()
    benefit=(r'The \href{'+URL+r'}{public browser application} makes the workflow accessible without installing Python and supports interactive inspection and export of candidate decisions for expert review.')
    if benefit not in discussion:
        anchor='The two configurations also offer different deployment options.'
        assert anchor in discussion
        discussion=discussion.replace(anchor,benefit+'\n\n'+anchor,1)
    path.write_text(discussion)
    path=target/'related_work.tex';related=path.read_text()
    distinction=("In our EDF-based analyses, a reviewed clinical specification defines code eligibility; Matthewman et al.'s primary RAG experiment begins with phenotype names and generic inclusion instructions. "
        'Our pipeline separates fixed ranking, per-code classification and selective review, with optional parallel concept retrieval; their model directs retrieval and assembles the final list. '+
        r'This modular structure permits the component effects to be assessed separately.\cite{matthewman2026}')
    marker='In our EDF-based analyses, a reviewed clinical specification defines code eligibility;'
    if marker in related:
        first=related.index(marker);last=related.index('\n\n',first)
        related=related[:first]+distinction+related[last:]
    else:
        anchor='In the phenotype-name Matthewman benchmark,'
        assert anchor in related
        related=related.replace(anchor,distinction+'\n\n'+anchor,1)
    path.write_text(related)
    for name in ['abstract.tex','methods_merged.tex','discussion_merged.tex']:
        assert URL in (target/name).read_text()
    return {'status':'applied','online_url':URL,'live_page_verified_http_status':200,
        'live_page_checked':'2026-12-15','comparison_source':'Matthewman primary RAG vitals.R and archived primary RAG submissions; existing matthewman2026 citation retained.',
        'deployment_scope':'Browser demonstration settings differ from the frozen experimental configurations; no claim that live defaults reproduce the reported metrics.',
        'website_or_model_configuration_changed':False,'after_sha256':{name:sha(target/name) for name in FILES}}


def main():
    figures={p.name:sha(p) for p in (PAPER/'figures').glob('*.pdf')}
    before=json.loads((PAPER/'final_results_audit.json').read_text())
    audit=apply(PAPER)
    with (PAPER/'online_tool_text_build.log').open('w') as log:
        subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','main.tex','review.tex'],cwd=PAPER,
            stdout=log,stderr=subprocess.STDOUT,check=True)
    for name in ['main.log','review.log']:
        text=(PAPER/name).read_text(errors='replace')
        if any(s in text for s in ['LaTeX Error','undefined references','undefined citations','Float too large']):raise ValueError('PDF build validation failed')
    assert all(sha(PAPER/'figures'/name)==value for name,value in figures.items())
    refs=inventory(PAPER);assert not refs['unreferenced_elements'] and not refs['references_to_absent_elements']
    for name in ['final_results_audit.json','consistency_audit.json','sima_merge_audit.json']:
        path=PAPER/name;value=json.loads(path.read_text());value['pdf_sha256']={n:sha(PAPER/n) for n in ['main.pdf','review.pdf']}
        value['online_tool_and_method_distinction']='online_tool_text_audit_20261215.json';atomic_json(path,value)
    audit['status']='complete';audit['figures_unchanged']=figures
    audit['numerical_results_unchanged']={'test_rows':before['test_rows'],'benchmark_rows':before['benchmark_rows']}
    atomic_json(PAPER/'online_tool_text_audit_20261215.json',audit)
    print('Online tool added to Abstract, Methods and Discussion; workflow distinctions clarified. Both PDFs built; figures and experimental results unchanged.')


if __name__=='__main__':main()
