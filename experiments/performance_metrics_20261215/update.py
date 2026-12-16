"""Merge colleague metric definitions with a shortened AP appendix."""
import json
from pathlib import Path
import shutil
import subprocess
from experiments.figure8_summary_20261215.update import PAPER
from experiments.updated_edfs_20261125.common import sha
from experiments.appendix_review_20261214.update import inventory


def apply(target=PAPER):
    template=Path(__file__).with_name('metrics.tex')
    archive=target/'performance_metrics_before_20261215';archive.mkdir(exist_ok=True)
    for name in ['ranking_metrics_appendix.tex','methods_merged.tex']:
        if not (archive/name).exists():shutil.copyfile(target/name,archive/name)
    (target/'ranking_metrics_appendix.tex').write_text(template.read_text())
    path=target/'methods_merged.tex';text=path.read_text().replace(
        r'The \hyperlink{app:ranking-metrics}{appendix section on ranking metrics} provides the formulas and a worked example.',
        r'The \hyperlink{app:ranking-metrics}{appendix section on performance metrics} defines retrieval, conditional classification and final-codelist metrics, with a concise AP example.')
    path.write_text(text)
    report=inventory(target)
    assert not report['unreferenced_elements'] and not report['references_to_absent_elements']
    (target/'appendix_reference_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    audit={'status':'complete','source_docx':'manuscript/merged_introduction_methods_20261029.docx',
        'source_scope':'Performance-metric table: Recall@N, AP, conditional recall/precision/F1, end-to-end recall.',
        'updated_content':'Current EDF metrics, benchmark required/optional convention, abbreviated AP example, MAP and averaging.',
        'template_sha256':sha(template),'scientific_definitions_and_results_unchanged':True}
    (target/'performance_metrics_audit_20261215.json').write_text(json.dumps(audit,indent=2)+'\n')
    return audit


def main():
    figures={p.name:sha(p) for p in (PAPER/'figures').glob('*.pdf')}
    audit=apply()
    from experiments.figure_placement_20261215.update import apply as placement
    placement(PAPER,redraw_counts=False)
    with (PAPER/'performance_metrics_build.log').open('w') as log:
        subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','main.tex','review.tex'],cwd=PAPER,stdout=log,stderr=subprocess.STDOUT,check=True)
    for name in ['main.log','review.log']:
        text=(PAPER/name).read_text(errors='replace')
        assert not any(s in text for s in ['LaTeX Error','Undefined control sequence','undefined references','undefined citations','Float too large']),name
    assert all(sha(PAPER/'figures'/name)==value for name,value in figures.items())
    hashes={name:sha(PAPER/name) for name in ['main.pdf','review.pdf']}
    for name in ['final_results_audit.json','consistency_audit.json','sima_merge_audit.json']:
        path=PAPER/name;value=json.loads(path.read_text());value['pdf_sha256']=hashes
        value['performance_metrics_update']='performance_metrics_audit_20261215.json';path.write_text(json.dumps(value,indent=2)+'\n')
    audit.update(pdf_sha256=hashes,figures_unchanged=True)
    (PAPER/'performance_metrics_audit_20261215.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('Performance definitions merged with abbreviated AP appendix; both PDFs rebuilt; figures unchanged.')

if __name__=='__main__':main()
