"""Remove target-journal branding while preserving bibliographic journal names."""
import json
from pathlib import Path
import re
import shutil
import subprocess
from experiments.figure8_summary_20261215.update import PAPER
from experiments.updated_edfs_20261125.common import sha


def apply(target=PAPER):
    path=target/'main.tex';text=path.read_text()
    archive=target/'preprint_style_before_20261215.tex'
    if not archive.exists():archive.write_text(text)
    text=re.sub(r'^% JAMIA.*\n','',text,flags=re.M)
    for command in ['journaltitle','DOI','access','appnotes']:
        text=re.sub(r'\\'+command+r'\{[^}]*\}',lambda m:'\\'+command+'{}',text)
    if r'\input{preprint_style.tex}' not in text:
        text=text.replace(r'\begin{document}',r'\input{preprint_style.tex}'+'\n'+r'\begin{document}',1)
    assert 'JAMIA' not in text
    path.write_text(text)
    shutil.copyfile(Path(__file__).with_name('style.tex'),target/'preprint_style.tex')
    audit={'status':'complete','journal_branding_removed':True,'headers':'Preprint and page number',
        'publisher_footer_removed':True,'bibliography_unchanged':True,'scientific_content_unchanged':True}
    (target/'preprint_style_audit_20261215.json').write_text(json.dumps(audit,indent=2)+'\n')
    return audit


def main():
    figures={p.name:sha(p) for p in (PAPER/'figures').glob('*.pdf')}
    bibliography=sha(PAPER/'references.bib')
    audit=apply()
    with (PAPER/'preprint_style_build.log').open('w') as log:
        subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','main.tex','review.tex'],cwd=PAPER,stdout=log,stderr=subprocess.STDOUT,check=True)
    for name in ['main.log','review.log']:
        text=(PAPER/name).read_text(errors='replace')
        assert not any(s in text for s in ['LaTeX Error','Undefined control sequence','undefined references','undefined citations','Float too large']),name
    for name in ['main.pdf','review.pdf']:
        text=subprocess.check_output(['pdftotext','-layout',str(PAPER/name),'-'],text=True)
        body=text.split('References',1)[0]
        assert 'JAMIA' not in body and 'Volume , Issue' not in text
        assert 'Copyright and licence statements to be updated' not in text
    assert sha(PAPER/'references.bib')==bibliography
    assert all(sha(PAPER/'figures'/name)==value for name,value in figures.items())
    hashes={name:sha(PAPER/name) for name in ['main.pdf','review.pdf']}
    for name in ['final_results_audit.json','consistency_audit.json','sima_merge_audit.json']:
        path=PAPER/name;value=json.loads(path.read_text());value['pdf_sha256']=hashes
        value['preprint_style_update']='preprint_style_audit_20261215.json';path.write_text(json.dumps(value,indent=2)+'\n')
    audit.update(pdf_sha256=hashes,figures_unchanged=True)
    (PAPER/'preprint_style_audit_20261215.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('Journal branding removed; neutral preprint headers; both PDFs rebuilt and checked.')

if __name__=='__main__':main()
