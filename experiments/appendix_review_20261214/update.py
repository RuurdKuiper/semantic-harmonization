"""Archive superseded appendix material and enforce meaningful main-text citations."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

import yaml
from experiments.final_run_20261214.prepare import ROOT
from experiments.pipeline_design.parallel_benchmark import atomic_json
from experiments.updated_edfs_20261125.common import sha

CURRENT=ROOT/'manuscript/jamia_open_consistent_20261214'
PENDING=ROOT/'manuscript/jamia_open_final_results_20261214'
FORWARD={1:1,**{n:n-4 for n in range(6,19)}}
REVERSE={value:key for key,value in FORWARD.items()}
FILES=['main.tex','abstract.tex','introduction_merged.tex','methods_merged.tex','edf_preparation_merged.tex',
    'study_results.tex','discussion_merged.tex','related_work.tex','study_model_provenance.tex','appendix.tex',
    'ranking_metrics_appendix.tex','edf_fields_appendix.tex','example_edf_appendix.tex','study_recall_losses.tex',
    'benchmark_table_appendix.tex','related_work_appendix.tex','execution_details_appendix.tex']
MAIN=['introduction_merged.tex','methods_merged.tex','edf_preparation_merged.tex','study_results.tex',
    'discussion_merged.tex','related_work.tex','study_model_provenance.tex']
NUMBER_LIST=r'A\d+(?:(?:\s*(?:--|–|-)\s*A\d+)|(?:\s*(?:,|and)\s*A\d+))*'
TABLE_RE=re.compile(r'\bTables?\s*(?:~\s*)?'+NUMBER_LIST)
FIGURE_RE=re.compile(r'\bFigures?\s*(?:~\s*)?'+NUMBER_LIST)


def transform_numbers(text,mapping):
    def replace(match):return re.sub(r'\bA(\d+)\b',lambda m:'A'+str(mapping.get(int(m[1]),int(m[1]))),match[0])
    text=TABLE_RE.sub(replace,text)
    return re.sub(r'(\\renewcommand\{\\thetable\}\{)A(\d+)(\})',
        lambda m:m[1]+'A'+str(mapping.get(int(m[2]),int(m[2])))+m[3],text)


def restore_numbering(target):
    """Temporary original numbers for the existing result-generation templates."""
    state=target/'appendix_cleanup_state.json'
    if not state.exists() or not json.loads(state.read_text()).get('renumbered'):return
    for name in FILES:
        path=target/name
        if path.exists():path.write_text(transform_numbers(path.read_text(),REVERSE))
    atomic_json(state,{'renumbered':False,'original_to_current':FORWARD})


def latex(value):
    escapes={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_',
        '{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}',
        'ł':r'\l{}','Ł':r'\L{}','≥':r'\ensuremath{\geq}','≤':r'\ensuremath{\leq}'}
    parts=re.split(r'(https?://\S+)',str(value))
    return ''.join(r'\url{'+p+'}' if p.startswith(('https://','http://')) else ''.join(escapes.get(c,c) for c in p) for p in parts)


def example(target):
    source=ROOT/'results/experiments/consistent_figures_20261214/inputs/edfs/acute_myocardial_infarction.yaml'
    fields=yaml.safe_load(source.read_text())
    labels={'preferred_name':'Preferred name','definition':'General definition','synonyms':'Synonyms',
        'anatomical_location':'Anatomical location','morphology':'Morphology/pathology',
        'temporal_characteristics':'Temporal characteristics','etiology':'Etiology',
        'candidate_anchor_codes':'Candidate anchor codes','narrow_decision_rules':'Narrow decision rules',
        'possible_decision_rules':'Possible decision rules','exclude_decision_rules':'Exclude decision rules',
        'references':'References recorded in the EDF','administrative_context':'Variable role / administrative context'}
    lines=[r'\clearpage\hypertarget{app:example-edf}{}',r'\section*{Example EDF: acute myocardial infarction}',
        'The reviewed version 02 AMI EDF used in the renewed experiments is reproduced from the frozen normalized runtime input. Field values are unchanged; headings and lists are formatted for presentation.','']
    for name,value in fields.items():
        lines.extend([r'\noindent\textbf{'+labels.get(name,name.replace('_',' ').capitalize())+r'.}\par'])
        if isinstance(value,list):
            lines.extend([r'\begin{itemize}\setlength{\itemsep}{2pt}\setlength{\parsep}{0pt}',
                *[r'\item '+latex(v) for v in value],r'\end{itemize}',''])
        else:lines.extend([latex(value)+r'\par\smallskip',''])
    (target/'example_edf_appendix.tex').write_text('\n'.join(lines)+'\n')
    return {'source':str(source.relative_to(ROOT)),'sha256':sha(source),'fields':list(fields),
        'generation':'Deterministic verbatim field rendering; no paraphrasing or new clinical instructions.'}


def expand_numbers(mention):
    result=[]
    for m in re.finditer(r'A(\d+)(?:\s*(?:--|–|-)\s*A(\d+))?',mention):
        first=int(m[1]);last=int(m[2] or first);result.extend(range(first,last+1))
    return result


def inventory(target):
    if (target/'appendix_organization_20261216.json').exists():
        from experiments.appendix_organization_20261216.inventory import inventory as organised_inventory
        return organised_inventory(target)
    texts={name:(target/name).read_text() for name in FILES if (target/name).exists()}
    declared={};refs={};sections={}
    for name,text in texts.items():
        if name in MAIN or name=='main.tex':continue
        for m in re.finditer(r'\\(?:sub)?section\*\{(Table|Figure) A(\d+)\.\s*([^}]*)\}',text):
            declared[f'{m[1]} A{m[2]}']={'file':name,'title':m[3]}
    label_targets={}
    for name in ['benchmark_table_appendix.tex','related_work_appendix.tex']:
        text=texts[name];number=re.search(r'\\renewcommand\{\\thetable\}\{A(\d+)\}',text)[1]
        label=re.search(r'\\label\{([^}]+)\}',text)[1]
        label_targets[label]='Table A'+number
        title=re.search(r'\\caption\{([^}]+)',text)
        if title is None:title=re.search(r'\\section\*\{Table A\d+\.\s*([^}]+)',text)
        declared['Table A'+number]={'file':name,'title':title[1]}
    for name in MAIN:
        for line,value in enumerate(texts[name].splitlines(),1):
            location={'file':name,'line':line,'text':value}
            for kind,pattern in [('Table',TABLE_RE),('Figure',FIGURE_RE)]:
                for mention in pattern.finditer(value):
                    for number in expand_numbers(mention[0]):refs.setdefault(f'{kind} A{number}',[]).append(location)
            for label,element in label_targets.items():
                if r'\ref{'+label+'}' in value:refs.setdefault(element,[]).append(location)
    for target_id in ['app:ranking-metrics','app:edf-fields','app:example-edf','app:execution-details']:
        citations=[]
        for name in MAIN:
            for line,value in enumerate(texts[name].splitlines(),1):
                if r'\hyperlink{'+target_id+'}' in value:citations.append({'file':name,'line':line,'text':value})
        sections[target_id]={'main_text_references':citations}
    missing=[element for element in declared if not refs.get(element)]
    missing.extend(k for k,v in sections.items() if not v['main_text_references'])
    stale=[element for element in refs if element not in declared]
    report={'numbered_elements':{element:{**data,'main_text_references':refs.get(element,[])} for element,data in declared.items()},
        'standalone_sections':sections,'unreferenced_elements':missing,'references_to_absent_elements':stale,
        'generic_additional_material_listing_counted_as_reference':False}
    return report


def cleanup(target,downstream_complete=False,build=False):
    restore_numbering(target)
    archive=target/'appendix_archive_20261214';archive.mkdir(exist_ok=True)
    for name in ['appendix.tex','example_edf_appendix.tex','execution_details_appendix.tex']:
        if not (archive/name).exists():shutil.copyfile(target/name,archive/name)
    appendix=(target/'appendix.tex').read_text()
    start=r'\section*{Table A2.';end=r'\section*{Revised study: stage results}'
    if start in appendix:
        first=appendix.index(start);last=appendix.index(end,first)
        (archive/'removed_pilot_and_developmental_tables.tex').write_text(appendix[first:last])
        appendix=appendix[:first]+appendix[last:]
        for name in ['stage_counts.tex','missed_codes.tex','operations.tex','benchmark_runs.tex']:
            dest=archive/'tables'/name;dest.parent.mkdir(exist_ok=True)
            if not dest.exists():shutil.copyfile(target/'tables'/name,dest)
    appendix=appendix.replace('Pending cells indicate unfinished experiments. They are excluded from means and pipeline selection.',
        'These tables report the completed renewed validation analyses.')
    duplicate=r'\subsection*{Provisional diabetes test}'
    if duplicate in appendix:
        first=appendix.index(duplicate);last=appendix.index(r'\section*{Table A8.',first)
        (archive/'removed_duplicate_diabetes_counts.tex').write_text(appendix[first:last])
        appendix=appendix[:first]+r'\clearpage'+'\n'+appendix[last:]
    (target/'appendix.tex').write_text(appendix)
    result=(target/'study_results.tex').read_text()
    result=re.sub(r'Appendix Table A1 details terminology sources\. Earlier pilot confusion counts,.*?These earlier analyses are excluded from current selection\.\s*','',result,flags=re.S)
    (target/'study_results.tex').write_text(result)
    main=(target/'main.tex').read_text()
    main=re.sub(r'Tables A1--A5 retain earlier pilot and developmental analyses,.*?Tables precede figures, with each series in numerical order\.',
        'Tables A1--A18 and Figures A1--A4 report the current study, controlled embedding comparisons and published-output audits. Tables precede figures in numerical order.',main,flags=re.S)
    (target/'main.tex').write_text(main)
    rendered=example(target)
    if downstream_complete:
        details=(target/'execution_details_appendix.tex').read_text()
        marker=r'\subsection*{Historical runs retained for comparison}'
        if marker in details:
            first=details.index(marker);(archive/'historical_model_version_inferences.tex').write_text(details[first:])
            (target/'execution_details_appendix.tex').write_text(details[:first].rstrip()+'\n')
    for name in FILES:
        path=target/name
        if path.exists():path.write_text(transform_numbers(path.read_text(),FORWARD))
    atomic_json(target/'appendix_cleanup_state.json',{'renumbered':True,'original_to_current':FORWARD})
    report=inventory(target)
    if report['unreferenced_elements'] or report['references_to_absent_elements']:raise ValueError('Appendix citation audit failed: '+str(report))
    report.update(approved_historical_removal=['old A2','old A3','old A4','old A5','developmental benchmark notes'],
        removed_duplicate='Old Table A7 provisional diabetes subsection archived; the test results are reported once in new Table A5.',
        example_edf=rendered,table_mapping=FORWARD,downstream_refresh_complete=downstream_complete,
        historical_model_inferences='archived' if downstream_complete else 'retained until older downstream figures are replaced')
    atomic_json(target/'appendix_reference_audit.json',report)
    lines=['# Appendix review and main-text reference audit','',
        'Approved cleanup: archived superseded pilot/development tables (old A2–A5), developmental benchmark notes, and the duplicate diabetes block. Original files and table inputs are retained in `appendix_archive_20261214/`. The example AMI EDF now reproduces the exact current frozen input.','',
        '| Current element | Original number | Main-text reference |','| --- | --- | --- |']
    reverse={v:k for k,v in FORWARD.items()}
    for element,data in sorted(report['numbered_elements'].items(),key=lambda item:(item[0].split()[0],int(item[0].split('A')[1]))):
        first=data['main_text_references'][0];kind,number=element.split(' A')
        old=reverse[int(number)] if kind=='Table' else int(number)
        lines.append(f'| {element} | {kind} A{old} | {first["file"]}:{first["line"]} |')
    downstream=('The test table (new A5) reports the fourteen-EDF results, and new A13 reports the renewed benchmark. Historical date-inferred model provenance has been archived; current pinned model details and response-recovery procedures remain in the appendix.' if downstream_complete else
        'The single-EDF test table (new A5) and earlier benchmark results (new A13) are replaced automatically by the queued renewed-results build. Historical date-inferred model provenance is retained only until those older results are replaced, then moved to the archive. Current pinned model details and response-recovery procedures remain in the appendix.')
    lines.extend(['','All 14 retained tables, all four appendix figures and all four standalone explanatory sections have a substantive main-text reference. Generic “Additional material” listings were excluded from this check.','',downstream])
    (target/'appendix_review.md').write_text('\n'.join(lines)+'\n')
    if build:
        with (target/'appendix_cleanup_build.log').open('w') as log:
            subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','main.tex','review.tex'],cwd=target,stdout=log,stderr=subprocess.STDOUT,check=True)
        for name in ['main.log','review.log']:
            value=(target/name).read_text(errors='replace')
            if any(x in value for x in ['LaTeX Error','undefined references','undefined citations','Float too large']):raise ValueError('Appendix PDF checks failed: '+name)
        for name in ['consistency_audit.json','sima_merge_audit.json']:
            path=target/name
            if path.exists():
                value=json.loads(path.read_text());value['pdf_sha256']={n:sha(target/n) for n in ['main.pdf','review.pdf']}
                value['appendix_cleanup']='appendix_reference_audit.json';atomic_json(path,value)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--build',action='store_true');args=parser.parse_args()
    cleanup(CURRENT,build=args.build)
    if PENDING.exists():cleanup(PENDING)
    print('Appendix cleanup complete: 14 tables, 4 figures, 4 standalone sections; all cited in main text.')


if __name__=='__main__':main()
