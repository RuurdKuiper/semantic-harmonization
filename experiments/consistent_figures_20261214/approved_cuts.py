"""Author-approved repetition cuts and appendix relocation; no result changes."""
import json
import re


def captions(text):
    """Yield balanced LaTeX caption spans, including nested groups."""
    cursor=0
    while True:
        first=text.find(r'\caption{',cursor)
        if first<0:return
        start=first+len(r'\caption{');depth=1;end=start
        while depth:
            if text[end]=='\\':end+=2;continue
            if text[end]=='{':depth+=1
            elif text[end]=='}':depth-=1
            end+=1
        yield first,end,text[start:end-1]
        cursor=end


def without_captions(text):
    for first,last,_ in reversed(list(captions(text))):text=text[:first]+text[last:]
    return text


def apply_cuts(target):
    files=['methods_merged.tex','study_results.tex','discussion_merged.tex','related_work.tex','main.tex']
    before={name:(target/name).read_text() for name in files}
    baseline=target/'approved_cuts_before_sources';baseline.mkdir(exist_ok=True)
    for name,value in before.items():
        if not (baseline/name).exists():(baseline/name).write_text(value)
    methods=before['methods_merged.tex']
    for first,last,caption in reversed(list(captions(methods))):
        if caption.startswith('(A) Primary ranking, classification'):
            caption=('(A) Primary ranking, classification and selective-review pathway, with optional parallel CodeMapper retrieval shown by dashed arrows. '
                '(B) Three-phase study design: validation using seven EDFs, retrospective testing using fourteen EDFs, and published-benchmark evaluation using seven phenotypes.')
            methods=methods[:first]+r'\caption{'+caption+'}'+methods[last:]
    first=methods.index('Phase 1',methods.index('Seven EDFs formed the validation set:'))
    last=methods.index(r'\input{edf_preparation_merged.tex}',first)
    methods=methods[:first]+(
        'Phase 1 used these seven validation EDFs to select retrieval weights, preliminary decision models and reviewers; optional parallel CodeMapper retrieval was evaluated separately. '
        'Phase 2 evaluated the frozen proprietary pipeline on fourteen updated EDF/reference pairs. Because these phenotypes had prior developmental or exploratory exposure, this was a retrospective test rather than an independent hold-out. '
        'Phase 3 evaluated both frozen branches against seven published phenotype codelists. '+
        r'Table~\ref{tab:study-dataset} reports the EDF allocations and reference-code availability. Earlier developmental runs were excluded from configuration selection.'+'\n\n')+methods[last:]
    first=methods.index('Configuration selection was sequential:',methods.index(r'\subsection{Frozen-pipeline evaluation}'))
    last=methods.index('New CPRD MiniLM embeddings',first)
    methods=methods[:first]+(
        'Configuration selection was sequential: retrieval weights were selected by mean validation average precision, followed by preliminary models and reviewers by mean validation F1. '
        'The optional parallel pathway was assessed without reselecting these components. This procedure did not jointly optimise all settings. '
        'Selected configurations were fixed before test scoring, with source hashes, package versions and model revisions retained.\n\n'
        'For the published benchmark, retrieval used phenotype names and classification used a generic current-condition policy fixed before scoring. '
        'The earlier reference-aligned developmental policy was excluded. ')+methods[last:]
    (target/'methods_merged.tex').write_text(methods)
    results=before['study_results.tex']
    for first,last,caption in reversed(list(captions(results))):
        if 'final-pipeline recall' not in caption and 'selected final pipelines' not in caption:continue
        caption=caption.replace('Hatched bars add one CodeMapper narrower-concept expansion round before classification and selective review; there is no mapping pass after review.',
            'Hatched bars include optional parallel CodeMapper retrieval.')
        caption=caption.replace('Hatched bars add name/synonym CodeMapper recognition and one narrower-concept round before classification/review.',
            'Hatched bars include optional parallel CodeMapper retrieval.')
        results=results[:first]+r'\caption{'+caption+'}'+results[last:]
    (target/'study_results.tex').write_text(results)

    related=before['related_work.tex']
    first=related.index(r'\begin{table*}');last=related.index(r'\end{table*}',first)+len(r'\end{table*}')
    table=related[first:last].replace(r'\begin{table*}[tbp]',r'\begin{table}[!htbp]').replace(r'\end{table*}',r'\end{table}')
    # Keep detailed endpoint comparisons alongside the table, with their sources.
    details=related[related.index("CUI-Curate's filtering evaluation"):].strip()
    appendix=(r'\clearpage\begingroup\renewcommand{\thetable}{A18}'+'\n'+table+'\n'+r'\endgroup'+'\n\n'+details+'\n'+r'\clearpage'+'\n')
    (target/'related_work_appendix.tex').write_text(appendix)
    benchmark_start=related.index('Our matched Matthewman comparison supports')
    benchmark_end=related.index('\n\n',benchmark_start)
    benchmark=related[benchmark_start:benchmark_end]
    benchmark=benchmark.replace('Our matched Matthewman comparison supports competitive performance rather than general superiority.',
        'In the phenotype-name Matthewman benchmark, both branches recovered most required codes, but the open-weight branch had lower precision.')
    benchmark=benchmark.replace(" The open-weight branch's lower precision further limits a claim applying to both branches.",'')
    summary=(r'\subsection{Comparison with related work}'+'\n'+
        r'Matthewman et al. and Chen et al. address codelist or concept-set authoring; CUI-Curate selects UMLS concepts for NLP, while PhenotypeRefiner and DARWIN EU extend concept selection to executable cohorts.\cite{matthewman2026,chen2026,blake2026,houghtaling2026,rijnbeek2026} Their output units and evaluation targets differ (Appendix Table~\ref{tab:related-work}).'+'\n\n'+benchmark+'\n\n'+
        r'CUI-Curate evaluates filtering conditional on retrieval, whereas Chen et al. also report agreement with reference-defined cohorts. These endpoints cannot be ranked directly against our end-to-end codelist metrics.\cite{blake2026,chen2026} Detailed comparisons appear alongside the appendix table.'+'\n')
    (target/'related_work.tex').write_text(summary)
    app=(target/'appendix.tex').read_text();inclusion=r'\input{related_work_appendix.tex}'
    if inclusion not in app:
        anchor=r'\input{benchmark_table_appendix.tex}'
        assert anchor in app
        (target/'appendix.tex').write_text(app.replace(anchor,anchor+'\n\n'+inclusion,1))

    discussion=before['discussion_merged.tex']
    discussion=discussion.replace(' The pipeline also achieved high recall in the Matthewman benchmark without phenotype-specific EDFs, suggesting applicability when only limited phenotype information is available.','')
    start='The Matthewman evaluation extends the workflow\'s applicability beyond structured EDF inputs.'
    if start in discussion:
        first=discussion.index(start);last=discussion.index('\n\n',first)
        discussion=discussion[:first]+discussion[last+2:]
    old=('Each of our configurations was run once. Fixed retrieval and constrained outputs remove some model-directed choices, but they do not establish that the complete workflow is less stochastic. Repeated fresh runs are needed to quantify stability, and the available single runs cannot establish statistically supported performance differences.')
    new=('Each configuration was run once; stability and statistically supported performance differences therefore remain unestablished, despite fixed retrieval and constrained outputs.')
    discussion=discussion.replace(old,new)
    first=discussion.index(r'\subsection{Future work}')
    discussion=discussion[:first]+r'''\subsection{Future work}
Further evaluation should combine independent phenotypes and clinically adjudicated references with repeated runs, confidence calibration and measurement of expert-review accuracy and workload. Linked terminology additions also require adjudication. Matched workflow comparisons need common clinical specifications, terminology releases, candidate universes and scoring, separating retrieval losses from selection errors. A shared benchmark could use public CUI-Curate references or requested Chen/DARWIN materials. Expert and execution-based assessments offer complementary validation.\cite{houghtaling2026,rijnbeek2026} Patient-level validity requires a separate cohort implementation and authorised clinical data.
'''
    (target/'discussion_merged.tex').write_text(discussion)
    main=before['main.tex'].replace('Evaluation on independent phenotypes, repeated runs and patient-level validation are needed to establish generalisability, stability and clinical validity.',
        'Clinical validity remains to be established.')
    main=main.replace('Tables A1--A17','Tables A1--A18').replace('Tables A6--A17','Tables A6--A18')
    (target/'main.tex').write_text(main)
    audit={'scope':'Author-approved caption, benchmark-discussion, future-validation and Methods consolidation; related-work table moved to Appendix A18.',
        'introduction_prose_changed':False,'study_design_prose_changed':True,
        'results_outside_captions_unchanged':without_captions(before['study_results.tex'])==without_captions(results),
        'before_words':{},'after_words':{}}
    for name in files:
        audit['before_words'][name]=len(re.findall(r"\b[\w'-]+\b",(baseline/name).read_text()))
        audit['after_words'][name]=len(re.findall(r"\b[\w'-]+\b",(target/name).read_text()))
    (target/'approved_cuts_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    table_audit=json.loads((target/'table_shortening_audit.json').read_text())
    table_audit['related_work_table']='Condensed comparison moved to Appendix Table A18; brief related-work discussion retained in the main text.'
    table_audit['prose_repetition_edits']='Applied only the author-approved caption, benchmark-discussion and future-validation cuts, plus the requested brief related-work overview.'
    (target/'table_shortening_audit.json').write_text(json.dumps(table_audit,indent=2)+'\n')
