"""Selective Sima editorial overlay; never changes frozen experiment inputs."""
import argparse
import difflib
from html import escape
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

from experiments.consistent_figures_20261214.run import ROOT,OUT,PAPER,SOURCE
from experiments.pipeline_design.study import save_json
from experiments.pipeline_design.parallel_benchmark import locked
from experiments.updated_edfs_20261125.common import sha

WORD=ROOT/'manuscript/merged_introduction_methods_20261029.docx'
WORD_SHA='ba25620baaded8b37af68b8522f1a14693f8ecfec8269c4b0c4a1ea90fbc6f00'
PREVIEW=ROOT/'manuscript/jamia_open_sima_merged_20261214'
FILES=['introduction_merged.tex','methods_merged.tex','edf_preparation_merged.tex']
TITLE='Clinical codelist construction from event definitions using hybrid retrieval, constrained classification, and selective review'
AUTHORS=['Ruurd Kuiper','Sima Mohammadi','Judit Riera Arnau','Benedikt Becker','Miriam Sturkenboom']
AUTHOR_BLOCK=r'''\author[1,$\dagger$]{Ruurd Kuiper}
\author[1,2,$\dagger$]{Sima Mohammadi}
\author[3]{Judit Riera Arnau}
\author[2]{Benedikt Becker}
\author[1,2]{Miriam Sturkenboom}
\address[1]{\orgdiv{Department of Data Science and Biostatistics}, \orgname{University Medical Center Utrecht}, \orgaddress{Utrecht, the Netherlands}}
\address[2]{\orgname{Vaccine Monitoring Collaboration for Europe (VAC4EU)}, \orgaddress{Brussels, Belgium}}
\address[3]{\orgdiv{Department of Clinical Pharmacology}, \orgname{Vall d'Hebron University Hospital campus, Vall Hebron Institut de Recerca (VHIR), Universitat Autònoma de Barcelona (UAB)}, \orgaddress{Barcelona, Spain}}
\corresp[$\dagger$]{Ruurd Kuiper and Sima Mohammadi contributed equally to this work and share first authorship.\par}
\corresp{Corresponding author and email to be completed.}
'''

EDF=r'''\subsection{Event Definition Form preparation}
For each phenotype, a structured EDF was prepared to provide the clinical specification guiding candidate-code retrieval and classification. EDFs were generated with assistance from GPT-5 through the publicly available ChatGPT web interface in August 2026. The model was provided with published phenotype definitions from the Brighton Collaboration, ACCESS, Sentinel Initiative, ADVANCE and VAC4EU and instructed to organise the source information into a structured format suitable for semantic concept retrieval and code classification. When source definitions differed, medical reviewers reconciled their interpretation against the intended clinical scope. The model was instructed to flag missing or insufficiently specified information for reviewer clarification rather than fill gaps without source support. Reviewers could consult additional scientific literature when resolving these gaps.

The EDF structure and corresponding generation prompts were iteratively refined during pilot development to reduce ambiguity, redundancy and instructions that could lead to inconsistent code classification. Revisions focused on distinguishing explicit disease concepts from broader, nonspecific or related clinical concepts. Each EDF specified the phenotype's intended variable role, such as an incident outcome or prevalent condition, together with the preferred event name, clinical definition, synonyms, anatomical location, morphology, temporal characteristics, aetiology, and inclusion and exclusion criteria. These fields guided the clinical scope of the corresponding codelist.

LLM-generated EDFs were independently reviewed by Judit Riera Arnau and Sima Mohammadi before pipeline use. Review assessed fidelity to the source definitions, unsupported or inaccurate information, completeness of required fields, internal consistency and clarity of the classification instructions. Disagreements were discussed and, when needed, referred to a third medical doctor. EDFs were revised following review. Source EDF documents were retained alongside the reviewed YAML representations used at runtime; these include explicit Narrow and exclusion rules and relevant clinical context, with candidate anchor codes and phenotype-specific references where supplied.

The \hyperlink{app:example-edf}{appendix example EDF} reproduces a complete populated acute myocardial infarction specification. Exact EDF and reference-file versions used for the current analyses are retained in the input manifests.
'''

SUMMARY='''# Selective merge of Sima’s review — 14 December 2026

Merged from `manuscript/merged_introduction_methods_20261029.docx` (Sima's
November review of the October export). The original Word document and the
preceding manuscript version are preserved. No experimental outputs, reference
labels, EDF runtime files or frozen protocols are changed by this editorial pass.

## Incorporated

- Shortened the closing Introduction paragraph and stated the two objectives:
  retrieval coverage and agreement with expert code classifications/codelists.
  Detailed workflow settings and phase descriptions remain in Methods.
- Expanded the TrialCode Agent description, retaining its verified BibTeX
  citation rather than transferring Word citation numbers. The primary preprint
  supports model/task-dependent retrieval and expansion effects.
- Clarified phenotype complexity descriptively (synonyms, subtypes, overlapping
  concepts and nonspecific codes), without inventing a quantitative selection rule.
- Made the EDF's intended variable role explicit when defining codelist scope.
- Incorporated Sima's account of EDF preparation: GPT-5 through the public
  ChatGPT interface, reviewer resolution of source conflicts/missing information,
  and clinical review for completeness, fidelity and consistency.
- Included the author-confirmed independent EDF review by Judit Riera Arnau
  (JR) and Sima Mohammadi (SM), with consultation of a third medical doctor.
- Described the independent initial reference review without access to LLM
  code-classification outputs, followed by expert adjudication of model/reference
  discrepancies. Later reference revisions are explicitly model-informed.
- Implemented the approved title, author order and affiliations, with equal
  contribution/shared first authorship for Ruurd Kuiper and Sima Mohammadi.
- Separated clinical reference preparation from deterministic scoring: current
  scoring uses frozen, versioned references and does not perform new adjudication.
- Clarified that Streamlit loads/selects previously prepared EDFs.
- Preserved the current parallel CodeMapper pathway, numerical results,
  terminology corpus, model choices and verified citation keys. Figure 2A labels
  were simplified as requested: Decision model / Adaptive stopping; Review
  uncertain / decisions with reasoning. Removed the five explanatory text groups;
  the optional pathway retains its dashed arrows. Subsequently tightened the
  vertical spacing, restored the panel divider, matched panel-title sizes and
  removed the five requested explanatory labels from panel B.
- Updated the main model-provenance paragraph to the explicitly pinned December
  validation protocol. Moved historical Jev version inferences, exact hashes,
  generation settings and Qwen response-recovery details into a supplementary
  execution appendix. The current PDF distinguishes completed earlier results
  from the ongoing rerun; downstream test/benchmark refresh remains pending.
- Moved the 28-row published-benchmark table to Appendix Table A17, preserving
  every numerical cell and updating the cross-reference. Condensed the related-
  work table using common task/approach, evaluation and comparison categories,
  then moved it to Appendix Table A18 as subsequently requested. The main text
  retains brief study comparisons and one benchmark-performance interpretation.
- Applied the specifically approved caption and Discussion/Future work/Conclusion
  cuts. CodeMapper mechanics remain in Methods; captions retain arm descriptions
  and legends. Retained limitations while reducing repeated validation agendas.
  Subsequently consolidated the study phases, sequential selection and freezing
  explanations, and Figure 2 caption exactly as approved. Kept benchmark-specific
  processing/scoring details and the seven-phenotype list. Branch refresh scope
  remains in provenance. Introduction consolidation remains unapplied.

## Deliberately not adopted / author completion items

1. **Pilot count:** earlier text says ten development phenotypes; the returned
   document says seven. The unsupported development count is omitted pending
   reconciliation. The seven validation phenotypes remain explicit and unchanged.
2. **Reference provenance records:** the author has confirmed the reviewer
   identities and initial-review independence. Retain the per-code adjudication
   ledger and exact initial/final version links to support separate counts of
   confirmed additions. The third medical doctor is identified only as AA in
   the source; no full name is invented. Later revisions are model-informed.
3. **Unreported analyses:** no new claim of an initial-versus-final EDF experiment,
   conditional classification metrics or counts of LLM-discovered/adjudicated
   additions. These need matching analyses or source records before reporting.
4. **Appendix promises:** do not claim a complete prompt/version/source archive
   exists merely because the returned draft promises one.
5. **Terminology metadata:** retain six systems and recorded source identifiers;
   do not introduce conflicting edition dates, say five exports, or assume all
   unavailable reference codes are historical.
6. **Study structure:** retain the current three-phase account and 21 internal
   EDF/reference pairs; do not silently relabel the 13 additional phenotypes as
   an already completed fourth phase for both refreshed branches.
7. **Correspondence:** author order, affiliations, title and shared first
   authorship are now approved and implemented. Corresponding author/email and
   detailed contributor roles remain to be supplied.
8. **Current implementation:** do not restore post-review Narrow-seed mapping,
   no-descendant wording or historical model selections superseded by the new
   parallel pathway and consistency refresh.

The TrialCode Agent wording was checked against the primary preprint:
https://www.medrxiv.org/content/10.64898/2026.08.20.26360962v1.full

`sima_merge_audit.json` records before/after hashes and preserved numerical files.
`sima_before_after.html` shows the exact prose changes. The same overlay is
reapplied after the ongoing consistent-results rebuild, so it survives that
automatic publication step.
'''


def transform(intro,methods,edf):
    old=('TrialCode Agent, also reported as a preprint, evaluated terminology-assisted code-set construction for trial emulation.')
    new=('TrialCode Agent, also reported as a preprint, evaluated code-set construction across multiple clinical terminologies against expert-built reference sets and found that the benefits of retrieval and terminology-guided expansion varied by model and task.')
    intro=intro.replace(old,new)
    start=intro.index('This study aims to develop and evaluate an LLM-assisted workflow')
    end=intro.index(r'\begin{figure*}',start)
    closing=('This study aims to develop and evaluate an LLM-assisted workflow for phenotype codelist development in VAC4EU. '
        'Specifically, we assess candidate-code retrieval coverage relative to expert reference codelists and agreement between model-produced and expert code classifications and final codelists. '
        'Reviewed Event Definition Forms (EDFs) provide the clinical and semantic specification for the EDF-based analyses. '+
        r'Figure~\ref{fig:study-goal} illustrates the EDF-to-codelist task alongside manual construction.'+'\n\n')
    intro=intro[:start]+closing+intro[end:]
    methods=re.sub(r'The initial EDF-development pilot comprised \d+ phenotypes, as described below\.\s*','',methods)
    methods=methods.replace('The updated proprietary analyses used 21 registered EDF/reference pairs;',
        'The updated dataset comprised 21 registered EDF/reference pairs;')
    original_reference_review=('Reference codelists were reviewed by two reviewers to assess consistency between the EDF definition and the assigned code classifications.')
    confirmed_reference_review=('Judit Riera Arnau and Sima Mohammadi independently reviewed the initial reference codelists against the corresponding EDF, without access to the LLM code-classification outputs. Disagreements were resolved through discussion and expert consensus.')
    methods=methods.replace(original_reference_review,confirmed_reference_review)
    reference_addendum=('After comparison of LLM-generated codelists with the initial references, medical reviewers assessed discrepancies against the EDF. Confirmed reference omissions or misclassifications were corrected, including the addition of previously unlisted codes judged to meet the Narrow criteria. These subsequent reference revisions were informed by expert adjudication of model--reference discrepancies. Performance was calculated against the fixed, versioned reference files supplied for each run.\n\n')
    reference_anchor='The three reference categories were retained in the source files.'
    if reference_addendum not in methods:
        assert reference_anchor in methods
        methods=methods.replace(reference_anchor,reference_addendum+reference_anchor,1)
    anchor='variation in clinical and semantic complexity.'
    addition=' The selected phenotypes varied in their synonyms, clinical subtypes, overlapping concepts and nonspecific code representations. Each EDF specified the intended variable role, such as an incident outcome or prevalent condition, to guide the scope of its codelist.'
    if addition not in methods:
        assert anchor in methods
        methods=methods.replace(anchor,anchor+addition,1)
    old=('Codes absent from a reference were scored as negative without an additional adjudication step in the scoring procedure. '
         'Such false positives indicate disagreement with the supplied reference, which may be incomplete; they do not by themselves establish clinical ineligibility.')
    new=('Scoring used fixed, versioned reference files and performed no new clinical adjudication. '
         'A Narrow prediction absent from the frozen reference counted as a false positive, indicating disagreement with the supplied reference, which may be incomplete, rather than establishing clinical ineligibility.')
    methods=methods.replace(old,new)
    methods=methods.replace('provides EDF and terminology selection, retrieval and stopping controls,',
        'loads previously prepared EDFs and provides terminology selection, retrieval and stopping controls,')
    return {'introduction_merged.tex':intro,'methods_merged.tex':methods,'edf_preparation_merged.tex':EDF}


def frontmatter(target):
    path=target/'main.tex';main=path.read_text()
    first=main.index(r'\author[');last=main.index(r'\input{abstract.tex}',first)
    main=main[:first]+AUTHOR_BLOCK+main[last:]
    main=re.sub(r'\\title\[[^\]]*\]\{[^\n]*\}',lambda _:r'\title[Clinical codelist construction from event definitions]{'+TITLE+'}',main,count=1)
    main=re.sub(r'pdftitle=\{[^}]*\}',lambda _:'pdftitle={'+TITLE+'}',main,count=1)
    main=re.sub(r'pdfauthor=\{[^}]*\}',lambda _:'pdfauthor={'+', '.join(AUTHORS)+'}',main,count=1)
    main=main.replace('[To be completed after author names and roles are confirmed.]','[Detailed contributor roles to be completed.]')
    path.write_text(main)
    save_json(target/'approved_authorship.json',{'title':TITLE,'author_order':AUTHORS,
        'affiliation_numbers':[[1],[1,2],[3],[2],[1,2]],'shared_first_authors':AUTHORS[:2],
        'approval':'User explicitly approved the proposed author list, updated title and shared first authorship.',
        'reviewers':{'JR':'Judit Riera Arnau','SM':'Sima Mohammadi'},
        'reference_review':'Initial review independent of LLM code predictions; later expert adjudication is model-informed.'})


def concise_execution_methods(target):
    """Keep the study protocol in Methods and implementation history in the appendix."""
    complete=(target/'consistency_audit.json').exists()
    methods=(target/'methods_merged.tex').read_text()
    recovery='During resumed evaluation, a Qwen response reached'
    if recovery in methods:
        first=methods.index(recovery);last=methods.index('\n\n',first)
        methods=methods[:first]+('Model responses were checked for valid structure and complete candidate coverage before scoring. '+
            r'Implementation settings and recovery procedures are reported in the \hyperlink{app:execution-details}{appendix}.')+methods[last:]
    methods=methods.replace('Laya was withdrawn after excessive Narrow decisions, including unrelated codes, in early validation runs; its incomplete outputs were excluded from selection. ', '')
    methods=methods.replace('The ceiling was introduced after Laya continued including unrelated codes; verified ranked-prefix decisions were reused. ', '')
    start='JPT-4B used its published question format, temperature 1.036'
    if start in methods:
        first=methods.index(start);last=methods.index('Possible EDF rules remained',first)
        methods=methods[:first]+'JPT-4B used its published question format and entropy-derived confidence. GPT review used medium reasoning effort. '+methods[last:]
    (target/'methods_merged.tex').write_text(methods)
    status=('The validation analyses use' if complete else 'The ongoing validation rerun specifies')
    provenance=(r'\subsection{Model versions and reproducibility}'+'\n\n'+status+
        r' fixed model identifiers: \texttt{jev-1.14.0}, \texttt{gpt-6-luna} and \texttt{gpt-6.1-sol}, with pinned revisions of JPT-4B, Qwen3.5-9B-8bit and MiniLM. The proprietary branch uses OpenAI text-embedding-3-large. EDFs, reference files and model configurations are versioned; provider-returned model identifiers and execution dates are archived. '+
        r'Exact revisions, checkpoint-reuse criteria and execution details are provided in the \hyperlink{app:execution-details}{appendix}.'+'\n\n'+
        ('Figures 1--6 use the revised validation configuration. ' if complete else 'The current PDF retains the preceding completed results while the validation rerun is in progress. ')+
        'The retrospective test and published-benchmark results retain earlier configurations pending their corresponding refresh. '
        'The fourteen-EDF retrospective test uses the proprietary branch; refreshed local retrospective tests remain pending.\n')
    (target/'study_model_provenance.tex').write_text(provenance)
    historical=(SOURCE/'study_model_provenance.tex').read_text()
    historical=historical[historical.index('The historical Jev runs requested'):]
    settings=(r'\clearpage\hypertarget{app:execution-details}{}'+'\n'+
        r'\section*{Supplementary execution and model provenance}'+'\n'+
        r'\subsection*{Current validation protocol}'+'\n'+
        'The December 2026 rerun covers both branches on the same seven revised validation EDF/reference pairs and 619,527-code corpus. Version 02 EDFs and references are selected where available. The local branch uses MiniLM at 30:70 lexical:semantic weighting; the proprietary branch uses OpenAI text-embedding-3-large at 45:55. Preliminary models and reviewers are selected sequentially on validation data. The optional parallel CodeMapper arm retains those choices.\n\n'+
        r'Jev is requested explicitly as \texttt{jev-1.14.0}. OpenAI requested IDs are \texttt{gpt-6-luna} and \texttt{gpt-6.1-sol}; returned IDs and execution times are archived. Hosted weight immutability cannot be independently guaranteed. Local revision hashes are MiniLM \texttt{1110a243fdf4706b3f48f1d95db1a4f5529b4d41}, JPT-4B \texttt{78312f855b8bebf83ae7e9e8f05b5a0f73f519a9} and Qwen \texttt{16daa4818c54ce5f5436f929d52542eb65bbed9d}. Model loading uses the pinned local snapshots offline.'+'\n\n'+
        'Inputs, model settings, score arrays and implementation hashes are frozen before execution. Completed outputs are reused only after verification of identical inputs and settings, retaining checkpoint hashes and original signatures. A reference-only change permits rescoring saved predictions without new inference when it leaves the EDF, candidate inputs, stopping and review policies, and selected configuration unchanged. If validation-based selection changes, downstream inference may need updating.\n\n'+
        r'\subsection*{Generation settings and response recovery}'+'\n'+
        'JPT-4B uses its published question format, temperature 1.036 and entropy-derived confidence through MLX. GPT review uses medium reasoning effort. Qwen review uses a 1,024-token thinking budget, temperature 0.6, top-p 0.95, top-k 20 and seed 42.\n\n'+
        'In resumed local evaluation, a Qwen response reached the 8,192-token output limit before completing its JSON. Invalid responses trigger recursive subdivision of the candidate batch with unchanged EDF instructions and generation settings. Subdivision changes the batch context for affected candidates and is recorded in the response audit. Each requested code must occur exactly once in a valid answer; truncated or incomplete responses are rejected. Raw responses and failures are archived. Completed compatible batches can be resumed; saved batch timings describe checkpointed calls rather than all failed attempts.\n\n'+
        r'\subsection*{Historical runs retained for comparison}'+'\n'+
        'The account below applies only to the archived checkpoints and retained earlier downstream results. It does not describe the explicitly versioned December validation rerun. Early Laya outputs were excluded from selection after excessive Narrow classifications; the final stopping policy includes a 10,000-candidate ceiling.\n\n'+historical)
    (target/'execution_details_appendix.tex').write_text(settings)
    appendix=(target/'appendix.tex').read_text()
    inclusion=r'\input{execution_details_appendix.tex}'
    if inclusion not in appendix:(target/'appendix.tex').write_text(appendix+'\n'+inclusion+'\n')
    save_json(target/'current_model_lock.json',json.loads((OUT/'model_lock.json').read_text()))


def simplify_figure2a(target):
    path=target/'figures/study_workflows.svg'
    ns='http://www.w3.org/2000/svg';ET.register_namespace('',ns)
    # Rebuild from the preserved template so repeated editorial passes cannot
    # accumulate coordinate shifts. The inference publisher changes only the
    # panel-B ranking label, which the author has requested removing altogether.
    tree=ET.parse(SOURCE/'figures/study_workflows.svg');root=tree.getroot()
    panel=root.findall('{'+ns+'}svg')[0]
    remove={'Each code once','+ chosen candidate ceiling',
        'Selected low-confidence decisions','Same review settings as usual',
        'ALL valid CodeMapper codes','Classified when enabled;',
        'not limited by ranking cutoff',
        'Keep only codes present in the study terminology corpus.',
        'When enabled, combine both routes, deduplicate code–terminology pairs, and classify each code once. No mapping step after review.'}
    replacements={'Preliminary model':'Decision model','Narrow / Exclude':'Adaptive stopping',
        'Uncertain decisions':'Review uncertain','GPT review':'decisions with reasoning'}
    for element in list(panel):
        if element.tag=='{'+ns+'}text':
            value=element.text or ''
            if value in remove or (value=='Adaptive stopping' and element.get('x')=='685'):
                panel.remove(element)
            elif value in replacements:
                element.text=replacements[value]
                if element.get('x')=='1305':element.set('font-size','18')
        elif element.tag=='{'+ns+'}rect' and element.get('x')=='1010':
            element.set('height','200')
        elif element.tag=='{'+ns+'}path' and element.get('d')=='M40 800 H1800':
            panel.remove(element)
    optional=ET.Element('{'+ns+'}g',{'transform':'translate(0,-90)'})
    moving=False
    for element in list(panel):
        if element.text=='OPTIONAL CODEMAPPER CONCEPT RETRIEVAL':moving=True
        if not moving:continue
        route=element.get('d','')
        if route=='M155 390 V635 H307':
            element.set('d','M155 390 V545 H307')
        elif route=='M960 635 H985 V370 H1002':
            element.set('d','M960 545 H985 V370 H1002')
        else:
            panel.remove(element);optional.append(element)
    panel.append(optional)
    panel.set('height','700');panel.set('viewBox','0 0 1840 700')
    panel.append(ET.Element('{'+ns+'}path',{'d':'M40 680 H1800','fill':'none','stroke':'#C9D3DA','stroke-width':'1.5'}))
    second=root.findall('{'+ns+'}svg')[1]
    remove_b={'No reference labels in classification prompts.','Previously used in development',
        'Full CPRD + Read-code subset','MiniLM ranking','Branch-specific ranking',
        'Select settings on validation data; evaluate both frozen pipelines.'}
    body=ET.Element('{'+ns+'}g',{'transform':'translate(0,-50)'})
    in_panel_b=False
    for element in list(second):
        value=element.text or ''
        if element.tag=='{'+ns+'}defs':continue
        if element.tag=='{'+ns+'}rect' and element.get('width')=='100%':continue
        if value=='B':in_panel_b=True
        # The source embeds cropped-out legacy panel-A geometry above B.
        if not in_panel_b or value in remove_b:
            second.remove(element);continue
        if element.tag=='{'+ns+'}text' and value in {'B','Study design'}:
            # Panel B's 1600-unit viewBox scales by 1840/1600.
            element.set('font-size',str(32*1600/1840));continue
        if element.tag=='{'+ns+'}rect':
            if element.get('x')=='620':element.set('height','200')
            elif element.get('x')=='1055':element.set('height','135')
        second.remove(element);body.append(element)
    second.append(body)
    second.set('y','700');second.set('height','640');second.set('viewBox','0 640 1600 556.52173913')
    root.set('height','1340');root.set('viewBox','0 0 1840 1340')
    tree.write(path,encoding='unicode')
    for suffix in ['pdf','png']:
        subprocess.run(['rsvg-convert','-f',suffix,'-o',str(path.with_suffix('.'+suffix)),str(path)],check=True)


def shorten_tables(target):
    results=target/'study_results.tex'
    text=results.read_text()
    label=r'\label{tab:study-benchmark}'
    if label in text:
        middle=text.index(label)
        first=text.rindex(r'\begin{table*}',0,middle)
        last=text.index(r'\end{table*}',middle)+len(r'\end{table*}')
        table=text[first:last]
        # Preserve every benchmark value; relocate only its container/caption.
        moved=(r'\clearpage\begingroup\renewcommand{\thetable}{A17}'+'\n'+
            table.replace(r'\begin{table*}[tbp]',r'\begin{table}[!htbp]').replace(r'\end{table*}',r'\end{table}')+
            '\n'+r'\endgroup\clearpage'+'\n')
        (target/'benchmark_table_appendix.tex').write_text(moved)
        text=text[:first]+text[last:]
    assert (target/'benchmark_table_appendix.tex').exists()
    text=text.replace(r'; Table~\ref{tab:study-benchmark} lists the completed runs.',
        r'; Appendix Table~\ref{tab:study-benchmark} lists the completed runs.')
    results.write_text(text)
    appendix=(target/'appendix.tex').read_text()
    inclusion=r'\input{benchmark_table_appendix.tex}'
    if inclusion not in appendix:
        anchor=r'\input{study_recall_losses.tex}'
        assert anchor in appendix
        appendix=appendix.replace(anchor,anchor+'\n\n'+inclusion,1)
        (target/'appendix.tex').write_text(appendix)
    related=target/'related_work.tex';original=related.read_text()
    baseline=target/'sima_before_sources';baseline.mkdir(exist_ok=True)
    if not (baseline/'related_work.tex').exists():(baseline/'related_work.tex').write_text(original)
    table=r'''\begin{table*}[tbp]
\centering
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.1}
\caption{Related approaches by task, evaluation and comparison with this study. CUI, UMLS concept unique identifier; OMOP, Observational Medical Outcomes Partnership.}
\label{tab:related-work}
\begin{tabular}{>{\raggedright\arraybackslash}p{0.14\textwidth}>{\raggedright\arraybackslash}p{0.28\textwidth}>{\raggedright\arraybackslash}p{0.28\textwidth}>{\raggedright\arraybackslash}p{0.22\textwidth}}
\toprule
Study & Task and approach & Evaluation & Comparison with this study \\
\midrule
Matthewman et al.\cite{matthewman2026} & Native-code codelists; LLM-directed retrieval and assembly. & Seven phenotypes; two corpus scopes; three RAG runs per model. & Matched benchmark; archived outputs rescored against common references. \\[4pt]
CUI-Curate\cite{blake2026} & UMLS CUI sets; semantic retrieval, graph expansion and LLM filtering. & Five concepts; repeated runs; clinician-adjudicated references. & Different identifier unit; filtering recall is conditional on retrieval. \\[4pt]
Chen et al.\cite{chen2026} & OMOP concept sets; agent-directed terminology tools and procedural guidance. & 22 development and 457 silver-test concept--terminology pairs; retrieval and cohort agreement. & Includes drugs and measurements; patient agreement is a different endpoint. \\[4pt]
Phenotype\-Refiner\cite{houghtaling2026} & Executable OMOP cohorts; specification, retrieval and diagnostic refinement. & Showcase runtime/cost and diagnostic observations; no independent accuracy validation. & Broader task; code-level accuracy does not establish cohort validity. \\[4pt]
DARWIN EU\cite{rijnbeek2026} & Clinical descriptions, concept sets and executable cohorts; expert-reviewed generation. & Protocol: eight planned phenotypes and four databases; results unavailable in inspected materials. & Overlapping concept-set task; matched definitions needed for comparison. \\[4pt]
Present study & Native codes in six terminologies; hybrid ranking, constrained classification and selective review; optional parallel retrieval. & Seven validation EDFs; fourteen retrospective test EDFs; seven-phenotype published benchmark. & Stage-level evaluation; independent clinical validation and workload assessment remain outstanding. \\
\bottomrule
\end{tabular}
\end{table*}'''
    if r'\begin{table*}' not in original:
        original=(baseline/'related_work.tex').read_text()
    first=original.index(r'\begin{table*}');last=original.index(r'\end{table*}',first)+len(r'\end{table*}')
    related.write_text(original[:first]+table+original[last:])
    main=target/'main.tex'
    main.write_text(main.read_text().replace('Tables A1--A16','Tables A1--A17').replace('Tables A6--A16','Tables A6--A17'))
    save_json(target/'table_shortening_audit.json',{
        'benchmark_table':'Moved intact to Appendix Table A17; all 28 numerical rows retained.',
        'related_work_table':'Condensed to common task/approach, evaluation and comparison columns; automatically renumbered Table 2.',
        'prose_repetition_edits':'None; suggestions require author approval.',
        'related_work_before_sha256':sha(baseline/'related_work.tex'),
        'related_work_after_sha256':sha(related),
        'moved_table_sha256':sha(target/'benchmark_table_appendix.tex')})


def apply(target,build=True):
    assert sha(WORD)==WORD_SHA,'The reviewed Word file has changed; inspect the new revision first.'
    before={name:(target/name).read_text() for name in FILES}
    simplify_figure2a(target)
    shorten_tables(target)
    protected=[target/'study_results.tex',target/'references.bib',*list((target/'figures').glob('*.pdf'))]
    protected_hashes={str(p.relative_to(target)):sha(p) for p in protected}
    # Keep the first pre-merge state as the audit base on repeated rebuilds.
    baseline=target/'sima_before_sources';baseline.mkdir(exist_ok=True)
    for name,value in before.items():
        if not (baseline/name).exists():(baseline/name).write_text(value)
    after=transform(before['introduction_merged.tex'],before['methods_merged.tex'],before['edf_preparation_merged.tex'])
    for name,value in after.items():(target/name).write_text(value)
    frontmatter(target)
    concise_execution_methods(target)
    from experiments.consistent_figures_20261214.approved_cuts import apply_cuts,without_captions
    result_before=(target/'study_results.tex').read_text()
    apply_cuts(target)
    assert without_captions(result_before)==without_captions((target/'study_results.tex').read_text())
    protected_hashes.pop('study_results.tex')
    after={name:(target/name).read_text() for name in FILES}
    assert all(sha(target/path)==value for path,value in protected_hashes.items())
    protected_hashes['study_results.tex']=sha(target/'study_results.tex')
    assert 'publicly available ChatGPT web interface' in after['edf_preparation_merged.tex']
    assert 'pilot set of 10 phenotypes' not in after['edf_preparation_merged.tex']
    assert 'corrections were quantified' not in after['methods_merged.tex']
    (target/'sima_merge_notes.md').write_text(SUMMARY)
    html=['<!doctype html><meta charset="utf-8"><title>Selective Sima merge</title>',
          '<style>body{font:15px/1.5 system-ui;margin:2em}table.diff{width:100%;font-size:13px;border-collapse:collapse}.diff td{padding:.25em;white-space:pre-wrap;overflow-wrap:anywhere;vertical-align:top}.diff_add{background:#dff4e3}.diff_sub{background:#ffe5dd}.diff_chg{background:#fff0c2}</style>',
          '<h1>Selective Sima merge</h1><p>Editorial changes only; model outputs, figures and clinical reference files are preserved.</p>']
    differ=difflib.HtmlDiff(wrapcolumn=95)
    for name in FILES:
        original=(baseline/name).read_text()
        html.append('<h2>'+escape(name)+'</h2>'+differ.make_table(original.splitlines(),after[name].splitlines(),fromdesc='Before selective merge',todesc='After selective merge',context=True,numlines=2))
    (target/'sima_before_after.html').write_text('\n'.join(html))
    if build:
        with (target/'sima_build.log').open('w') as log:
            subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','main.tex','review.tex'],cwd=target,stdout=log,stderr=subprocess.STDOUT,check=True)
        for filename in ['main.log','review.log']:
            text=(target/filename).read_text(errors='replace')
            assert all(x not in text for x in ['Undefined control sequence','LaTeX Error','undefined references','Float too large'])
    audit={'status':'complete' if build else 'applied_waiting_for_result_build','source_word':str(WORD.relative_to(ROOT)),
        'source_word_sha256':WORD_SHA,'source_author':'Sima Mohammadi',
        'title_and_authorship_approved':True,'shared_first_authors':AUTHORS[:2],
        'named_reviewers_and_initial_review_independence_author_confirmed':True,
        'before_hashes':{name:sha(baseline/name) for name in FILES},'after_hashes':{name:sha(target/name) for name in FILES},
        'numerical_results_and_figure_hashes_preserved':protected_hashes,
        'experiment_protocol_sha256':sha(OUT/'protocol.json'),'clinical_inputs_and_reference_labels_changed':False,
        'unresolved_items':'See sima_merge_notes.md',
        'pdf_sha256':{name:sha(target/name) for name in ['main.pdf','review.pdf']} if build else {}}
    save_json(target/'sima_merge_audit.json',audit)
    if build and (target/'consistency_audit.json').exists():
        consistency=json.loads((target/'consistency_audit.json').read_text())
        consistency['sima_editorial_review']='selectively merged'
        consistency['pdf_sha256']=audit['pdf_sha256']
        save_json(target/'consistency_audit.json',consistency)
    assert sha(WORD)==WORD_SHA
    return audit


def preview():
    if not PREVIEW.exists():shutil.copytree(SOURCE,PREVIEW)
    apply(PREVIEW)
    (PREVIEW/'README.md').write_text('# Selective Sima editorial merge — 14 December 2026\n\nThis version incorporates compatible Introduction/Methods edits from Sima\'s returned Word review. It preserves the last completed experimental results from ../jamia_open_parallel_20261214/. The all-branch consistency rerun is still separate and in progress. This PDF does not claim that those new runs have finished.\n\nSee sima_merge_notes.md, sima_merge_audit.json and sima_before_after.html for exact changes and unresolved author items. The same editorial overlay is applied to ../jamia_open_consistent_20261214/ after its results and editorial build complete.\n')
    # Stage the current working source too; its automatic result renderer will
    # be followed by watch(), which reapplies this overlay before final delivery.
    apply(PAPER,build=False)
    print('Selective merge preview:',PREVIEW/'main.pdf')


def watch():
    with locked(OUT/'sima_worker.lock',blocking=False):
        while True:
            path=OUT/'editorial_status.json'
            state=json.loads(path.read_text()) if path.exists() else {}
            if state.get('status')=='complete':break
            save_json(OUT/'sima_status.json',{'status':'waiting_for_consistent_results','editorial_status':state.get('status','pending')})
            time.sleep(20)
        try:
            audit=apply(PAPER)
            save_json(OUT/'sima_status.json',{'status':'complete','manuscript':str((PAPER/'main.pdf').relative_to(ROOT)),
                'source_word_sha256':WORD_SHA,'pdf_sha256':audit['pdf_sha256']})
        except Exception as exc:
            save_json(OUT/'sima_status.json',{'status':'incomplete','error_type':type(exc).__name__,'error':str(exc)[:700]})
            raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch',action='store_true');parser.add_argument('--detach',action='store_true')
    args=parser.parse_args()
    if args.detach:
        with locked(OUT/'sima_launch.lock',blocking=False):
            marker=OUT/'sima_worker.json'
            if marker.exists():
                try:os.kill(json.loads(marker.read_text())['pid'],0)
                except ProcessLookupError:pass
                else:raise RuntimeError('A Sima overlay worker is already active')
            with (OUT/'sima.log').open('a') as log:
                process=subprocess.Popen([sys.executable,'-u','-m','experiments.consistent_figures_20261214.merge_sima','--watch'],
                    cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            save_json(marker,{'pid':process.pid});print('Sima overlay worker PID',process.pid)
    elif args.watch:watch()
    else:preview()


if __name__=='__main__':main()
