"""Apply background-first, plain-language guidance to appendix tables and figures."""
from pathlib import Path
import hashlib,json,re
ROOT=Path(__file__).resolve().parents[2]
PAPER=ROOT/'manuscript/preprint_corrected_threshold_20261215'
GUIDANCE={
'Table A1':r'''A code can be selected only if it occurs in the terminology corpus searched by the pipeline. This table identifies the six exports used in Phases 1 and 2 and the number of searchable code--vocabulary pairs retained after preprocessing. Phase 3 uses a separate CPRD corpus.

Counts describe our loaded exports, not official terminology sizes or numbers of billable codes. MDR denotes MedDRA, RCD2 Read version 2, and SNOMEDCT\_US the US SNOMED edition. Source identifiers label the local exports and do not independently verify official releases. MedDRA is 28.0, but the ICPC edition cannot be confirmed from its 1993 identifier and the Read identifier denotes a local export. Separate language, hierarchy-level and active-status metadata were not documented.''',
'Table A2':r'''A reviewer can change uncertain preliminary decisions, so its contribution should be compared using the same starting answers. This table compares three reviewers applied to the same OpenAI Decisions outputs on the seven validation EDFs, before parallel CodeMapper retrieval.

Each column gives the resulting recall (R), precision (P) and F1 as percentages. Relevant codes that never reached classification still count as missed. Qwen's review of the local JPT-4B outputs is a separate comparison, shown in Table A3 and Figure A3.''',
'Table A3':r'''Summary scores can hide whether a pipeline misses relevant codes or adds reference-negative codes. This table gives the validation counts for preliminary decisions, shared-input reviewer comparisons, local-pipeline review and the final parallel-pathway comparison.

TP counts included reference positives; FP counts included reference negatives. FN counts missed positives, including codes never classified. TN counts assessed negatives correctly excluded; unassessed negatives are not counted. All counts use the evaluated reference scope.''',
'Table A4':r'''The preliminary model determines which candidates enter the codelist before uncertain decisions are reviewed. This table compares that initial selection for Jev, OpenAI Decisions and JPT-4B across the seven validation EDFs, without selective review or parallel CodeMapper retrieval.

R, P and F1 are end-to-end recall, precision and F1, expressed as percentages. All models use the same EDFs and references, with pinned revisions and the retrieval settings selected for their respective branches.''',
'Table A5':r'''Average test performance can hide substantial differences between phenotypes, and review can improve or worsen an individual codelist. This table shows both stages for every retrospective test EDF, using the same parallel CodeMapper candidates in each branch.

Classified denotes the preliminary output; Reviewed denotes the output after selective review. Each row gives one branch, EDF and stage. TP, FP and FN count included reference positives, included reference negatives and missed reference positives, respectively. R, P and F1 are end-to-end percentages; FN includes relevant codes never classified.''',
'Table A6':r'''Recovering most required codes does not guarantee a good whole-list grade: missing even one required code makes a list incorrect under the published grading rule. This table places Matthewman et al.'s original LLM-assigned grades alongside our deterministic rescoring and code-level recall and precision.

R measures required-code recall; P accepts required or optional codes. List scores award 1 for correct, 0.5 for partially correct and 0 for incorrect, then express the mean as a percentage. Rescoring uses normalised identifiers and the same fixed references as our pipelines. Each row includes seven phenotypes with three runs each, including empty submissions; the original and rescored grades are distinct evaluations.''',
'Table A7':r'''A fair scoring comparison requires the same reference list for every system. Some targets saved with the published evaluations differed from the fixed, corpus-scoped references used here. This table documents those differences so that changes in the scoring target remain visible.

Added and Removed count identifiers entering or leaving the reference; Relabeled counts changes between required and optional status. Unavailable counts archived target identifiers outside the tested corpus. Counts cover distinct identifiers across the four models and three runs. All systems use the fixed reference. Adding an optional code can affect precision, but does not add a recall requirement.''',
'Table A8':r'''Repeated calls to the same model can produce different codelists, and an average can conceal an empty submission or a particularly weak run. This table therefore retains the three published runs separately for each model, phenotype and corpus scope.

Each cell lists run 1 / run 2 / run 3 as percentages. R measures required-code recall; P accepts required or optional codes, after verified formatting normalisation. Unresolved submitted identifiers remain in the precision denominator; empty submissions receive zero recall and precision. Figures A5--A7 show phenotype-level means for Gemini 3 Pro alongside our pipelines; Figure~\ref{fig:study-published_benchmark} averages across phenotypes.''',
'Table A9':r'''Matthewman et al. used an LLM judge to score whole codelists. In inspected cases, this judge accepted some formatting differences: for example, it graded the second Gemini 3 Flash full-corpus eosinophilic oesophagitis submission as correct despite missing caret prefixes. Exact identifier matching would give that submission only 33.3\% required-code recall; accepting the verified formatting variants gives 100\%. This does not establish that their judge applied identical rules consistently across submissions. To support a fair comparison, we normalised verified formatting variants in their saved predictions before applying the same identifier-based scoring used for our outputs. The table below shows how this adjustment changes recall and precision.

R is recall of required reference codes; P is precision accepting required or optional codes. Strict R and Strict P use exact browser identifiers. Norm. R and Norm. P also accept missing ESCT caret prefixes (\texttt{\^{}}) and omitted Read trailing-dot padding when the variant uniquely identifies a browser entry. Native SNOMED identifiers were not translated because one concept can correspond to several browser entries. Each row averages 21 submissions: seven phenotypes with three runs each. Changed runs counts submissions affected by normalisation. The main comparison uses the normalised scores.''',
'Table A10':r'''An encoder can improve ranking without improving the final codelist. This comparison varies the encoder and retrieval weight on the same seven EDFs, keeping OpenAI Decisions and GPT-6.1 Sol fixed and omitting parallel CodeMapper retrieval.

Columns show BM25:semantic weights. AP measures ranking quality (0--1; higher is better). R, P and F1 are end-to-end percentages after review.''',
'Table A11':r'''The final scores in Table A10 can change through missed reference codes, additional reference-negative predictions or review decisions. This table supplies the underlying counts before and after review for each encoder and weighting condition.

Decision denotes preliminary classification; Review denotes selective review. TP, TN, FP and FN are true-positive, true-negative, false-positive and false-negative counts. N counts classified candidates; Reviewed counts candidates sent for review. FN includes reference positives never classified, while TN includes only assessed negatives, so the four confusion counts do not generally sum to N.''',
'Figure A1':r'''Lexical matching and semantic similarity can prioritise different codes. We varied their relative weights to select a balance that placed reference-positive codes early in the ranking. These curves show the validation average precision (AP) across all 21 tested weights, before classification.

MiniLM is shown above and OpenAI embeddings below. Coloured curves represent individual EDFs; black is their equally weighted mean. Higher AP indicates earlier relevant hits. Dotted lines mark the selected lexical weights, 0.30 and 0.45; semantic weight is one minus lexical weight. Both panels use the same axes and EDF colours.''',
'Figure A2':r'''Relevant codes can fall below the part of a ranking that is assessed. This figure shows how much of each reference codelist is recovered within the first 100, 1,000 and 10,000 candidates, before classification or review.

The panels show recall at those three cutoffs, from top to bottom. Recall uses all evaluated Narrow reference codes; codes below the cutoff count as missed. Weights are BM25:semantic, and AP optimum marks weights selected by mean validation average precision. Average weights the seven EDFs equally. A 100-code cutoff cannot recover every positive when a reference contains more than 100 positives.''',
'Figure A3':r'''A reviewer's performance on proprietary-model outputs does not show how much it helps the local pipeline. This figure compares codelists before and after Qwen reviews JPT-4B's uncertain decisions, using the local MiniLM 30:70 ranking and no parallel CodeMapper retrieval.

The three panels show end-to-end recall, precision and F1 as percentages for the seven validation EDFs. Average gives each EDF equal weight. This is the local counterpart to the shared-input reviewer comparison in Figure~\ref{fig:study-review_overall}.''',
'Figure A4':r'''Better retrieval does not automatically produce a better final codelist. This figure follows each encoder and weighting condition through the same OpenAI Decisions classifier and GPT-6.1 Sol reviewer, showing downstream performance without parallel CodeMapper retrieval.

Panels show end-to-end recall, precision and F1 after review. Each encoder is evaluated at 50:50 BM25:semantic weighting and at its AP-selected weighting. AP optimum denotes selection by mean validation average precision, not by these final scores. Average gives each of the seven EDFs equal weight.''',
'Figure A5':r'''The benchmark's average recall can conceal missing required codes for particular phenotypes. This figure shows which phenotypes are recovered completely and where required codes remain absent, separately for the full CPRD and Read-only corpora.

Recall is the percentage of corpus-available required codes included in the final list; optional codes do not enter its denominator. Our two pipelines include selective review and parallel CodeMapper retrieval. Gemini 3 Pro bars average three runs; our bars show one run. Average weights the seven phenotypes equally.''',
'Figure A6':r'''A codelist can recover the required codes while also including many additions unsupported by the reference. This figure shows that aspect of benchmark performance for each phenotype and corpus scope.

Precision is the percentage of predicted codes found in the required or optional reference sets. Other predictions remain in the denominator; reference disagreement does not by itself establish clinical ineligibility. Our pipelines include selective review and parallel CodeMapper retrieval. Gemini 3 Pro bars average three runs; our bars show one run. Average weights the seven phenotypes equally.''',
'Figure A7':r'''Recall and precision describe different errors; F1 summarises their balance. This figure shows the resulting benchmark F1 for each phenotype, helping identify the cases behind the overall means in Figure~\ref{fig:study-published_benchmark}.

F1 is the harmonic mean of required-code recall and precision accepting required or optional codes, calculated separately for each run. Both corpus scopes are shown. Our pipelines include selective review and parallel CodeMapper retrieval. Gemini 3 Pro bars average three runs; our bars show one run. Average weights the seven phenotypes equally.''',
'Figure A8':r'''The fourteen-EDF test average can hide phenotypes with low recall or precision. This figure shows every final test codelist separately, so those differences remain visible alongside the overall averages.

Panels show (A) recall, (B) precision and (C) F1 after selective review. Each EDF has two bars: proprietary and local, both including parallel CodeMapper retrieval. Only evaluated Narrow reference codes count as positive; Possible, Exclude and unlisted codes count as negative within the scoring scope. Each pipeline has one run per EDF. Average weights the fourteen EDFs equally, with F1 calculated per EDF before averaging.''',
}
A12=r'''Relevant codes can be missed when processing stops before reaching them or when a model excludes them. This validation audit separates those two sources of loss in the final reviewed lists, with and without parallel CodeMapper retrieval.

Included counts reference positives retained in the list. Unclassified counts positives never assessed; Non-Narrow counts positives assessed but excluded. Available equals the sum of those three columns, and the last two sum to FN. Unavailable reference positives are shown for provenance and are outside the recall denominator.'''
TABLE_TITLES={'benchmark_table_appendix.tex':'Published-benchmark results after selective review.',
              'related_work_appendix.tex':'Related approaches by task, evaluation and comparison with this study.'}
CAPTIONS={
'benchmark_table_appendix.tex':r'''Overall benchmark means can hide differences between phenotypes and between corpus scopes. This table shows the final reviewed results for each branch, phenotype and scope, including parallel CodeMapper retrieval.

Required counts reference positives; recall measures their recovery, while precision accepts required or optional codes. The whole-list grade asks a stricter completeness question: C includes every required code with no reference-negative additions; P includes every required code with reference-negative additions; I misses at least one required code. Thus a list with high recall can still receive I.''',
'related_work_appendix.tex':r'''Related studies produce different outputs and evaluate different tasks, so their reported scores cannot all be compared directly.

This table places those differences alongside each study's approach and evaluation design. Read across each row to see what the method produces, how it was assessed and how that comparison applies to this study. CUI, UMLS concept unique identifier; OMOP, Observational Medical Outcomes Partnership.''',
}
FIELDS=r'''Ranking and classification need different levels of clinical detail. The EDF-based pipeline uses selected fields to retrieve candidates, then supplies the complete populated EDF to classification and review. This table makes that allocation explicit.

Each row is an EDF field; the columns show whether it entered lexical retrieval (BM25), semantic retrieval (embeddings), or classification/review. ``Yes'' means included when populated. Both encoders received the same semantic-query text, although tokenisation and truncation could differ. Phase 3 used phenotype-name retrieval and a generic classification policy instead.'''

def sha_bytes(s):return hashlib.sha256(s).hexdigest()
def table_bodies(text):return [sha_bytes(m[0].replace(r'\\[4pt]',r'\\[1pt]').encode()) for m in re.finditer(r'\\begin\{(tabular|longtable)\}.*?\\end\{\1\}',text,re.S)]
def apply(target=PAPER):
 if (target/'appendix_structure_20261216.json').exists() and r'\section*{Table A11.' not in (target/'appendix.tex').read_text():
  return {'status':'already_streamlined','numbered_tables':5,'numbered_figures':8}
 names=['appendix.tex','study_recall_losses.tex','benchmark_table_appendix.tex','related_work_appendix.tex','edf_fields_appendix.tex']
 original={n:(target/n).read_text() for n in names};changes=[]
 p=target/'appendix.tex';s=original[p.name]
 for ident,guidance in GUIDANCE.items():
  pat=r'(\\(?:sub)?section\*\{'+re.escape(ident)+r'\.[^\n]*\}\n)(.*?)(?=\\begin\{|\\begingroup|\\Needspace)'
  m=re.search(pat,s,re.S);assert m,ident
  before=m[2];after=guidance+'\n'
  s=s[:m.start(2)]+after+s[m.end(2):]
  changes.append({'element':ident,'before':before,'after':after})
 start=s.index(r'\section*{Table A10.');end=s.index(r'\section*{Table A11.',start)
 s=s[:start]+s[start:end].replace(r'\\[4pt]',r'\\[1pt]')+s[end:]
 p.write_text(s)
 p=target/'study_recall_losses.tex';s=original[p.name];start=s.index('\n')+1;end=s.index(r'\begingroup',start)
 changes.append({'element':'Table A12','before':s[start:end],'after':A12});p.write_text(s[:start]+A12+'\n'+s[end:])
 for name,caption in CAPTIONS.items():
  s=original[name]
  s=re.sub(r'% BEGIN APPENDIX TABLE GUIDANCE.*?% END APPENDIX TABLE GUIDANCE\n?', '',s,flags=re.S)
  m=re.search(r'^\\caption\{(.*)\}$',s,re.M);assert m,name
  changes.append({'element':'Table A13' if name.startswith('benchmark') else 'Table A14','before':m[1],'after':caption})
  s=s[:m.start(1)]+TABLE_TITLES[name]+s[m.end(1):]
  label=re.search(r'\\label\{[^}]+\}',s);assert label,name
  guide='\n% BEGIN APPENDIX TABLE GUIDANCE\n'+r'\begin{minipage}{\textwidth}\raggedright'+'\n'+caption+'\n'+r'\end{minipage}\par\medskip'+'\n% END APPENDIX TABLE GUIDANCE\n'
  s=s[:label.end()]+guide+s[label.end():].lstrip('\n')
  (target/name).write_text(s)
 p=target/'edf_fields_appendix.tex';s=original[p.name];start=s.index('\n',s.index(r'\section*'))+1;end=s.index(r'\begin{center}',start)
 changes.append({'element':'EDF field-use table','before':s[start:end],'after':FIELDS});p.write_text(s[:start]+FIELDS+'\n\n'+s[end:])
 for n,before in original.items():assert table_bodies(before)==table_bodies((target/n).read_text()),'Changed numerical table body: '+n
 report={'status':'applied','numbered_tables':14,'numbered_figures':8,'additional_field_use_table':True,'numerical_table_bodies_unchanged':True,'layout_adjustment':'Table A10 extra row gaps reduced from 4pt to 1pt; font sizes unchanged. Table-content checks normalise only this spacing command.','changes':changes}
 out=ROOT/'artifacts/manuscript_review_20261216/appendix_plain_language.json'
 # Preserve the initial before-text if this editorial layer is reapplied by the publisher.
 if out.exists():
  old=json.loads(out.read_text());before={x['element']:x['before'] for x in old['changes']}
  for x in report['changes']:x['before']=before.get(x['element'],x['before'])
 out.write_text(json.dumps(report,indent=2)+'\n')
 return report
if __name__=='__main__':
 result=apply();print(f"Appendix guidance: {result['numbered_tables']} tables and {result['numbered_figures']} figures; {result['status']}.")
