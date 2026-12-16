"""Describe full-corpus ranking accurately and foreground AP, without inference."""
import re

REPLACEMENTS={
 'introduction_merged.tex':{
  'candidate-code retrieval coverage relative to expert reference codelists':'candidate-code ranking quality relative to expert reference codelists',
 },
 'main.tex':{
  'hybrid retrieval, constrained classification':'hybrid ranking, constrained classification',
  'Hybrid retrieval, candidate-constrained':'Hybrid ranking, candidate-constrained',
 },
 'edf_preparation_merged.tex':{
  'candidate-code retrieval and classification':'candidate-code ranking and classification',
  'semantic concept retrieval and code classification':'semantic ranking and code classification',
 },
 'methods_merged.tex':{
  'TN count assessed reference-negative codes only. ':'',
  'TN are codes predicted as not included whose reference status is Possible, Exclude or unlisted. Codes never submitted for classification receive no explicit prediction and are not counted as TN. ':'',
  'select retrieval weights':'select ranking weights',
  'Retrieval indexed that description':'Ranking used that description',
  'corpus was scored for retrieval':'corpus was scored for ranking',
  'positive set for retrieval evaluation':'positive set for ranking evaluation',
  'phenotype-specific retrieval corpus':'phenotype-specific ranking corpus',
  'Pipeline for candidate-code retrieval and classification':'Pipeline for candidate-code ranking and classification',
  'retrieval of potentially relevant medical concepts from the terminology corpus':'ranking of all eligible medical codes in the terminology corpus',
  'lexical and embedding-based retrieval with':'lexical and embedding-based ranking with',
  'Semantic concept retrieval':'Hybrid code ranking',
  'The retrieval stage':'The ranking stage',
  'to avoid retrieving concepts mentioned only as exclusions':'to avoid prioritising concepts mentioned only as exclusions',
  'omitted from retrieval;':'omitted from ranking;',
  'lexical retrieval, semantic retrieval and classification':'lexical ranking, semantic ranking and classification',
  'formulate retrieval queries':'formulate ranking queries',
  'the same retrieval procedure':'the same ranking procedure',
  'Following retrieval,':'Following ranking,',
  'retrieval weights were selected':'ranking weights were selected',
  'benchmark, retrieval used phenotype names':'benchmark, ranking used phenotype names',
  'other retrieved terminologies':'other candidate terminologies',
  'conditional only on retrieved candidates':'conditional only on assessed candidates',
  'Retrieval runs in the browser':'Ranking runs in the browser',
 },
 'edf_fields_appendix.tex':{
  'uses selected fields to retrieve candidates':'uses selected fields to rank codes',
  'lexical retrieval (BM25), semantic retrieval (embeddings)':'lexical ranking (BM25), semantic ranking (embeddings)',
  'phenotype-name retrieval':'phenotype-name ranking',
  'omitted from retrieval to avoid matching':'omitted from ranking to avoid prioritising',
 },
 'model_prompts_appendix.tex':{
  'Retrieval uses deterministic ranking rather than an LLM prompt.':'Ranking is deterministic and does not use an LLM prompt.',
 },
 'ranking_metrics_appendix.tex':{
  'where TN denotes assessed reference-negative codes correctly excluded.':'where TN counts model-excluded codes with Possible, Exclude or unlisted reference status; unclassified codes are not TN.',
  'where TN denotes codes predicted as not included whose reference status is Possible, Exclude or unlisted. Codes never submitted for classification receive no explicit prediction and do not enter the TN count.':'where TN counts model-excluded codes with Possible, Exclude or unlisted reference status; unclassified codes are not TN.',
  'Recall, precision and F1 are likewise calculated per EDF before equally weighted averaging, rather than pooling confusion counts. Benchmark metrics are calculated per run, averaged across the three published repeats within each phenotype, and then averaged equally across phenotypes; our pipelines have one run per configuration. Mean F1 is therefore generally different from the harmonic mean of mean recall and mean precision.':'Recall, precision and F1 are calculated per EDF and averaged equally. Benchmark metrics are calculated per run, averaged over the three published repeats within each phenotype, then equally across phenotypes; our pipelines have one run per configuration. Mean F1 need not equal the harmonic mean of mean recall and mean precision.',
 },
 'study_results.tex':{
  'Appendix Figures S1 and S2 report the weight sweeps and retrieval recall.':'Appendix Figure S1 reports the full AP weight sweeps; Figure S2 provides supplementary reference-code coverage at fixed ranking cutoffs.',
 },
 'discussion_merged.tex':{
  'why retrieval, stopping and classification':'why ranking, stopping and classification',
  'evaluates retrieval average precision':'evaluates ranking average precision',
  'Optimising retrieval alone':'Optimising ranking alone',
  'effects of retrieval, classification and selective review':'effects of ranking, classification and selective review',
  'our retrieval coverage and stopping rules':'our ranking coverage and stopping rules',
  'MiniLM retrieval and open-weight models':'MiniLM ranking and open-weight models',
  'combination of retrieval, preliminary classification':'combination of ranking, preliminary classification',
  'despite fixed retrieval and constrained outputs':'despite fixed ranking and constrained outputs',
  'separating retrieval losses from selection errors':'separating ranking and stopping losses from classification errors',
 },
 'appendix.tex':{
  'TN counts assessed negatives correctly excluded; unassessed negatives are not counted.':'TN counts codes predicted as not included whose reference status is Possible, Exclude or unlisted. Codes never submitted for classification receive no explicit prediction and are not counted as TN.',
  'Higher AP indicates earlier relevant hits.':'Higher AP indicates that reference-positive codes occur earlier in the ranking.',
  'Better retrieval does not automatically produce a better final codelist.':'Better ranking does not automatically produce a better final codelist.',
  'Relevant codes can fall below the part of a ranking that is assessed. This figure shows how much of each reference codelist is recovered within the first 100, 1,000 and 10,000 candidates, before classification or review.':'Average precision is the primary ranking metric and selects the ranking weights. As a supplementary coverage check, this figure shows the proportion of evaluated Narrow reference codes within the first 100, 1,000 and 10,000 ranked candidates, before classification or review.',
 }
}

METHODS=r'''\subsubsection{Evaluation of code ranking}
Ranking quality was assessed by average precision (AP): precision was calculated at each rank occupied by an evaluated Narrow reference code and averaged over those reference codes. AP therefore rewards placing relevant codes early in the ranking.\cite{manning2008ir} Mean average precision (MAP) averaged AP across the seven validation EDFs, giving each EDF equal weight. The lexical weight with the highest MAP was selected. AP used the complete ranked corpus, before adaptive stopping or the 10,000-candidate ceiling. Coverage at fixed ranking cutoffs was assessed as a supplementary measure. \hyperlink{app:ranking-metrics}{Appendix A} defines AP and the classification and final-codelist metrics, with a concise AP example.

'''

AP=r'''\subsection*{Average precision for ranking}
Average precision (AP) is the primary ranking metric. For an EDF, let $M$ be the number of corpus entries, $y_k=1$ when the code at rank $k$ is an evaluated Narrow reference code and zero otherwise, and $R_e=\sum_{k=1}^{M}y_k$. Precision within the first $k$ entries is $P(k)=\sum_{i=1}^{k}y_i/k$. Then
\[
\mathrm{AP}_e=\frac{1}{R_e}\sum_{k=1}^{M}y_kP(k).
\]
AP rewards placing reference-positive codes early in the ranking. For three positives at ranks 1, 3 and 5, $\mathrm{AP}=(1+2/3+3/5)/3=0.756$; at ranks 1, 2 and 3 it equals 1. AP is a ranking score, distinct from precision of the final codelist.\cite{manning2008ir}

Mean average precision is $\mathrm{MAP}=E^{-1}\sum_{e=1}^{E}\mathrm{AP}_e$, with $E=7$ validation EDFs. The lexical weight with the highest MAP was selected. AP uses the full ranking before adaptive stopping or the candidate ceiling; ranking scores were rounded to six decimal places, tied scores retained corpus order, and tied MAP values favoured the lower lexical weight. All evaluated EDFs have positive references; the AP implementation returns zero if none are present.

\subsection*{Supplementary ranking coverage}
Recall at rank $K$ describes the proportion of evaluated Narrow reference codes among the first $K$ ranked candidates:
\[
\mathrm{Recall@}K=\frac{\sum_{k=1}^{\min(K,M)}y_k}{R_e}.
\]
Figure S2 reports this supplementary measure at $K=100$, $1{,}000$ and $10{,}000$. It was not used to select ranking weights and does not measure final codelist recall.

\subsection*{Averaging final-codelist metrics}
'''

def apply(target):
 for name,replacements in REPLACEMENTS.items():
  p=target/name;text=p.read_text()
  for before,after in replacements.items():text=text.replace(before,after)
  p.write_text(text)
 p=target/'methods_merged.tex';text=p.read_text()
 text=re.sub(r'\\subsubsection\{Evaluation of concept retrieval\}.*?(?=\\subsubsection\{Evaluation of code classification\})',lambda m:METHODS,text,flags=re.S)
 p.write_text(text)
 p=target/'ranking_metrics_appendix.tex';text=p.read_text()
 text=re.sub(r'\\subsection\*\{Retrieval recall and average precision\}.*?(?=Recall, precision and F1 are (?:likewise )?calculated)',lambda m:AP,text,flags=re.S)
 p.write_text(text)
