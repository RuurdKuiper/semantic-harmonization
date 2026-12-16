"""Publish the author-confirmed threshold correction after all grids complete."""
import argparse,ast,json,os,re,shutil,subprocess,sys,time
from pathlib import Path
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/tmp/corrected_primary_mpl')
os.environ.setdefault('XDG_CACHE_HOME','/tmp/corrected_primary_cache')
import pandas as pd
from experiments.final_run_20261214.prepare import ROOT
from experiments.updated_edfs_20261125.common import sha
from experiments.pipeline_design.parallel_benchmark import atomic_json,locked,redact

BASE=ROOT/'results/experiments'
OUT=BASE/'corrected_threshold_20261215'
PAPER=ROOT/'manuscript/preprint_corrected_threshold_20261215'
VALIDATION=BASE/'consistent_figures_20261214'
EXTENSION=BASE/'review_extension_20261215'
BENCHMARK=BASE/'benchmark_review_extension_20261215'


def stage():
 if not PAPER.is_dir():
  raise FileNotFoundError('Restore the current manuscript source bundle before publishing results.')
 source=PAPER/'supporting_data/reference_counts_original.tex'
 if not source.exists():raise FileNotFoundError(source)
 # Older template routines still expect this temporary compatibility copy.
 archive=PAPER/'dataset_counts_before_20261215';archive.mkdir(exist_ok=True)
 if not (archive/'study_results.tex').exists():shutil.copyfile(source,archive/'study_results.tex')
 (PAPER/'CORRECTED_RESULTS_PENDING.md').write_text('''# Primary review-threshold correction

The author confirmed that confidence below 0.70 was intended; 0.30 was an inverse-threshold implementation error.
This version will use corrected results throughout. Original 0.30 manuscript versions are preserved in legacy/history.zip (see legacy/manifest.json).
No mixed-threshold PDF is published. Retrieval, initial classifications, model IDs and the 300-code review cap remain fixed.
Completed 0.30 review answers are retained; additionally eligible decisions are reviewed in checkpointed batches.

Waiting for the local EDF extension and corrected component/local-benchmark grids. The publication worker rebuilds both
PDFs automatically when all complete, updating Abstract, Methods, Results, Discussion, figures and appendix tables.
''')
 path=PAPER/'methods_merged.tex';text=path.read_text().replace('confidence below 0.30','confidence below 0.70');path.write_text(text)
 (PAPER/'threshold_correction_appendix.tex').write_text(r'''\subsection*{Correction of the review threshold}
The intended selective-review criterion was confidence below 0.70. An implementation error initially applied 0.30. The results reported here correct this error while retaining the selected encoders, model identifiers, candidate decisions and 300-code review cap. Existing review answers were retained; additionally selected candidates were reviewed in batches of no more than ten with unchanged EDFs and generation settings. The threshold was corrected to the intended value, rather than selected by optimising these evaluation results. Original outputs and correction manifests are retained for audit.
''')
 path=PAPER/'execution_details_appendix.tex';text=path.read_text()
 if r'\input{threshold_correction_appendix.tex}' not in text:text+='\n'+r'\input{threshold_correction_appendix.tex}'+'\n'
 path.write_text(text)
 return PAPER


def ready():
 locations=[OUT/'proprietary/status.json',OUT/'local/status.json',EXTENSION/'proprietary/status.json',EXTENSION/'local/status.json',BENCHMARK/'status.json']
 states={str(p.relative_to(ROOT)):json.loads(p.read_text()).get('status') if p.exists() else 'pending' for p in locations}
 return all(v=='complete' for v in states.values()),states


def corrected_results():
 protocol=json.loads((OUT/'protocol.json').read_text());tasks={t['baseline_review']:t for t in protocol['tasks']}
 def corrected(path):
  task=tasks[str(path.relative_to(ROOT))];result=json.loads((OUT/task['branch']/'final'/f'{task["id"]}.json').read_text());assert result['complete'];return result
 frames={k:pd.read_csv(VALIDATION/f'{k}_metrics.csv') for k in ['decision','review','final','embedding']}
 def replace(frame,index,result):
  for k,v in result['metrics'].items():
   if k in frame.columns:frame.loc[index,k]=v
  if 'reviewed' in frame.columns:frame.loc[index,'reviewed']=result.get('reviewed',result.get('total_reviewed',0))
 for i,row in frames['review'].iterrows():
  path=VALIDATION/row.branch/'reviews'/row['name']/row.decision_name/f'{row.phenotype}.json';replace(frames['review'],i,corrected(path))
 for i,row in frames['final'].iterrows():
  if row.topology=='linear':result=corrected(VALIDATION/row.branch/'reviews'/row.reviewer/row.decision_name/f'{row.phenotype}.json')
  else:
   result=json.loads((EXTENSION/row.branch/'final'/f'{row.phenotype}.json').read_text());result['metrics']=result['metrics'];result['reviewed']=result['total_reviewed']
  replace(frames['final'],i,result)
 for i,row in frames['embedding'].iterrows():
  if row.stage!='review':continue
  path=VALIDATION/'embedding_ablation'/f'{row.embedder}_w{row.lexical_weight:.2f}'/'reviews/gpt61_sol/openai_decisions'/f'{row.phenotype}.json'
  replace(frames['embedding'],i,corrected(path))
 for key,frame in frames.items():frame.to_csv(OUT/f'{key}_metrics.csv',index=False)
 tests=pd.read_csv(BASE/'final_results_20261214/test_metrics.csv')
 for branch in ['proprietary','local']:
  new=pd.read_csv(EXTENSION/branch/'metrics.csv').query('split == "test"').set_index('phenotype')
  for i,row in tests[(tests.branch==branch)&(tests.stage=='review')].iterrows():
   for k in tests.columns:
    if k in new.columns:tests.loc[i,k]=new.loc[row.phenotype,k]
 tests.to_csv(OUT/'test_metrics.csv',index=False)
 benchmark=pd.read_csv(BASE/'final_results_20261214/benchmark_metrics.csv')
 proprietary=pd.read_csv(BENCHMARK/'metrics.csv').set_index(['subset','phenotype'])
 for i,row in benchmark.iterrows():
  if row.branch=='proprietary':new=proprietary.loc[(row.subset,row.phenotype)].to_dict()
  else:
   path=BASE/'benchmark_refresh_20261214/local'/row.subset/'reviews/qwen35_9b_8bit/local_parallel'/f'{row.phenotype}.json';new=corrected(path)['metrics']
  for k,v in new.items():
   if k in benchmark.columns:benchmark.loc[i,k]=str(v) if isinstance(v,(list,dict)) else v
 benchmark.to_csv(OUT/'benchmark_metrics.csv',index=False)
 published=pd.read_csv(BASE/'final_results_20261214/published_metrics.csv');published.to_csv(OUT/'published_metrics.csv',index=False)
 shutil.copyfile(BASE/'final_results_20261214/comparator_selection.json',OUT/'comparator_selection.json')
 return frames,tests,benchmark,published


def validation_pages(frames):
 from experiments.consistent_figures_20261214 import publish as renderer
 from experiments.appendix_review_20261214.update import restore_numbering
 restore_numbering(PAPER)
 renderer.PAPER=PAPER;renderer.SOURCE=PAPER;renderer.OUT=OUT
 renderer.LATER=r'\subsection{Phase 2: retrospective test across fourteen EDFs}'
 choices=json.loads((VALIDATION/'selections.json').read_text())
 # Reuse the established result/appendix templates, without overwriting edited Methods, Introduction or workflow figures.
 tree=ast.parse(Path(renderer.__file__).read_text());function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='publish')
 nodes=[n for n in function.body if (108<=n.lineno<=120) or (126<=n.lineno<=178) or (213<=n.lineno<=266)]
 import matplotlib.pyplot as plt
 env={**renderer.__dict__,'frames':frames,'choices':choices,'plt':plt}
 original_helpers=renderer.get_helpers
 def helpers():
  h=original_helpers();original_section=h.section
  def section(text,start,end,value):
   if end==r'\subsection*{Provisional diabetes test}' and end not in text:end=r'\section*{Table A8.'
   return original_section(text,start,end,value)
  h.section=section;return h
 env['get_helpers']=helpers
 oldbars=renderer.bars
 renderer.bars=lambda frame,series,filename,gap=None:oldbars(frame,series,filename,gap=None)
 env['bars']=renderer.bars
 try:exec(compile(ast.Module(body=nodes,type_ignores=[]),str(Path(renderer.__file__)),'exec'),env)
 finally:renderer.bars=oldbars
 # Regenerate only the affected controlled-embedding figure, preserving blue-first series order.
 from experiments.pipeline_design import embedding_comparison_manuscript as plots
 from experiments.pipeline_design import report
 import matplotlib.pyplot as plt
 from experiments.figure3_palette_20261214.update import PALETTE
 conditions=[(p,w,f'{label} {100*w:.0f}:{100*(1-w):.0f}'+(' (AP optimum)' if w==selected else '')) for p,label,selected in [('openai','OpenAI',.45),('local','MiniLM',.3)] for w in [.5,selected]]
 retrieval=pd.read_csv(renderer.EXT/'retrieval.csv');extra,_=plots.recall_at_100(renderer.EXT,json.loads((renderer.EXT/'protocol.json').read_text()),conditions,retrieval)
 retrieval=retrieval.merge(extra,on=['embedder','lexical_weight','phenotype'])
 extension={'output':OUT,'cases':renderer.CASES,'selection':json.loads((renderer.EXT/'retrieval_selection.json').read_text()),'conditions':conditions,'retrieval':retrieval,'pipeline':frames['embedding']}
 old=report.categorical_bars;sweeps=plots.plot_weight_sweeps
 def recolor(ax,categories,series,**kw):return old(ax,categories,[(label,value,{**style,'color':PALETTE[label.replace(' (AP optimum)','')]}) for label,value,style in series],**kw)
 original_save=plt.Figure.savefig
 def save_svg(fig,path,*args,**kwargs):
  result=original_save(fig,path,*args,**kwargs)
  if Path(path).suffix=='.pdf':original_save(fig,Path(path).with_suffix('.svg'),*args,**kwargs)
  return result
 report.categorical_bars=recolor;plots.plot_weight_sweeps=lambda *a:None;plt.Figure.savefig=save_svg
 (PAPER/'corrected_component_figures').mkdir(exist_ok=True)
 try:plots.plot_extension(extension,PAPER/'corrected_component_figures',plt)
 finally:report.categorical_bars=old;plots.plot_weight_sweeps=sweeps;plt.Figure.savefig=original_save
 for suffix in ['pdf','png','svg']:shutil.copyfile(PAPER/'corrected_component_figures'/f'embedding_review.{suffix}',PAPER/'figures'/f'study_embedding_review.{suffix}')
 return choices


def update_text_and_figures(frames,tests,benchmark,published):
 from experiments.final_results_20261214 import publish as final
 final.PAPER=PAPER;final.OUT=OUT
 from experiments.appendix_review_20261214.update import cleanup
 # The existing table writer expects pre-cleanup table numbers.
 final.update_tables(tests,benchmark)
 cleanup(PAPER,downstream_complete=True)
 # Preserve the edited prose and replace only paragraphs containing result summaries.
 tm=tests.groupby(['branch','stage'])[['recall','precision','f1']].mean();fm=frames['final'].groupby(['branch','topology'])[['recall','precision','f1']].mean()
 rm=frames['review'].query('branch == "proprietary"').groupby('name').f1.mean()
 bm=benchmark.groupby(['branch','subset'])[['recall','precision','f1']].mean();pm=published[published.model.eq('gemini-3-pro-preview')].groupby('subset').f1.mean()
 pct=lambda x:f'{100*x:.1f}'+r'\%'
 path=PAPER/'study_results.tex';text=path.read_text();start=text.index(r'\subsection{Phase 2:')
 tail=(r'\subsection{Phase 2: retrospective test across fourteen EDFs}'+'\n\n'+
 'Both frozen pipelines were evaluated on the same fourteen updated test EDF/reference pairs, including parallel CodeMapper retrieval and the corrected 0.70 review threshold. Across EDFs, mean F1 changed from '+pct(tm.loc['proprietary','decision'].f1)+' after classification to '+pct(tm.loc['proprietary','review'].f1)+' after review in the proprietary branch, and from '+pct(tm.loc['local','decision'].f1)+' to '+pct(tm.loc['local','review'].f1)+' in the local branch. Final mean recall and precision were '+pct(tm.loc['proprietary','review'].recall)+' and '+pct(tm.loc['proprietary','review'].precision)+' for the proprietary pipeline, and '+pct(tm.loc['local','review'].recall)+' and '+pct(tm.loc['local','review'].precision)+' for the local pipeline '+r'(Figure~\ref{fig:study-provisional_test}).'+'\n\n'+
 'Means weight the fourteen EDFs equally; F1 is calculated per EDF before averaging. Appendix Table A5 reports per-EDF results and confusion counts. Appendix Figure A8 shows final per-EDF recall, precision and F1 for both pipelines including parallel CodeMapper retrieval. These phenotypes had prior developmental or exploratory exposure and do not constitute an independent hold-out.\n\n'+
 final.figure('study_provisional_test.pdf','Phase 2: mean recall, precision and F1 across fourteen updated test EDFs after classification and selective review, including parallel CodeMapper retrieval in both branches. Each EDF receives equal weight; these are single-run retrospective tests.','fig:study-provisional_test')+
 r'\subsection{Phase 3: published phenotype benchmark}'+'\n\n'+
 'Both pipelines were evaluated on seven published phenotypes and two corpus scopes, including parallel CodeMapper retrieval and the corrected 0.70 review threshold. '+r'Figure~\ref{fig:study-published_benchmark} shows mean recall, precision and F1. Recall uses required reference codes; precision accepts required or optional codes. Appendix Figures A5--A7 show the phenotype-level metrics; Appendix Table~\ref{tab:study-benchmark} retains our detailed results.'+'\n\n'+
 'On the full corpus, mean F1 was '+pct(bm.loc['proprietary','full'].f1)+' for the proprietary pipeline and '+pct(bm.loc['local','full'].f1)+' for the local pipeline, compared with '+pct(pm.loc['full'])+' for Gemini 3 Pro. On the Read-only corpus, the respective values were '+pct(bm.loc['proprietary','read'].f1)+', '+pct(bm.loc['local','read'].f1)+' and '+pct(pm.loc['read'])+'.\n\n'+
 'Gemini 3 Pro was selected once using the highest overall mean F1 across both scopes and all seven phenotypes. The 168 archived primary RAG submissions from all four published models were rescored against common references. Published metrics are calculated per run before averaging three runs per phenotype; our pipelines have one run per configuration. Appendix Tables A6--A9 retain grading, reference and identifier-formatting audits.\n\n'+
 final.figure('study_published_benchmark.pdf','Phase 3: mean recall, precision and F1 across seven published benchmark phenotypes, separately for the full CPRD and Read-only corpora. Recall uses required codes; precision accepts required or optional codes. F1 is calculated per run before equally weighted phenotype averaging. Gemini 3 Pro bars average three runs; our bars show one run.','fig:study-published_benchmark'))
 text=text[:start]+tail
 # The corrected comparison describes fixed model choices; do not imply re-tuning against corrected test outcomes.
 text=text.replace('GPT-6.1 Sol was selected among proprietary reviewers.','GPT-6.1 Sol was retained as the proprietary reviewer; model choices were fixed before correcting the review threshold.')
 text=text.replace('Review uses confidence below 0.3,','Review uses confidence below 0.70,')
 path.write_text(text)
 path=PAPER/'methods_merged.tex';text=path.read_text().replace('confidence below 0.30','confidence below 0.70');path.write_text(text)
 path=PAPER/'abstract.tex';text=path.read_text();start=text.index(r'\textbf{Results:}');end=text.index(r'\textbf{Discussion:}',start)
 linears=frames['final'].query('topology == "linear"')
 result='Across seven validation events, mean F1 was '+pct(fm.loc['proprietary','linear'].f1)+' for the proprietary pipeline and '+pct(fm.loc['local','linear'].f1)+' for the open-weight pipeline. Parallel CodeMapper retrieval changed mean F1 to '+pct(fm.loc['proprietary','parallel'].f1)+' and '+pct(fm.loc['local','parallel'].f1)+', respectively. Across fourteen retrospective test EDFs, final mean F1 was '+pct(tm.loc['proprietary','review'].f1)+' and '+pct(tm.loc['local','review'].f1)+'. In the full-corpus published benchmark, mean F1 was '+pct(bm.loc['proprietary','full'].f1)+' and '+pct(bm.loc['local','full'].f1)+', compared with '+pct(pm.loc['full'])+' for Gemini 3 Pro. '
 path.write_text(text[:start]+r'\textbf{Results:} '+result+text[end:])
 path=PAPER/'discussion_merged.tex';text=path.read_text();start=text.index('Selective review changed mean validation F1');end=text.index(' However,',start)
 dm=frames['decision'].groupby('branch').f1.mean()
 text=text[:start]+'Selective review changed mean validation F1 from '+pct(frames['decision'].query('name == "openai_decisions"').f1.mean())+' to '+pct(fm.loc['proprietary','linear'].f1)+' in the proprietary branch and from '+pct(frames['decision'].query('branch == "local"').f1.mean())+' to '+pct(fm.loc['local','linear'].f1)+' in the open-weight branch.'+text[end:]
 text=re.sub(r'With the optional pathway, mean F1 changed from .*?in the open-weight branch\.', 'With the optional pathway, mean F1 changed from '+pct(fm.loc['proprietary','linear'].f1)+' to '+pct(fm.loc['proprietary','parallel'].f1)+' in the proprietary branch and from '+pct(fm.loc['local','linear'].f1)+' to '+pct(fm.loc['local','parallel'].f1)+' in the open-weight branch.',text)
 text=final.sync_test_interpretation(text,tests);path.write_text(text)
 path=PAPER/'related_work.tex';text=path.read_text();start=text.index('In the phenotype-name Matthewman benchmark,');end=text.index('\n\n',start)
 paragraph='In the phenotype-name Matthewman benchmark, proprietary and local mean F1 were '+pct(bm.loc['proprietary','full'].f1)+' and '+pct(bm.loc['local','full'].f1)+' on the full corpus, versus '+pct(pm.loc['full'])+' for Gemini 3 Pro. On the Read-only corpus, the corresponding values were '+pct(bm.loc['proprietary','read'].f1)+', '+pct(bm.loc['local','read'].f1)+' and '+pct(pm.loc['read'])+'.'
 text=text[:start]+paragraph+text[end:]
 if 'Local benchmark errors primarily arose' in text:
  start=text.index('Local benchmark errors primarily arose');end=text.index('\n\n',start)
  text=text[:start]+('Local benchmark errors primarily arose during preliminary classification. Qwen review improved mean full-corpus precision from 35.6'+r'\% to '+pct(bm.loc['local','full'].precision)+', but wrist fracture and myocardial infarction exceeded the 300-decision review cap. Retained predictions included off-target procedures and investigations, indicating over-inclusion beyond reference incompleteness alone. Reduced clinical guidance from phenotype names and a generic policy, different terminologies, phenotype mix and reference-list sizes may contribute; their effects require a controlled comparison.')+text[end:]
 path.write_text(text)
 # Generate the final/test/benchmark graphics using corrected CSVs and the current editorial layouts.
 from experiments.figure8_summary_20261215 import update as summary
 summary.SOURCE=OUT;summary.apply(PAPER)
 from experiments.compact_figures_20261215 import update as compact
 compact.SOURCE=OUT;compact.apply(PAPER)
 from experiments.test_appendix_figures_20261215 import update as test_figures
 test_figures.SOURCE=OUT;test_figures.apply(PAPER)
 # Update review-count and false-negative audits in supplementary tables via the established templates above.
 return {'reviewer_comparison_mean_f1':rm.to_dict(),'fixed_primary_reviewer':'gpt61_sol'}


def publish():
 stage();ok,states=ready()
 if not ok:raise RuntimeError('Corrected grids incomplete: '+str(states))
 from experiments.appendix_streamline_20261216.update import prepare_regeneration
 prepare_regeneration(PAPER)
 from experiments.review_extension_20261215.run import verify
 for path in [OUT/'protocol.json',EXTENSION/'protocol.json',BENCHMARK/'protocol.json']:verify(json.loads(path.read_text())['source_hashes'])
 frames,tests,benchmark,published=corrected_results();validation_pages(frames)
 audit=update_text_and_figures(frames,tests,benchmark,published)
 from experiments.dataset_counts_20261215 import update as dataset
 dataset.SOURCE=BASE/'final_results_20261214';dataset.apply(PAPER)
 from experiments.performance_metrics_20261215.update import apply as performance
 performance(PAPER)
 from experiments.model_prompts_20261215.update import apply as prompts
 prompts(PAPER)
 from experiments.figure_placement_20261215.update import apply as placement
 placement(PAPER)
 from experiments.preprint_style_20261215.update import apply as preprint
 preprint(PAPER)
 for path in [PAPER/'study_results.tex',PAPER/'methods_merged.tex']:
  text=path.read_text().replace('confidence below 0.3,','confidence below 0.70,').replace('confidence below 0.30','confidence below 0.70')
  path.write_text(text)
 placement(PAPER,redraw_counts=False)
 # Retain the approved background-first appendix explanations on result rebuilds.
 from experiments.manuscript_review_20261216.appendix_guidance import apply as appendix_guidance
 appendix_guidance(PAPER)
 from experiments.appendix_streamline_20261216.update import apply as streamline_appendix
 streamline_appendix(PAPER)
 from experiments.appendix_organization_20261216.update import apply as organise_appendix
 organise_appendix(PAPER)
 with (PAPER/'corrected_threshold_build.log').open('w') as log:
  subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','main.tex','review.tex'],cwd=PAPER,stdout=log,stderr=subprocess.STDOUT,check=True)
 for name in ['main.log','review.log']:
  text=(PAPER/name).read_text(errors='replace');assert not any(s in text for s in ['LaTeX Error','Undefined control sequence','undefined references','undefined citations','Float too large'])
 from experiments.appendix_review_20261214.update import inventory
 refs=inventory(PAPER);assert not refs['unreferenced_elements'] and not refs['references_to_absent_elements']
 (PAPER/'appendix_reference_audit.json').write_text(json.dumps(refs,indent=2)+'\n')
 audit.update(status='complete',review_threshold=.7,review_cap=300,author_intent='Correction of an inverse-threshold implementation error, confirmed by the author; not a post-hoc threshold optimisation.',
  pdf_sha256={n:sha(PAPER/n) for n in ['main.pdf','review.pdf']},rows={'tests':len(tests),'benchmark':len(benchmark),'published':len(published)})
 atomic_json(PAPER/'corrected_primary_results_audit.json',audit)
 (PAPER/'CORRECTED_RESULTS_PENDING.md').unlink(missing_ok=True)
 (PAPER/'README.md').write_text('# Primary results with corrected confidence threshold\n\nConfidence below 0.70 is the intended review criterion; 0.30 was an inverse-threshold implementation error. The Abstract, Methods, Results, Discussion, figures and appendices use corrected review outputs. Initial classifications, encoder/model choices and the 300-code review cap are unchanged. Original 0.30 manuscript versions are preserved in legacy/history.zip (see legacy/manifest.json).\n')
 atomic_json(OUT/'publication_status.json',{'status':'complete','manuscript':str((PAPER/'main.pdf').relative_to(ROOT)),'updated_at':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()})
 print('Published corrected primary results:',PAPER/'main.pdf',flush=True)


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--stage',action='store_true');parser.add_argument('--watch',action='store_true');parser.add_argument('--launch',action='store_true');args=parser.parse_args()
 if args.stage:stage();print('Staged corrected primary manuscript:',PAPER);return
 if args.launch:
  stage()
  command=[sys.executable,'-m','experiments.corrected_threshold_20261215.publish','--watch']
  if Path('/usr/bin/caffeinate').exists():command=['/usr/bin/caffeinate','-i',*command]
  with (OUT/'publish.log').open('a') as log:p=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  atomic_json(OUT/'publisher.json',{'pid':p.pid,'command':command});print('Publisher PID',p.pid);return
 if args.watch:
  with locked(OUT/'publication.lock',blocking=False):
   while True:
    ok,states=ready()
    atomic_json(OUT/'publication_status.json',{'status':'publishing' if ok else 'waiting_for_corrected_results','dependencies':states})
    if ok:break
    if any(v=='incomplete' for v in states.values()):print('A review worker is incomplete; awaiting resume.',flush=True)
    time.sleep(20)
   try:publish()
   except Exception as exc:atomic_json(OUT/'publication_status.json',{'status':'incomplete','error_type':type(exc).__name__,'error':redact(str(exc))[:1500]});raise
 else:publish()

if __name__=='__main__':main()
