"""Organise supplementary prose and captioned items without changing saved results."""
from pathlib import Path
import json,re,shutil

ROOT=Path(__file__).resolve().parents[2]
PAPER=ROOT/'manuscript/preprint_corrected_threshold_20261215'
MARKER='appendix_organization_20261216.json'
TABLE_MAP={1:1,3:2,2:3,4:4,5:5}
FIGURE_MAP={1:1,2:2,4:3,3:4,8:5,5:6,6:7,7:8}
PROSE=[
 ('A','ranking_metrics_appendix.tex','app:ranking-metrics','Performance metrics'),
 ('B','example_edf_appendix.tex','app:example-edf','Example event definition form'),
 ('C','edf_fields_appendix.tex','app:edf-fields','EDF fields used by the pipeline'),
 ('D','execution_details_appendix.tex','app:execution-details','Model settings and execution details'),
 ('E','model_prompts_appendix.tex','app:model-prompts','Classification and selective-review prompts'),
]
TABLE_TITLES={1:'Terminology sources and corpus sizes',2:'Phase 3: formatting sensitivity',3:'Phase 1: per-EDF confusion counts',4:'Phase 3: published-benchmark results after selective review',5:'Related approaches by task, evaluation and comparison with this study'}
FIGURE_TITLES={1:'Phase 1: MiniLM and OpenAI ranking-weight sweeps',2:'Phase 1: ranking coverage at fixed cutoffs',3:'Phase 1: controlled embedding comparison after selective review',4:'Phase 1: local-pipeline selective review',5:'Phase 2: final per-EDF recall, precision and F1',6:'Phase 3: phenotype-level recall',7:'Phase 3: phenotype-level precision',8:'Phase 3: phenotype-level F1'}
TABLE_HEADINGS={1:'Terminology sources and corpus sizes',2:'Phase 3: formatting sensitivity',3:'Phase 1: per-EDF confusion counts',4:'Phase 3: final benchmark results',5:'Comparison with related approaches'}
FIGURE_HEADINGS={1:'Phase 1: ranking-weight selection',2:'Phase 1: ranking coverage at fixed cutoffs',3:'Phase 1: post-review embedding comparison',4:'Phase 1: local-pipeline selective review',5:'Phase 2: per-EDF test results',6:'Phase 3: phenotype-level recall',7:'Phase 3: phenotype-level precision',8:'Phase 3: phenotype-level F1'}

def renumber(text,tables=TABLE_MAP,figures=FIGURE_MAP):
 from experiments.appendix_review_20261214.update import TABLE_RE,FIGURE_RE
 for pattern,mapping in [(TABLE_RE,tables),(FIGURE_RE,figures)]:
  def convert(m):
   if re.fullmatch(r'Figures\s+A1--A8',m[0]):return m[0]
   return re.sub(r'\bA(\d+)\b',lambda n:'A'+str(mapping[int(n[1])]),m[0])
  text=pattern.sub(convert,text)
 return re.sub(r'(\\renewcommand\{\\thetable\}\{)A(\d+)(\})',lambda m:m[1]+'A'+str(tables[int(m[2])])+m[3],text)

def restore(target=PAPER):
 """Return to the numeric publisher's canonical five-table source before regeneration."""
 marker=target/MARKER
 if not marker.exists():return
 state=json.loads(marker.read_text());saved=target/'legacy/editorial_snapshots/appendix_before_organization_20261216'
 for name in ['appendix.tex','benchmark_table_appendix.tex','related_work_appendix.tex',*[p[1] for p in PROSE]]:
  shutil.copy2(saved/name,target/name)
 inverse_t={v:k for k,v in TABLE_MAP.items()};inverse_f={v:k for k,v in FIGURE_MAP.items()}
 for p in target.glob('*.tex'):
  if p.name.startswith('layout_') or p.name in state['snapshot_files']:continue
  text=p.read_text()
  text=re.sub(r'\b(Tables?|Figures?)(\s*(?:~\s*)?)(S\d+(?:(?:\s*--\s*S\d+)|(?:\s*(?:,|and)\s*S\d+))*)',lambda m:m[1]+m[2]+m[3].replace('S','A'),text)
  text=renumber(text,inverse_t,inverse_f)
  for after,before in reversed(list(state['reference_text_changes'].items())):text=text.replace(after,before)
  text=text.replace(state['new_overview'],state['old_overview'])
  p.write_text(text)
 marker.unlink()

def caption(kind,number,title):
 return r'\begingroup\captionsetup{hypcap=false}\renewcommand{\the'+kind+'}{S'+str(number)+r'}\captionof{'+kind+'}{'+title+r'.}\endgroup'

def apply(target=PAPER):
 if (target/MARKER).exists():return json.loads((target/MARKER).read_text())
 snapshot_names=['appendix.tex','benchmark_table_appendix.tex','related_work_appendix.tex',*[p[1] for p in PROSE]]
 saved=target/'legacy/editorial_snapshots/appendix_before_organization_20261216';saved.mkdir(parents=True,exist_ok=True)
 for name in snapshot_names:shutil.copy2(target/name,saved/name)
 for p in target.glob('*.tex'):
  if not p.name.startswith('layout_'):p.write_text(renumber(p.read_text()))
 changes={}
 replacements={
  'appendix example EDF':'Appendix B',
  'appendix section on EDF field use':'Appendix C',
  'model-prompt appendix':'Appendix E',
  'appendix section on performance metrics':'Appendix A',
 }
 for name in ['methods_merged.tex','edf_preparation_merged.tex','study_model_provenance.tex']:
  p=target/name;text=p.read_text()
  for before,after in replacements.items():
   if before in text:text=text.replace(before,after);changes[after]=before
  before=r'\hyperlink{app:execution-details}{appendix}';after=r'\hyperlink{app:execution-details}{Appendix D}'
  if before in text:text=text.replace(before,after);changes[after]=before
  for anchor,letter in [('app:example-edf','B'),('app:edf-fields','C'),('app:ranking-metrics','A')]:
   before='The '+r'\hyperlink{'+anchor+'}{Appendix '+letter+'}'
   after=r'\hyperlink{'+anchor+'}{Appendix '+letter+'}'
   if before in text:text=text.replace(before,after);changes[after]=before
  for anchor,letter in [('app:execution-details','D'),('app:model-prompts','E')]:
   before='in the '+r'\hyperlink{'+anchor+'}{Appendix '+letter+'}'
   after='in '+r'\hyperlink{'+anchor+'}{Appendix '+letter+'}'
   if before in text:text=text.replace(before,after);changes[after]=before
  p.write_text(text)
 for letter,name,anchor,title in PROSE:
  p=target/name;text=p.read_text()
  text=re.sub(r'\\section\*\{[^\n]+\}',lambda m:r'\section*{Appendix '+letter+'. '+title+'}',text,count=1)
  if letter=='A':text=re.sub(r'^\s*\\clearpage','',text)
  elif not text.lstrip().startswith(r'\clearpage'):text='\\clearpage\n'+text
  p.write_text(text)
 source=(target/'appendix.tex').read_text()
 # Extract numbered items independently of their former table/figure grouping.
 starts=list(re.finditer(r'\\section\*\{(Table|Figure) A(\d+)\.\s*([^\n]+)\}',source))
 blocks={}
 for i,m in enumerate(starts):
  end=starts[i+1].start() if i+1<len(starts) else len(source)
  block=source[m.end():end]
  block=re.sub(r'\\input\{(?:benchmark_table_appendix|related_work_appendix|model_prompts_appendix|execution_details_appendix)\.tex\}','',block)
  block=re.sub(r'\\Needspace\{[^\n]+\}','',block)
  block=block.replace(r'\clearpage','').replace(r'\begin{landscape}','').replace(r'\end{landscape}','').strip()
  kind=m[1].lower();number=int(m[2]);title=(TABLE_TITLES if kind=='table' else FIGURE_TITLES)[number]
  if kind=='table':
   insert=block.index(r'\begin{center}' if number==1 or number==2 else r'\subsection*{Preliminary decisions}')
   block=block[:insert]+caption(kind,number,title)+'\n'+block[insert:]
  else:
   block+='\n'+caption(kind,number,title)+'\n'
  blocks[(kind,number)]=block
 for name,number in [('benchmark_table_appendix.tex',4),('related_work_appendix.tex',5)]:
  p=target/name;text=p.read_text()
  text=re.sub(r'^\s*\\clearpage','',text)
  text=re.sub(r'\\section\*\{Table A\d+\.[^\n]+\}\n','',text)
  label=re.search(r'\\refstepcounter\{table\}\\label\{([^}]+)\}',text)[1]
  text=re.sub(r'\\refstepcounter\{table\}\\label\{[^}]+\}\n','',text)
  text=text.replace(r'\begin{minipage}',r'\noindent\begin{minipage}')
  insert=text.index(r'\begin{center}')
  cap=caption('table',number,TABLE_TITLES[number])+r'\label{'+label+'}\n'
  # Put the label inside the caption group so it records the appendix number.
  cap=cap.replace(r'\endgroup\label{'+label+'}',r'\label{'+label+r'}\endgroup')
  text=text[:insert]+cap+text[insert:];p.write_text(text)
  blocks[('table',number)]=r'\input{'+name+'}'
 lines=[*[r'\input{'+name+'}' for _,name,_,_ in PROSE],r'\clearpage',r'\hypertarget{app:tables}{}',r'\section*{Appendix F. Supplementary tables}',
  'Tables follow their first substantive citation in the main text. Phase labels identify the validation (Phase 1), retrospective EDF test (Phase 2), and published benchmark (Phase 3) analyses.','']
 for number in range(1,6):
  if number==2:lines.append(r'\Needspace{0.52\textheight}')
  elif number>1:lines.append(r'\clearpage')
  lines.append(r'\subsection*{Appendix F'+str(number)+'. '+TABLE_HEADINGS[number]+'}')
  lines.append(blocks[('table',number)])
 lines.extend([r'\clearpage',r'\hypertarget{app:figures}{}',r'\section*{Appendix G. Supplementary figures}',
  'Figures follow their first substantive citation in the main text. Each caption identifies its study phase.',''])
 for number in range(1,9):
  if number>1:lines.append(r'\clearpage')
  if number==5:lines.append(r'\begin{landscape}')
  lines.append(r'\subsection*{Appendix G'+str(number)+'. '+FIGURE_HEADINGS[number]+'}')
  lines.append(blocks[('figure',number)])
  if number==5:lines.append(r'\end{landscape}')
 (target/'appendix.tex').write_text('\n'.join(lines)+'\n')
 p=target/'main.tex';text=p.read_text()
 old='The appendix defines the metrics and EDF inputs, provides numerical results and comparator audits (Tables A1--A5), and presents detailed plots (Figures A1--A8), model prompts and execution provenance.'
 new='Appendices A--E provide metric definitions, the EDF example, field allocation, execution details and model prompts. Appendix F contains supplementary tables (S1--S5), and Appendix G contains supplementary figures (S1--S8). Tables and figures follow their first substantive citation in the main text.'
 assert old in text;text=text.replace(old,new)
 text=text.replace('Appendix Tables A1--A5 and Figures A1--A8 provide detailed results and provenance.','Appendices A--E document inputs, model settings, prompts and metrics. Supplementary tables (Appendix F) and figures (Appendix G) provide detailed results and comparisons.')
 text=text.replace(r'\section*{Appendix: additional analyses and provenance}',r'\section*{Supplementary appendices}')
 p.write_text(text)
 from .ranking_language import apply as ranking_language
 ranking_language(target)
 # Convert all public references after the canonical A-number permutation.
 from experiments.appendix_review_20261214.update import TABLE_RE,FIGURE_RE
 for p in target.glob('*.tex'):
  if p.name.startswith('layout_'):continue
  text=p.read_text()
  for pattern in [TABLE_RE,FIGURE_RE]:text=pattern.sub(lambda m:re.sub(r'\bA(\d+)\b',r'S\1',m[0]),text)
  p.write_text(text)
 state={'status':'complete','table_old_to_new':TABLE_MAP,'figure_old_to_new':FIGURE_MAP,'text_appendices':{letter:{'file':name,'title':title,'anchor':anchor} for letter,name,anchor,title in PROSE},'snapshot_files':snapshot_names,'reference_text_changes':changes,'old_overview':old,'new_overview':new,'table_titles':TABLE_TITLES,'figure_titles':FIGURE_TITLES,'number_prefix':'S','order':'metrics first, other text next; tables and figures each in first-citation order','scientific_results_unchanged':True}
 (target/MARKER).write_text(json.dumps(state,indent=2)+'\n')
 return state

if __name__=='__main__':print(json.dumps(apply(),indent=2))
