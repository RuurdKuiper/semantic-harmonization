"""Consolidate manuscript dependencies and legacy files with verified archival copies."""
from pathlib import Path
import hashlib,json,re,shutil,zipfile
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'manuscript/preprint_corrected_threshold_20261215';OUT=ROOT/'artifacts/repository_consolidation_20261216';LEG=P/'legacy'
HIST_ART=['benchmark_stage_audit_20261215','experiment_timings','guillain_barre_audit_20261215','manuscript_review','reference_availability','reference_size_performance_20261215','required_only_sensitivity_20261215','review_budget_audit_20261215','review_run_pause_20261215','review_threshold_20261215','terminology_descriptions_audit_20261215']
KEEP_JSON={'appendix_cleanup_state.json','appendix_reference_audit.json','corrected_primary_results_audit.json','editorial_review_20261216.json','figure_placement_audit_20261215.json','current_model_lock.json'}
KEEP_DIRS={'legacy','supporting_data','figures','prompts'}
KEEP_TEX={'main.tex','review.tex','abstract.tex','introduction_merged.tex','methods_merged.tex','edf_preparation_merged.tex','study_model_provenance.tex','study_results.tex','discussion_merged.tex','related_work.tex','appendix.tex','ranking_metrics_appendix.tex','edf_fields_appendix.tex','example_edf_appendix.tex','study_recall_losses.tex','benchmark_table_appendix.tex','related_work_appendix.tex','model_prompts_appendix.tex','execution_details_appendix.tex','threshold_correction_appendix.tex','preprint_style.tex','layout_early_figures.tex','layout_introduction_merged.tex','layout_methods_merged.tex','layout_study_results.tex'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def excluded(p):return any(x in {'__pycache__','.matplotlib-cache','plot_cache','font_cache','.git'} for x in p.parts) or p.name=='.DS_Store' or p.suffix in {'.aux','.out','.fls','.fdb_latexmk','.log','.toc','.blg','.pyc'} or p.name.endswith('.synctex.gz')
def files(path):return [path] if path.is_file() else [p for p in path.rglob('*') if p.is_file() and not p.is_symlink() and not excluded(p)]
def plan():
 OUT.mkdir(parents=True,exist_ok=True);LEG.mkdir(exist_ok=True)
 olds=[p for p in (ROOT/'manuscript').iterdir() if p.is_dir() and p!=P]
 loose=[p for p in (ROOT/'manuscript').iterdir() if p.is_file() and p.name!='README.md' and not p.name.startswith(('~$','.'))]
 current=[]
 for p in P.iterdir():
  if p.is_dir():
   if p.name not in KEEP_DIRS:current.append(p)
  elif p.name in KEEP_TEX|KEEP_JSON|{'main.pdf','review.pdf','main.bbl','review.bbl','README.md','references.bib','.gitignore','revise_components.py'} or p.suffix in {'.sty','.cls','.bst'}:continue
  else:current.append(p)
 # Keep all current figure formats, but archive superseded figure stems.
 main='\n'.join((P/n).read_text() for n in KEEP_TEX if (P/n).exists())
 used={Path(m).stem for m in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',main)}
 current += [p for p in (P/'figures').iterdir() if p.is_file() and p.stem not in used]
 arts=[ROOT/'artifacts'/n for n in HIST_ART if (ROOT/'artifacts'/n).exists()]
 return olds,loose,current,arts

def main():
 olds,loose,current,arts=plan();candidates=olds+loose+current+arts
 allfiles={str(f.relative_to(ROOT)):f for p in candidates for f in files(p) if not excluded(f)}
 # Preserve the original current helper before replacing it with a dependency-free table helper.
 allfiles[str((P/'revise_components.py').relative_to(ROOT))]=P/'revise_components.py'
 manifest={'format':'sha256-deduplicated-history-v1','records':[],'top_level_manuscript_versions':[p.name for p in olds], 'historical_artifact_folders':HIST_ART}
 objects={}
 for name,p in sorted(allfiles.items()):
  digest=sha(p);objects.setdefault(digest,p);manifest['records'].append({'original_path':name,'sha256':digest,'bytes':p.stat().st_size})
 dest=LEG/'history.zip'
 assert not dest.exists(),'Archive already exists; refuse to replace history.'
 with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for digest,p in objects.items():z.write(p,'objects/'+digest)
 with zipfile.ZipFile(dest) as z:
  assert z.testzip() is None
  for digest in objects:assert hashlib.sha256(z.read('objects/'+digest)).hexdigest()==digest
 manifest.update(files_preserved=len(allfiles),unique_objects=len(objects),archive_bytes=dest.stat().st_size,archive_sha256=sha(dest),original_bytes=sum(x['bytes'] for x in manifest['records']))
 (LEG/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 # Runtime count input is copied, not read from an old draft folder.
 support=P/'supporting_data';support.mkdir(exist_ok=True)
 shutil.copy2(P/'dataset_counts_before_20261215/study_results.tex',support/'reference_counts_original.tex')
 for n in ['dataset_evaluated_narrow_counts.csv','figure8_summary_metrics.csv','test_appendix_figure_metrics.csv','recall_loss_audit.csv','reference_metadata.json']:
  if (P/n).exists():shutil.copy2(P/n,support/n)
 # Comments remain directly readable alongside the compressed legacy history.
 editorial=LEG/'editorial';editorial.mkdir(exist_ok=True)
 shutil.copy2(ROOT/'manuscript/merged_introduction_methods_20261029.docx',editorial/'merged_introduction_methods_20261029.docx')
 # Preserve provenance summaries as a small active reference; detailed snapshots go into history.
 prov=ROOT/'artifacts/terminology_provenance';prov.mkdir(exist_ok=True)
 for rel in ['20261029/source_provenance.md','20261029/raw_source_inventory.json','20261029/full_export_description_findings.md','20261030/snomed_definitive/README.md']:
  src=ROOT/'artifacts/reference_availability'/rel
  if src.exists():shutil.copy2(src,prov/('definitive_export_notes.md' if rel.endswith('README.md') else src.name))
 # Recheck source hashes immediately before removing originals.
 for rec in manifest['records']:assert sha(ROOT/rec['original_path'])==rec['sha256']
 for p in candidates:
  if p.is_dir():shutil.rmtree(p)
  elif p.exists():p.unlink()
 # Keep only the terminology table actually included by the current appendix.
 table=P/'tables/vocabularies.tex';table.parent.mkdir(exist_ok=True)
 # tables/ was archived as a whole; recover its one live file.
 lookup={r['original_path']:r for r in manifest['records']}
 key=str(table.relative_to(ROOT));rec=lookup[key]
 with zipfile.ZipFile(dest) as z:table.write_bytes(z.read('objects/'+rec['sha256']))
 # Cache directories and stale Word owner files are not part of legacy scientific content.
 for p in list(P.rglob('__pycache__'))+list(P.rglob('.matplotlib-cache')):
  if p.exists():shutil.rmtree(p)
 (OUT/'consolidation_manifest.json').write_text(json.dumps({k:v for k,v in manifest.items() if k!='records'},indent=2)+'\n')
 print(json.dumps({k:manifest[k] for k in ['files_preserved','unique_objects','original_bytes','archive_bytes']}))

if __name__=='__main__':main()
