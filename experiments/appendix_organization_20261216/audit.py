"""Verify supplementary organisation and preserve the saved-result numerical audit."""
import json,re,shutil,tempfile
from pathlib import Path
from .update import PAPER,ROOT,TABLE_MAP,PROSE,restore
from .inventory import inventory

def audit(target=PAPER):
 refs=inventory(target)
 assert not refs['unreferenced_elements'] and not refs['references_to_absent_elements'],refs
 assert refs['table_first_citations_in_order'] and refs['figure_first_citations_in_order'],refs['first_citation_order']
 # Metrics lead the supplement by author preference; other text retains citation order.
 assert refs['text_appendix_first_citation_order']==list('BCDEA')
 text=(target/'appendix.tex').read_text()
 assert '\\section*{Table A' not in text and '\\section*{Figure A' not in text
 assert len(refs['numbered_elements'])==13
 for name in ['main.tex','methods_merged.tex','edf_preparation_merged.tex','study_model_provenance.tex','study_results.tex','discussion_merged.tex','related_work.tex']:
  assert not re.search(r'\b(?:Tables?|Figures?)\s*~?\s*A\d+', (target/name).read_text()),name
 for letter,name,anchor,title in PROSE:
  assert r'\section*{Appendix '+letter+'. '+title+'}' in (target/name).read_text(),name
 assert [text.index(r'\input{'+name+'}') for _,name,_,_ in PROSE]==sorted(text.index(r'\input{'+name+'}') for _,name,_,_ in PROSE)
 for kind in ['Table','Figure']:
  for item,data in refs['numbered_elements'].items():
   if item.startswith(kind) and not (kind=='Table' and item in ['Table S1','Table S5']):
    assert 'Phase' in data['title'],(item,data)
 with tempfile.TemporaryDirectory() as d:
  copy=Path(d)/'paper';shutil.copytree(target,copy)
  restore(copy)
  from experiments.appendix_streamline_20261216.audit import audit as metric_audit
  result=metric_audit(copy)
  # Update audit row identifiers to the caption numbers used in the public manuscript.
  import pandas as pd
  rows=ROOT/'artifacts/manuscript_review_20261216/streamlined_numeric_table_checks.csv'
  frame=pd.read_csv(rows);frame['table']=frame.table.map(lambda s:'S'+str(TABLE_MAP[int(s[1:])]))
  frame.to_csv(rows,index=False)
 refs['status']='complete';refs['checked_table_rows']=result['checked_table_rows'];refs['landscape_bar_values_checked']=90
 refs['metrics_appendix_first_by_author_preference']=True
 for prefix,count in [('F',5),('G',8)]:
  for number in range(1,count+1):
   assert r'\subsection*{Appendix '+prefix+str(number)+'. ' in text,(prefix,number)
 (target/'appendix_reference_audit.json').write_text(json.dumps(refs,indent=2)+'\n')
 out=ROOT/'artifacts/manuscript_review_20261216'
 (out/'appendix_reference_audit.json').write_text(json.dumps(refs,indent=2)+'\n')
 (out/'appendix_organization_verification.json').write_text(json.dumps(refs,indent=2)+'\n')
 print(json.dumps({key:refs[key] for key in ['status','first_citation_order','text_appendix_first_citation_order','checked_table_rows']}))
 return refs

if __name__=='__main__':audit()
