"""Check caption numbers and appendix names against substantive main-text citations."""
import re
from .update import PROSE

def inventory(target):
 from experiments.appendix_review_20261214.update import expand_numbers
 number_list=r'S\d+(?:(?:\s*--\s*S\d+)|(?:\s*(?:,|and)\s*S\d+))*'
 TABLE_RE=re.compile(r'\bTables?\s*(?:~\s*)?'+number_list)
 FIGURE_RE=re.compile(r'\bFigures?\s*(?:~\s*)?'+number_list)
 names=['appendix.tex','benchmark_table_appendix.tex','related_work_appendix.tex']
 declared={}
 for name in names:
  text=(target/name).read_text()
  for m in re.finditer(r'\\renewcommand\{\\the(table|figure)\}\{S(\d+)\}\\captionof\{\1\}\{([^}\n]+)\}',text):
   declared[f'{m[1].title()} S{m[2]}']={'file':name,'title':m[3].rstrip('.')}
 main_names={'introduction_merged.tex','methods_merged.tex','edf_preparation_merged.tex','study_model_provenance.tex','study_results.tex','discussion_merged.tex','related_work.tex'}
 def expand(name):
  result=[]
  for i,line in enumerate((target/name).read_text().splitlines(),1):
   result.append((name,i,line))
   for nested in re.findall(r'\\input\{([^}]+)\}',line):
    if nested in main_names:result.extend(expand(nested))
  return result
 lines=sum([expand(n) for n in ['introduction_merged.tex','methods_merged.tex','study_results.tex','discussion_merged.tex']],[])
 refs={};sections={};prose_order=[]
 for name,line,value in lines:
  loc={'file':name,'line':line,'text':value}
  for kind,pattern in [('Table',TABLE_RE),('Figure',FIGURE_RE)]:
   for m in pattern.finditer(value):
    for number in expand_numbers(m[0].replace('S','A')):refs.setdefault(f'{kind} S{number}',[]).append(loc)
  for label,number in [('tab:study-benchmark',4),('tab:related-work',5)]:
   if r'\ref{'+label+'}' in value:refs.setdefault('Table S'+str(number),[]).append(loc)
  for letter,_,anchor,_ in PROSE:
   if r'\hyperlink{'+anchor+'}' in value:
    sections.setdefault(anchor,{'appendix':letter,'main_text_references':[]})['main_text_references'].append(loc)
    if letter not in prose_order:prose_order.append(letter)
 order={kind:[key for key in refs if key.startswith(kind)] for kind in ['Table','Figure']}
 section_refs={anchor:sections.get(anchor,{'appendix':letter,'main_text_references':[]}) for letter,_,anchor,_ in PROSE}
 return {'numbered_elements':{key:{**data,'main_text_references':refs.get(key,[])} for key,data in declared.items()},'standalone_sections':section_refs,
  'unreferenced_elements':[key for key in declared if not refs.get(key)]+[key for key,v in section_refs.items() if not v['main_text_references']],
  'references_to_absent_elements':[key for key in refs if key not in declared],
  'first_citation_order':order,'text_appendix_first_citation_order':prose_order,
  'table_first_citations_in_order':order['Table']==[f'Table S{i}' for i in range(1,6)],
  'figure_first_citations_in_order':order['Figure']==[f'Figure S{i}' for i in range(1,9)],
  'generic_additional_material_listing_counted_as_reference':False}
