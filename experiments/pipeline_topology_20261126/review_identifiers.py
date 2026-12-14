"""Restore only uniquely matching, omitted Read-v2 padding dots.

Clinical labels/confidences/explanations are never changed. A returned code
already equal to any requested identifier is left alone. Non-Read codes and
different substantive Read codes must still pass the original strict check.
"""
def restore_read_padding(response, requested):
    exact=set(requested);aliases={}
    for code,vocabulary in exact:
        if vocabulary=='RCD2' and len(code)==5 and code.endswith('.'):
            aliases.setdefault(code.rstrip('.'),set()).add(code)
    corrections=[]
    for item in response.get('classifications',[]):
        code=item.get('code');vocabulary=item.get('vocabulary')
        if not isinstance(code,str) or (code,vocabulary) in exact or vocabulary!='RCD2':continue
        matches=aliases.get(code.rstrip('.'),set())
        if len(code)<5 and len(matches)==1:
            restored=next(iter(matches))
            if code.ljust(5,'.')==restored:
                item['code']=restored
                corrections.append({'vocabulary':vocabulary,'returned_code':code,'requested_code':restored})
    return corrections
