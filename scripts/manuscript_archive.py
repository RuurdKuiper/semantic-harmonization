#!/usr/bin/env python3
"""List or restore a legacy file/version from the consolidated manuscript archive."""
import argparse,hashlib,json
from pathlib import Path
import zipfile
ROOT=Path(__file__).resolve().parents[1]
LEGACY=ROOT/'manuscript/preprint_corrected_threshold_20261215/legacy'
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('prefix',nargs='?',default='manuscript/');p.add_argument('--output',type=Path,help='Restore matching original relative paths beneath this directory; existing differing files are refused.');p.add_argument('--verify',action='store_true');a=p.parse_args()
 manifest=json.loads((LEGACY/'manifest.json').read_text());rows=[r for r in manifest['records'] if r['original_path'].startswith(a.prefix)]
 if not rows:raise SystemExit('No archived paths match that prefix.')
 if not a.output and not a.verify:
  for r in rows:print(r['original_path'])
  return
 with zipfile.ZipFile(LEGACY/'history.zip') as z:
  checked={}
  for r in rows:
   digest=r['sha256']
   if digest not in checked:
    data=z.read('objects/'+digest);assert hashlib.sha256(data).hexdigest()==digest;checked[digest]=data
   data=checked[digest]
   if a.output:
    rel=Path(r['original_path']);assert not rel.is_absolute() and '..' not in rel.parts
    dest=a.output/rel
    if dest.exists() and dest.read_bytes()!=data:raise SystemExit(f'Refusing to overwrite differing file: {dest}')
    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)
 print(f'Verified {len(rows)} paths ({len(checked)} unique objects).'+(' Restored beneath '+str(a.output) if a.output else ''))
if __name__=='__main__':main()
