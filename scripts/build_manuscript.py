#!/usr/bin/env python3
"""Build the current preprint without inference or older manuscript directories."""
from pathlib import Path
import argparse,subprocess
ROOT=Path(__file__).resolve().parents[1]
PAPER=ROOT/'manuscript/preprint_corrected_threshold_20261215'
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--render-diagrams',action='store_true',help='Render the current editable SVGs for Figures 1 and 2.');a=p.parse_args()
 from experiments.figure_placement_20261215.update import apply
 apply(PAPER,redraw_counts=False)
 if a.render_diagrams:
  for name in ['study_goal','study_workflows']:
   subprocess.run(['rsvg-convert','-f','pdf','-o',str(PAPER/'figures'/f'{name}.pdf'),str(PAPER/'figures'/f'{name}.svg')],check=True)
 subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','main.tex','review.tex'],cwd=PAPER,check=True)
 for name in ['main.log','review.log']:
  text=(PAPER/name).read_text(errors='replace')
  assert not any(s in text for s in ['LaTeX Error','Undefined control sequence','undefined references','undefined citations','Float too large']),name
 print(PAPER/'main.pdf')
if __name__=='__main__':
 import sys
 sys.path.insert(0,str(ROOT));main()
