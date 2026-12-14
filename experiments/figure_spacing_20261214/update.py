"""Remove the branch separator in Figures 4 and 6 without changing pinned code."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import pandas as pd

from experiments.consistent_figures_20261214 import publish as renderer
from experiments.consistent_figures_20261214.run import ROOT,OUT
from experiments.pipeline_design.parallel_benchmark import atomic_json
from experiments.updated_edfs_20261125.common import sha

CURRENT=ROOT/'manuscript/jamia_open_consistent_20261214'
PENDING=ROOT/'manuscript/jamia_open_final_results_20261214'


def main():
    os.environ.setdefault('MPLBACKEND','Agg')
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.model-cache/matplotlib'))
    import matplotlib.pyplot as plt
    decision_path=OUT/'decision_metrics.csv';final_path=OUT/'final_metrics.csv'
    inputs={str(p.relative_to(ROOT)):sha(p) for p in [decision_path,final_path]}
    original=renderer.categorical_bars;old_paper=renderer.PAPER;checked=[]
    def adjacent(ax,categories,series,**kwargs):
        assert kwargs.get('gap_after') is None
        original(ax,categories,series,**kwargs)
        n=len(categories)
        # Every complete category must have touching bars across the branch
        # boundary, as well as within each branch's series.
        for case in range(n):
            bars=[ax.patches[group*n+case] for group in range(len(series))]
            for left,right in zip(bars,bars[1:]):
                assert abs(left.get_x()+left.get_width()-right.get_x())<1e-10
        checked.append({'categories':n,'series':len(series),'adjacent_edges_checked':True})
    renderer.PAPER=CURRENT;renderer.categorical_bars=adjacent
    try:
        with plt.rc_context({'font.size':9,'axes.spines.top':False,'axes.spines.right':False}):
            decisions=pd.read_csv(decision_path);final=pd.read_csv(final_path)
            renderer.bars(decisions.assign(series=decisions.name),[(n,renderer.LABELS[n],c,None) for n,c in
                [('jev','#2566a5'),('openai_decisions','#79a7d1'),('jpt4b','#c55b13')]],'decision_models')
            series=[('proprietary_linear','Proprietary: full pipeline','#2566a5',None),
                ('proprietary_parallel','Proprietary: full pipeline + CodeMapper','#79a7d1','//'),
                ('local_linear','Local: full pipeline','#c55b13',None),
                ('local_parallel','Local: full pipeline + CodeMapper','#e5a46e','//')]
            renderer.bars(final.assign(series=final.branch+'_'+final.topology),series,'mapping_branches')
    finally:renderer.PAPER=old_paper;renderer.categorical_bars=original
    for suffix in ['pdf','svg','png']:
        shutil.copyfile(CURRENT/'figures'/f'study_mapping_branches.{suffix}',CURRENT/'figures'/f'study_parallel_branches.{suffix}')
    names=[f'{stem}.{suffix}' for stem in ['study_decision_models','study_mapping_branches','study_parallel_branches'] for suffix in ['pdf','svg','png']]
    if PENDING.exists():
        for name in names:shutil.copyfile(CURRENT/'figures'/name,PENDING/'figures'/name)
    with (CURRENT/'figure_spacing_build.log').open('w') as log:
        subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','main.tex','review.tex'],cwd=CURRENT,
            stdout=log,stderr=subprocess.STDOUT,check=True)
    for name in ['main.log','review.log']:
        text=(CURRENT/name).read_text(errors='replace')
        assert all(x not in text for x in ['LaTeX Error','undefined references','undefined citations','Float too large'])
    for name in ['consistency_audit.json','sima_merge_audit.json']:
        path=CURRENT/name;value=json.loads(path.read_text())
        value['pdf_sha256']={n:sha(CURRENT/n) for n in ['main.pdf','review.pdf']}
        value['subsequent_figure_spacing_edit']='Figures 4 and 6: branch separator removed; numerical inputs unchanged.'
        atomic_json(path,value)
    audit={'scope':'Remove extra space between proprietary/local bars in Figures 4 and 6.',
        'metrics_unchanged':inputs,'plot_geometry_checks':checked,
        'figure_hashes':{n:sha(CURRENT/'figures'/n) for n in names},'pending_version_updated':PENDING.exists()}
    for target in [CURRENT,PENDING] if PENDING.exists() else [CURRENT]:atomic_json(target/'figure_spacing_audit.json',audit)
    assert all(sha(ROOT/name)==value for name,value in inputs.items())
    print('Figures 4 and 6 rebuilt with touching bars; current PDFs and pending final assets updated.')


if __name__=='__main__':main()
