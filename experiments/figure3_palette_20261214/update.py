"""Use orange MiniLM and blue OpenAI series without changing plot data."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import pandas as pd

from experiments.consistent_figures_20261214.run import ROOT,OUT,EXT,CASES,WEIGHTS
from experiments.pipeline_design import embedding_comparison_manuscript as renderer
from experiments.pipeline_design import report as plot_module
from experiments.pipeline_design.parallel_benchmark import atomic_json
from experiments.updated_edfs_20261125.common import sha

CURRENT=ROOT/'manuscript/jamia_open_consistent_20261214'
PENDING=ROOT/'manuscript/jamia_open_final_results_20261214'
PALETTE={'MiniLM 50:50':'#e5a46e','MiniLM 30:70':'#c55b13','OpenAI 50:50':'#79a7d1','OpenAI 45:55':'#2566a5'}


def main():
    os.environ.setdefault('MPLBACKEND','Agg')
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.model-cache/matplotlib'))
    import matplotlib.pyplot as plt
    inputs=[EXT/'retrieval.csv',EXT/'retrieval_selection.json',OUT/'embedding_metrics.csv']
    before={str(p.relative_to(ROOT)):sha(p) for p in inputs}
    retrieval=pd.read_csv(inputs[0]);selection=json.loads(inputs[1].read_text());embedding=pd.read_csv(inputs[2])
    conditions=[(provider,weight,f'{label} {100*weight:.0f}:{100*(1-weight):.0f}'+(' (AP optimum)' if weight==WEIGHTS[branch] else ''))
        for provider,branch,label in [('openai','proprietary','OpenAI'),('local','local','MiniLM')]
        for weight in [.5,WEIGHTS[branch]]]
    extra,_=renderer.recall_at_100(EXT,json.loads((EXT/'protocol.json').read_text()),conditions,retrieval)
    retrieval=retrieval.merge(extra,on=['embedder','lexical_weight','phenotype'],how='left',validate='one_to_one')
    extension={'output':OUT,'cases':CASES,'selection':selection,'conditions':conditions,'retrieval':retrieval,'pipeline':embedding}
    original_bars=plot_module.categorical_bars;original_sweeps=renderer.plot_weight_sweeps;original_save=plt.Figure.savefig
    checked=[]
    def recolor(ax,categories,series,**kwargs):
        values=[]
        for label,data,style in series:
            key=label.replace(' (AP optimum)','')
            values.append((label,data,{**style,'color':PALETTE[key]}))
        original_bars(ax,categories,values,**kwargs)
        # Confirm both the requested colors and unchanged numerical heights.
        from matplotlib.colors import to_rgba
        n=len(categories)
        for i,(label,data,style) in enumerate(values):
            for j,name in enumerate(categories):
                height=100*(data.mean() if name=='__average__' else data.loc[name])
                patch=ax.patches[i*n+j]
                assert abs(patch.get_height()-height)<1e-8
                assert patch.get_facecolor()==to_rgba(style['color'])
        checked.append({'series':[v[0] for v in values],'heights_preserved':True,'palette_verified':True})
    def save(figure,path,*args,**kwargs):
        result=original_save(figure,path,*args,**kwargs)
        path=Path(path)
        if path.suffix=='.pdf':original_save(figure,path.with_suffix('.svg'),*args,**kwargs)
        return result
    destination=Path(tempfile.mkdtemp(prefix='figure3_palette_',dir='/tmp'))
    plot_module.categorical_bars=recolor;renderer.plot_weight_sweeps=lambda *args:None;plt.Figure.savefig=save
    try:
        with plt.rc_context({'font.size':9,'axes.spines.top':False,'axes.spines.right':False}):
            renderer.plot_extension(extension,destination,plt)
    finally:
        plot_module.categorical_bars=original_bars;renderer.plot_weight_sweeps=original_sweeps;plt.Figure.savefig=original_save
    names=[]
    for stem in ['retrieval','embedding_recall','embedding_review']:
        for suffix in ['pdf','svg','png']:
            name=f'study_{stem}.{suffix}';names.append(name)
            for paper in [CURRENT,PENDING] if PENDING.exists() else [CURRENT]:
                shutil.copyfile(destination/f'{stem}.{suffix}',paper/'figures'/name)
    with (CURRENT/'figure3_palette_build.log').open('w') as log:
        subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','main.tex','review.tex'],cwd=CURRENT,
            stdout=log,stderr=subprocess.STDOUT,check=True)
    for name in ['main.log','review.log']:
        text=(CURRENT/name).read_text(errors='replace')
        assert all(x not in text for x in ['LaTeX Error','undefined references','undefined citations','Float too large'])
    for name in ['consistency_audit.json','sima_merge_audit.json']:
        path=CURRENT/name;value=json.loads(path.read_text());value['pdf_sha256']={n:sha(CURRENT/n) for n in ['main.pdf','review.pdf']}
        value['figure3_palette']='MiniLM orange; OpenAI blue; light fixed 50:50, dark AP-selected weight.';atomic_json(path,value)
    audit={'scope':'Figure 3 plus the same encoder/weight series in Appendix Figures A2 and A4.',
        'palette':PALETTE,'source_hashes_unchanged':before,'geometry_and_height_checks':checked,
        'figure_hashes':{n:sha(CURRENT/'figures'/n) for n in names},'pending_version_updated':PENDING.exists()}
    for paper in [CURRENT,PENDING] if PENDING.exists() else [CURRENT]:atomic_json(paper/'figure3_palette_audit.json',audit)
    assert all(sha(ROOT/path)==expected for path,expected in before.items())
    print('Figure 3 and matching appendix plots recolored; numerical heights unchanged; both PDFs rebuilt.')


if __name__=='__main__':main()
