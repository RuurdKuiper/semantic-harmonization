"""Explore association of final pipeline performance with reference positive count."""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/tmp/reference_size_performance_mpl')
os.environ.setdefault('XDG_CACHE_HOME','/tmp/reference_size_performance_cache')
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from experiments.updated_edfs_20261125.common import ROOT,sha
from experiments.test_appendix_figures_20261215.update import NAMES as TEST_NAMES

OUT=ROOT/'artifacts/reference_size_performance_20261215'
VALIDATION=ROOT/'results/experiments/consistent_figures_20261214/final_metrics.csv'
TEST=ROOT/'results/experiments/final_results_20261214/test_metrics.csv'
NAMES={**TEST_NAMES,'acute_disseminated_encephalomyelitis':'ADEM','acute_myocardial_infarction':'Acute myocardial infarction',
 'eczema_vaccinatum':'Eczema vaccinatum','erythema_multiforme':'Erythema multiforme','guillain_barre':'Guillain–Barré syndrome',
 'kidney_disease':'Kidney disease','myocarditis':'Myocarditis'}
COLORS={'proprietary':'#2566a5','local':'#c55b13'}


def main():
 OUT.mkdir(parents=True,exist_ok=True)
 v=pd.read_csv(VALIDATION);v=v[v.topology.eq('parallel')].assign(split='Validation')
 t=pd.read_csv(TEST);t=t[t.stage.eq('review')].assign(split='Test')
 cols=['branch','phenotype','split','available_narrow','tp','fp','fn','recall','precision','f1']
 f=pd.concat([v[cols],t[cols]],ignore_index=True);f['edf']=f.phenotype.map(NAMES)
 assert len(f)==42 and f.edf.notna().all() and not f.duplicated(['branch','phenotype']).any()
 assert f.groupby('branch').size().eq(21).all()
 assert f.groupby('phenotype').available_narrow.nunique().eq(1).all()
 assert np.allclose(f.available_narrow,f.tp+f.fn)
 assert np.allclose(f.recall,f.tp/f.available_narrow)
 assert np.allclose(f.precision,f.tp/(f.tp+f.fp))
 assert np.allclose(f.f1,2*f.tp/(2*f.tp+f.fp+f.fn))
 f.to_csv(OUT/'plot_data.csv',index=False)
 correlations=[]
 for branch,g in f.groupby('branch'):
  for split,data in [('All',g),*list(g.groupby('split'))]:
   for metric in ['recall','precision','f1']:
    r,p=spearmanr(data.available_narrow,data[metric])
    correlations.append({'branch':branch,'split':split,'metric':metric,'n_edfs':len(data),'spearman_rho':float(r),'p_unadjusted':float(p)})
 corr=pd.DataFrame(correlations);corr.to_csv(OUT/'spearman_correlations.csv',index=False)
 fig,axes=plt.subplots(2,3,figsize=(11.4,6.6),sharex=True,sharey=True)
 for row,branch in enumerate(['proprietary','local']):
  g=f[f.branch.eq(branch)];color=COLORS[branch]
  for col,metric in enumerate(['recall','precision','f1']):
   ax=axes[row,col]
   for split,marker,filled in [('Validation','o',True),('Test','^',False)]:
    d=g[g.split.eq(split)]
    ax.scatter(d.available_narrow,100*d[metric],s=43,marker=marker,facecolors=color if filled else 'white',edgecolors=color,linewidths=1.2,
        alpha=.9,label=f'{split} ({len(d)} EDFs)',zorder=3)
   rho=corr[(corr.branch.eq(branch))&corr.split.eq('All')&corr.metric.eq(metric)].spearman_rho.iloc[0]
   ax.text(.04,.06,f'Spearman ρ = {rho:+.2f}',transform=ax.transAxes,fontsize=9,
       bbox=dict(facecolor='white',edgecolor='none',alpha=.8,pad=2))
   ax.set_xscale('log');ax.set(xlim=(2.3,3800),ylim=(-2,107),xticks=[3,10,30,100,300,1000,3000],
       xticklabels=['3','10','30','100','300','1,000','3,000'])
   ax.tick_params(labelsize=8);ax.grid(which='major',alpha=.18,zorder=0)
   if row==0:ax.set_title(metric.title() if metric!='f1' else 'F1',fontsize=12)
   if col==0:ax.set_ylabel(branch.title()+' + CodeMapper\nScore (%)',fontsize=10)
   if row==1:ax.set_xlabel('Narrow reference codes (log scale)',fontsize=9)
   if col==2:
    labels={'kidney_disease':(-80,10),'eczema_vaccinatum':(7,-14),'fever':(7,7),
        'acute_respiratory_distress_syndrome_ards':(7,-16)}
    if branch=='local':
     labels.update(eczema_vaccinatum=(7,-22),acute_respiratory_distress_syndrome_ards=(7,10))
    for name,offset in labels.items():
     d=g[g.phenotype.eq(name)].iloc[0]
     label='ARDS' if name=='acute_respiratory_distress_syndrome_ards' else NAMES[name]
     ax.annotate(label,(d.available_narrow,100*d[metric]),xytext=offset,textcoords='offset points',fontsize=7.5,
         arrowprops=dict(arrowstyle='-',color='.65',lw=.6),color='.2')
 axes[0,0].legend(fontsize=8,loc='lower left',bbox_to_anchor=(0,1.12),ncol=2,frameon=False)
 fig.suptitle('Final reviewed pipelines: reference codelist size and performance',fontsize=13,y=.995)
 fig.tight_layout(rect=(0,.015,1,.95),h_pad=2,w_pad=1)
 for ext in ['png','pdf','svg']:fig.savefig(OUT/f'reference_size_performance.{ext}',dpi=220)
 plt.close(fig)
 # Provide named per-EDF values as an easily inspected HTML table alongside the static scientific figure.
 html=f.sort_values(['branch','split','available_narrow'])[['edf','branch','split','available_narrow','recall','precision','f1']].copy()
 for metric in ['recall','precision','f1']:html[metric]=html[metric].map(lambda x:f'{100*x:.1f}%')
 (OUT/'per_edf_values.html').write_text('<!doctype html><meta charset="utf-8"><title>Reference size and final performance</title>'+html.to_html(index=False))
 audit={'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [VALIDATION,TEST]},'rows':42,'unique_edfs':21,
  'validation_edfs':7,'test_edfs':14,'stage':'final reviewed','topology':'parallel CodeMapper for both branches',
  'x_definition':'Number of corpus-present Narrow reference code–vocabulary pairs, not the number of model-predicted positives.',
  'statistics':'Spearman rank correlations computed separately per branch, combined and by split. P-values are exploratory, unadjusted, and not shown on the plot.',
  'limitations':'Validation used for configuration selection; phenotypes differ in clinical scope, reference construction and terminology mix; one run per EDF/branch. Correlation is descriptive and cannot establish a causal codelist-size effect.',
  'model_calls':0,'manuscript_modified':False}
 (OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
 (OUT/'README.md').write_text('''# Reference size and final pipeline performance

Both complete pipelines include parallel CodeMapper retrieval and selective review.
All 21 EDFs are included: 7 validation and 14 retrospective test EDFs. Each panel
contains 21 points. Blue is proprietary; orange is local. Filled circles denote
validation, open triangles denote test EDFs. The x-axis is the number of evaluated
Narrow reference code–vocabulary pairs (3–2,585), on a logarithmic scale.

Recall, precision and F1 use the EDF scoring definition: only Narrow references
are positive. The plot is descriptive. Model settings were selected on validation;
reference size is confounded with phenotype, terminology mix and clinical guidance.
The two branches are not pooled as 42 independent phenotypes. Per-split correlations
are saved to help distinguish within-split from combined associations. P-values
are unadjusted exploratory calculations, not confirmatory evidence.

No new model calls and no manuscript changes.
''')
 print(corr.round(4).to_string(index=False))

if __name__=='__main__':main()
