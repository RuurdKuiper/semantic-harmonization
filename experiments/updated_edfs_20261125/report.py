"""Build standalone exploratory graphs/tables; never call manuscript generators."""
import json
import logging
import os
from pathlib import Path

from experiments.updated_edfs_20261125.common import ROOT,OUT,sha,save_json
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'plot_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logging.getLogger('fontTools').setLevel(logging.ERROR)
BLUE='#255E86';TEAL='#176F73';ORANGE='#B36A2E';GREY='#A8B2B9';INK='#203341'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':INK,'text.color':INK,'savefig.facecolor':'white','pdf.fonttype':42,'svg.fonttype':'none'})
NAMES={'acute_disseminated_encephalomyelitis':'ADEM','acute_myocardial_infarction':'Acute myocardial infarction',
       'eczema_vaccinatum':'Eczema vaccinatum','erythema_multiforme':'Erythema multiforme','guillain_barre':'Guillain–Barré syndrome',
       'kidney_disease':'Kidney disease','myocarditis':'Myocarditis','type_1_diabetes':'Type 1 diabetes'}


def save(fig,name):
    folder=OUT/'figures';folder.mkdir(exist_ok=True)
    for suffix in ['png','pdf','svg']:fig.savefig(folder/f'{name}.{suffix}',dpi=190,bbox_inches='tight')
    plt.close(fig)


def table(frame,columns,percent=()):
    titles={'display_name':'EDF','n_edfs':'EDFs','old_mean_f1':'Original mean F1','new_mean_f1':'Updated mean F1',
            'old_recall':'Original recall','new_recall':'Updated recall','old_precision':'Original precision','new_precision':'Updated precision',
            'old_f1':'Original F1','new_f1':'Updated F1','recall':'Recall','precision':'Precision','f1':'F1','tp':'TP','tn':'TN','fp':'FP','fn':'FN',
            'available_narrow':'Available Narrow','unavailable_narrow':'Unavailable Narrow','fn_unclassified':'Never classified FN',
            'fn_classified':'Classified FN','reviewed':'Reviewed','provisional':'Provisional'}
    lines=['| '+' | '.join(titles.get(c,c.replace('_',' ').title()) for c in columns)+' |','| '+' | '.join(['---']*len(columns))+' |']
    for _,row in frame.iterrows():
        vals=[]
        for c in columns:
            value=row[c]
            if pd.isna(value):val='—'
            elif c in percent:val=f'{100*value:.2f}%'
            elif isinstance(value,(float,np.floating)):val=f'{value:.2f}'
            else:val=str(value)
            vals.append(val.replace('|','/'))
        lines.append('| '+' | '.join(vals)+' |')
    return '\n'.join(lines)


def paired_graph(frame,title,name,display):
    metrics=['recall','precision','f1'];fig,axes=plt.subplots(1,3,figsize=(18,max(6,len(frame)*.62)),sharey=True)
    y=np.arange(len(frame));height=.34
    for ax,metric in zip(axes,metrics):
        before=100*frame['old_'+metric].to_numpy();after=100*frame['new_'+metric].to_numpy()
        ax.barh(y-height/2,before,height,color=GREY,label='Original references')
        ax.barh(y+height/2,after,height,color=TEAL,label='Updated references')
        for yy,a,b in zip(y,before,after):
            ax.text(a+.6,yy-height/2,f'{a:.1f}',va='center',fontsize=8,color='#667681')
            ax.text(b+.6,yy+height/2,f'{b:.1f}',va='center',fontsize=8,color=TEAL)
        ax.set(xlim=(0,112),xticks=[0,25,50,75,100],xlabel=metric.title()+' (%)')
        ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    axes[0].set(yticks=y,yticklabels=display);axes[0].invert_yaxis();axes[1].legend(loc='lower center',bbox_to_anchor=(.5,-.20),ncol=2)
    fig.suptitle(title,fontsize=16,fontweight='bold',y=1.01)
    fig.text(.5,-.02,'Same saved predictions and terminology corpus; only reference labels/membership change. Means weight EDFs equally.',ha='center',fontsize=11)
    fig.tight_layout();save(fig,name)


def main():
    manifest=json.loads((OUT/'manifest.json').read_text());newcases={k:v for k,v in manifest['cases'].items() if v['is_new']}
    paired=pd.read_csv(OUT/'rescoring/paired_metrics.csv');summary=pd.read_csv(OUT/'rescoring/summary.csv')
    chosen=paired[(paired.experiment=='embedding_extension')&(paired.stage=='openai_w0.35/review')].copy()
    chosen=chosen.sort_values('phenotype');chosen.to_csv(OUT/'rescoring/selected_branch.csv',index=False)
    display=[NAMES.get(x,x) for x in chosen.phenotype]
    avg={'phenotype':'Mean'}
    for metric in ['recall','precision','f1']:
        for prefix in ['old_','new_']:avg[prefix+metric]=chosen[prefix+metric].mean()
    plotted=pd.concat([chosen,pd.DataFrame([avg])],ignore_index=True)
    paired_graph(plotted,'Saved OpenAI 35:65 → Jev → GPT-6 Luna: revised-reference rescoring',
                 'rescoring_selected_branch',display+['Mean (7 EDFs)'])
    heat=paired.copy();heat['scenario']=heat.experiment+' / '+heat.stage
    pivot=heat.pivot(index='scenario',columns='phenotype',values='delta_f1')*100
    fig,ax=plt.subplots(figsize=(13,11));masked=np.ma.masked_invalid(pivot.to_numpy());limit=max(1,np.nanmax(np.abs(masked)))
    cmap=plt.get_cmap('RdYlGn').copy();cmap.set_bad('#EEEEEE')
    im=ax.imshow(masked,cmap=cmap,vmin=-limit,vmax=limit,aspect='auto')
    for i in range(len(pivot)):
        for j in range(len(pivot.columns)):
            v=pivot.iloc[i,j];ax.text(j,i,'—' if pd.isna(v) else f'{v:+.1f}',ha='center',va='center',fontsize=9)
    ax.set(yticks=range(len(pivot)),yticklabels=pivot.index,xticks=range(len(pivot.columns)),
           xticklabels=[NAMES.get(x,x) for x in pivot.columns],title='Reference revision: change in F1 (percentage points)')
    plt.setp(ax.get_xticklabels(),rotation=40,ha='right');fig.colorbar(im,ax=ax,label='Updated minus original F1 (pp)',shrink=.7)
    fig.text(.5,.01,'Grey cells: no completed saved output for that EDF. No new inference calls. Different rows may cover 7 or 8 EDFs.',ha='center')
    fig.tight_layout(rect=(0,.035,1,1));save(fig,'rescoring_all_stages_delta_f1')
    counts=paired[(paired.experiment=='study')&(paired.stage=='initial/jev')].sort_values('phenotype')
    fig,axes=plt.subplots(1,2,figsize=(16,7),sharey=True)
    y=np.arange(len(counts))
    for ax,prefix,title in zip(axes,['old_','new_'],['Original references','Updated references']):
        av=counts[prefix+'available_narrow'];un=counts[prefix+'unavailable_narrow']
        ax.barh(y,av,color=TEAL,label='Available Narrow');ax.barh(y,un,left=av,color=ORANGE,label='Unavailable Narrow')
        for yy,a,u in zip(y,av,un):ax.text(a+u+12,yy,f'{int(a)} + {int(u)}',va='center',fontsize=9)
        ax.set(title=title,xlabel='Reference Narrow codes',xlim=(0,max(counts.old_available_narrow.max()+counts.old_unavailable_narrow.max(),counts.new_available_narrow.max()+counts.new_unavailable_narrow.max())*1.22))
        ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    axes[0].set(yticks=y,yticklabels=[NAMES.get(x,x) for x in counts.phenotype]);axes[0].invert_yaxis();axes[1].legend()
    fig.suptitle('Reference availability in the unchanged study corpus',fontsize=16,fontweight='bold');fig.tight_layout();save(fig,'reference_availability')
    lines=['# Updated EDF experiment — separate exploratory results','',
           'This report does not update the active application, frozen study outputs or manuscript. All evaluation uses the same saved 619,527-code study corpus. '
           'This is separate from the newer browser dictionary.','',
           '## 1. Rescoring past experiments','',
           f'{len(paired)} completed saved stage/EDF outputs across {len(summary)} experiment/stage groups and eight existing EDFs were rescored. '
           'Predictions, source EDFs, model outputs and terminology corpus were not rerun or changed. Differences below arise only from revised reference membership and labels. '
           'Rows with different EDF counts are not directly interchangeable. The published CPRD benchmark is excluded because these new references do not replace its phenotype lists.','',
           '### Selected OpenAI 35:65 branch','',
           'The seven validation EDFs are shown here; diabetes was not part of this embedding extension. Metrics are final after GPT-6 Luna review, before mapping.','',
           '![Paired rescoring](figures/rescoring_selected_branch.png)','']
    shown=chosen.copy();shown['EDF']=display
    lines += [table(shown,['EDF','old_recall','new_recall','old_precision','new_precision','old_f1','new_f1'],
                        ['old_recall','new_recall','old_precision','new_precision','old_f1','new_f1']),'',
              f'Equal-EDF mean F1: **{chosen.old_f1.mean():.2%} → {chosen.new_f1.mean():.2%}** '
              f'({100*(chosen.new_f1.mean()-chosen.old_f1.mean()):+.2f} percentage points). '
              f'{int((chosen.delta_f1>1e-12).sum())} EDFs improved, {int((chosen.delta_f1<-1e-12).sum())} worsened, '
              f'{int((chosen.delta_f1.abs()<=1e-12).sum())} were unchanged. This does not establish a model improvement.','',
              '### All saved configurations','',table(summary,['experiment','stage','n_edfs','old_mean_f1','new_mean_f1','improved','worsened','unchanged'],['old_mean_f1','new_mean_f1']),'',
              '![F1 changes](figures/rescoring_all_stages_delta_f1.png)','',
              '![Reference availability](figures/reference_availability.png)','',
              'Detailed paired recall, precision, F1, confusion counts, loss categories, input paths and hashes: '
              '[paired_metrics.csv](rescoring/paired_metrics.csv).','',
              '## 2. New EDFs: proprietary pipeline','',
              'Thirteen new V02 definitions were converted deterministically from Word into experiment-local YAML. Clinical wording was retained, '
              'including the variable role; header spelling and wrapped rule paragraphs were normalized. The source references never enter model prompts. '
              'Source Word and CSV hashes are in [manifest.json](manifest.json).','',
              'OpenAI text-embedding-3-large at 3,072 dimensions; 35% BM25 / 65% semantic ranking; Jev `jev-1.14.0`; '
              'GPT-6 Luna `gpt-6-luna` with medium reasoning. The whole corpus is ranked. Classification uses 20-code batches, '
              'ten consecutive zero-Narrow batches after at least three batches, and a 10,000-candidate ceiling. '
              'GPT reviews confidence strictly below 0.30, at most 300 lowest-confidence decisions in batches of ten. '
              'The selected proprietary pipeline excludes mapping. No new model or retrieval settings are selected using these references.','']
    metrics_path=OUT/'new_runs/metrics.csv';status_path=OUT/'new_runs/status.json'
    status=json.loads(status_path.read_text()) if status_path.exists() else {'status':'not started','completed_cases':0}
    lines += [f'Run status: **{status["status"]}**; {status.get("completed_cases",0)}/13 EDFs completed.','']
    if metrics_path.exists():
        metrics=pd.read_csv(metrics_path);review=metrics[metrics.stage=='review'].sort_values('phenotype');initial=metrics[metrics.stage=='initial'].set_index('phenotype')
        aggregate=[]
        for stage,group in metrics.groupby('stage',sort=False):
            tp,fp,fn=(int(group[k].sum()) for k in ['tp','fp','fn'])
            aggregate.append({'stage':stage,'completed_edfs':len(group),
                              'mean_recall':group.recall.mean(),'mean_precision':group.precision.mean(),'mean_f1':group.f1.mean(),
                              'tp':tp,'fp':fp,'fn':fn,'micro_recall':tp/(tp+fn) if tp+fn else 0.,
                              'micro_precision':tp/(tp+fp) if tp+fp else 0.,'micro_f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.})
        pd.DataFrame(aggregate).to_csv(OUT/'new_runs/summary.csv',index=False)

        fig,axes=plt.subplots(1,3,figsize=(18,max(7,len(review)*.55)),sharey=True);y=np.arange(len(review));h=.34
        for ax,metric in zip(axes,['recall','precision','f1']):
            a=100*initial.loc[review.phenotype,metric].to_numpy();b=100*review[metric].to_numpy()
            ax.barh(y-h/2,a,h,color=BLUE,label='Initial Jev');ax.barh(y+h/2,b,h,color=TEAL,label='After GPT review')
            for yy,aa,bb in zip(y,a,b):ax.text(bb+.6,yy+h/2,f'{bb:.1f}',va='center',fontsize=8)
            ax.set(xlim=(0,112),xticks=[0,25,50,75,100],xlabel=metric.title()+' (%)');ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
        labels=[manifest['cases'][n]['folder']+(' *' if bool(p) else '') for n,p in zip(review.phenotype,review.provisional)]
        axes[0].set(yticks=y,yticklabels=labels);axes[0].invert_yaxis();axes[1].legend(loc='lower center',bbox_to_anchor=(.5,-.18),ncol=2)
        fig.suptitle('New EDFs: OpenAI 35:65 → Jev → GPT-6 Luna',fontsize=16,fontweight='bold')
        fig.text(.5,.005,'* Provisional reference: one unlabeled code is unscored. Completed cases only; missing runs are not zero performance.',ha='center')
        fig.tight_layout(rect=(0,.03,1,1));save(fig,'new_edfs_stage_performance')
        # Separate dictionary availability, processing cutoff, and code decisions.
        fig,axes=plt.subplots(1,2,figsize=(18,max(7,len(review)*.55)),sharey=True)
        categories=[('tp','Included',TEAL),('fn_unclassified','Available, never classified',BLUE),
                    ('fn_classified','Classified, not included',ORANGE),('unavailable_narrow','Unavailable',GREY)]
        totals=(review.available_narrow+review.unavailable_narrow).to_numpy()
        for ax,normalized in zip(axes,[False,True]):
            left=np.zeros(len(review))
            for key,label,color in categories:
                values=review[key].to_numpy(dtype=float)
                if normalized:values=100*values/np.maximum(totals,1)
                ax.barh(y,values,left=left,color=color,label=label,height=.7);left+=values
            if not normalized:
                for yy,total in zip(y,totals):ax.text(total+8,yy,str(int(total)),va='center',fontsize=9)
            ax.set(xlabel='Share of all reference Narrow codes (%)' if normalized else 'Reference Narrow codes')
            ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
            if normalized:ax.set_xlim(0,100)
            else:ax.set_xlim(0,max(totals)*1.12)
        axes[0].set(yticks=y,yticklabels=labels);axes[0].invert_yaxis()
        fig.suptitle('New EDFs: where reference codes are retained or lost',fontsize=16,fontweight='bold')
        handles,legend=axes[1].get_legend_handles_labels();fig.legend(handles,legend,loc='lower center',ncol=4)
        fig.tight_layout(rect=(0,.07,1,1));save(fig,'new_edfs_loss_breakdown')
        lines += ['![New EDF performance](figures/new_edfs_stage_performance.png)','',table(review,['display_name','recall','precision','f1','reviewed','provisional'],['recall','precision','f1']),'',
                  f'Equal-EDF means across {len(review)} completed cases: recall {review.recall.mean():.2%}, precision {review.precision.mean():.2%}, F1 {review.f1.mean():.2%}.','',
                  '[All stage metrics](new_runs/metrics.csv) · [Retrieval metrics](new_runs/retrieval_metrics.csv).','',
                  '![New EDF losses](figures/new_edfs_loss_breakdown.png)','',
                  table(review,['display_name','tp','tn','fp','fn','available_narrow','unavailable_narrow','fn_unclassified','fn_classified']),'']
        best=review.loc[review.f1.idxmax()];worst=review.loc[review.f1.idxmin()]
        change=review.set_index('phenotype').f1-initial.loc[review.phenotype].f1
        total_available=int(review.available_narrow.sum());total_unavailable=int(review.unavailable_narrow.sum())
        total_nc=int(review.fn_unclassified.sum());total_fc=int(review.fn_classified.sum())
        lines += ['### Interpretation of completed new cases','',
                  f'Highest post-review F1: **{best.display_name} ({best.f1:.2%})**; '
                  f'lowest: **{worst.display_name} ({worst.f1:.2%})**. '
                  'These are different phenotypes and reference sizes, not paired evidence of a model change.','',
                  f'GPT review improved F1 in {int((change>1e-12).sum())} cases, lowered it in {int((change<-1e-12).sum())}, '
                  f'and left it unchanged in {int((change.abs()<=1e-12).sum())}.','',
                  f'Across completed cases, {total_available:,} reference Narrow identifiers were available and '
                  f'{total_unavailable:,} were unavailable. Among available positives, {total_nc:,} never reached classification '
                  f'and {total_fc:,} were assessed but not included after review. '
                  'These totals are descriptive and can be dominated by larger codelists; the primary summaries remain equally weighted EDF means.','']
    else:lines += ['No new EDF performance results are available yet; no pending case is represented as a zero.','']
    if (OUT/'diagnostics/reference_narrow_outcomes.csv').exists():
        lines += ['### Per-code review files','',
                  '[Reference Narrow outcomes and ranks](diagnostics/reference_narrow_outcomes.csv) records included, unavailable, never-classified and classified-non-Narrow codes. '
                  '[Reference-negative inclusions](diagnostics/reference_negative_inclusions.csv) retains predicted Narrow codes that disagree with the supplied references, with model explanations. '
                  'Both exports reconcile exactly with the reported confusion/loss counts.','']
    lines += ['## Evaluation rules and limitations','',
              '- Recall uses only reference Narrow codes present in the tested corpus; unavailable positives are counted separately. '
              'FN includes both unclassified available positives and assessed non-Narrow positives.','- Possible reference labels are negative in this binary Narrow/Exclude experiment. '
              'Codes outside the reference are treated as negative, except explicitly unlabeled reference identifiers, which are unscored. '
              'Fever: MDR 10070594 (PFAPA syndrome); pulmonary embolism: MDR 10037436 (pulmonary thromboembolism). '
              'These two EDFs are provisional until labels are adjudicated.','- The new EDFs and updated references may share expert preparation; this is an exploratory extension, not a newly proven independent hold-out. '
              'One model run per EDF; no claims of statistical significance or patient-level validity.','- Earlier saved runs used historical model aliases, with date-inferred Jev versions. New runs pin Jev and archive returned provider model IDs where available. '
              'New-case performance and reference-only rescoring answer different questions.','- The six new definitions without reference sets are excluded. '
              'The proposed CodeMapper concept-retrieval/Jev-expansion pipeline is not implemented or evaluated here.','']
    recovered=OUT/'new_runs/reviews/gpt6_luna/jev/respiratory_tract_infection_acute.json'
    if recovered.exists() and json.loads(recovered.read_text()).get('technical_recovery'):
        lines += ['## Technical response recovery','',
                  'GPT omitted one requested code in a 10-candidate respiratory-infection review batch. The synthetic fallback was rejected. '
                  'The original batch was retried with the same EDF, model and reasoning settings; only the missing decision was replaced, '
                  'preserving the other nine original decisions. The failed checkpoint, recovery metadata and additional provider call are archived. '
                  'No synthetic missing-response fallback is counted as a real model decision.','']
    protected={p:sha(ROOT/p)==expected for p,expected in manifest['protected_hashes'].items()}
    save_json(OUT/'isolation_check.json',{'protected_files_unchanged':all(protected.values()),'checks':protected})
    if not all(protected.values()):raise ValueError('A protected source changed; inspect isolation_check.json.')
    lines += ['All protected active definitions, configurations, study metrics and manuscript files match their pre-experiment hashes.','']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    print('Report written:',OUT/'report.md',flush=True)

if __name__=='__main__':main()
