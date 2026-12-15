"""Add the saved local benchmark stage audit to the related-work discussion."""
import json
from pathlib import Path
import subprocess
import pandas as pd
from experiments.figure8_summary_20261215.update import PAPER
from experiments.updated_edfs_20261125.common import sha

ROOT=Path(__file__).resolve().parents[2]
AUDIT=ROOT/'artifacts/benchmark_stage_audit_20261215/stage_metrics.csv'


def apply(target=PAPER):
    frame=pd.read_csv(AUDIT)
    local=frame[frame.branch.eq('local') & frame.subset.eq('full')]
    means=local.groupby('stage').precision.mean()
    final=local[local.stage.eq('review')].set_index('phenotype')
    assert final.loc['wrist_fracture','eligible']==2020 and final.loc['wrist_fracture','false_positives']==1482
    assert final.loc['myocardial_infarction','eligible']==1616
    paragraph=('Local benchmark errors primarily arose during preliminary classification. Qwen review increased mean full-corpus precision from '
        f'{100*means.loc["parallel_classification"]:.1f}'+r'\% to '+f'{100*means.loc["review"]:.1f}'+r'\%, '
        'but wrist fracture and myocardial infarction had 2,020 and 1,616 review-eligible decisions, respectively, against a 300-decision cap per phenotype. '
        'The final wrist-fracture list retained 1,482 reference-negative codes, including ganglion aspiration; myocardial-infarction predictions included ECG and pericardial-fluid specimen codes. '
        'These examples indicate over-inclusion beyond reference incompleteness alone. Both cases reached the candidate ceiling, consistent with excess Narrow decisions sustaining processing while review remained bounded. '
        'Parallel CodeMapper retrieval changed benchmark performance little. Reduced clinical guidance from phenotype names and a generic policy, together with different terminologies, phenotype mix and reference-list sizes, may contribute; their effects require a controlled comparison.')
    path=target/'related_work.tex';text=path.read_text()
    archive=target/'benchmark_discussion_before_20261215.tex'
    if not archive.exists():archive.write_text(text)
    marker='Local benchmark errors primarily arose during preliminary classification.'
    if marker in text:
        start=text.index(marker);end=text.index('\n\n',start);text=text[:start]+paragraph+text[end:]
    else:
        anchor='CUI-Curate evaluates filtering conditional on retrieval,'
        assert text.count(anchor)==1
        text=text.replace(anchor,paragraph+'\n\n'+anchor,1)
    text=text.replace(' Lower local precision limited generalisation across branches.','')
    path.write_text(text)
    audit={'status':'complete','stage_metrics_sha256':sha(AUDIT),'related_work_sha256':sha(path),
        'results_unchanged':True,'new_model_calls':0}
    (target/'benchmark_discussion_audit_20261215.json').write_text(json.dumps(audit,indent=2)+'\n')
    return audit


def main():
    before={p.name:sha(p) for p in (PAPER/'figures').glob('*.pdf')}
    audit=apply()
    with (PAPER/'benchmark_discussion_build.log').open('w') as log:
        subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','main.tex','review.tex'],cwd=PAPER,stdout=log,stderr=subprocess.STDOUT,check=True)
    for name in ['main.log','review.log']:
        text=(PAPER/name).read_text(errors='replace')
        assert not any(s in text for s in ['LaTeX Error','Undefined control sequence','undefined references','undefined citations','Float too large']),name
    assert all(sha(PAPER/'figures'/name)==value for name,value in before.items())
    hashes={name:sha(PAPER/name) for name in ['main.pdf','review.pdf']}
    for name in ['final_results_audit.json','consistency_audit.json','sima_merge_audit.json']:
        path=PAPER/name;value=json.loads(path.read_text());value['pdf_sha256']=hashes
        value['benchmark_discussion_update']='benchmark_discussion_audit_20261215.json';path.write_text(json.dumps(value,indent=2)+'\n')
    audit['pdf_sha256']=hashes;audit['figures_unchanged']=True
    (PAPER/'benchmark_discussion_audit_20261215.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('Local benchmark stage interpretation added; both PDFs rebuilt; figures unchanged.')

if __name__=='__main__':main()
