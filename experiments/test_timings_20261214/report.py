"""Report total elapsed and checkpointed model timings without changing runs."""
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/'artifacts/experiment_timings/20261214'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def duration(seconds):
    seconds=round(seconds);hours,seconds=divmod(seconds,3600);minutes,seconds=divmod(seconds,60)
    return (f'{hours}h ' if hours else '')+f'{minutes}m {seconds:02d}s'


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    now=datetime.now(timezone.utc);rows=[];summaries=[]
    for branch,model,reviewer in [('proprietary','openai_decisions','gpt61_sol'),('local','jpt4b','qwen35_9b_8bit')]:
        root=ROOT/'results/experiments'/f'{branch}_test_20261214'
        protocol=read(root/'protocol.json');status=read(root/'status.json')
        parallel_name=branch+'_parallel';branch_rows=[]
        for case in protocol['cases']:
            baseline=read(root/'decisions'/model/f'{case}.json')
            parallel=read(root/'decisions'/parallel_name/f'{case}.json')
            review=read(root/'reviews'/reviewer/parallel_name/f'{case}.json')
            ranked=sum(baseline.get('batch_seconds',[]))
            extra=sum(parallel.get('extra_batch_seconds',[]))
            reviewed=sum(review.get('batch_seconds',[]))
            phase=('complete' if review.get('complete') else 'review_in_progress' if review else
                'awaiting_review' if parallel.get('complete') else 'parallel_classification_in_progress' if parallel else
                'awaiting_parallel_classification' if baseline.get('complete') else 'ranked_classification_in_progress' if baseline else 'pending')
            row={'branch':branch,'phenotype':case,'status':phase,
                'ranked_classification_seconds':ranked,'codemapper_extra_classification_seconds':extra,
                'selective_review_seconds':reviewed,'total_checkpointed_model_seconds':ranked+extra+reviewed,
                'ranked_candidates':len(baseline.get('records',[])),
                'codemapper_extra_candidates':len(parallel.get('extra_records',[])),
                'reviewed_candidates':review.get('reviewed',len(review.get('replacements',[])))}
            # Parallel model_seconds includes ranked time, so never sum both.
            if parallel.get('complete'):
                assert abs(float(parallel['model_seconds'])-ranked-extra)<1e-6
            if review.get('complete'):
                assert abs(float(review['model_seconds'])-reviewed)<1e-6
            rows.append(row);branch_rows.append(row)
        stat=(root/'run.log').stat()
        if not hasattr(stat,'st_birthtime'):raise ValueError('Run start evidence requires the original filesystem creation timestamp')
        start=datetime.fromtimestamp(stat.st_birthtime,timezone.utc)
        end=datetime.fromisoformat(status['updated_at']) if status['status']=='complete' else now
        summary={'branch':branch,'status':status['status'],'started_utc_approximate':start.isoformat(),
            'start_evidence':'Creation timestamp of original append-only run.log on this filesystem; inferred launch time, not a recorded monotonic start.',
            'finished_utc':end.isoformat() if status['status']=='complete' else None,
            'elapsed_wall_seconds_approximate':(end-start).total_seconds(),
            'completed_final_cases':sum(row['status']=='complete' for row in branch_rows),'total_cases':len(branch_rows),
            'model_seconds':sum(row['total_checkpointed_model_seconds'] for row in branch_rows),
            'ranked_classification_seconds':sum(row['ranked_classification_seconds'] for row in branch_rows),
            'codemapper_extra_classification_seconds':sum(row['codemapper_extra_classification_seconds'] for row in branch_rows),
            'selective_review_seconds':sum(row['selective_review_seconds'] for row in branch_rows)}
        # Discovery is cached for the local branch, so it incurs no new service
        # time there. The proprietary log gives its first service-request time.
        if branch=='proprietary':
            match=re.search(r'^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}).*CodeMapper GET /code-mapper/server-info',
                (root/'run.log').read_text(),re.M)
            calls=root/'codemapper/calls.json'
            if match and calls.exists():
                began=datetime.strptime(match[1],'%Y-%m-%d %H:%M:%S,%f').replace(tzinfo=ZoneInfo('Europe/Amsterdam'))
                summary['codemapper_discovery_elapsed_seconds_approximate']=calls.stat().st_mtime-began.timestamp()
        else:summary['codemapper_discovery']='Reused cached candidates; no new service calls.'
        summaries.append(summary)
    with (DEST/'test_set_timings.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (DEST/'summary.json').write_text(json.dumps({'generated_at_utc':now.isoformat(),'runs':summaries},indent=2)+'\n')
    lines=['# Test-run timings','',f'Generated {now.astimezone(ZoneInfo("Europe/Amsterdam")).isoformat()}.','',
        '| Branch | Status | Elapsed overall | Checkpointed model time |',
        '| --- | --- | --- | --- |']
    for s in summaries:
        lines.append(f'| {s["branch"]} | {s["status"]} | {duration(s["elapsed_wall_seconds_approximate"])} | {duration(s["model_seconds"])} |')
    lines.extend(['','Overall elapsed time includes preparation, retrieval, model calls, checkpoint writing and service overhead. Launch times are inferred from the original log creation timestamps; completion times are explicitly recorded. Model time sums saved batch timers once per stage; parallel decision totals already include ranked classification, so these are not counted twice.',
        '', 'The proprietary run includes fresh CodeMapper discovery and hosted model calls. The local run reuses discovery and ranking caches and uses local model inference. This is observed operational timing, not a matched hardware or fresh-start benchmark. Incomplete local batches and later reviews are absent from its current model-time total.',
        '', 'Refresh this report without changing either run: `.venv-study/bin/python -m experiments.test_timings_20261214.report`.',
        '', 'Per-EDF stage durations and completion flags are in `test_set_timings.csv`.'])
    (DEST/'README.md').write_text('\n'.join(lines)+'\n')
    for s in summaries:
        print(s['branch'],s['status'],'elapsed',duration(s['elapsed_wall_seconds_approximate']),
            'checkpointed model',duration(s['model_seconds']),'completed final EDFs',s['completed_final_cases'])


if __name__=='__main__':main()
