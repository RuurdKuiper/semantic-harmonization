"""Compute local ranking in a separate process to release its memory promptly.

This uses the exact runner's scores/signature and atomically publishes each
finished score file. It changes scheduling, not inputs or ranking arithmetic.
"""
import os
from dotenv import load_dotenv
from experiments.pipeline_topology_20261126.common import ROOT, OUT, CASES, prepare, sha, save_json
from experiments.pipeline_topology_20261126.run import build_worker


def main():
    load_dotenv(ROOT/'.env')
    os.environ.setdefault('HF_HOME', str(ROOT/'.model-cache/huggingface'))
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    worker, _ = build_worker('local', prepare())
    destination=worker.output/'scores';destination.mkdir(parents=True,exist_ok=True)
    worker.output=OUT/'local/score_preparation'
    prepared=[]
    for name in CASES:
        filename=f'{name}_{worker.source_signature(name)}.npz'
        target=destination/filename
        if target.exists(): continue
        worker.scores(name)
        source=worker.output/'scores'/filename
        os.replace(source,target)
        prepared.append({'phenotype':name,'score_file':str(target.relative_to(ROOT)),'sha256':sha(target)})
        print('Published exact local scores:',name,flush=True)
    save_json(OUT/'local/score_preparation/receipt.json',{'runner_sha256':sha(ROOT/'experiments/pipeline_topology_20261126/run.py'),
        'helper_sha256':sha(__file__),'prepared':prepared,'note':'Separate-process ranking; same source signatures and arithmetic.'})


if __name__ == '__main__':main()
