"""Execute independent runner processes to avoid sharing provider monkeypatches."""
import subprocess
import sys

from experiments.final_run_20261214.prepare import ROOT, OUT
from experiments.pipeline_design.study import save_json
from experiments.final_run_20261214.run import now


def main():
    for task in ('run', 'extension'):
        save_json(OUT/'workflow_status.json', {'status': 'running', 'task': task, 'updated_at': now()})
        result = subprocess.run([sys.executable, '-u', '-m', f'experiments.final_run_20261214.{task}'], cwd=ROOT)
        if result.returncode:
            save_json(OUT/'workflow_status.json', {'status': 'incomplete', 'task': task,
                'returncode': result.returncode, 'updated_at': now()})
            return result.returncode
    save_json(OUT/'workflow_status.json', {'status': 'complete', 'updated_at': now()})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
