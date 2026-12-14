"""Launch the resumable primary refresh, followed by its embedding comparison."""
import json
import os
import subprocess
import sys

from experiments.final_run_20261214.prepare import ROOT, OUT
from experiments.pipeline_design.parallel_benchmark import locked
from experiments.pipeline_design.study import save_json


def main():
    with locked(OUT/'launch.lock', blocking=False):
        marker = OUT/'worker.json'
        if marker.exists():
            previous = json.loads(marker.read_text())
            try:
                os.kill(previous['pid'], 0)
            except ProcessLookupError:
                pass
            else:
                raise RuntimeError(f"Existing worker PID {previous['pid']} is still active")
        with locked(OUT/'worker.lock', blocking=False):
            pass
        command = [sys.executable, '-u', '-m', 'experiments.final_run_20261214.workflow']
        with (OUT/'run.log').open('a') as log:
            process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        save_json(marker, {'pid': process.pid, 'command': command, 'log': str((OUT/'run.log').relative_to(ROOT))})
        print(f'Worker PID {process.pid}; log: {OUT/"run.log"}')


if __name__ == '__main__':
    main()
