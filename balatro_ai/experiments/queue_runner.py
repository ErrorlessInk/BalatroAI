"""Run a list of project modules one after another, stopping at the first failure.

    python -m balatro_ai.experiments.queue_runner plan.json

``plan.json`` is a list of ``{"name": ..., "module": "balatro_ai....", "args": [...]}``. Each
step's output goes to ``runs/queue-logs/<name>.log``; a state file records what finished,
so re-running the same plan skips completed steps. One GPU job at a time, by construction.

The plan is read again before each step and the first step not yet completed runs next, so a step
written into the plan while the runner works (12-04: the main line's scoring put at the front of the
5090's specialist plan) runs after the current step instead of after the whole plan.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path


def read_plan(path, tries=5):
    """The plan, read again; another program may be replacing the file at this moment."""
    for i in range(tries):
        try:
            return json.loads(path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            if i == tries - 1:
                raise
            time.sleep(2)


def main(argv=None):
    plan_path = Path((argv or sys.argv[1:])[0])
    logs = Path('runs/queue-logs')
    logs.mkdir(parents=True, exist_ok=True)
    state_path = plan_path.with_suffix('.state.json')
    state = json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else {}
    while True:
        step = next((s for s in read_plan(plan_path) if state.get(s['name'], {}).get('exit_code') != 0), None)
        if step is None:
            return
        name = step['name']
        started = time.time()
        state[name] = dict(status='running', started=started)
        state_path.write_text(json.dumps(state, indent=1), encoding='utf-8')
        with (logs / f'{name}.log').open('a', encoding='utf-8') as log:
            code = subprocess.call([sys.executable, '-u', '-m', step['module'], *map(str, step.get('args', []))],
                                   stdout=log, stderr=subprocess.STDOUT)
        state[name] = dict(status='completed' if code == 0 else 'failed', exit_code=code, started=started,
                           seconds=time.time() - started)
        state_path.write_text(json.dumps(state, indent=1), encoding='utf-8')
        print(f"{name}: exit {code} after {state[name]['seconds']:.0f}s", flush=True)
        if code != 0:
            raise SystemExit(code)


if __name__ == '__main__':
    main()
