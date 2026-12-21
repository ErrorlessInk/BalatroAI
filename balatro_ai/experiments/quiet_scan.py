"""Measure on a quiet machine: pause our own training runs, run the scans, always resume.

    python -m balatro_ai.experiments.quiet_scan --plan <plan.json> --pause <run dir> [<run dir> ...]

``plan.json`` is ``{"cells": [[thread_scan arguments], ...]}``; every cell is one
``python -m balatro_ai.experiments.thread_scan ...`` with this process's interpreter and
environment. The runs named by ``--pause`` that are running get the trainer's own pause
request (``control.json``, which it reads between updates), the cells run once all of them
report ``paused``, and the resume request is written whatever happened in between. A line
per event goes to ``<plan>.log``; the last one is ``QUIET SCAN DONE``.

Only run directories of this project are touched, through the same file the dashboard
writes. Nothing else on the machine is paused or measured.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def status(run):
    """The trainer's reported status, or None when there is no readable status file."""
    try:
        return json.loads((Path(run) / 'latest.json').read_text(encoding='utf-8')).get('status')
    except (FileNotFoundError, json.JSONDecodeError, PermissionError):
        return None


def request(run, command):
    path = Path(run) / 'control.json'
    temporary = path.with_name(f'.control-{os.getpid()}.tmp')
    temporary.write_text(json.dumps(dict(command=command, requested_at=time.time())) + '\n', encoding='utf-8')
    for attempt in range(5):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(.02)


def wait_for(runs, wanted, timeout, poll):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if all(status(run) == wanted for run in runs):
            return True
        time.sleep(poll)
    return all(status(run) == wanted for run in runs)


def quiet(runs, work, timeout=300., poll=.5, note=lambda text: None):
    """Call ``work`` while the running ones among ``runs`` are paused; resume them always."""
    active = [Path(run) for run in runs if status(run) == 'running']
    started = time.monotonic()
    try:
        for run in active:
            request(run, 'pause')
        if not wait_for(active, 'paused', timeout, poll):
            raise TimeoutError(f'not paused after {timeout:.0f}s: '
                               f'{[str(run) for run in active if status(run) != "paused"]}')
        note(f'paused {[run.name for run in active]} after {time.monotonic() - started:.0f}s')
        return work()
    finally:
        for run in active:
            request(run, 'resume')
        resumed = wait_for(active, 'running', timeout, poll)
        note(f'resume requested for {[run.name for run in active]} after {time.monotonic() - started:.0f}s; '
             f'statuses {[status(run) for run in active]}' + ('' if resumed else ' (NOT ALL RUNNING)'))


def thread_scan_cell(arguments):
    return subprocess.call([sys.executable, '-u', '-m', 'balatro_ai.experiments.thread_scan', *arguments])


def main(argv=None, run_cell=thread_scan_cell):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--pause', nargs='*', default=[])
    parser.add_argument('--timeout', type=float, default=300.)
    args = parser.parse_args(argv)
    plan = Path(args.plan)
    log = plan.with_suffix('.log')

    def note(text):
        with log.open('a', encoding='utf-8') as stream:
            stream.write(text + '\n')

    def work():
        for number, cell in enumerate(json.loads(plan.read_text(encoding='utf-8'))['cells'], 1):
            started = time.monotonic()
            note(f'cell {number} exit {run_cell(cell)} after {time.monotonic() - started:.0f}s: {" ".join(cell)}')
    try:
        quiet(args.pause, work, timeout=args.timeout, note=note)
    except Exception as error:
        note(f'FAILED: {error!r}')
        raise
    finally:
        note('QUIET SCAN DONE')


if __name__ == '__main__':
    main()
