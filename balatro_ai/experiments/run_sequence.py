"""Run several training runs one after another in one detached process.

    python -m balatro_ai.experiments.run_sequence <sequence.json>

``sequence.json`` is a list of ``{"config": path, "run": dir, "updates": n}``. Each entry is
``python -m balatro_ai.train --config ... --run ... --updates ...`` with this process's
interpreter and environment; a run that fails does not stop the ones after it. A line per
run goes to ``<sequence>.log`` next to the file. Used on the remote machine, where one
detached command is easier to keep track of than a chain of them.
"""
import json
import subprocess
import sys
import time
from pathlib import Path


def main(argv=None):
    path = Path((argv or sys.argv[1:])[0])
    log = path.with_suffix('.log')
    for entry in json.loads(path.read_text(encoding='utf-8')):
        started = time.time()
        code = subprocess.call([sys.executable, '-u', '-m', 'balatro_ai.train', '--config', entry['config'],
                                '--run', entry['run'], '--updates', str(entry['updates'])])
        with log.open('a', encoding='utf-8') as stream:
            stream.write(f"{entry['run']} exit {code} after {time.time() - started:.0f}s\n")


if __name__ == '__main__':
    main()
