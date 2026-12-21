"""The main line: one long continuation with a recorded lineage.

    python -m balatro_ai.experiments.mainline --run runs/mainline --parent <checkpoint> [--overrides file.json]
    python -m balatro_ai.experiments.mainline --run runs/mainline                      (continue after a stop)
    python -m balatro_ai.experiments.mainline --run runs/mainline --overrides new.json (continue, one change)
    python -m balatro_ai.experiments.mainline --run runs/mainline --stop

The first segment resumes the parent's weights, optimizer moments and RNG state; later
segments resume the run's own latest checkpoint. Every segment writes the exact config it
trains with and appends to ``lineage.json`` which keys changed against the checkpoint it
started from, so each change to the recipe has a place and a time. The trainer refuses a
changed model shape or reward objective, so those still need an explicit surgery checkpoint.

An immutable snapshot is kept every ``archive_every`` updates under ``checkpoints/archive``;
those are what gets evaluated (fixed identities, greedy, paired) and forked.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

DEFAULTS = dict(eval_every=0, curriculum=False, inspect_every=0, print_every=16, save_every=16, archive_every=64)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', required=True)
    parser.add_argument('--parent', help='checkpoint that starts the main line (first segment only)')
    parser.add_argument('--fresh-from', help='checkpoint whose config starts a new main line with a freshly '
                        'initialised network (first segment only; e.g. a student distilled from it)')
    parser.add_argument('--resume-if-started', action='store_true',
                        help='with --parent: a run that already has a checkpoint goes on from it instead of refusing '
                             '(a queued fork restarted after a crash)')
    parser.add_argument('--until', type=int,
                        help='train until this update (instead of --updates): a resumed run trains only what is left')
    parser.add_argument('--overrides', help='JSON file of config keys to set for this segment')
    parser.add_argument('--updates', type=int, help='stop after this many updates; default runs until stopped')
    parser.add_argument('--note', default='')
    parser.add_argument('--stop', action='store_true', help='ask the running trainer to stop after its current update')
    args = parser.parse_args(argv)
    run = Path(args.run).resolve()
    if args.stop:
        (run / 'control.json').write_text(json.dumps(dict(command='stop', requested_at=time.time())), encoding='utf-8')
        print(f'stop requested for {run}')
        return 0
    import torch
    import balatro_native
    run.mkdir(parents=True, exist_ok=True)
    lineage_path = run / 'lineage.json'
    lineage = (json.loads(lineage_path.read_text(encoding='utf-8')) if lineage_path.exists()
               else dict(protocol='mainline-v1', segments=[]))
    latest = run / 'checkpoints' / 'latest.pt'
    if args.parent and args.fresh_from:
        parser.error('--parent and --fresh-from both start a main line: give one')
    fresh = False
    if latest.exists():
        if (args.parent or args.fresh_from) and not args.resume_if_started:
            parser.error('this main line already has a checkpoint; --parent and --fresh-from only start a new one')
        source, resume = latest, 'auto'
    elif args.fresh_from:
        if lineage['segments']:
            parser.error('this main line already has segments; --fresh-from only starts a new one')
        source, resume, fresh = Path(args.fresh_from), None, True
    elif args.parent:
        source, resume = Path(args.parent), str(args.parent)
    else:
        parser.error('--parent is required to start a main line')
    state = torch.load(source, map_location='cpu', weights_only=False)
    previous = state['config']
    overrides = json.loads(Path(args.overrides).read_text(encoding='utf-8')) if args.overrides else {}
    config = {**previous, **({} if lineage['segments'] else DEFAULTS), **overrides}
    # A fresh network starts at update 0 whatever the checkpoint it takes its config from had done.
    update, steps = (0, 0) if fresh else (state['progress']['update'], state['progress']['steps'])
    del state
    if args.until is not None:
        if update >= args.until:
            print(f'already at update {update} (until {args.until}): nothing to train', flush=True)
            return 0
        args.updates = args.until - update
    changed = {key: [previous.get(key), value] for key, value in config.items() if previous.get(key) != value}
    config_path = run / f'config-u{update}.json'
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding='utf-8')
    segment = dict(started=time.time(), from_update=update, from_steps=steps, source=str(source),
                   source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), changed=changed, note=args.note,
                   native_module=str(Path(balatro_native.__file__).parent), config=str(config_path), fresh=fresh)
    lineage['segments'].append(segment)

    def save():
        lineage_path.write_text(json.dumps(lineage, ensure_ascii=False, indent=1), encoding='utf-8')

    save()
    print(f'main line segment from update {update} ({steps / 1e6:.2f}M decisions); changed: {json.dumps(changed)}',
          flush=True)
    command = [sys.executable, '-u', '-m', 'balatro_ai.train', '--config', str(config_path), '--run', str(run)]
    if resume is not None:
        command += ['--resume', resume]
    if args.updates is not None:
        command += ['--updates', str(args.updates)]
    code = subprocess.call(command)
    segment.update(ended=time.time(), exit_code=code)
    try:
        last = json.loads((run / 'latest.json').read_text(encoding='utf-8'))
        segment.update(to_update=last['update'], to_steps=last['steps'], status=last['status'])
    except (OSError, json.JSONDecodeError, KeyError):
        pass
    save()
    return code


if __name__ == '__main__':
    sys.exit(main())
