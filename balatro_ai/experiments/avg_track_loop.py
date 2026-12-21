"""Score the main line as it trains, on the machine that trains it, at low priority.

    python -m balatro_ai.experiments.avg_track_loop --run runs/gold/gold-main --output runs/gold/gold-main-eval
        [--every 32] [--start 736] [--threads 2] [--interval 120]

The author asked (11-27) for the main line's independent evaluation to be visible all the time,
to see a plateau when it comes. Every `every` updates, once the four snapshots u-48, u-32,
u-16 and u are archived, their weights are averaged and played greedily on the fixed gold games
(the same 600 as the laptop's scripts/track_gold_main_avg.sh: index 60000, 40 per deck), with
balatro_ai.experiments.mainline_track writing track.json and u<u>.episodes.jsonl into
`output`, the format the dashboard reads. The process runs below normal priority with few
environment threads, so the training it shares the machine with comes first.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

SNAPSHOT_STEP = 16   # the main line archives every 16 updates
WINDOW = 4           # four consecutive snapshots per average


def due_updates(archived, done, every=32, start=0, step=SNAPSHOT_STEP, window=WINDOW):
    """Updates u (multiples of `every`, at least `start`) not scored yet whose `window`
    snapshots u, u-step, ... are all archived, oldest first."""
    archived = set(archived)
    return [u for u in sorted(archived)
            if u % every == 0 and u >= start and str(u) not in done
            and all(u - step * k in archived for k in range(window))]


def score_point(argv):
    """Score one point with balatro_ai.experiments.mainline_track in a child process (it inherits the
    below-normal priority and the environment). 12-02 on the laptop: scored in this process, a point
    left about 3 GB held until the next one, memory the training on the same machine needed."""
    import subprocess
    subprocess.run([sys.executable, '-m', 'balatro_ai.experiments.mainline_track', *argv], check=True)


def below_normal_priority():
    if sys.platform == 'win32':
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', required=True, help='the training run folder (with checkpoints/archive)')
    parser.add_argument('--output', required=True)
    parser.add_argument('--every', type=int, default=32)
    parser.add_argument('--start', type=int, default=0, help='first update to score')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--interval', type=float, default=120., help='seconds between looks when nothing is due')
    parser.add_argument('--once', action='store_true', help='score what is due and stop')
    parser.add_argument('--prune', action='store_true',
                        help='after each scored point remove the snapshots no score needs any more, keeping '
                             'milestones spread evenly over the run (experiments/prune_archive.py; author, 12-01)')
    parser.add_argument('--keep-every', type=int, default=128)
    parser.add_argument('--budget', type=int, default=40)
    args = parser.parse_args(argv)
    below_normal_priority()
    from balatro_ai.experiments.average_weights import average
    archive = Path(args.run) / 'checkpoints' / 'archive'
    output = Path(args.output)
    scratch = output / 'average'
    scratch.mkdir(parents=True, exist_ok=True)
    while True:
        track_file = output / 'track.json'
        done = set(json.loads(track_file.read_text(encoding='utf-8')).get('snapshots', {})) if track_file.exists() else set()
        archived = {int(m.group(1)) for p in archive.glob('u*.pt') if (m := re.fullmatch(r'u(\d+)', p.stem))}
        due = due_updates(archived, done, args.every, args.start)
        if not due:
            if args.once:
                return 0
            time.sleep(args.interval)
            continue
        u = due[0]
        averaged = scratch / f'u{u}.pt'
        average([str(archive / f'u{u - SNAPSHOT_STEP * k}.pt') for k in reversed(range(WINDOW))], str(averaged))
        score_point(['--archive', str(scratch), '--output', str(output), '--stake', '8', '--episodes', '40',
                     '--index-start', '60000', '--threads', str(args.threads), '--only', str(u)])
        averaged.unlink(missing_ok=True)
        (output / 'status.json').write_text(json.dumps(dict(last_scored=u, at=time.time())), encoding='utf-8')
        if args.prune:
            from balatro_ai.experiments import prune_archive
            prune_archive.main(['--run', str(args.run), '--track', str(output), '--keep-every', str(args.keep_every),
                                '--budget', str(args.budget), '--apply'])


if __name__ == '__main__':
    sys.exit(main())
