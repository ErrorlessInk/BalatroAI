"""Which archived snapshots of a run its scoring no longer needs, and (with --apply) remove them.

    python -m balatro_ai.experiments.prune_archive --run runs/gold/gold-main-laptop \
        --track runs/gold/gold-main-laptop-eval [--keep-every 128] [--apply]

The laptop main line archives a snapshot every 16 updates, about 49 MB each (12-01: about 7 GB a
day at the laptop's speed, with 4 GB free on E:). The scoring (avg_track_loop) averages the
snapshots u-48, u-32, u-16 and u at every 32nd update u. A snapshot is no longer needed once
every point it belongs to has been scored. Milestones are kept anyway (starting points for forks,
the curve's milestones): every `keep_every`-th update, the spacing doubled whenever more than
`budget` would be kept, so they stay evenly spread over the whole run (author, 12-01: "同意清理，
清理快照不要全部清理，随着时间均匀分布保留"). Anything newer than the last scored point stays too.
Without --apply nothing is removed: the list and the space it would free are printed.
Removing main-line snapshots needs the author's word.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

STEP, WINDOW, EVERY = 16, 4, 32


def kept_interval(start, latest, keep_every=128, budget=None):
    """The spacing of the milestones kept: `keep_every` updates, doubled until the run from `start`
    to `latest` holds at most `budget` of them (the author, 12-01: keep snapshots spread evenly
    over the whole run, not all removed)."""
    interval = keep_every
    while budget and (latest - start) // interval > budget:
        interval *= 2
    return interval


def removable(archived, scored, keep_every=128, step=STEP, window=WINDOW, every=EVERY, budget=None):
    """The archived updates that no unscored point needs and that are not kept as milestones
    (every `keep_every`-th update, spaced wider as the run grows when a `budget` is given)."""
    scored = set(scored)
    archived = sorted(archived)
    if not archived:
        return []
    if keep_every:
        keep_every = kept_interval(archived[0], archived[-1], keep_every, budget)
    # A point whose window reaches back before the first snapshot can never be scored.
    first = archived[0]
    out = []
    for s in archived:
        if keep_every and s % keep_every == 0:
            continue
        points = [p for p in (s + step * k for k in range(window))
                  if p % every == 0 and p - step * (window - 1) >= first]
        if points and all(p in scored for p in points):
            out.append(s)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', required=True)
    parser.add_argument('--track', required=True, help='the scoring output folder (track.json)')
    parser.add_argument('--keep-every', type=int, default=128)
    parser.add_argument('--budget', type=int, default=40,
                        help='at most this many milestones: the spacing doubles as the run grows (0: no limit)')
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args(argv)
    archive = Path(args.run) / 'checkpoints' / 'archive'
    files = {int(m.group(1)): p for p in archive.glob('u*.pt') if (m := re.fullmatch(r'u(\d+)', p.stem))}
    track = Path(args.track) / 'track.json'
    scored = {int(k) for k in json.loads(track.read_text(encoding='utf-8')).get('snapshots', {})} if track.exists() else set()
    gone = removable(files, scored, args.keep_every, budget=args.budget or None)
    size = sum(files[u].stat().st_size for u in gone)
    print(json.dumps(dict(archived=len(files), scored=len(scored), removable=[f'u{u}' for u in gone],
                          frees_gb=round(size / 2**30, 2), applied=args.apply)))
    if args.apply:
        for u in gone:
            files[u].unlink()
    return gone


if __name__ == '__main__':
    main()
