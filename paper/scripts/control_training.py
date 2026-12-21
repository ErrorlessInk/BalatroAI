"""What the four lines of the step-size control did in training, from their logs: games won with the live
weights and sampled actions, the policy change (KL) and entropy per update, over the 256 updates that lead to
the four verdict points (after update 2,728 up to 2,984).

    python paper/scripts/control_training.py

Reads runs/gold/<line>/metrics.jsonl (one record per update; train.episodes and train.wins are running
totals). Writes paper/data/control_training.json. Nothing is played or trained.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIRST, LAST = 2728, 2984
LINES = [   # (line, folder)
    ('small step, first run', 'runs/gold/deck-general-quarter'),
    ('small step, second run', 'runs/gold/deck-general-quarter-b'),
    ('old step, first run', 'runs/gold/deck-general-oldstep'),
    ('old step, second run', 'runs/gold/deck-general-oldstep-b'),
]


def window(records: list[dict], first: int, last: int) -> dict:
    """Games, wins and the mean KL, entropy and clip fraction of the updates after `first` up to `last`."""
    by_update = {r['update']: r for r in records if 'train' in r and 'ppo' in r}
    inside = list(range(first + 1, last + 1))
    missing = [u for u in [first, *inside] if u not in by_update]
    if missing:
        raise ValueError(f'updates missing from the log: {missing[:5]}')
    start, end = by_update[first]['train'], by_update[last]['train']
    steps = {by_update[u]['ppo']['updates'] for u in inside}
    if len(steps) != 1:
        raise ValueError(f'optimiser steps per update changed inside the window: {sorted(steps)}')
    mean = lambda key: sum(by_update[u]['ppo'][key] for u in inside) / len(inside)
    episodes, wins = end['episodes'] - start['episodes'], end['wins'] - start['wins']
    return {'first': first, 'last': last, 'updates': len(inside), 'episodes': episodes, 'wins': wins,
            'win_rate': wins / episodes, 'kl': mean('kl'), 'entropy': mean('entropy'),
            'clip_fraction': mean('clip_fraction'), 'optimiser_steps_per_update': steps.pop()}


def load(folder: str) -> list[dict]:
    records = []
    for line in open(ROOT / folder / 'metrics.jsonl', encoding='utf-8'):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def main() -> None:
    table = {'note': __doc__.split('\n\n')[0].replace('\n', ' '), 'lines': []}
    for line, folder in LINES:
        table['lines'].append({'line': line, 'folder': folder, **window(load(folder), FIRST, LAST)})
    (ROOT / 'paper/data/control_training.json').write_text(json.dumps(table, indent=1), encoding='utf-8')
    for r in table['lines']:
        print(f"{r['line']}: {r['episodes']:,} games, won {100 * r['win_rate']:.2f}%; KL {r['kl']:.4f}, "
              f"entropy {r['entropy']:.3f}, clip {r['clip_fraction']:.3f}, {r['optimiser_steps_per_update']} optimiser steps")


if __name__ == '__main__':
    main()
