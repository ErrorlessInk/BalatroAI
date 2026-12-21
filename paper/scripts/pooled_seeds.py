"""Two-seed fork comparisons that the record pooled over the same games, counted by game.

    python paper/scripts/pooled_seeds.py

Several rows of Table 13 (negative.json) pool the comparisons of two training seeds that were scored
on the same games: 2,400 games per seed give 4,800 game--seed pairs, not 4,800 games. The record's
pooled intervals treat the pairs as independent. Here each row is computed both ways: over the pairs,
as the record did, and over the games, by first averaging the two seeds' paired differences of each
game. Blinds are the furthest blind position cleared (24 for a won game), wins are 0/1, intervals are
normal 95% intervals. Writes paper/data/pooled_seeds.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRACK = 'runs/gold-forks4-track'
CHECK = 'runs/takeover'

# row of negative.json -> [(arm file, control file) for seed a, seed b]
ROWS = {
    27: ('Collection segment 256 steps (b1-h256)', [(f'{TRACK}/b1-h256-{s}/u288.episodes.jsonl', f'{TRACK}/b1-ctrl-{s}/u288.episodes.jsonl') for s in 'ab']),
    28: ('Entropy coefficient 0.003 (p1-ent)', [(f'{TRACK}/p1-ent-{s}/u288.episodes.jsonl', f'{TRACK}/b1-ctrl-{s}/u288.episodes.jsonl') for s in 'ab']),
    29: ('Entropy coefficient 0.003 on the 1-epoch recipe (c5-ent)',
         [(f'{CHECK}/win-check-1128/c5-ent-a-7200.jsonl', f'{CHECK}/win-check-1127/c5-ctrl-a-7200.jsonl'),
          (f'{CHECK}/win-check-1128/c5-ent-b-7200.jsonl', f'{CHECK}/win-check-1128/c5-ctrl-b-7200.jsonl')]),
    39: ('Separate critic (c5-crit)', [(f'{TRACK}/c5-crit-{s}/u1088.episodes.jsonl', f'{TRACK}/c5-ctrl-{s}/u1088.episodes.jsonl') for s in 'ab']),
    40: ('Privileged value head (c5-pv)',
         [(f'{CHECK}/win-check-1128/c5-pv-a-7200.jsonl', f'{CHECK}/win-check-1127/c5-ctrl-a-7200.jsonl'),
          (f'{CHECK}/win-check-1128/c5-pv-b-7200.jsonl', f'{CHECK}/win-check-1128/c5-ctrl-b-7200.jsonl')]),
    43: ('Three times the games on six weak decks (d1-hard)', [(f'{TRACK}/d1-hard-{s}/u1088.episodes.jsonl', f'{TRACK}/c5-ctrl-{s}/u1088.episodes.jsonl') for s in 'ab']),
    44: ('Cubic progress reward, first round (w1-cub)', [(f'{TRACK}/w1-cub-{s}/u1088.episodes.jsonl', f'{TRACK}/c5-ctrl-{s}/u1088.episodes.jsonl') for s in 'ab']),
    45: ('Linear progress reward, first round (w1-lin)', [(f'{TRACK}/w1-lin-{s}/u1088.episodes.jsonl', f'{TRACK}/c5-ctrl-{s}/u1088.episodes.jsonl') for s in 'ab']),
}


def load(path: str) -> list[dict]:
    with open(ROOT / path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def _diffs(arm: list[dict], control: list[dict], key) -> dict[str, float]:
    a = {r['index_key']: key(r) for r in arm}
    c = {r['index_key']: key(r) for r in control}
    if set(a) != set(c) or len(a) != len(arm) or len(c) != len(control):
        raise ValueError('arm and control were not scored on the same games')
    return {k: a[k] - c[k] for k in a}


def _interval(values: list[float]) -> dict:
    n = len(values)
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    hw = 1.96 * sd / math.sqrt(n)
    return {'mean': mean, 'half_width': hw, 'low': mean - hw, 'high': mean + hw}


def compare(seeds: list[tuple[list[dict], list[dict]]]) -> dict:
    out = {}
    for name, key in (('blinds', lambda r: float(r['furthest_cleared'])), ('win', lambda r: float(bool(r['won'])))):
        per_seed = [_diffs(arm, control, key) for arm, control in seeds]
        games = set(per_seed[0])
        if any(set(d) != games for d in per_seed):
            raise ValueError('the seeds were not scored on the same games')
        pairs = [d[g] for d in per_seed for g in sorted(games)]
        by_game = [sum(d[g] for d in per_seed) / len(per_seed) for g in sorted(games)]
        out[name] = {'pairs': _interval(pairs), 'by_game': _interval(by_game)}
        out['games'], out['pairs'] = len(games), len(pairs)
    return out


def main() -> None:
    rows = []
    for row, (what, files) in ROWS.items():
        result = compare([(load(a), load(c)) for a, c in files])
        rows.append({'row': row, 'what': what, 'files': [list(f) for f in files], **result})
        b, w = result['blinds'], result['win']
        print(f"row {row}: {result['games']} games x 2 seeds; blinds {b['pairs']['mean']:+.3f} "
              f"pairs [{b['pairs']['low']:+.3f}, {b['pairs']['high']:+.3f}] by game [{b['by_game']['low']:+.3f}, {b['by_game']['high']:+.3f}]; "
              f"win {100 * w['pairs']['mean']:+.2f} pts pairs [{100 * w['pairs']['low']:+.2f}, {100 * w['pairs']['high']:+.2f}] "
              f"by game [{100 * w['by_game']['low']:+.2f}, {100 * w['by_game']['high']:+.2f}]")
    note = ('Two-seed rows of Table 13 that pool both seeds on the same games. "pairs" treats the 2N game-seed '
            'pairs as independent, as the record did; "by_game" averages the two seeds per game first, so each '
            'game counts once. Normal 95% intervals; blinds = furthest blind position cleared; win in fractions.')
    (ROOT / 'paper/data/pooled_seeds.json').write_text(json.dumps({'note': note, 'rows': rows}, indent=1) + '\n',
                                                       encoding='utf-8')


if __name__ == '__main__':
    main()
