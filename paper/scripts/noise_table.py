"""How large the noise is at each level, from stored game rows: the luck of the games, the jitter of a training
line from one save to the next, the same recipe on another machine, the same recipe with another seed, and the
spread a run gets from training with the recipe fixed (within-recipe pairs of forks from one save).

    python paper/scripts/noise_table.py

Every comparison is paired on the same games (index_key). Blinds are the mean furthest cleared stage; wins are
in percentage points. "Half-width" is the 95% half-width from the game-to-game spread. Fork rows use the fork
protocol (four-snapshot average, 2,400 games, 160 per deck); the general line uses 9,000 games (600 per deck).
Writes paper/data/noise.json. Nothing is played.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FORKS = 'runs/gold-forks4-track'
REMOTE = 'runs/remote-forks-track'
GENERAL = 'runs/gold/deck-general-quarter-all-eval'
FULL = 'runs/gold/deck-mainpts-eval'
PAIRS = [   # (level, what, first rows, second rows)
    ('same recipe and seed, other machine', 'c2 control (laptop) vs r1 control (remote machine), seed 88101, from u640',
     f'{FORKS}/c2-ctrl-a/u704', f'{REMOTE}/r1-ctrl-a/u704'),
    ('same recipe, other seed', 'b1 controls, seed 88101 vs 88102, 64 updates from u224', f'{FORKS}/b1-ctrl-a/u288', f'{FORKS}/b1-ctrl-b/u288'),
    ('same recipe, other seed', 'c2 controls, seed 88101 vs 88102, 64 updates from u640', f'{FORKS}/c2-ctrl-a/u704', f'{FORKS}/c2-ctrl-b/u704'),
    ('same recipe, other seed', 'c5 controls, seed 88101 vs 88102, to u1088', f'{FORKS}/c5-ctrl-a/u1088', f'{FORKS}/c5-ctrl-b/u1088'),
    ('same recipe, other seed', 'lr1 controls, seed 88101 vs 88102, 64 updates from u3840', f'{FORKS}/lr1-ctrl-a/u3904', f'{FORKS}/lr1-ctrl-b/u3904'),
    ('same recipe, other seed', 'p5 controls, seed 88101 vs 88102, to u5520', f'{FORKS}/p5-ctrl-a/u5520', f'{FORKS}/p5-ctrl-b/u5520'),
    ('same recipe, other seed', 'main line u640-u704 (seed 88008) vs c2 control (seed 88101), from u640',
     'runs/gold-main-avg2400-track/u704', f'{FORKS}/c2-ctrl-a/u704'),
]
TRAINING = [   # (what, groups of runs with one recipe each): forks of one save, scored on the same 2,400 games
    ('six same-recipe pairs forked from the save of update 3,840, scored at u3904',
     [['lr1-ctrl-a', 'lr1-ctrl-b'], ['lr1-lr50-a', 'lr1-lr50-b'], ['lr1-lr25-a', 'lr1-lr25-b'],
      ['w2-cub-a', 'w2-cub-b'], ['dp1-a', 'dp1-b'], ['rp1-a', 'rp1-b']]),
    ('the three pairs of the step-size round (lr1) alone',
     [['lr1-ctrl-a', 'lr1-ctrl-b'], ['lr1-lr50-a', 'lr1-lr50-b'], ['lr1-lr25-a', 'lr1-lr25-b']]),
]
JITTER = [   # (what, folder, updates): the spread of one line's points on the same 9,000 games
    ('quarter step, flat stretch, 32 updates apart', 'runs/gold/deck-general-quarter-all-eval', list(range(3176, 3497, 32))),
    ('quarter step, flat stretch, 128 updates apart', 'runs/gold/deck-general-quarter-all-eval', [3112, 3240, 3368, 3496]),
    ('full step, plateau, about 128 updates apart', 'runs/gold/deck-mainpts-eval', [2032, 2160, 2288, 2352]),
]


def load(stem: str) -> dict[str, tuple[float, float]]:
    out = {}
    for line in open(ROOT / f'{stem}.episodes.jsonl', encoding='utf-8'):
        r = json.loads(line)
        out[r['index_key']] = (float(bool(r['won'])), float(r['furthest_cleared']))
    return out


def one(rows: dict) -> dict:
    """Mean and 95% half-width of one scoring point's win rate and blinds (the luck of its games)."""
    n = len(rows)
    out = {'games': n}
    for i, name in ((0, 'win'), (1, 'blinds')):
        xs = [v[i] for v in rows.values()]
        m = sum(xs) / n
        sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
        out[name], out[name + '_half_width'] = m, 1.96 * sd / math.sqrt(n)
    return out


def paired(first: dict, second: dict) -> dict:
    keys = sorted(set(first) & set(second))
    n = len(keys)
    out = {'games': n}
    for i, name in ((0, 'win'), (1, 'blinds')):
        d = [second[k][i] - first[k][i] for k in keys]
        m = sum(d) / n
        sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1))
        out[name], out[name + '_half_width'] = m, 1.96 * sd / math.sqrt(n)
    return out


def spread(points: list[dict]) -> dict:
    """Standard deviation over a line's points, and the mean absolute paired change between neighbouring points."""
    wins = [sum(v[0] for v in p.values()) / len(p) for p in points]
    blinds = [sum(v[1] for v in p.values()) / len(p) for p in points]
    sd = lambda xs: math.sqrt(sum((x - sum(xs) / len(xs)) ** 2 for x in xs) / (len(xs) - 1))
    steps = [paired(a, b) for a, b in zip(points, points[1:])]
    return {'points': len(points), 'win_sd': sd(wins), 'blinds_sd': sd(blinds),
            'neighbour_win_abs': sum(abs(s['win']) for s in steps) / len(steps),
            'neighbour_blinds_abs': sum(abs(s['blinds']) for s in steps) / len(steps),
            'neighbour_win_half_width': sum(s['win_half_width'] for s in steps) / len(steps),
            'neighbour_blinds_half_width': sum(s['blinds_half_width'] for s in steps) / len(steps)}


def training_spread(groups: list[list[dict]]) -> dict:
    """Split the spread of a run's mean into the part from training (recipe fixed) and the part from the
    scoring games, pooled over groups of runs with one recipe each: a games x runs analysis within each
    group, as balatro_ai/experiments/fork_verdict.py does. Only games that every run played are used.
    The detectable change is 2.8 standard errors of a difference of means with two seeds on each side
    (a two-sided test at the 5% level that finds it with probability 0.8)."""
    common = sorted(set.intersection(*(set(run) for group in groups for run in group)))
    n = len(common)
    out = {'games': n}
    for i, name in ((0, 'win'), (1, 'blinds')):
        ss_res = df_res = ss_run = df_run = 0.
        for group in groups:
            y = [[run[k][i] for run in group] for k in common]
            r = len(group)
            run_m = [sum(row[j] for row in y) / n for j in range(r)]
            game_m = [sum(row) / r for row in y]
            grand = sum(run_m) / r
            ss_res += sum((y[g][j] - game_m[g] - run_m[j] + grand) ** 2 for g in range(n) for j in range(r))
            df_res += (n - 1) * (r - 1)
            ss_run += sum((m - grand) ** 2 for m in run_m)
            df_run += r - 1
        scoring = ss_res / df_res / n
        t, s = math.sqrt(max(ss_run / df_run - scoring, 0.)), math.sqrt(scoring)
        out[name] = {'training_sd': t, 'scoring_sd': s, 'df': int(df_run),
                     'detectable': 2.8 * math.sqrt(t * t + s * s), 'detectable_training_only': 2.8 * t}
    return out


def main() -> None:
    table = {'note': __doc__.split('\n')[0], 'luck': [], 'jitter': [], 'pairs': [], 'training': []}
    for what, stem in (('one point of the general line, 9,000 games (u3496)', f'{GENERAL}/u3496'),
                       ('one fork point, 2,400 games (c2 control, u704)', f'{FORKS}/c2-ctrl-a/u704')):
        table['luck'].append({'what': what, 'rows': stem, **one(load(stem))})
    for what, folder, ups in JITTER:
        table['jitter'].append({'what': what, 'folder': folder, 'updates': ups, **spread([load(f'{folder}/u{u}') for u in ups])})
    for level, what, a, b in PAIRS:
        table['pairs'].append({'level': level, 'what': what, 'first': a, 'second': b, **paired(load(a), load(b))})
    for what, groups in TRAINING:
        table['training'].append({'what': what, 'groups': groups,
                                  **training_spread([[load(f'{FORKS}/{name}/u3904') for name in g] for g in groups])})
    (ROOT / 'paper/data/noise.json').write_text(json.dumps(table, indent=1), encoding='utf-8')
    for r in table['luck']:
        print(f"luck  {r['what']}: win {100 * r['win']:.2f} +- {100 * r['win_half_width']:.2f} points, "
              f"blinds {r['blinds']:.2f} +- {r['blinds_half_width']:.2f}")
    for j in table['jitter']:
        print(f"jitter {j['what']}: SD over points win {100 * j['win_sd']:.2f} points, blinds {j['blinds_sd']:.3f}; "
              f"neighbours |change| win {100 * j['neighbour_win_abs']:.2f} (+- {100 * j['neighbour_win_half_width']:.2f}), "
              f"blinds {j['neighbour_blinds_abs']:.3f} (+- {j['neighbour_blinds_half_width']:.3f})")
    for r in table['pairs']:
        print(f"{r['level']}: {r['what']}: win {100 * r['win']:+.2f} +- {100 * r['win_half_width']:.2f}, "
              f"blinds {r['blinds']:+.3f} +- {r['blinds_half_width']:.3f} ({r['games']} games)")
    for e in table['training']:
        w, b = e['win'], e['blinds']
        print(f"training spread, {e['what']} ({w['df']} df, {e['games']} games): "
              f"win training {100 * w['training_sd']:.2f} scoring {100 * w['scoring_sd']:.2f} points, detectable "
              f"{100 * w['detectable']:.2f} ({100 * w['detectable_training_only']:.2f} without scoring luck); "
              f"blinds training {b['training_sd']:.3f} scoring {b['scoring_sd']:.3f}, detectable {b['detectable']:.3f} "
              f"({b['detectable_training_only']:.3f})")


if __name__ == '__main__':
    main()
