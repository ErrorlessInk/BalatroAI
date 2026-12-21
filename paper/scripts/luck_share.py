"""How much of the variance of an outcome belongs to the game, among models that played the same games.

    python paper/scripts/luck_share.py

For one stage, y[g, m] is the outcome of game g for model m (won or lost, or blinds cleared). The model means
are removed and the rest is split, as in a two-way analysis without replication, into a game component and a
residual: share = s2_game / (s2_game + s2_residual), with s2_game = (MS_game - MS_residual) / models. This is
the intraclass correlation of the games; with equal model variances it equals the mean correlation between two
models over the games. The 95% interval resamples games (percentile bootstrap, 2,000 draws).

Two stages: the eight sibling forks of the published figure (forked at u1024 and scored at u1088 on the same
2,400 games, about 3% won), and the four lines of the step-size control at u2984 (forked at u2375, the same
9,000 validation games, about 22% won). The models of each stage share one parent, so the share is that of
closely related models. Writes paper/data/luck_share.json. Nothing is played.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FORKS = 'runs/gold-forks4-track'
STAGES = [   # (what, [episode files without .episodes.jsonl])
    ('eight sibling forks from u1024, scored at u1088 (2,400 games)',
     [f'{FORKS}/{name}/u1088' for name in ('c5-ctrl-a', 'c5-ctrl-b', 'd1-hard-a', 'd1-hard-b',
                                            'w1-lin-a', 'w1-lin-b', 'w1-cub-a', 'w1-cub-b')]),
    ('the four step-size control lines from u2375, scored at u2984 (9,000 games)',
     [f'runs/gold/{folder}/u2984' for folder in ('deck-general-quarter-all-eval', 'deck-general-quarter-b-score',
                                                 'deck-general-oldstep-score', 'deck-general-oldstep-b-score')]),
]


def game_share(y: np.ndarray) -> float:
    """Game component over game plus residual, for y of shape (games, models)."""
    n, k = y.shape
    centred = y - y.mean(0)
    game_m = centred.mean(1)
    ms_game = k * ((game_m - game_m.mean()) ** 2).sum() / (n - 1)
    ms_res = ((centred - game_m[:, None]) ** 2).sum() / ((n - 1) * (k - 1))
    s2_game = (ms_game - ms_res) / k
    return float(s2_game / (s2_game + ms_res))


def bootstrap(y: np.ndarray, reps: int = 2000, seed: int = 20261221) -> tuple[float, float]:
    """Percentile 95% interval of game_share over games drawn with replacement."""
    rng = np.random.default_rng(seed)
    n = y.shape[0]
    draws = [game_share(y[rng.integers(0, n, n)]) for _ in range(reps)]
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def load(stems: list[str]) -> tuple[np.ndarray, np.ndarray, int]:
    rows = []
    for stem in stems:
        found = {}
        for line in open(ROOT / f'{stem}.episodes.jsonl', encoding='utf-8'):
            r = json.loads(line)
            found[r['index_key']] = (float(bool(r['won'])), float(r['furthest_cleared']))
        rows.append(found)
    common = sorted(set.intersection(*(set(found) for found in rows)))
    wins = np.array([[found[g][0] for found in rows] for g in common])
    blinds = np.array([[found[g][1] for found in rows] for g in common])
    return wins, blinds, len(common)


def main() -> None:
    table = {'note': __doc__.split('\n\n')[0], 'stages': []}
    for what, stems in STAGES:
        wins, blinds, games = load(stems)
        stage = {'what': what, 'runs': stems, 'models': len(stems), 'games': games, 'won': float(wins.mean())}
        for name, y in (('win', wins), ('blinds', blinds)):
            low, high = bootstrap(y)
            stage[name] = {'share': game_share(y), 'low': low, 'high': high}
        table['stages'].append(stage)
        print(f"{what}: {100 * stage['won']:.1f}% won; game share of the variance of winning "
              f"{100 * stage['win']['share']:.1f}% ({100 * stage['win']['low']:.1f} to {100 * stage['win']['high']:.1f}), "
              f"of blinds {100 * stage['blinds']['share']:.1f}% ({100 * stage['blinds']['low']:.1f} to "
              f"{100 * stage['blinds']['high']:.1f})")
    (ROOT / 'paper/data/luck_share.json').write_text(json.dumps(table, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
