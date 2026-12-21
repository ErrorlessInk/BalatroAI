"""Balatro at gold stake in numbers, for the final model u3496: how often it wins, how far the same model's score
moves between two sets of 9,000 games, how much the decks differ, where games end, how long they are, and the
win rate the trainer saw while it trained.

    python paper/scripts/setting_table.py

Reads stored greedy rows (validation: the general line's scoring file; test: greedy arm of the one test run) and the
training run's metrics (cumulative counts per update). Writes paper/data/setting.json. Nothing is played.
"""
from __future__ import annotations

import glob
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VALIDATION = 'runs/gold/deck-general-quarter-all-eval/u3496.episodes.jsonl'
TEST = 'runs/search/test/b_*/greedy.*.jsonl'
METRICS = 'runs/gold/deck-general-quarter/metrics.jsonl'
WINDOW = (3399, 3527)        # the last 128 updates before the stop (u3527): sampled play while training


def load(pattern: str) -> list[dict]:
    rows = []
    for f in sorted(glob.glob(str(ROOT / pattern))):
        rows += [json.loads(l) for l in open(f, encoding='utf-8') if l.strip()]
    return rows


def rate(rows: list[dict]) -> dict:
    n = len(rows)
    w = sum(bool(r['won']) for r in rows) / n
    b = [r['furthest_cleared'] for r in rows]
    mb = sum(b) / n
    sb = math.sqrt(sum((x - mb) ** 2 for x in b) / (n - 1))
    return {'games': n, 'win': w, 'win_half_width': 1.96 * math.sqrt(w * (1 - w) / n),
            'blinds': mb, 'blinds_half_width': 1.96 * sb / math.sqrt(n)}


def ends(rows: list[dict]) -> dict:
    """Share of games that ended in each ante (lost there) and share won."""
    n = len(rows)
    out = {str(a): sum((not r['won']) and r['ante'] == a for r in rows) / n for a in range(1, 9)}
    out['won'] = sum(bool(r['won']) for r in rows) / n
    return out


def window(path: Path, lo: int, hi: int) -> dict:
    at = {}
    for line in open(path, encoding='utf-8'):
        r = json.loads(line)
        if r.get('update') in (lo, hi):
            at[r['update']] = r['train']
    a, b = at[lo], at[hi]
    eps, wins = b['episodes'] - a['episodes'], b['wins'] - a['wins']
    by_deck = {d: (b['by_deck'][d]['wins'] - a['by_deck'][d]['wins']) / (b['by_deck'][d]['episodes'] - a['by_deck'][d]['episodes'])
               for d in sorted(b['by_deck'])}
    return {'updates': [lo, hi], 'episodes': eps, 'win': wins / eps, 'by_deck': by_deck}


def main() -> None:
    val, test = load(VALIDATION), load(TEST)
    v, t = rate(val), rate(test)
    by_deck = {}
    for r in val:
        by_deck.setdefault(r['deck'], []).append(r)
    decks = {d: rate(rs)['win'] for d, rs in sorted(by_deck.items())}
    se = math.sqrt((v['win_half_width'] / 1.96) ** 2 + (t['win_half_width'] / 1.96) ** 2)
    steps = [r['steps'] for r in val]
    table = {'note': __doc__.split('\n')[0], 'sources': {'validation': VALIDATION, 'test': TEST, 'metrics': METRICS},
             'validation': v, 'test': t,
             'test_minus_validation': {'win': t['win'] - v['win'], 'standard_error': se,
                                       'note': 'different games, so unpaired'},
             'by_deck_validation': decks,
             'ends_validation': ends(val),
             'decisions_per_game_validation': {'mean': sum(steps) / len(steps), 'max': max(steps),
                                               'won_mean': sum(r['steps'] for r in val if r['won']) / max(1, sum(bool(r['won']) for r in val))},
             'training_sampled': window(ROOT / METRICS, *WINDOW)}
    (ROOT / 'paper/data/setting.json').write_text(json.dumps(table, indent=1), encoding='utf-8')
    print(f"validation {100 * v['win']:.2f}% +- {100 * v['win_half_width']:.2f}, blinds {v['blinds']:.2f} +- {v['blinds_half_width']:.2f}")
    print(f"test       {100 * t['win']:.2f}% +- {100 * t['win_half_width']:.2f}, blinds {t['blinds']:.2f} +- {t['blinds_half_width']:.2f}")
    print(f"test - validation {100 * (t['win'] - v['win']):+.2f} points (SE {100 * se:.2f})")
    lo, hi = min(decks, key=decks.get), max(decks, key=decks.get)
    print(f"decks: {lo} {100 * decks[lo]:.1f}% .. {hi} {100 * decks[hi]:.1f}%")
    print('ended in ante:', {k: round(100 * x, 1) for k, x in table['ends_validation'].items()})
    d = table['decisions_per_game_validation']
    print(f"decisions per game: mean {d['mean']:.1f}, max {d['max']}, won games {d['won_mean']:.1f}")
    s = table['training_sampled']
    print(f"sampled win rate while training u{s['updates'][0]}-u{s['updates'][1]}: {100 * s['win']:.2f}% over {s['episodes']} games")


if __name__ == '__main__':
    main()
