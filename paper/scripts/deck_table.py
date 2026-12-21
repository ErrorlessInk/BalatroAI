"""The final model per deck: greedy play and the search plug-in, on the validation and the test split.

    python paper/scripts/deck_table.py [--save paper/data/deck_results.json] [--latex out.tex]

Reads only stored game rows (nothing is played): greedy validation games from the general line's
scoring file, plug-in validation games from the acceptance run, and both arms of the one test-split
run. Per deck and in total: games, wins, win rate, mean blinds cleared, and the paired difference
of the plug-in against greedy (wins gained and lost, standard error of the difference in wins).
The totals must equal runs/search/accept/summary.json and runs/search/test/summary.json; the
script checks that and stops if they differ.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DECKS = ['b_red', 'b_blue', 'b_yellow', 'b_green', 'b_black', 'b_magic', 'b_nebula', 'b_ghost', 'b_abandoned',
         'b_checkered', 'b_zodiac', 'b_painted', 'b_anaglyph', 'b_plasma', 'b_erratic']
SOURCES = {
    'validation': {'greedy': 'runs/gold/deck-general-quarter-all-eval/u3496.episodes.jsonl',
                   'plugin': 'runs/search/accept/full/b_*/search.*.jsonl',
                   'summary': 'runs/search/accept/summary.json'},
    'test': {'greedy': 'runs/search/test/b_*/greedy.*.jsonl',
             'plugin': 'runs/search/test/b_*/search.*.jsonl',
             'summary': 'runs/search/test/summary.json'},
}


def load(pattern: str, root: Path = ROOT) -> dict[str, dict]:
    rows = {}
    for f in sorted(glob.glob(str(root / pattern))):
        for line in open(f, encoding='utf-8'):
            if line.strip():
                r = json.loads(line)
                rows[r['index_key']] = r
    return rows


def compare(greedy: dict[str, dict], plugin: dict[str, dict], decks=DECKS) -> list[dict]:
    """One dict per deck and a last one for all decks; the two arms must hold the same games."""
    if set(greedy) != set(plugin):
        raise ValueError('greedy and plug-in rows are not the same games')
    out = []
    for deck in list(decks) + ['all']:
        ids = [i for i in greedy if deck == 'all' or greedy[i]['deck'] == deck]
        n = len(ids)
        if not n:
            raise ValueError(f'no games of {deck}')
        d = [int(plugin[i]['won']) - int(greedy[i]['won']) for i in ids]
        mean = sum(d) / n
        var = sum((x - mean) ** 2 for x in d) / (n - 1) if n > 1 else 0.
        out.append({'deck': deck, 'games': n,
                    'greedy_wins': sum(bool(greedy[i]['won']) for i in ids),
                    'plugin_wins': sum(bool(plugin[i]['won']) for i in ids),
                    'greedy_blinds': sum(greedy[i]['furthest_cleared'] for i in ids) / n,
                    'plugin_blinds': sum(plugin[i]['furthest_cleared'] for i in ids) / n,
                    'gained': sum(x > 0 for x in d), 'lost': sum(x < 0 for x in d),
                    'se_wins': math.sqrt(var / n) * n})
    return out


def check(table: list[dict], summary: dict) -> None:
    total = table[-1]
    s = summary['full_vs_greedy']
    want = {'greedy_wins': round(s['reference_win'] * s['pairs']), 'plugin_wins': round(s['other_win'] * s['pairs']),
            'gained': s['wins_gained'], 'lost': s['wins_lost'], 'games': s['pairs']}
    for k, v in want.items():
        if total[k] != v:
            raise ValueError(f'{k}: table {total[k]}, summary {v}')
    for row in table[:-1]:
        n, g, p = summary['by_deck'][row['deck']]
        if (row['games'], row['greedy_wins'], row['plugin_wins']) != (n, g, p):
            raise ValueError(f"{row['deck']}: table {row['games'], row['greedy_wins'], row['plugin_wins']}, summary {n, g, p}")


def latex(tables: dict[str, list[dict]]) -> str:
    lines = [r'\begin{tabular}{lrrrrrr}', r'\toprule',
             r' & \multicolumn{3}{c}{Validation} & \multicolumn{3}{c}{Test} \\',
             r'Deck & Greedy & Plug-in & $\Delta$ wins & Greedy & Plug-in & $\Delta$ wins \\', r'\midrule']
    for i, row in enumerate(tables['validation']):
        t = tables['test'][i]
        name = 'All decks' if row['deck'] == 'all' else row['deck'][2:].capitalize()
        if row['deck'] == 'all':
            lines.append(r'\midrule')
        cells = []
        for r in (row, t):
            cells += [f"{100 * r['greedy_wins'] / r['games']:.1f}", f"{100 * r['plugin_wins'] / r['games']:.1f}",
                      f"{r['plugin_wins'] - r['greedy_wins']:+d}"]
        lines.append(f"{name} & " + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines) + '\n'


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--save', default='paper/data/deck_results.json')
    p.add_argument('--latex')
    a = p.parse_args(argv)
    tables = {}
    for split, src in SOURCES.items():
        table = compare(load(src['greedy']), load(src['plugin']))
        check(table, json.loads((ROOT / src['summary']).read_text(encoding='utf-8')))
        tables[split] = table
    (ROOT / a.save).write_text(json.dumps({'note': __doc__.split('\n')[0], 'sources': SOURCES, **tables}, indent=1),
                               encoding='utf-8')
    if a.latex:
        Path(a.latex).write_text(latex(tables), encoding='utf-8')
    for split, table in tables.items():
        print(split)
        for r in table:
            print(f"  {r['deck']:12s} {r['games']:5d}  greedy {100 * r['greedy_wins'] / r['games']:5.1f}%  "
                  f"plug-in {100 * r['plugin_wins'] / r['games']:5.1f}%  {r['plugin_wins'] - r['greedy_wins']:+4d} wins "
                  f"(+{r['gained']}/-{r['lost']}, SE {r['se_wins']:.1f})  blinds {r['greedy_blinds']:.2f} -> {r['plugin_blinds']:.2f}")


if __name__ == '__main__':
    main()
