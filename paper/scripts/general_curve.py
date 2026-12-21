"""The general model's scored points from u1771 to the final model u3496, and the step-size comparison.

    python paper/scripts/general_curve.py

Every point is the 6x256 general model played greedily on the same 9,000 validation games (15 decks,
games 60000-60599, gold stake). Up to u2352 the line trained at its own learning rate; from the save
u2375 the rate was pinned at a quarter, 4.4e-6 (takeover record 12-05 and 12-07). Groups of points are
compared the way scripts/paired_points.py does it: per game, wins and blinds are averaged over a group's
points, and the second group minus the first is averaged over the games, with a 95% interval from the
game-to-game spread.
Writes paper/data/general_curve.json and paper/figures/general_curve.pdf (and .png). Nothing is played.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FULL = 'runs/gold/deck-mainpts-eval'
QUARTER = 'runs/gold/deck-general-quarter-all-eval'
CUT_AT = 2375                                                     # the save the quarter step started from
GROUPS = {                                                        # the comparisons of the record, then the ends
    'full step, plateau': [2032, 2160, 2288, 2352],
    'quarter step, first four': [2408, 2440, 2472, 2504],
    'quarter step, last four': [3400, 3432, 3464, 3496],
}
COMPARISONS = [('full step, plateau', 'quarter step, first four'),
               ('quarter step, first four', 'quarter step, last four'),
               ('full step, plateau', 'quarter step, last four')]
BLUE, INK, INK2, GRID = '#257de0', '#191919', '#666666', '#e6e6e6'


def points() -> dict[int, Path]:
    out = {}
    for folder in (FULL, QUARTER):
        for f in sorted((ROOT / folder).glob('u*.episodes.jsonl')):
            out[int(f.name[1:].split('.')[0])] = f
    return dict(sorted(out.items()))


def load(path: Path) -> dict[str, tuple[float, float]]:
    out = {}
    for line in open(path, encoding='utf-8'):
        r = json.loads(line)
        out[r['index_key']] = (float(bool(r['won'])), float(r['furthest_cleared']))
    return out


def group(played: list[dict]) -> dict[str, tuple[float, float]]:
    keys = set(played[0]).intersection(*played[1:])
    return {k: tuple(sum(d[k][i] for d in played) / len(played) for i in (0, 1)) for k in keys}


def compare(first: dict, second: dict) -> dict:
    keys = sorted(set(first) & set(second))
    n = len(keys)
    out = {'games': n}
    for i, name in ((0, 'win'), (1, 'blinds')):
        d = [second[k][i] - first[k][i] for k in keys]
        m = sum(d) / n
        sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1))
        out[name] = m
        out[name + '_half_width_95'] = 1.96 * sd / math.sqrt(n)
    return out


def figure(table: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                         'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(6.6, 2.6), constrained_layout=True)
    xs = [p['update'] for p in table['points']]
    ys = [100 * p['win'] for p in table['points']]
    half = [100 * 1.96 * math.sqrt(p['win'] * (1 - p['win']) / p['games']) for p in table['points']]
    ax.axvline(CUT_AT, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax.text(CUT_AT + 15, 23.4, 'learning rate cut to a quarter (4.4e-6)', color=INK2, fontsize=7, va='top')
    ax.errorbar(xs, ys, yerr=half, color=BLUE, lw=2, marker='o', ms=4.5, mec='white', mew=1, elinewidth=1,
                capsize=0, zorder=3)
    for name, ups in GROUPS.items():
        g = table['groups'][name]
        ax.plot([min(ups) - 12, max(ups) + 12], [100 * g['win']] * 2, color=INK, lw=1.2, zorder=4)
    ax.set(xlabel='update', ylabel='games won (%)', ylim=(17, 24))
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix('.pdf'))
    fig.savefig(out.with_suffix('.png'), dpi=200)


def main() -> None:
    files = points()
    rows = {u: load(f) for u, f in files.items()}
    games = {len(r) for r in rows.values()}
    if games != {9000} or len({frozenset(r) for r in rows.values()}) != 1:
        raise ValueError('every point must hold the same 9,000 games')
    table = {'note': __doc__.split('\n')[0], 'cut_at': CUT_AT, 'sources': [FULL, QUARTER],
             'points': [{'update': u, 'games': len(r), 'win': sum(v[0] for v in r.values()) / len(r),
                         'blinds': sum(v[1] for v in r.values()) / len(r), 'file': str(files[u].relative_to(ROOT))}
                        for u, r in rows.items()],
             'groups': {}, 'comparisons': []}
    groups = {name: group([rows[u] for u in ups]) for name, ups in GROUPS.items()}
    for name, g in groups.items():
        table['groups'][name] = {'updates': GROUPS[name], 'win': sum(v[0] for v in g.values()) / len(g),
                                 'blinds': sum(v[1] for v in g.values()) / len(g)}
    for a, b in COMPARISONS:
        c = compare(groups[a], groups[b])
        decks_up = 0
        for deck in sorted({k.split('/')[0] for k in groups[a]}):
            ks = [k for k in groups[a] if k.startswith(deck + '/')]
            decks_up += sum(groups[b][k][0] for k in ks) > sum(groups[a][k][0] for k in ks)
        table['comparisons'].append({'first': a, 'second': b, 'decks_up': decks_up, **c})
    (ROOT / 'paper/data/general_curve.json').write_text(json.dumps(table, indent=1), encoding='utf-8')
    figure(table, ROOT / 'paper/figures/general_curve')
    for p in table['points']:
        print(f"  u{p['update']}: {100 * p['win']:.2f}%  {p['blinds']:.2f} blinds")
    for name, g in table['groups'].items():
        print(f"{name} {g['updates']}: {100 * g['win']:.2f}%  {g['blinds']:.2f} blinds")
    for c in table['comparisons']:
        print(f"{c['second']} minus {c['first']}: win {100 * c['win']:+.2f} +- {100 * c['win_half_width_95']:.2f} points, "
              f"blinds {c['blinds']:+.2f} +- {c['blinds_half_width_95']:.2f}, {c['decks_up']} of 15 decks up")


if __name__ == '__main__':
    main()
