"""The from-zero Yellow specialist: the line whose step was cut early (A, then A') against the line that kept the
big step until it went flat (B), on the same 3,000 Yellow games.

    python paper/scripts/yellow_curves.py

A and B share their first 2,304 updates (fresh network, no teacher, Yellow deck only, learning rate 7.5e-5).
A: cut to 1.76e-5 at u2304; its second stage carried on to u2880 is A' (folder ...-stage2). A's short third stage at
4.4e-6 (u2560-u2649, paused) is left out. B: 7.5e-5 on from u2304 to u3648, then its own cut to 1.76e-5 (stopped
at u3786 without a verdict). Takeover record 12-05 13:52, 12-06 10:37-10:50, 12-07 00:28 and 00:36.
The group comparison is the record's (12-07 00:28): B flat (u3392-u3584) against A' flat (u2720-u2816).
Writes paper/data/yellow_curves.json and paper/figures/yellow_curves.pdf (and .png). Nothing is played.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from general_curve import compare, group, load  # noqa: E402  (same pairing as the general line)

SHORT = 'runs/gold/deck-b_yellow-scratch-eval'
STAGE2 = 'runs/gold/deck-b_yellow-scratch-stage2-eval'
LONG = 'runs/gold/deck-b_yellow-scratch-long-eval'
A_CUT, B_CUT = 2304, 3648
GROUPS = {'A before the cut (u2112-u2304)': (SHORT, [2112, 2176, 2240, 2304]),
          'A after the cut (u2464-u2560)': (SHORT, [2464, 2496, 2528, 2560]),
          "A' flat (u2720-u2816)": (STAGE2, [2720, 2752, 2784, 2816]),
          'B flat (u3392-u3584)': (LONG, [3392, 3456, 3520, 3584])}
COMPARISONS = [('A before the cut (u2112-u2304)', 'A after the cut (u2464-u2560)'),
               ('A after the cut (u2464-u2560)', "A' flat (u2720-u2816)"),
               ('A before the cut (u2112-u2304)', 'B flat (u3392-u3584)'),
               ("A' flat (u2720-u2816)", 'B flat (u3392-u3584)')]
BLUE, ORANGE, INK, INK2, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e6e6e6'


def series() -> dict[str, list[tuple[int, str]]]:
    def pts(folder, lo, hi):
        out = []
        for f in (ROOT / folder).glob('u*.episodes.jsonl'):
            u = int(f.name[1:].split('.')[0])
            if lo <= u <= hi:
                out.append((u, folder))
        return sorted(out)
    shared = pts(SHORT, 0, A_CUT)
    return {'shared (7.5e-5)': shared,
            'A: cut to 1.76e-5 at u2304, then A\'': pts(SHORT, A_CUT + 1, 2560) + pts(STAGE2, 2561, 10_000),
            'B: 7.5e-5 until flat, cut at u3648': pts(LONG, A_CUT + 1, 10_000)}


def figure(table: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                         'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(6.6, 2.8), constrained_layout=True)
    style = {'shared (7.5e-5)': (INK2, 'o'), "A: cut to 1.76e-5 at u2304, then A'": (BLUE, 'o'),
             'B: 7.5e-5 until flat, cut at u3648': (ORANGE, 's')}
    last_shared = table['series']['shared (7.5e-5)'][-1]
    for name, pts in table['series'].items():
        colour, marker = style[name]
        xs = [p['update'] for p in pts]
        ys = [100 * p['win'] for p in pts]
        if name != 'shared (7.5e-5)':
            xs, ys = [last_shared['update']] + xs, [100 * last_shared['win']] + ys
        ax.plot(xs, ys, color=colour, lw=2, marker=marker, ms=4, mec='white', mew=1, label=name, zorder=3)
    for x, text in ((A_CUT, 'A: cut'), (B_CUT, 'B: cut')):
        ax.axvline(x, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
        ax.text(x + 20, 4, text, color=INK2, fontsize=7)
    ax.set(xlabel='update', ylabel='Yellow games won (%)', ylim=(0, 32))
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc='upper left', labelcolor=INK)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix('.pdf'))
    fig.savefig(out.with_suffix('.png'), dpi=200)


def main() -> None:
    table = {'note': __doc__.split('\n')[0], 'cuts': {'A': A_CUT, 'B': B_CUT}, 'series': {}, 'groups': {}, 'comparisons': []}
    games = set()
    for name, pts in series().items():
        rows = []
        for u, folder in pts:
            r = load(ROOT / folder / f'u{u}.episodes.jsonl')
            games.add(len(r))
            rows.append({'update': u, 'games': len(r), 'win': sum(v[0] for v in r.values()) / len(r),
                         'blinds': sum(v[1] for v in r.values()) / len(r), 'folder': folder})
        table['series'][name] = rows
    groups = {}
    for name, (folder, ups) in GROUPS.items():
        groups[name] = group([load(ROOT / folder / f'u{u}.episodes.jsonl') for u in ups])
        g = groups[name]
        table['groups'][name] = {'folder': folder, 'updates': ups, 'win': sum(v[0] for v in g.values()) / len(g),
                                 'blinds': sum(v[1] for v in g.values()) / len(g)}
    for a, b in COMPARISONS:
        table['comparisons'].append({'first': a, 'second': b, **compare(groups[a], groups[b])})
    table['games_per_point'] = sorted(games)
    (ROOT / 'paper/data/yellow_curves.json').write_text(json.dumps(table, indent=1), encoding='utf-8')
    figure(table, ROOT / 'paper/figures/yellow_curves')
    print('games per point:', sorted(games))
    for name, g in table['groups'].items():
        print(f"{name}: {100 * g['win']:.2f}%  {g['blinds']:.2f} blinds")
    for c in table['comparisons']:
        print(f"{c['second']} minus {c['first']}: win {100 * c['win']:+.2f} +- {100 * c['win_half_width_95']:.2f}, "
              f"blinds {c['blinds']:+.2f} +- {c['blinds_half_width_95']:.2f} ({c['games']} games)")


if __name__ == '__main__':
    main()
