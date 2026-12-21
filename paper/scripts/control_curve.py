"""The step-size control point by point: two runs at the old step and two at the small step, all from the save u2375.

    python paper/scripts/control_curve.py

Every run continues the save of update 2,375 with the same batch (8,192 games x 128 steps): the small
step is the quarter step 4.4e-6, the old step 1.9487e-5 (takeover record 12-11 03:36 and 03:41,
12-13 14:12). The first run of each step has seed 20261201, the second 20261213. Every point is the
network played greedily on the same 9,000 validation games. Groups and paired differences are computed
as in general_curve.py (per game, averaged over a group's points; second minus first, 95% interval from
the game-to-game spread). The mean of two runs is the points of both in one group. The verdict points
and the rules were fixed in advance (record 12-13 03:15, 12-13 14:19, 12-14 02:12). The interval of
run_spread treats the four runs as four observations, two per step (record 12-14 02:12).
Writes paper/data/control_curve.json and paper/figures/control_curve.pdf (and .png). Nothing is played.
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location('general_curve', Path(__file__).resolve().parent / 'general_curve.py')
gc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gc)

ORANGE = '#f47230'
SMALL, OLD = 'small step (4.4e-6)', 'old step (1.95e-5)'
# name: (step, folder, colour, line style, restarts from its own save)
RUNS = {
    'small step, run 1': (SMALL, gc.QUARTER, gc.BLUE, '-', [2504, 2508]),
    'small step, run 2': (SMALL, 'runs/gold/deck-general-quarter-b-score', gc.BLUE, (0, (4, 2)), []),
    'old step, run 1': (OLD, 'runs/gold/deck-general-oldstep-score', ORANGE, '-', [2411, 2922]),
    'old step, run 2': (OLD, 'runs/gold/deck-general-oldstep-b-score', ORANGE, (0, (4, 2)), []),
}
FIRST, LAST = 2408, 2984
PLATEAU = gc.GROUPS['full step, plateau']
GROUPS = {'first four': [2408, 2440, 2472, 2504], 'verdict': [2792, 2856, 2920, 2984]}
T_975_2 = 4.303                                                   # Student t, 97.5% quantile, 2 degrees of freedom
T_975_1 = 12.706                                                  # Student t, 97.5% quantile, 1 degree of freedom
SEEDS = [20261201, 20261213]                                      # run 1 and run 2 of each step


def points(folder: Path, first: int, last: int) -> dict[int, Path]:
    out = {}
    for f in folder.glob('u*.episodes.jsonl'):
        u = int(f.name[1:].split('.')[0])
        if first <= u <= last:
            out[u] = f
    return dict(sorted(out.items()))


def differences(olds: list[dict[int, dict]], smalls: list[dict[int, dict]]) -> list[dict]:
    """Mean of the small-step runs minus mean of the old-step runs, at every update all runs scored."""
    common = set.intersection(*(set(r) for r in olds + smalls))
    return [{'update': u, **gc.compare(gc.group([r[u] for r in olds]), gc.group([r[u] for r in smalls]))}
            for u in sorted(common)]


def run_spread(d: float, small_gap: float, old_gap: float) -> dict:
    """Interval of d when the four runs are four observations: run-to-run variance from the two
    same-step gaps (one degree of freedom each), and d's variance is s^2/2 + s^2/2 = s^2."""
    s = math.sqrt((small_gap ** 2 + old_gap ** 2) / 4)
    return {'s': s, 'half_width_95': T_975_2 * s, 'low': d - T_975_2 * s, 'high': d + T_975_2 * s}


def seed_paired(d1: float, d2: float) -> dict:
    """Post-hoc check, not part of the written rules: the runs of the two steps share their training seed
    (run 1: 20261201, run 2: 20261213), so pair them by seed and treat the two same-seed differences as
    two observations, one degree of freedom."""
    mean = (d1 + d2) / 2
    se = abs(d1 - d2) / 2                                      # sd of two values (|d1-d2|/sqrt 2) / sqrt 2
    return {'mean': mean, 'se': se, 'half_width_95': T_975_1 * se, 'low': mean - T_975_1 * se,
            'high': mean + T_975_1 * se}


def with_training_spread(d: float, luck_half_width: float, training_sd: float) -> dict:
    """Interval of d with the spread a run gets from training taken from other runs (noise.json): two runs
    a side give (1/2 + 1/2) training_sd^2, and the paired luck of the scoring games is added."""
    se = math.sqrt(training_sd ** 2 + (luck_half_width / 1.96) ** 2)
    return {'training_sd': training_sd, 'se': se, 'half_width_95': 1.96 * se, 'low': d - 1.96 * se, 'high': d + 1.96 * se}


def summary(rows: dict) -> dict:
    return {'games': len(rows), 'win': sum(v[0] for v in rows.values()) / len(rows),
            'blinds': sum(v[1] for v in rows.values()) / len(rows)}


def figure(table: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42, 'axes.edgecolor': gc.INK2, 'axes.labelcolor': gc.INK, 'xtick.color': gc.INK2,
                         'ytick.color': gc.INK2, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, (top, low) = plt.subplots(2, 1, figsize=(6.6, 4.1), sharex=True, constrained_layout=True,
                                   gridspec_kw={'height_ratios': [3, 2]})
    lo, hi = min(GROUPS['verdict']) - 16, max(GROUPS['verdict']) + 16
    for ax in (top, low):
        ax.axvspan(lo, hi, color=gc.GRID, alpha=0.6, lw=0, zorder=0)
        ax.grid(color=gc.GRID, lw=0.6)
        ax.set_axisbelow(True)
    plateau = 100 * table['plateau']['win']
    top.axhline(plateau, color=gc.INK2, lw=1, ls=(0, (3, 3)), zorder=1)
    top.text(2610, plateau - 0.12, 'plateau, u2032-u2352', color=gc.INK2, fontsize=7, va='top')
    top.text((lo + hi) / 2, 23.35, 'verdict points', color=gc.INK2, fontsize=7, ha='center', va='top')
    common = {x['update'] for x in table['differences']}             # the twelve points every run has
    for name, (_, _, colour, style, _) in RUNS.items():
        pts = [p for p in table['runs'][name] if p['update'] in common]
        filled = style == '-'
        top.plot([p['update'] for p in pts], [100 * p['win'] for p in pts], color=colour, lw=1.6, ls=style,
                 marker='o' if colour == gc.BLUE else 's', ms=4, mfc=colour if filled else 'white',
                 mec='white' if filled else colour, mew=1, zorder=3, label=name)
    top.legend(loc='lower right', ncol=2, fontsize=7, frameon=False, handlelength=3, columnspacing=1.5)
    top.set(ylabel='games won (%)', ylim=(18.9, 23.4), xlim=(FIRST - 24, LAST + 70))
    d = table['differences']
    low.axhline(0, color=gc.INK2, lw=0.8, zorder=1)
    low.errorbar([x['update'] for x in d], [100 * x['win'] for x in d], yerr=[100 * x['win_half_width_95'] for x in d],
                 color=gc.INK, lw=0, elinewidth=1, marker='o', ms=3.5, mec='white', mew=0.8, capsize=0, zorder=3)
    for name, ups in GROUPS.items():
        g = table['groups'][f'small minus old, {name}']
        low.plot([min(ups) - 12, max(ups) + 12], [100 * g['win']] * 2, color=gc.BLUE, lw=1.6, zorder=4)
        low.text(max(ups) + 18, 100 * g['win'] - 0.04, f"{100 * g['win']:+.2f}", color=gc.INK, fontsize=7, va='top')
    low.set(xlabel='update', ylabel='small minus old,\nmean of two runs\n(points)')
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix('.pdf'))
    fig.savefig(out.with_suffix('.png'), dpi=200)


def main() -> None:
    runs = {name: {u: gc.load(f) for u, f in points(ROOT / folder, FIRST, LAST).items()}
            for name, (_, folder, *_) in RUNS.items()}
    plateau_rows = [gc.load(ROOT / gc.FULL / f'u{u}.episodes.jsonl') for u in PLATEAU]
    every = [r for rows in runs.values() for r in rows.values()] + plateau_rows
    if {len(r) for r in every} != {9000} or len({frozenset(r) for r in every}) != 1:
        raise ValueError('every point must hold the same 9,000 games')
    missing = [(name, u) for name, rows in runs.items() for ups in GROUPS.values() for u in ups if u not in rows]
    if missing:
        raise ValueError(f'group points not scored in every run: {missing}')
    plateau = gc.group(plateau_rows)
    noise = json.loads((ROOT / 'paper/data/noise.json').read_text(encoding='utf-8'))
    of_step = {step: [runs[n] for n, (s, *_) in RUNS.items() if s == step] for step in (SMALL, OLD)}
    table = {'note': __doc__.split('\n')[0], 'sources': [f for _, f, *_ in RUNS.values()] + [gc.FULL],
             'restarts': {n: r for n, (*_, r) in RUNS.items()},
             'plateau': {'updates': PLATEAU, **summary(plateau)},
             'runs': {name: [{'update': u, **summary(r)} for u, r in rows.items()] for name, rows in runs.items()},
             'differences': differences(of_step[OLD], of_step[SMALL]), 'groups': {}}
    for name, ups in GROUPS.items():
        grp = {n: gc.group([rows[u] for u in ups]) for n, rows in runs.items()}
        side = {step: gc.group([rows[u] for rows in of_step[step] for u in ups]) for step in (SMALL, OLD)}
        for n in RUNS:
            table['groups'][f'{n} minus plateau, {name}'] = {'updates': ups, **gc.compare(plateau, grp[n])}
        for s in ('small step, run 1', 'small step, run 2'):
            for o in ('old step, run 1', 'old step, run 2'):
                table['groups'][f'{s} minus {o}, {name}'] = {'updates': ups, **gc.compare(grp[o], grp[s])}
        same_small = gc.compare(grp['small step, run 2'], grp['small step, run 1'])
        same_old = gc.compare(grp['old step, run 2'], grp['old step, run 1'])
        table['groups'][f'small run 1 minus small run 2, {name}'] = {'updates': ups, **same_small}
        table['groups'][f'old run 1 minus old run 2, {name}'] = {'updates': ups, **same_old}
        d = gc.compare(side[OLD], side[SMALL])
        table['groups'][f'small minus old, {name}'] = {
            'updates': ups, **d, 'four runs as four observations': {
                k: run_spread(d[k], same_small[k], same_old[k]) for k in ('win', 'blinds')},
            'with the training spread of noise.json': [
                {'what': e['what'], 'df': e['win']['df'],
                 **{k: with_training_spread(d[k], d[f'{k}_half_width_95'], e[n]['training_sd'])
                    for k, n in (('win', 'win'), ('blinds', 'blinds'))}} for e in noise['training']]}
        by_seed = [gc.compare(grp[f'old step, run {i}'], grp[f'small step, run {i}']) for i in (1, 2)]
        table['groups'][f'small minus old, {name}']['paired by training seed (post hoc)'] = {
            'seeds': SEEDS, **{k: seed_paired(by_seed[0][k], by_seed[1][k]) for k in ('win', 'blinds')}}
        table['groups'][f'old minus plateau, {name}'] = {'updates': ups, **gc.compare(plateau, side[OLD])}
        table['groups'][f'small minus plateau, {name}'] = {'updates': ups, **gc.compare(plateau, side[SMALL])}
    (ROOT / 'paper/data/control_curve.json').write_text(json.dumps(table, indent=1), encoding='utf-8')
    figure(table, ROOT / 'paper/figures/control_curve')
    for x in table['differences']:
        print(f"  u{x['update']}: small minus old {100 * x['win']:+.2f} +- {100 * x['win_half_width_95']:.2f} points")
    for name, g in table['groups'].items():
        print(f"{name}: win {100 * g['win']:+.2f} +- {100 * g['win_half_width_95']:.2f} points, "
              f"blinds {g['blinds']:+.3f} +- {g['blinds_half_width_95']:.3f}")
        for k, r in g.get('four runs as four observations', {}).items():
            sc = 100 if k == 'win' else 1
            print(f"    four runs, {k}: s {sc * r['s']:.3f}, {sc * r['low']:+.2f} to {sc * r['high']:+.2f}")
        for k, r in {k: v for k, v in g.get('paired by training seed (post hoc)', {}).items() if k != 'seeds'}.items():
            sc = 100 if k == 'win' else 1
            print(f"    paired by seed, {k}: {sc * r['low']:+.2f} to {sc * r['high']:+.2f}")
        for o in g.get('with the training spread of noise.json', []):
            print(f"    training spread from {o['what']} ({o['df']} df): win {100 * o['win']['low']:+.2f} to "
                  f"{100 * o['win']['high']:+.2f}, blinds {o['blinds']['low']:+.3f} to {o['blinds']['high']:+.3f}")


if __name__ == '__main__':
    main()
