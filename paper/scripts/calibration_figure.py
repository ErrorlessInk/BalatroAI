"""How well the final model's win head is calibrated: a reliability figure from the recorded validation run.

    python paper/scripts/calibration_figure.py [--record runs/final-record/u3496]

Reads the record of balatro_ai.experiments.final_record (per decision: game, ante, win logit; per game:
won). Each game contributes one reading per ante, its first decision of that ante (antes 1 to 8), so long
games do not weigh more than short ones. A two-number refit (logistic, a * logit + b) is fitted on the
even-numbered games and both the raw and the refitted head are shown on the odd-numbered ones.
Writes paper/figures/calibration.pdf (and .png) and the numbers behind it, paper/data/calibration.json.
Nothing is played here.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BLUE, ORANGE = '#257de0', '#f47230'      # categorical slots 1 and 2 of the dataviz reference palette (validated)
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'


def ante_starts(game: np.ndarray, ante: np.ndarray, logit: np.ndarray) -> dict[tuple[int, int], float]:
    """(game, ante) -> win logit at that game's first decision of the ante, for antes 1 to 8."""
    out = {}
    for g, a, x in zip(game.tolist(), ante.tolist(), logit.tolist()):
        if 1 <= a <= 8 and (g, a) not in out:
            out[(g, a)] = x
    return out


def fit_refit(logit: np.ndarray, won: np.ndarray, steps: int = 200) -> tuple[float, float]:
    """Logistic regression of won on logit (Newton's method): returns a, b of a * logit + b."""
    a, b = 1., 0.
    x = np.stack([logit, np.ones_like(logit)], 1)
    for _ in range(steps):
        p = 1. / (1. + np.exp(-(a * logit + b)))
        grad = x.T @ (won - p)
        hess = (x * (p * (1 - p))[:, None]).T @ x + 1e-9 * np.eye(2)
        step = np.linalg.solve(hess, grad)
        a, b = a + step[0], b + step[1]
        if np.abs(step).max() < 1e-10:
            break
    return float(a), float(b)


def reliability(p: np.ndarray, won: np.ndarray, edges=np.linspace(0, 1, 11)) -> list[dict]:
    """Per bin of predicted probability: readings, mean prediction, observed rate and its 95% Wilson interval."""
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        n = int(m.sum())
        if not n:
            continue
        k = float(won[m].sum())
        z, f = 1.96, k / n
        centre = (f + z * z / (2 * n)) / (1 + z * z / n)
        half = z * math.sqrt(f * (1 - f) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        out.append({'lo': float(lo), 'hi': float(hi), 'n': n, 'says': float(p[m].mean()), 'happens': f,
                    'low': centre - half, 'high': centre + half})
    return out


def load(record: Path):
    """Arrays over (game, ante) readings: logit, won, ante, the game's index number, and deck/index keys."""
    logits, wons, antes, index, keys = [], [], [], [], []
    for npz in sorted(glob.glob(str(record / 'b_*' / 'decisions.*.npz'))):
        start = int(re.search(r'decisions\.(\d+)-\d+\.npz', npz).group(1))
        rows = [json.loads(l) for l in open(npz.replace('decisions.', 'games.').replace('.npz', '.jsonl'), encoding='utf-8')]
        won = {r['env']: bool(r['won']) for r in rows}
        z = np.load(npz)
        for (g, a), x in ante_starts(z['game'], z['ante'], z['win_logit']).items():
            logits.append(x); wons.append(won[g]); antes.append(a); index.append(start + g)
            keys.append(f'{Path(npz).parent.name}/{start + g}')
    return np.array(logits), np.array(wons, float), np.array(antes), np.array(index), keys


def figure(table: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                         'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.6, 2.9), constrained_layout=True)
    left.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
    for key, colour, marker, name in (('raw', BLUE, 'o', 'win head'), ('refit', ORANGE, 's', 'after refit')):
        bins = table['held_out'][key]
        x = [b['says'] for b in bins]; y = [b['happens'] for b in bins]
        err = [[b['happens'] - b['low'] for b in bins], [b['high'] - b['happens'] for b in bins]]
        left.errorbar(x, y, yerr=err, color=colour, lw=2, marker=marker, ms=5, mec='white', mew=1.2, capsize=0,
                      label=name, zorder=3)
    left.set(xlim=(0, 1), ylim=(0, 1), xlabel='predicted win probability', ylabel='games won')
    left.set_aspect('equal')
    left.grid(color=GRID, lw=0.6); left.set_axisbelow(True)
    left.legend(frameon=False, loc='upper left', labelcolor=INK)
    left.set_title('(a) reliability, held-out games', loc='left', color=INK, fontsize=8)
    antes = [r['ante'] for r in table['by_ante']]
    for key, colour, marker, name in (('says_raw', BLUE, 'o', 'win head'), ('says_refit', ORANGE, 's', 'after refit')):
        right.plot(antes, [100 * r[key] for r in table['by_ante']], color=colour, lw=2, marker=marker, ms=5,
                   mec='white', mew=1.2, label=name, zorder=3)
    right.plot(antes, [100 * r['happens'] for r in table['by_ante']], color=INK, lw=2, marker='D', ms=4.5, mec='white',
               mew=1.2, label='games won', zorder=4)
    right.set(xlabel='ante', ylabel='win probability (%)', xticks=antes, ylim=(0, 100))
    right.grid(color=GRID, lw=0.6); right.set_axisbelow(True)
    right.legend(frameon=False, loc='upper left', labelcolor=INK)
    right.set_title('(b) mean at the start of each ante, held-out games', loc='left', color=INK, fontsize=8)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix('.pdf'))
    fig.savefig(out.with_suffix('.png'), dpi=200)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--record', default='runs/final-record/u3496')
    p.add_argument('--data', default='paper/data/calibration.json')
    p.add_argument('--figure', default='paper/figures/calibration')
    a = p.parse_args(argv)
    logit, won, ante, index, keys = load(ROOT / a.record)
    fit, test = index % 2 == 0, index % 2 == 1
    ra, rb = fit_refit(logit[fit], won[fit])
    raw = 1. / (1. + np.exp(-logit)); refit = 1. / (1. + np.exp(-(ra * logit + rb)))

    def gap(pr, m):
        bins = reliability(pr[m], won[m])
        return sum(b['n'] * abs(b['says'] - b['happens']) for b in bins) / m.sum()

    per = np.zeros_like(logit)                  # a refit per ante (16 numbers), for the live display
    per_ante = {}
    for k in range(1, 9):
        m = ante == k
        ak, bk = fit_refit(logit[fit & m], won[fit & m])
        per[m] = 1. / (1. + np.exp(-(ak * logit[m] + bk)))
        per_ante[str(k)] = {'a': ak, 'b': bk}
    table = {'note': __doc__.split('\n')[0], 'record': a.record, 'readings': int(len(logit)),
             'games': len(set(keys)),
             'refit': {'a': ra, 'b': rb, 'fitted_on': 'even-numbered games', 'shown_on': 'odd-numbered games'},
             'held_out': {'raw': reliability(raw[test], won[test]), 'refit': reliability(refit[test], won[test])},
             'gap_points': {'raw': 100 * gap(raw, test), 'refit': 100 * gap(refit, test), 'per_ante_refit': 100 * gap(per, test)},
             'per_ante_refit': per_ante,
             'brier': {'raw': float(((raw[test] - won[test]) ** 2).mean()), 'refit': float(((refit[test] - won[test]) ** 2).mean()),
                       'per_ante_refit': float(((per[test] - won[test]) ** 2).mean())},
             'by_ante': [{'ante': int(k), 'readings': int((test & (ante == k)).sum()),
                          'says_raw': float(raw[test & (ante == k)].mean()), 'says_refit': float(refit[test & (ante == k)].mean()),
                          'says_per_ante_refit': float(per[test & (ante == k)].mean()),
                          'happens': float(won[test & (ante == k)].mean())} for k in range(1, 9)]}
    (ROOT / a.data).write_text(json.dumps(table, indent=1), encoding='utf-8')
    figure(table, ROOT / a.figure)
    print(f"{table['readings']} readings; refit a={ra:.3f} b={rb:.3f}; held-out gap {table['gap_points']['raw']:.2f} -> "
          f"{table['gap_points']['refit']:.2f} points (per-ante refit {table['gap_points']['per_ante_refit']:.2f}); Brier {table['brier']['raw']:.4f} -> {table['brier']['refit']:.4f}")
    for r in table['by_ante']:
        print(f"  ante {r['ante']}: {r['readings']:5d} readings, says {100 * r['says_raw']:5.1f}% (refit {100 * r['says_refit']:5.1f}%), "
              f"happens {100 * r['happens']:5.1f}%")


if __name__ == '__main__':
    main()
