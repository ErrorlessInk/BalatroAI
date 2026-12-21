"""Paired comparison of two GROUPS of 9,000-game scoring points (12-05: the keep-or-revert rule of a main-line change
reads several points before the change against several after it; one point against one point spreads by about
0.8 percentage points).

    python scripts/paired_points.py u160,u192,u224,u256,u288 u384,u416,u448
    python scripts/paired_points.py u160,u192 teacher            (teacher = the general model's u2352 average)
    EVALS=runs/gold/big-distill-eval by default
    python scripts/paired_points.py runs/gold/deck-general-quarter-eval/u2408 runs/gold/deck-b_yellow-eval/u2408
                                                                 (a point with a folder is read from that folder:
                                                                 two runs scored on the same games, 12-05)

Every game (index_key: deck and game number) is played once by each point. For each game the wins (and the blinds
cleared) are averaged over the points of a group; the difference second group minus first group is then averaged
over the games both groups played, with a 95% interval from the game-to-game spread. A game missing from a point
(a censored game) is left out of every group.
"""
import json
import math
import os
import sys

EVALS = os.environ.get('EVALS', 'runs/gold/big-distill-eval')
TEACHER = 'runs/gold/deck-mainpts-eval/u2352.episodes.jsonl'


def load(point):
    path = (TEACHER if point == 'teacher' else f'{point}.episodes.jsonl' if '/' in point
            else f'{EVALS}/{point}.episodes.jsonl')
    out = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            out[r['index_key']] = (float(bool(r['won'])), float(r['furthest_cleared']))
    return out


def group(points):
    """{game: (mean win, mean blinds) over the points} for the games every point played"""
    played = [load(p) for p in points]
    keys = set(played[0]).intersection(*played[1:])
    return {k: tuple(sum(d[k][i] for d in played) / len(played) for i in (0, 1)) for k in keys}


def compare(first, second):
    """[(mean, 95% half-width)] of second minus first, for wins and for blinds, and the number of games"""
    keys = sorted(set(first) & set(second))
    n = len(keys)
    out = []
    for i in (0, 1):
        d = [second[k][i] - first[k][i] for k in keys]
        m = sum(d) / n
        sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1))
        out.append((m, 1.96 * sd / math.sqrt(n)))
    return out, n


def main(argv):
    a, b = (group(x.split(',')) for x in argv[:2])
    for name, g in zip(argv[:2], (a, b)):
        print(f'{name}: win {100 * sum(v[0] for v in g.values()) / len(g):.2f}%  '
              f'blinds {sum(v[1] for v in g.values()) / len(g):.2f}  ({len(g)} games)')
    ((dw, cw), (ds, cs)), n = compare(a, b)
    print(f'{argv[1]} minus {argv[0]}: win {100 * dw:+.2f} +- {100 * cw:.2f} points   '
          f'blinds {ds:+.2f} +- {cs:.2f}   ({n} games)')


if __name__ == '__main__':
    main(sys.argv[1:])
