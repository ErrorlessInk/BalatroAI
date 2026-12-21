"""The acceptance summary of the search plug-in (docs/research/2026-12-search-plugin-design.zh-CN.md, section 6).

    python -m balatro_ai.experiments.planner_accept --greedy-rows runs/gold/deck-general-quarter-all-eval/u3496.episodes.jsonl
        --full runs/search/accept/full [--a-only runs/search/accept/a-only] [--save runs/search/accept/summary.json]

Each arm folder holds one folder per deck written by ``planner_eval`` (``scripts/search_accept.sh``).
The greedy arm is the stored scoring of the same identities. Main result: the full plug-in against
greedy, game by game: the win-rate difference with a 95% bootstrap interval and the exact McNemar
test. Everything else (blinds, the early search alone, what the other parts add, decks, antes, cost)
is reported as it is.

The verdict: two arms are judged (the full plug-in and the early search alone), so an arm is
accepted only if the 97.5% paired bootstrap interval of its win-rate difference is entirely above
zero (Bonferroni: 5% over both arms; the rule was written down on 12-09 before any acceptance game).
``--verdict-level 95`` gives the single-arm rule of the design note.

The test split has no stored scoring. There both arms are played by ``planner_eval`` into one folder
(``scripts/search_test.sh``) and the greedy arm is read from it:

    python -m balatro_ai.experiments.planner_accept --greedy-arm runs/search/test --full runs/search/test
        --expect 9000 --verdict-level 95 --save runs/search/test/summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from balatro_ai.experiments.planner_eval import paired, stored_rows


def read_arm(folder, arm='search'):
    """{index_key: row} of the games of ``arm`` ('search' or 'greedy') in a folder with one folder
    per deck, and the summed cost of the chunks."""
    rows, cost = {}, {}
    for path in sorted(Path(folder).glob(f'*/{arm}.*.jsonl')):
        if path.name.endswith('.time.json'):
            continue
        for line in path.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            rows[row['index_key']] = row
    for path in sorted(Path(folder).glob(f'*/{arm}.*.time.json')):
        for key, value in json.loads(path.read_text(encoding='utf-8')).items():
            cost[key] = cost.get(key, 0) + value
    return rows, cost


def death_antes(rows):
    """Share of games that end in each ante without a win (1..8), and the share won."""
    out = {str(k): 0 for k in range(1, 9)}
    won = 0
    for r in rows:
        if bool(r['won']):
            won += 1
        else:
            k = str(min(max(int(r.get('ante', 1)), 1), 8))
            out[k] += 1
    n = max(len(rows), 1)
    return dict({k: v / n for k, v in out.items()}, won=won / n)


def compare(reference, other, draws=10000):
    """``other`` against ``reference`` on the identities both hold."""
    keys = sorted(set(reference) & set(other))
    a, b = [reference[k] for k in keys], [other[k] for k in keys]
    result = paired(a, b, draws=draws)
    result.update(reference_win=float(np.mean([bool(r['won']) for r in a])), other_win=float(np.mean([bool(r['won']) for r in b])),
                  reference_blinds=float(np.mean([r['furthest_cleared'] for r in a])),
                  other_blinds=float(np.mean([r['furthest_cleared'] for r in b])))
    return result


def win_interval(result, level, draws=200000, seed=29):
    """The paired bootstrap interval of the win-rate difference at ``level`` percent.

    A resample of the games is fully described by how many of its games are wins gained, wins lost
    and unchanged, so those three counts are drawn directly: the same distribution as resampling
    the games one by one, without a table of draws x games."""
    n, gained, lost = int(result['pairs']), int(result['wins_gained']), int(result['wins_lost'])
    if n == 0:
        return [0., 0.]
    same = max(n - gained - lost, 0)
    counts = np.random.default_rng(seed).multinomial(n, [gained / n, lost / n, same / n], size=draws)
    means = (counts[:, 0] - counts[:, 1]) / n
    tail = (100. - float(level)) / 2.
    return [float(np.percentile(means, tail)), float(np.percentile(means, 100. - tail))]


def verdict(name, result, level):
    """(accepted, the interval at the verdict's level, the line to print)."""
    ci = win_interval(result, level)
    accepted = bool(ci[0] > 0.)
    return accepted, ci, (f"verdict of {name} at the {level:g}% level: interval {100 * ci[0]:+.2f} to {100 * ci[1]:+.2f} points: "
                          + ('ACCEPTED (entirely above zero)' if accepted else 'NOT CONFIRMED (reaches zero)'))


def line(name, r):
    return (f"{name}: {r['pairs']} games; win {100 * r['reference_win']:.2f}% -> {100 * r['other_win']:.2f}% "
            f"({100 * r['win_delta']:+.2f} points, 95% interval {100 * r['win_ci'][0]:+.2f} to {100 * r['win_ci'][1]:+.2f}; "
            f"{r['wins_gained']} gained, {r['wins_lost']} lost, exact McNemar p = {r['mcnemar_p']:.4f}); blinds "
            f"{r['reference_blinds']:.2f} -> {r['other_blinds']:.2f} ({r['stage_delta']:+.3f}, {r['stage_ci'][0]:+.3f} to {r['stage_ci'][1]:+.3f})")


def cost_of(rows, cost):
    n = max(len(rows), 1)
    out = {f'{key}_per_game': value / n for key, value in cost.items()}
    for key in ('searched_build', 'changed_build', 'searched_round', 'changed_round', 'decisions'):
        out[f'{key}_per_game'] = float(np.mean([r.get(key, 0) for r in rows.values()])) if rows else 0.
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--greedy-rows', help='a stored scoring file whose games are the greedy arm (validation)')
    parser.add_argument('--greedy-arm', help="a folder written by planner_eval: its greedy games are the greedy arm (the test split)")
    parser.add_argument('--full', required=True, help="the full plug-in's folder")
    parser.add_argument('--a-only', help="the early build search alone")
    parser.add_argument('--expect', type=int, default=0, help='games the full arm must hold (0: no check)')
    parser.add_argument('--verdict-level', type=float, default=97.5,
                        help='percent of the interval an arm must have entirely above zero (97.5: two arms judged)')
    parser.add_argument('--save')
    args = parser.parse_args(argv)
    if bool(args.greedy_rows) == bool(args.greedy_arm):
        parser.error('give the greedy arm once: --greedy-rows (a stored scoring) or --greedy-arm (a played folder)')
    greedy_cost = None
    if args.greedy_rows:
        greedy = stored_rows(args.greedy_rows)
    else:
        greedy, greedy_cost = read_arm(args.greedy_arm, 'greedy')
        if args.expect and len(greedy) != args.expect:
            raise SystemExit(f'the greedy arm holds {len(greedy)} games, not {args.expect}: the run is not complete')
    full, full_cost = read_arm(args.full)
    missing = [k for k in full if k not in greedy]
    if missing:
        raise SystemExit(f'{len(missing)} games of the full arm have no greedy game, e.g. {missing[:3]}')
    if args.expect and len(full) != args.expect:
        raise SystemExit(f'the full arm holds {len(full)} games, not {args.expect}: the run is not complete')
    # A row without the field is a validation game (written before the field existed).
    splits = sorted({r.get('split', 'validation') for r in full.values()} | {greedy[k].get('split', 'validation') for k in full})
    if len(splits) != 1:
        raise SystemExit(f'the arms hold games of more than one split: {splits}')
    print(f'{len(full)} games of split {splits[0]}')
    report = dict(splits=splits, full_vs_greedy=compare(greedy, full), full_cost=cost_of(full, full_cost))
    if greedy_cost is not None:
        report['greedy_cost'] = cost_of({k: greedy[k] for k in full}, greedy_cost)
    main_result = report['full_vs_greedy']
    print(line('full plug-in against greedy', main_result))
    report['verdict_level'] = args.verdict_level
    report['accepted'], report['win_ci_verdict'], text = verdict('the full plug-in', main_result, args.verdict_level)
    print(text)
    if args.a_only:
        early, early_cost = read_arm(args.a_only)
        report.update(a_only_vs_greedy=compare(greedy, early), full_vs_a_only=compare(early, full),
                      a_only_cost=cost_of(early, early_cost))
        print(line('early build search alone against greedy', report['a_only_vs_greedy']))
        report['a_only_accepted'], report['a_only_win_ci_verdict'], text = verdict(
            'the early search alone', report['a_only_vs_greedy'], args.verdict_level)
        print(text + f" ({len(early)} games)")
        print(line('full plug-in against the early search alone', report['full_vs_a_only']))
    by_deck = {}
    for key, row in full.items():
        d = by_deck.setdefault(row['deck'], [0, 0, 0])
        d[0] += 1
        d[1] += int(bool(greedy[key]['won']))
        d[2] += int(bool(row['won']))
    report['by_deck'] = by_deck
    print('by deck (games, greedy wins, plug-in wins): ' + '; '.join(f'{d} {v[0]} {v[1]} {v[2]}' for d, v in sorted(by_deck.items())))
    report['deaths'] = dict(greedy=death_antes([greedy[k] for k in full]), full=death_antes(list(full.values())))
    print('games ending in ante 1..8 without a win, greedy: ' + ' '.join(f"{100 * report['deaths']['greedy'][str(k)]:.1f}" for k in range(1, 9)))
    print('games ending in ante 1..8 without a win, plug-in: ' + ' '.join(f"{100 * report['deaths']['full'][str(k)]:.1f}" for k in range(1, 9)))
    c = report['full_cost']
    print(f"cost of the full plug-in per game: {c.get('seconds_per_game', 0):.1f} s, {c.get('world_moves_per_game', 0):.0f} world moves, "
          f"{c.get('network_rows_per_game', 0):.0f} network rows; searched {c['searched_build_per_game']:.1f} build and "
          f"{c['searched_round_per_game']:.1f} round decisions, changed {c['changed_build_per_game']:.1f} and {c['changed_round_per_game']:.1f}")
    if args.save:
        Path(args.save).write_text(json.dumps(report, indent=1), encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
