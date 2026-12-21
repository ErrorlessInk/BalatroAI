"""The verdict on a fork: is a change better, counting both the training run's own randomness
and the luck left in the scoring games.

    python -m balatro_ai.experiments.fork_verdict --arm rp1-a rp1-b --control lr1-ctrl-a lr1-ctrl-b
        [--group lr1-lr50-a lr1-lr50-b] [--group ...] [--update u3904] [--out verdict.json]

A run is named by its folder under the track folders (default runs/gold-forks4-track and
runs/gold-forks4-track-extra, the second for games beyond the first 2,400); its score rows are
<track>/<name>/<update>.episodes.jsonl, and only the games every named run played are used.

Why: every fork is scored on the same games, so the luck of the deal (a spread of about 5.5
blinds between games) is already paired away. Two things are left (author, 11-29: "得想个去掉
运气的因素也能检测改动有效度的方案"):
  - the scoring luck after the two models start to play differently: about 0.08 blinds and
    0.45 points of win rate in one run's mean on 2,400 games;
  - the training run itself: the same recipe trained twice from the same start differs by
    about 0.13 blinds and 0.5 points (six learning-rate forks from u3840). No scoring trick
    removes it; only more runs do.
The old rule (both seeds the same way, beyond the gap between two controls) took the second
from one pair of controls. Here it is estimated from every group of runs with one recipe (the
arm's seeds, the control's seeds and any --group): the spread of their run means, less the
scoring noise, which comes from the game-by-run residual. The difference of the arm's and the
control's mean has the error sqrt((training^2 + scoring^2) (1/n_arm + 1/n_control)).

The decision (`decide`), on the z of the blinds cleared and of the wins:
  - one z <= -2: "worse", or "trade-off" if the other z >= 2 (the author decides);
  - round 1 (fewer than four seeds a side): "propose" if one z >= 2.5 and the other >= -1;
    "drop" if both are below 1; otherwise "round 2": two more seeds a side, and every run
    involved scored on 9,600 games (the extra 7,200 in runs/gold-forks4-track-extra);
  - round 2 (four seeds a side or more): "propose" if one z >= 2 and the other >= -1, else "drop".
"propose" means the evidence is enough to put the change to the author; the main line changes
only on the author's word. With a handful of runs the training noise is itself uncertain (its
degrees of freedom are printed), which is why round 1 asks for 2.5 rather than 2.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DECISIONS = ('drop', 'round 2', 'propose', 'worse', 'trade-off')
METRICS = ('stage', 'wins')
TRACKS = ('runs/gold-forks4-track', 'runs/gold-forks4-track-extra')


def load_runs(names, tracks=TRACKS, update='u3904'):
    """name -> dict(stage=array, wins=array) on the games every named run played, in one order."""
    rows = {}
    for name in names:
        found = {}
        paths = [Path(name)] if Path(name).is_file() else [Path(t) / name / f'{update}.episodes.jsonl' for t in tracks]
        for path in paths:
            if not path.is_file():
                continue
            for line in path.open(encoding='utf-8'):
                r = json.loads(line)
                found.setdefault(r['index_key'], (float(r['furthest_cleared']), float(bool(r['won']))))
        if not found:
            raise SystemExit(f'no score rows for {name} ({update}) in {", ".join(map(str, tracks))}')
        rows[name] = found
    common = sorted(set.intersection(*(set(found) for found in rows.values())))
    return {name: dict(stage=np.array([found[k][0] for k in common]), wins=np.array([found[k][1] for k in common]))
            for name, found in rows.items()}


def training_noise(runs, groups):
    """The spread of a run's mean that comes from training (recipe fixed) and from the scoring
    games, pooled over groups of runs with one recipe each (groups of one add nothing)."""
    out = {}
    games = None
    for metric in METRICS:
        ss_res = df_res = ss_run = df_run = 0.
        for group in groups:
            if len(group) < 2:
                continue
            y = np.column_stack([runs[name][metric] for name in group])
            games = y.shape[0]
            run_m, game_m, grand = y.mean(0), y.mean(1, keepdims=True), y.mean()
            ss_res += float(((y - game_m - run_m + grand) ** 2).sum())
            df_res += (y.shape[0] - 1) * (y.shape[1] - 1)
            ss_run += float(((run_m - grand) ** 2).sum())
            df_run += y.shape[1] - 1
        if not df_run:
            raise SystemExit('the training noise needs at least one group of two runs with the same recipe')
        scoring = ss_res / df_res / games
        out[metric] = dict(training_sd=float(np.sqrt(max(ss_run / df_run - scoring, 0.))),
                           scoring_sd=float(np.sqrt(scoring)), df=int(df_run))
    out['games'] = int(games)
    return out


def compare(runs, arm, control, noise):
    out = {'seeds': min(len(arm), len(control))}
    for metric in METRICS:
        a = [float(runs[name][metric].mean()) for name in arm]
        c = [float(runs[name][metric].mean()) for name in control]
        n = noise[metric]
        se = float(np.sqrt((n['training_sd'] ** 2 + n['scoring_sd'] ** 2) * (1 / len(a) + 1 / len(c))))
        diff = float(np.mean(a) - np.mean(c))
        out[metric] = dict(arm=float(np.mean(a)), control=float(np.mean(c)), arm_runs=a, control_runs=c,
                           difference=diff, se=se, z=diff / se if se > 0 else 0.)
    return out


def decide(z_stage, z_wins, seeds):
    hi, lo = max(z_stage, z_wins), min(z_stage, z_wins)
    if lo <= -2:
        return 'trade-off' if hi >= 2 else 'worse'
    if seeds >= 4:
        return 'propose' if hi >= 2 and lo >= -1 else 'drop'
    if hi >= 2.5 and lo >= -1:
        return 'propose'
    return 'drop' if hi < 1 else 'round 2'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--arm', nargs='+', required=True, help="the arm's runs (one per training seed)")
    parser.add_argument('--control', nargs='+', required=True, help="the control's runs, from the same start")
    parser.add_argument('--group', nargs='+', action='append', default=[],
                        help='more runs with one recipe each, for the training noise only (repeatable)')
    parser.add_argument('--track', nargs='+', default=list(TRACKS))
    parser.add_argument('--update', default='u3904')
    parser.add_argument('--out')
    args = parser.parse_args(argv)
    groups = [args.arm, args.control, *args.group]
    runs = load_runs([name for group in groups for name in group], args.track, args.update)
    noise = training_noise(runs, groups)
    result = compare(runs, args.arm, args.control, noise)
    decision = decide(result['stage']['z'], result['wins']['z'], result['seeds'])
    verdict = dict(arm=args.arm, control=args.control, groups=args.group, update=args.update, games=noise['games'],
                   noise=noise, stage=result['stage'], wins=result['wins'], seeds=result['seeds'], decision=decision)
    n, s, w = noise, result['stage'], result['wins']
    print(f"{' '.join(args.arm)} against {' '.join(args.control)} on {noise['games']} games, {result['seeds']} seeds a side")
    print(f"  noise of one run's mean: training {n['stage']['training_sd']:.3f} blinds, {100 * n['wins']['training_sd']:.2f} points;"
          f" scoring {n['stage']['scoring_sd']:.3f} blinds, {100 * n['wins']['scoring_sd']:.2f} points ({n['stage']['df']} df)")
    print(f"  blinds {s['arm']:.2f} vs {s['control']:.2f}: {s['difference']:+.2f} +- {s['se']:.2f}, z {s['z']:+.2f}")
    print(f"  wins   {100 * w['arm']:.2f}% vs {100 * w['control']:.2f}%: {100 * w['difference']:+.2f} +- {100 * w['se']:.2f} points,"
          f" z {w['z']:+.2f}")
    print(f'  decision: {decision}')
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(verdict, indent=1), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
