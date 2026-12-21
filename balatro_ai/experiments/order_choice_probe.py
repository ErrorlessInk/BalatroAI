"""Is feeding the Ceremonial Dagger worth anything? A frozen-policy probe.

    python -m balatro_ai.experiments.order_choice_probe --checkpoint <with the choice head> --output <json>
                                                        [--start-jokers j_ceremonial] [--episodes 67] [--stake 1]

The Dagger is rare, so a normal evaluation says nothing about it. Here every game starts
holding the jokers named by --start-jokers (a diagnostic option of the native module, never
used in training), on the standard fixed identities, and two arms play them as a pair:

  never       the frozen policy, greedy. A feeding choice starts two log-units below the plain
              blind selection, so greedy never feeds: this is "own a Dagger, never use it".
  feed-best   the same policy, except at a blind selection: if a feeding choice shows a positive
              what-if (candidate column 41, the measured change of the next hand's strength), take
              the one with the largest.

Reported: wins, mean furthest stage, feedings per game, and the paired comparison (exact
McNemar on wins). The rule is a probe of whether the choice has value, not a proposed policy.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

SELECT_BLIND = 2


def exact_mcnemar(plus, minus):
    """Two-sided exact binomial p for `plus` against `minus` discordant pairs."""
    n, k = plus + minus, min(plus, minus)
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def play(model, identities, *, device, threads, cfg, options, start_jokers, feed_best):
    import torch
    from balatro_ai.checkpoint import require_choice_head
    from balatro_ai.env import NativeEnv
    from balatro_ai.evaluation_utils import DECKS
    from balatro_ai.model import to_tensors
    require_choice_head(model, options)
    n = len(identities)
    env = NativeEnv(num_envs=n, num_threads=threads, seed=880301, stakes=sorted({i['stake'] for i in identities}), decks=list(DECKS),
                    max_steps=int(cfg['max_steps']), candidates=int(cfg['candidates']),
                    preview_budget=int(cfg['preview_budget']), start_jokers=list(start_jokers), **options)
    packet = env.reset_fixed([i['seed'] for i in identities], [i['stake'] for i in identities],
                             [i['deck'] for i in identities], public_seeds=[i['public_seed'] for i in identities])
    finished = np.zeros(n, bool)
    rows = [None] * n
    for _ in range(int(cfg['max_steps']) + 2):
        if finished.all():
            break
        obs = to_tensors(packet, device)
        with torch.inference_mode():
            action = model(obs)[0].float().argmax(-1).cpu().numpy()
        if feed_best:
            cand, mask = packet['candidates'], packet['mask'].astype(bool)
            width = cand.shape[1]
            fed = (cand[:, :, 0] == SELECT_BLIND) & (cand[:, :, 1] >= 0) & mask[:, :width] & (cand[:, :, 40] > 0)
            gain = np.where(fed, cand[:, :, 41], -np.inf)
            best = gain.argmax(1)
            take = gain[np.arange(n), best] > 0
            action = np.where(take, best, action)
        packet = env.step(action.tolist())
        for episode in packet['episodes']:
            i = int(episode['env'])
            if not finished[i]:
                finished[i] = True
                rows[i] = dict(episode, **identities[i])
    if not finished.all():
        raise RuntimeError('an evaluation lane did not finish')
    return rows


def summary(rows):
    natural = [r for r in rows if r['reason'] in ('win', 'loss')]
    return dict(episodes=len(natural), censored=len(rows) - len(natural), wins=sum(bool(r['won']) for r in natural),
                mean_stage=float(np.mean([r['furthest_cleared'] for r in natural])),
                feedings_per_game=float(np.mean([r.get('dagger_fed', 0) for r in natural])),
                games_that_fed=sum(r.get('dagger_fed', 0) > 0 for r in natural))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--start-jokers', nargs='+', default=['j_ceremonial'])
    parser.add_argument('--episodes', type=int, default=67, help='identities per deck')
    parser.add_argument('--index-start', type=int, default=60000)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--stake', type=int, default=1, help='stake the identities are played on (1 white .. 8 gold)')
    args = parser.parse_args(argv)
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.env import native_options
    from balatro_ai.evaluation_utils import DECKS, public_seed_for, seed_for
    identities = [dict(deck=deck, stake=args.stake, index=args.index_start + i, index_key=f'{deck}/{args.index_start + i}',
                       seed=seed_for('validation', deck, args.stake, args.index_start + i),
                       public_seed=public_seed_for('validation', deck, args.stake, args.index_start + i))
                  for deck in DECKS for i in range(args.episodes)]
    model, state = load_model_checkpoint(args.checkpoint, args.device)
    cfg = state['config']
    options = dict(native_options(cfg), auto_order=True, order_choices=True)
    result = dict(checkpoint=str(args.checkpoint), update=state['progress']['update'], start_jokers=args.start_jokers, stake=args.stake,
                  native_options=options, arms={})
    played = {}
    for name, feed_best in (('never', False), ('feed-best', True)):
        started = time.perf_counter()
        played[name] = play(model, identities, device=args.device, threads=args.threads, cfg=cfg, options=options,
                            start_jokers=args.start_jokers, feed_best=feed_best)
        result['arms'][name] = dict(summary(played[name]), seconds=time.perf_counter() - started)
        s = result['arms'][name]
        print(f"{name:10s} wins {s['wins']}/{s['episodes']} ({s['wins'] / s['episodes']:.1%})  stage {s['mean_stage']:.2f}  "
              f"feedings per game {s['feedings_per_game']:.2f} (in {s['games_that_fed']} games)")
    plus = sum(bool(b['won']) and not a['won'] for a, b in zip(played['never'], played['feed-best']))
    minus = sum(bool(a['won']) and not b['won'] for a, b in zip(played['never'], played['feed-best']))
    stage = [b['furthest_cleared'] - a['furthest_cleared'] for a, b in zip(played['never'], played['feed-best'])]
    result['feed_best_vs_never'] = dict(wins_gained=plus, wins_lost=minus, p=exact_mcnemar(plus, minus),
                                        mean_stage_difference=float(np.mean(stage)))
    print(f"feed-best vs never: wins +{plus}/-{minus} p={result['feed_best_vs_never']['p']:.4f}  "
          f"stage {np.mean(stage):+.3f}")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=1), encoding='utf-8')
    for name, rows in played.items():
        Path(args.output).with_suffix(f'.{name}.episodes.jsonl').write_text(
            ''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')


if __name__ == '__main__':
    main()
