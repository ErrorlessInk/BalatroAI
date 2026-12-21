"""Can the win-probability head be shown to a player? Compare what it says with what happens.

    python -m balatro_ai.experiments.outcome_calibration --checkpoint <ckpt> --output <json>
                                                         [--episodes 20] [--sample]

The frozen policy plays fixed validation identities (15 decks x --episodes), greedy as in
evaluation or sampled as in training (--sample). At every decision the head's probability
of winning the run is recorded and later paired with the result of that game. Reported:

  calibration   decisions grouped by predicted probability: predicted against actual
  by ante       mean predicted and actual win rate of the decisions taken in each ante
  ranking       AUC: how often a decision from a won game got a higher number than one from
                a lost game (0.5 = no information)
  swings        change of the number across one decision, by action type: which kinds of
                decision move the estimate, the raw material of a per-decision annotation
  refit         a two-number correction (Platt) fitted on half of the games and checked on
                the other half; the head is trained on sampled play, so greedy play can need it

Decisions of one game share its result, so the counts overstate the evidence; the split for
the refit is by game for that reason.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ACTION_NAMES = ['play', 'discard', 'select blind', 'skip blind', 'cash out', 'reroll', 'next round', 'skip pack',
                'buy', 'sell joker', 'sell consumable', 'use consumable', 'redeem voucher', 'open pack',
                'pick pack card', 'joker left', 'joker right', 'hand left', 'hand right', 'sort rank', 'sort suit',
                'reroll boss', 'buy and use']


def auc(score, label):
    """Probability that a positive outranks a negative (ties count half)."""
    score, label = np.asarray(score, float), np.asarray(label, bool)
    positives, negatives = int(label.sum()), int((~label).sum())
    if not positives or not negatives:
        return None
    order = np.argsort(score, kind='stable')
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    for value in np.unique(score[np.concatenate(([False], np.diff(score[order]) == 0))]):
        tied = score == value
        ranks[tied] = ranks[tied].mean()
    return float((ranks[label].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def reliability(p, won, bins=10):
    """Per probability band: decisions, mean prediction, actual win rate; plus the weighted gap (ECE)."""
    p, won = np.asarray(p, float), np.asarray(won, float)
    band = np.minimum((p * bins).astype(int), bins - 1)
    table, gap = [], 0.
    for b in range(bins):
        chosen = band == b
        if chosen.any():
            predicted, actual = float(p[chosen].mean()), float(won[chosen].mean())
            gap += chosen.mean() * abs(predicted - actual)
            table.append(dict(low=b / bins, high=(b + 1) / bins, decisions=int(chosen.sum()),
                              predicted=predicted, actual=actual))
    return table, float(gap)


def platt(logit, won, steps=200):
    """Slope and offset that best map the head's logit to the observed results (Newton steps)."""
    x, y = np.asarray(logit, float), np.asarray(won, float)
    a, b = 1., 0.
    for _ in range(steps):
        q = 1 / (1 + np.exp(-(a * x + b)))
        w = np.maximum(q * (1 - q), 1e-9)
        grad = np.array([((q - y) * x).sum(), (q - y).sum()])
        hess = np.array([[(w * x * x).sum() + 1e-9, (w * x).sum()], [(w * x).sum(), w.sum() + 1e-9]])
        step = np.linalg.solve(hess, grad)
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-9:
            break
    return float(a), float(b)


def scores(p, won):
    p, won = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6), np.asarray(won, float)
    table, gap = reliability(p, won)
    return dict(decisions=int(len(p)), mean_predicted=float(p.mean()), actual=float(won.mean()),
                brier=float(((p - won) ** 2).mean()),
                log_loss=float(-(won * np.log(p) + (1 - won) * np.log(1 - p)).mean()),
                auc=auc(p, won), calibration_gap=gap, calibration=table)


def analyse(game, logit, ante, kind, won_by_game):
    """All tables from the per-decision records (arrays in play order) and the result of each game."""
    game, logit, ante, kind = (np.asarray(v) for v in (game, logit, ante, kind))
    won = np.asarray(won_by_game, bool)[game]
    p = 1 / (1 + np.exp(-logit.astype(float)))
    out = dict(games=int(len(won_by_game)), wins=int(np.sum(won_by_game)), overall=scores(p, won), by_ante={})
    for a in sorted(set(ante.tolist())):
        chosen = ante == a
        out['by_ante'][str(int(a))] = dict(decisions=int(chosen.sum()), predicted=float(p[chosen].mean()),
                                           actual=float(won[chosen].mean()), auc=auc(p[chosen], won[chosen]))
    first = np.concatenate(([True], game[1:] != game[:-1])) if len(game) else np.zeros(0, bool)
    order = np.argsort(game, kind='stable')                 # decisions of one game, in play order
    g, q, k = game[order], p[order], kind[order]
    start = np.concatenate(([True], g[1:] != g[:-1]))
    out['first_decision'] = dict(predicted=float(q[start].mean()), actual=float(np.asarray(won_by_game, float).mean()),
                                 auc=auc(q[start], np.asarray(won_by_game, bool)[g[start]]))
    same = g[1:] == g[:-1]
    delta, moved_by = (q[1:] - q[:-1])[same], k[:-1][same]
    out['swings'] = dict(mean_abs=float(np.abs(delta).mean()), share_above_5_points=float((np.abs(delta) > .05).mean()),
                         by_action={})
    for t in sorted(set(moved_by.tolist())):
        chosen = moved_by == t
        out['swings']['by_action'][ACTION_NAMES[int(t)]] = dict(
            decisions=int(chosen.sum()), mean_change=float(delta[chosen].mean()),
            mean_abs_change=float(np.abs(delta[chosen]).mean()))
    games = np.unique(game)
    fit = np.isin(game, games[::2])
    if fit.any() and (~fit).any() and 0 < won[fit].mean() < 1:
        a, b = platt(logit[fit], won[fit])
        refit = 1 / (1 + np.exp(-(a * logit[~fit].astype(float) + b)))
        out['refit'] = dict(slope=a, offset=b, held_out_before=scores(p[~fit], won[~fit]),
                            held_out_after=scores(refit, won[~fit]))
        for key in ('held_out_before', 'held_out_after'):
            out['refit'][key].pop('calibration')
    del first
    return out


def play(model, identities, *, device, threads, cfg, sample, seed=0):
    import torch
    from balatro_ai.env import NativeEnv, native_options
    from balatro_ai.evaluation_utils import DECKS
    from balatro_ai.experiments.macro_rules import legacy_inputs
    from balatro_ai.model import to_tensors
    n = len(identities)
    env = NativeEnv(num_envs=n, num_threads=threads, seed=880301, stakes=[1], decks=list(DECKS),
                    max_steps=int(cfg['max_steps']), candidates=int(cfg['candidates']),
                    preview_budget=int(cfg['preview_budget']),
                    mask_free_moves=bool(cfg.get('mask_free_moves', False)), **native_options(cfg))
    packet = env.reset_fixed([i['seed'] for i in identities], [i['stake'] for i in identities],
                             [i['deck'] for i in identities], public_seeds=[i['public_seed'] for i in identities])
    finished, won = np.zeros(n, bool), np.zeros(n, bool)
    records = dict(game=[], logit=[], ante=[], kind=[])
    torch.manual_seed(seed)
    for _ in range(int(cfg['max_steps']) + 2):
        if finished.all():
            break
        obs = to_tensors(packet, device)
        with torch.inference_mode():
            logits, _, win = model(legacy_inputs(model, obs))
            logits = logits.float()
            action = torch.multinomial(logits.softmax(-1), 1).squeeze(1) if sample else logits.argmax(-1)
        live = np.flatnonzero(~finished)
        chosen = action.cpu().numpy()
        records['game'].append(live)
        records['logit'].append(win.float().cpu().numpy()[live])
        records['ante'].append(packet['meta'][live, 3].astype(int))
        records['kind'].append(packet['candidates'][live, chosen[live], 0].astype(int))
        packet = env.step(action.cpu().tolist())
        for episode in packet['episodes']:
            i = int(episode['env'])
            if not finished[i]:
                finished[i], won[i] = True, bool(episode['won'])
    if not finished.all():
        raise RuntimeError('an evaluation lane did not finish')
    return {key: np.concatenate(value) for key, value in records.items()}, won


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--episodes', type=int, default=20, help='identities per deck')
    parser.add_argument('--index-start', type=int, default=60000)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--sample', action='store_true', help='sample actions as in training instead of greedy')
    args = parser.parse_args(argv)
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.evaluation_utils import DECKS, public_seed_for, seed_for
    identities = [dict(deck=deck, stake=1, seed=seed_for('validation', deck, 1, args.index_start + i),
                       public_seed=public_seed_for('validation', deck, 1, args.index_start + i))
                  for deck in DECKS for i in range(args.episodes)]
    model, state = load_model_checkpoint(args.checkpoint, args.device)
    started = time.perf_counter()
    records, won = play(model, identities, device=args.device, threads=args.threads, cfg=state['config'],
                        sample=args.sample)
    result = dict(checkpoint=str(args.checkpoint), update=state['progress']['update'],
                  mode='sampled' if args.sample else 'greedy', seconds=time.perf_counter() - started,
                  **analyse(records['game'], records['logit'], records['ante'], records['kind'], won))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=1), encoding='utf-8')
    o = result['overall']
    print(f"{result['mode']}: games {result['games']} wins {result['wins']} | decisions {o['decisions']} "
          f"predicted {o['mean_predicted']:.3f} actual {o['actual']:.3f} | AUC {o['auc']:.3f} Brier {o['brier']:.4f} "
          f"gap {o['calibration_gap']:.3f} | first decision: predicted {result['first_decision']['predicted']:.3f} "
          f"AUC {result['first_decision']['auc']:.3f}")
    for row in o['calibration']:
        print(f"  says {row['low']:.1f}-{row['high']:.1f}: {row['decisions']:6d} decisions, "
              f"mean {row['predicted']:.3f}, actually won {row['actual']:.3f}")
    print('  by ante: ' + '  '.join(f"A{a} {r['predicted']:.2f}/{r['actual']:.2f} auc {r['auc'] or 0:.2f}"
                                   for a, r in result['by_ante'].items()))
    if 'refit' in result:
        r = result['refit']
        print(f"  refit on half the games: slope {r['slope']:.2f} offset {r['offset']:+.2f} | held-out gap "
              f"{r['held_out_before']['calibration_gap']:.3f} -> {r['held_out_after']['calibration_gap']:.3f}, "
              f"Brier {r['held_out_before']['brier']:.4f} -> {r['held_out_after']['brier']:.4f}")
    swings = result['swings']
    print(f"  one decision moves the estimate by {swings['mean_abs']:.4f} on average; "
          f"{swings['share_above_5_points']:.1%} of decisions move it by more than 5 points")
    for name, row in sorted(swings['by_action'].items(), key=lambda kv: -kv[1]['mean_abs_change']):
        print(f"    {name:16s} n {row['decisions']:6d}  mean change {row['mean_change']:+.4f}  "
              f"mean |change| {row['mean_abs_change']:.4f}")


if __name__ == '__main__':
    main()
