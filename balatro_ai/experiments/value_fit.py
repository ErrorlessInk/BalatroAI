"""How well does the value head predict what is still to come? (frozen checkpoint, sampled play)

    python -m balatro_ai.experiments.value_fit --checkpoint <ckpt> --stake 8 [--lanes 512] [--steps 500]

Plays the checkpoint's own sampled policy, as training does, and compares the value it gives
each decision with what the rest of that game then paid, summed from the trainer's own
per-step rewards (`reward_schedule.transform_rewards`): +1 for a win or -1 for a loss at the
end, `progress_reward_scale` / 24 for every blind position newly cleared, and the engine's
small potential term (rounds played, chips towards the blind). Only games that end inside
the run are counted.

On a stake where every game is lost the end reward is the same -1 for all, so the returns
differ only by the progress part and are tiny; the value loss is then tiny too, whatever the
quality of the critic. The explained variance here is free of that scale: 1 is a perfect
prediction of what is left, 0 is no better than one constant.
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def explained(returns, values):
    """Explained variance, error in reward units, and the spread of the returns."""
    returns, values = np.asarray(returns, float), np.asarray(values, float)
    spread = returns.var()
    error = returns - values
    return dict(n=int(len(returns)), return_mean=float(returns.mean()), return_std=float(np.sqrt(spread)),
                value_mean=float(values.mean()), rmse=float(np.sqrt((error ** 2).mean())), bias=float(error.mean()),
                explained_variance=float(1. - error.var() / spread) if spread > 0 else float('nan'),
                correlation=float(np.corrcoef(returns, values)[0, 1]) if spread > 0 and values.var() > 0 else float('nan'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--stake', type=int, default=1)
    parser.add_argument('--lanes', type=int, default=512)
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output')
    args = parser.parse_args(argv)
    import torch
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.env import NativeEnv, native_options
    from balatro_ai.model import OBS_KEYS, to_tensors
    from balatro_ai.performance import policy_forward
    from balatro_ai.reward_schedule import transform_rewards
    model, state = load_model_checkpoint(args.checkpoint, args.device)
    cfg = state['config']
    per_stage = float(cfg.get('progress_reward_scale', 0.)) / 24.
    terminal = float(cfg.get('terminal_reward_scale', 1.))
    env = NativeEnv(num_envs=args.lanes, num_threads=args.threads, seed=97531, stakes=[args.stake], decks=cfg['decks'],
                    max_steps=cfg['max_steps'], candidates=cfg['candidates'], preview_budget=cfg['preview_budget'],
                    **native_options(cfg))
    packet = env.reset()
    scale = float(cfg.get('progress_reward_scale', 0.))
    open_values = [[] for _ in range(args.lanes)]
    open_rewards = [[] for _ in range(args.lanes)]
    open_stages = [[] for _ in range(args.lanes)]
    open_antes = [[] for _ in range(args.lanes)]
    values, returns, antes, left = [], [], [], []
    games = wins = 0
    torch.manual_seed(11)
    with torch.no_grad():
        for _ in range(args.steps):
            logits, value, _ = policy_forward(model, to_tensors({k: packet[k] for k in OBS_KEYS if k in packet}, args.device),
                                              cfg.get('precision', 'fp32'))
            action = torch.multinomial(logits.softmax(-1), 1).squeeze(1).cpu().numpy()
            stage = np.rint(packet['global'][:, 1111] * 24).astype(int)
            ante = packet['meta'][:, 3].astype(int)
            v = value.cpu().numpy()
            for i in range(args.lanes):
                open_values[i].append(float(v[i]))
                open_stages[i].append(int(stage[i]))
                open_antes[i].append(int(ante[i]))
            current, packet = packet, env.step(action)
            # The environment here pays no progress of its own (native scale 0); the trainer's
            # transformation adds it, exactly as during collection.
            reward, _ = transform_rewards(current, packet, native_scale=0., progress_scale=scale, terminal_scale=terminal,
                                          progress_power=float(cfg.get('progress_reward_power', 1.)))
            for i in range(args.lanes):
                open_rewards[i].append(float(reward[i]))
            for episode in packet['episodes']:
                i = int(episode['env'])
                if episode.get('reason') in ('win', 'loss', 'won', 'lost') and not episode.get('truncated'):
                    final = int(episode['furthest_cleared'])
                    games += 1
                    wins += int(bool(episode['won']))
                    to_go = np.cumsum(open_rewards[i][::-1])[::-1]          # undiscounted: gamma is 1
                    for value_then, paid, stage_then, ante_then in zip(open_values[i], to_go, open_stages[i], open_antes[i]):
                        values.append(value_then)
                        returns.append(float(paid))
                        antes.append(ante_then)
                        left.append(max(final - stage_then, 0))
                open_values[i], open_rewards[i], open_stages[i], open_antes[i] = [], [], [], []
    values, returns, antes, left = map(np.asarray, (values, returns, antes, left))
    result = dict(checkpoint=args.checkpoint, stake=args.stake, games=games, wins=wins, per_stage_reward=per_stage,
                  overall=explained(returns, values),
                  by_ante={int(a): explained(returns[antes == a], values[antes == a]) for a in sorted(set(antes.tolist()))
                           if (antes == a).sum() >= 200})
    o = result['overall']
    print(f"stake {args.stake}: {games} finished games ({wins} won), {o['n']} decisions")
    print(f"  returns: mean {o['return_mean']:+.3f}, spread (std) {o['return_std']:.3f}   value head: mean {o['value_mean']:+.3f}")
    print(f"  error of the value head: {o['rmse']:.4f} = {o['rmse'] / per_stage if per_stage else float('nan'):.2f} blinds' worth of progress reward"
          f"   explained variance {o['explained_variance']:.2f}   correlation {o['correlation']:.2f}")
    print(f"  blinds still cleared after a decision: mean {left.mean():.2f}, std {left.std():.2f}")
    for ante, row in result['by_ante'].items():
        print(f"    ante {ante}: n {row['n']:6d}  return std {row['return_std']:.3f}  rmse {row['rmse']:.4f}  explained variance {row['explained_variance']:+.2f}")
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as stream:
            json.dump(result, stream, indent=1)
    return result


if __name__ == '__main__':
    main()
