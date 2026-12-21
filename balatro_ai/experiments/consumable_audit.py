"""How does a policy treat consumables? Offered support, probabilities and what-if values.

Samples from the policy on fresh training-style games and, for every state that holds a
consumable or shows one in the shop, records by card set (Planet / Tarot / Spectral):
whether Use / Sell / Buy / Buy-and-use were offered, the probability the policy gave each,
and the schema-7 what-if gain shown for it. Diagnostic only.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch


def card_set(center):
    """Entity centre value (CenterId + 1) to a consumable set name."""
    if 151 <= center <= 172:
        return 'Tarot'
    if 173 <= center <= 184:
        return 'Planet'
    if 185 <= center <= 202:
        return 'Spectral'
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output')
    parser.add_argument('--lanes', type=int, default=192)
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args(argv)
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.env import NativeEnv, native_options
    from balatro_ai.experiments.macro_rules import legacy_inputs
    from balatro_ai.model import to_tensors
    from balatro_ai.train import ALL_DECKS
    model, state = load_model_checkpoint(args.checkpoint, args.device)
    cfg = state['config']
    options = native_options(cfg)
    env = NativeEnv(num_envs=args.lanes, num_threads=args.threads, seed=4401, stakes=[1], decks=ALL_DECKS,
                    max_steps=1500, candidates=int(cfg['candidates']), preview_budget=int(cfg['preview_budget']),
                    mask_free_moves=bool(cfg.get('mask_free_moves', False)), **options)
    packet = env.reset()
    has_whatif = packet['candidates'].shape[-1] > 44
    phases = ('blind_select', 'hand', 'round_eval', 'shop', 'pack')
    held = collections.defaultdict(lambda: collections.defaultdict(float))
    shop = collections.defaultdict(lambda: collections.defaultdict(float))
    torch.manual_seed(3)
    for _ in range(args.steps):
        obs = to_tensors(packet, args.device)
        with torch.inference_mode():
            probs = model(legacy_inputs(model, obs))[0].float().softmax(-1)
            action = torch.multinomial(probs, 1).squeeze(1).cpu().numpy()
        probs = probs.cpu().numpy()
        cand, mask, meta, ent = packet['candidates'], packet['mask'].astype(bool), packet['meta'], packet['entities']
        kinds = cand[:, :, 0].astype(int)
        target = cand[:, :, 1].astype(int)
        for i in range(args.lanes):
            phase = phases[int(meta[i, 0])]
            for row in np.flatnonzero(ent[i, :, 0] == 3):       # held consumables
                name = card_set(int(ent[i, row, 1]))
                if not name:
                    continue
                key = (phase, name)
                use = mask[i] & (kinds[i] == 11) & (target[i] == row)
                sell = mask[i] & (kinds[i] == 10) & (target[i] == row)
                h = held[key]
                h['states'] += 1
                h['use_offered'] += use.any()
                h['p_use'] += probs[i][use].sum()
                h['p_sell'] += probs[i][sell].sum()
                h['used'] += bool(use[action[i]])
                h['sold'] += bool(sell[action[i]])
                if has_whatif and use.any():
                    valid = use & (cand[i, :, 40] > 0)
                    h['use_whatif_valid'] += valid.any()
                    if valid.any():
                        gain = cand[i, valid, 41].max()
                        h['use_gain_sum'] += gain
                        h['use_gain_positive'] += gain > .02
            if phase != 'shop':
                continue
            for row in np.flatnonzero((ent[i, :, 0] == 4) & (np.abs(ent[i, :, 22] - 4 / 7) < 1e-3)):   # shop cards
                name = card_set(int(ent[i, row, 1]))
                if not name:
                    continue
                buy = mask[i] & (kinds[i] == 8) & (target[i] == row)
                both = mask[i] & (kinds[i] == 22) & (target[i] == row)
                s = shop[name]
                s['states'] += 1
                s['buy_offered'] += buy.any()
                s['buy_use_offered'] += both.any()
                s['p_buy'] += probs[i][buy].sum()
                s['p_buy_use'] += probs[i][both].sum()
                s['bought'] += bool(buy[action[i]])
                s['bought_used'] += bool(both[action[i]])
                if has_whatif and both.any():
                    valid = both & (cand[i, :, 40] > 0)
                    if valid.any():
                        gain = cand[i, valid, 41].max()
                        s['buy_use_gain_sum'] += gain
                        s['buy_use_gain_positive'] += gain > .02
                        s['buy_use_whatif_valid'] += 1
        packet = env.step(action.tolist())
    result = dict(checkpoint=str(args.checkpoint), update=state['progress']['update'], native_options=options,
                  held={f'{k[0]}/{k[1]}': dict(v) for k, v in held.items()}, shop={k: dict(v) for k, v in shop.items()})
    print('held consumables, per state holding one:')
    print(f"  {'phase/set':22s} {'states':>7s} {'use offered':>11s} {'P(use)':>8s} {'P(sell)':>8s} {'used':>6s} {'sold':>6s} "
          f"{'what-if>0.02':>12s} {'mean gain':>9s}")
    for key, v in sorted(held.items()):
        n = v['states']
        valid = max(v.get('use_whatif_valid', 0), 1)
        print(f"  {key[0] + '/' + key[1]:22s} {int(n):7d} {v['use_offered'] / n:11.2f} {v['p_use'] / n:8.4f} {v['p_sell'] / n:8.4f} "
              f"{int(v['used']):6d} {int(v['sold']):6d} {v.get('use_gain_positive', 0) / valid:12.2f} "
              f"{v.get('use_gain_sum', 0) / valid:9.3f}")
    print('consumables on sale in the shop, per state showing one:')
    print(f"  {'set':10s} {'states':>7s} {'buy off.':>8s} {'buy+use off.':>12s} {'P(buy)':>8s} {'P(buy+use)':>10s} {'bought':>6s} "
          f"{'b+used':>6s} {'what-if>0.02':>12s} {'mean gain':>9s}")
    for key, v in sorted(shop.items()):
        n = v['states']
        valid = max(v.get('buy_use_whatif_valid', 0), 1)
        print(f"  {key:10s} {int(n):7d} {v['buy_offered'] / n:8.2f} {v['buy_use_offered'] / n:12.2f} {v['p_buy'] / n:8.4f} "
              f"{v['p_buy_use'] / n:10.4f} {int(v['bought']):6d} {int(v['bought_used']):6d} "
              f"{v.get('buy_use_gain_positive', 0) / valid:12.2f} {v.get('buy_use_gain_sum', 0) / valid:9.3f}")
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
