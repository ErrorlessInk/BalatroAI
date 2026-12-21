"""Frozen-policy macro-rule interventions on paired evaluation identities.

Diagnostic only: no optimizer step is taken and nothing here is a training recipe.
Each arm replays the same game identities with the same frozen weights and overrides
a small set of public, hand-written macro rules. The paired difference estimates how
much progress the current policy leaves on the table for that specific skill.

Rules (all computed from the public observation tensors only):
  nofree   mask the six free reorder/sort action types (15..20)
  planet   use a held Planet card as soon as the engine offers UseConsumable for it
  voucher  redeem an offered voucher when at least `voucher_reserve` dollars remain
  nosell   never sell a Joker or a consumable
  eco      never reroll when the money left afterwards would be below `eco_floor`
  noskip   never skip a blind
  save     never spend (buy, buy-and-use, open a pack, redeem a voucher, reroll) when the money
           left afterwards would be below `save_floor`; a probe of whether a frozen policy
           is held back by spending everything, as on gold stake
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from balatro_ai.evaluation_utils import DECKS, seed_for, public_seed_for, wilson_interval

FREE_LOW, FREE_HIGH = 15, 20
PLANET_LOW, PLANET_HIGH = 173, 184      # entity centre value = Jackdaw CenterId + 1
ARMS = {
    'base': (),
    'nofree': ('nofree',),
    'nofree+planet': ('nofree', 'planet'),
    'nofree+planet+voucher': ('nofree', 'planet', 'voucher'),
    'nofree+planet+voucher+nosell': ('nofree', 'planet', 'voucher', 'nosell'),
    'all': ('nofree', 'planet', 'voucher', 'nosell', 'eco'),
    'nofree+voucher': ('nofree', 'voucher'),
    'nofree+nosell': ('nofree', 'nosell'),
    'nofree+eco': ('nofree', 'eco'),
}
# Schema-7 arms: native options plus an optional greedy rule on the what-if columns.
V7X = dict(free_moves=False, exhaustive_preview=True, lookahead_samples=4)
ARMS7 = {
    'v7-nofree': dict(env=dict(free_moves=False)),
    'v7-exhaustive': dict(env=dict(free_moves=False, exhaustive_preview=True)),
    'v7-whatif-0.05': dict(env=V7X, rules=('whatif',), threshold=.05),
    'v7-whatif-0.15': dict(env=V7X, rules=('whatif',), threshold=.15),
    'v7-whatif-use-only': dict(env=V7X, rules=('whatif',), threshold=.02, kinds=(11, 14, 22)),
    'v7-whatif-0.05-reserve': dict(env=V7X, rules=('whatif',), threshold=.05, reserve=5.),
    # Discard lookahead (needs the native build with discard_samples).
    'v7-discard-env': dict(env=dict(V7X, discard_samples=3)),
    'v7-discard-0.1': dict(env=dict(V7X, discard_samples=3), rules=('discard',), discard_threshold=.1),
    'v7-discard-0.3': dict(env=dict(V7X, discard_samples=3), rules=('discard',), discard_threshold=.3),
    'v7-discard-0.3+use': dict(env=dict(V7X, discard_samples=3), rules=('discard', 'whatif'), discard_threshold=.3,
                               threshold=.02, kinds=(11, 14, 22)),
    # Surplus-money probes on the information main line: the policy as trained, then the
    # same policy made to spend money it holds above a reserve instead of leaving the shop.
    'v7-info': dict(env=V7X),
    'v7-surplus-reroll-30': dict(env=V7X, rules=('surplus',), surplus_reserve=30.),
    'v7-surplus-reroll-50': dict(env=V7X, rules=('surplus',), surplus_reserve=50.),
    'v7-surplus-buy-30': dict(env=V7X, rules=('whatif',), threshold=.02, kinds=(8, 22), reserve=30.),
    'v7-surplus-buy+reroll-30': dict(env=V7X, rules=('whatif', 'surplus'), threshold=.02, kinds=(8, 22), reserve=30.,
                                     surplus_reserve=30.),
}


# Vouchers that players rate as strong on high stakes: more hands, discards, hand size, joker
# slots, shop slots, cheaper shops and rerolls, a higher interest cap, and the planet pair our
# policy's one route (levelling Pair / High Card) uses. Left out: Hieroglyph and Petroglyph (they
# take a hand or discard), the tarot/planet/spectral rate ones, Magic Trick, Illusion, Hone,
# Glow Up, Crystal Ball, Omen Globe, Director's Cut and Retcon.
STRONG_VOUCHERS = ('v_grabber', 'v_nacho_tong', 'v_wasteful', 'v_recyclomancy', 'v_paint_brush', 'v_palette',
                   'v_blank', 'v_antimatter', 'v_overstock_norm', 'v_overstock_plus', 'v_clearance_sale',
                   'v_liquidation', 'v_reroll_surplus', 'v_reroll_glut', 'v_seed_money', 'v_money_tree',
                   'v_telescope', 'v_observatory')


def voucher_centers(keys):
    """The entity table's centre values (centre id + 1) of the named vouchers."""
    from balatro_ai.effects_table import centers
    ids = {c['key']: c['id'] + 1 for c in centers() if c['set'] == 'Voucher'}
    return [ids[key] for key in keys]


def joker_centers(classes):
    """The centre values of the jokers in the named classes of the shop audit (xmult, scaling, economy, flat, other)."""
    from balatro_ai.effects_table import centers
    from balatro_ai.experiments.shop_audit import joker_class
    return [c['id'] + 1 for c in centers() if c['set'] == 'Joker' and joker_class(c['key']) in classes]


def legacy_inputs(model, obs):
    """Feed a schema-6 network from a schema-7 table: the inherited columns come first."""
    wide = model.global_token.in_features
    cols = model.action_attrs.in_features + 7
    if obs['global'].shape[-1] == wide and obs['candidates'].shape[-1] == cols:
        return obs
    return dict(obs, **{'global': obs['global'][:, :wide], 'candidates': obs['candidates'][:, :, :cols]})


def choose(model, obs, rules, *, voucher_reserve=10., eco_floor=25., sample=False, threshold=.05,
           kinds=(8, 11, 14, 22), reserve=None, discard_threshold=.3, surplus_reserve=30., save_floor=0.,
           voucher_keys=None, joker_classes=(), joker_reserve=0.):
    """Return actions and per-lane flags of which override fired.

    ``voucher_keys`` limits the voucher rule to the named vouchers (all of them when None).
    The joker rule buys an offered joker of ``joker_classes`` when ``joker_reserve`` dollars remain."""
    logits = model(legacy_inputs(model, obs))[0].float()
    cand, legal = obs['candidates'], obs['mask']
    types = cand[:, :, 0].long()
    allowed = legal.clone()
    money = obs['meta'][:, 5]
    if 'nofree' in rules:
        allowed &= ~((types >= FREE_LOW) & (types <= FREE_HIGH))
    if 'nosell' in rules:
        allowed &= ~((types == 9) | (types == 10))
    if 'eco' in rules:
        cost = (obs['global'][:, 21] * 10).round()
        allowed &= ~((types == 5) & ((money - cost) < eco_floor)[:, None])
    if 'noskip' in rules:
        allowed &= ~(types == 3)
    if 'save' in rules:
        entities = obs['entities']
        rows = cand[:, :, 1].long().clamp(0, entities.shape[1] - 1)
        price = entities[torch.arange(len(entities), device=entities.device)[:, None], rows, 8].clamp(max=20).expm1()
        buys = (types == 8) | (types == 22) | (types == 13) | (types == 12)
        allowed &= ~(buys & ((money[:, None] - price) < save_floor))
        allowed &= ~((types == 5) & ((money - (obs['global'][:, 21] * 10).round()) < save_floor)[:, None])
    # A rule can never remove every option: fall back to the engine's legal set.
    allowed = torch.where(allowed.any(-1, keepdim=True), allowed, legal)
    masked = logits.masked_fill(~allowed, -torch.inf)
    action = (torch.multinomial(masked.softmax(-1), 1).squeeze(1) if sample else masked.argmax(-1))
    ent = obs['entities']
    target = cand[:, :, 1].long()
    rows = target.clamp(0, ent.shape[1] - 1)
    batch = torch.arange(len(ent), device=ent.device)[:, None]
    center = ent[batch, rows, 1].long()
    fired = {}
    if 'voucher' in rules:
        cost = ent[batch, rows, 8].clamp(max=20).expm1()
        want = legal & (types == 12) & (target >= 0) & ((money[:, None] - cost) >= voucher_reserve)
        if voucher_keys is not None:
            named = torch.tensor(voucher_centers(voucher_keys), device=center.device)
            want &= torch.isin(center, named)
        hit = want.any(-1)
        action = torch.where(hit, want.float().argmax(-1), action)
        fired['voucher'] = hit
    if 'joker' in rules:
        cost = ent[batch, rows, 8].clamp(max=20).expm1()
        named = torch.tensor(joker_centers(tuple(joker_classes)) or [-1], device=center.device)
        want = (legal & (types == 8) & (target >= 0) & torch.isin(center, named)
                & ((money[:, None] - cost) >= joker_reserve))
        hit = want.any(-1)
        action = torch.where(hit, want.float().argmax(-1), action)
        fired['joker'] = hit
    if 'planet' in rules:
        want = legal & (types == 11) & (target >= 0) & (center >= PLANET_LOW) & (center <= PLANET_HIGH)
        hit = want.any(-1)
        action = torch.where(hit, want.float().argmax(-1), action)
        fired['planet'] = hit
    if 'discard' in rules:
        # Take the discard with the largest sampled gain in next-hand strength. The native
        # table only estimates discards when no offered play clears the blind.
        valid = legal & (types == 1) & (cand[:, :, 47] > 0)
        gain = torch.where(valid, cand[:, :, 41], torch.full_like(cand[:, :, 41], -torch.inf))
        best, index = gain.max(-1)
        hit = best >= discard_threshold
        action = torch.where(hit, index, action)
        fired['discard'] = hit
    if 'whatif' in rules:
        # Greedy on the public what-if: take the offered action with the largest measured
        # gain in next-hand strength when it reaches the threshold. Costs are ignored
        # unless a reserve is given; this is a probe of the information, not a strategy.
        wanted = torch.zeros_like(legal)
        for kind in kinds:
            wanted |= types == kind
        valid = legal & wanted & (cand[:, :, 40] > 0)
        if reserve is not None:
            price = ent[batch, rows, 8].clamp(max=20).expm1()
            paid = (types == 8) | (types == 22)
            valid &= ~paid | ((money[:, None] - price) >= reserve)
        gain = torch.where(valid, cand[:, :, 41], torch.full_like(cand[:, :, 41], -torch.inf))
        best, index = gain.max(-1)
        hit = best >= threshold
        action = torch.where(hit, index, action)
        fired['whatif'] = hit
    if 'surplus' in rules:
        # Never leave the shop on surplus money: where the chosen action is to leave and a
        # reroll would still keep the reserve, reroll instead. What to buy stays the policy's call.
        cost = (obs['global'][:, 21] * 10).round()
        reroll = legal & (types == 5)
        leaving = types.gather(1, action[:, None]).squeeze(1) == 6
        hit = leaving & reroll.any(-1) & ((money - cost) >= surplus_reserve)
        action = torch.where(hit, reroll.float().argmax(-1), action)
        fired['surplus'] = hit
    return action, types.gather(1, action[:, None]).squeeze(1), fired


def run_arm(model, rules, identities, *, device, threads, k, preview_budget, max_steps, sample=False, seed=0,
            mask_free_moves=False, native_options=None, rule_options=None):
    from balatro_ai.checkpoint import require_choice_head
    from balatro_ai.env import NativeEnv
    from balatro_ai.model import to_tensors
    require_choice_head(model, native_options)
    n = len(identities)
    rule_options = rule_options or {}
    env = NativeEnv(num_envs=n, num_threads=threads, seed=880301, stakes=[1], decks=list(DECKS),
                    max_steps=max_steps, candidates=k, preview_budget=preview_budget,
                    mask_free_moves=mask_free_moves, **(native_options or {}))
    packet = env.reset_fixed([i['seed'] for i in identities], [i['stake'] for i in identities],
                             [i['deck'] for i in identities],
                             public_seeds=[i['public_seed'] for i in identities])
    finished = np.zeros(n, bool)
    rows = [None] * n
    counts = np.zeros((n, 23), np.int64)
    fired_counts = {key: np.zeros(n, np.int64) for key in ('planet', 'voucher', 'joker', 'whatif', 'discard', 'surplus')}
    last = dict(jokers=np.zeros(n), money=np.zeros(n), consumables=np.zeros(n))
    decisions = 0
    torch.manual_seed(seed)
    started = time.perf_counter()
    for _ in range(max_steps + 2):
        if finished.all():
            break
        obs = to_tensors(packet, device)
        with torch.inference_mode():
            action, kind, fired = choose(model, obs, rules, sample=sample, **rule_options)
        live = ~finished
        kind_np = kind.cpu().numpy()
        counts[np.flatnonzero(live), kind_np[live]] += 1
        for key, hit in fired.items():
            fired_counts[key][live] += hit.cpu().numpy()[live]
        entity_kind = packet['entities'][:, :, 0]
        last['jokers'][live] = (entity_kind == 2).sum(1)[live]
        last['consumables'][live] = (entity_kind == 3).sum(1)[live]
        last['money'][live] = packet['meta'][live, 5]
        decisions += int(live.sum())
        packet = env.step(action.cpu().tolist())
        for episode in packet['episodes']:
            i = int(episode['env'])
            if finished[i]:
                continue
            finished[i] = True
            row = dict(episode)
            row.update(identities[i], action_types={str(t): int(c) for t, c in enumerate(counts[i]) if c},
                       planets_used=int(fired_counts['planet'][i]),
                       vouchers_redeemed=int(fired_counts['voucher'][i]),
                       jokers_forced=int(fired_counts['joker'][i]),
                       whatif_taken=int(fired_counts['whatif'][i]),
                       discard_rule_taken=int(fired_counts['discard'][i]),
                       surplus_rule_taken=int(fired_counts['surplus'][i]),
                       final_jokers=int(last['jokers'][i]), final_money=float(last['money'][i]),
                       final_consumables=int(last['consumables'][i]))
            rows[i] = row
    if not finished.all():
        raise RuntimeError('an evaluation lane did not finish')
    return rows, decisions, time.perf_counter() - started


def summarize(rows):
    natural = [r for r in rows if r['reason'] in ('win', 'loss')]
    n = len(natural)
    wins = sum(bool(r['won']) for r in natural)
    low, high = wilson_interval(wins, n)
    stage = np.array([r['furthest_cleared'] for r in natural], float)
    ante = np.array([r['max_ante'] for r in natural], float)
    total_actions = {}
    for r in natural:
        for key, value in r['action_types'].items():
            total_actions[key] = total_actions.get(key, 0) + value
    return dict(episodes=n, censored=len(rows) - n, wins=wins, win_rate=wins / n, ci_low=low, ci_high=high,
                mean_stage=float(stage.mean()), reach4=float((ante >= 4).mean()),
                reach6=float((ante >= 6).mean()), reach8=float((ante >= 8).mean()),
                mean_steps=float(np.mean([r['steps'] for r in natural])),
                mean_final_jokers=float(np.mean([r['final_jokers'] for r in natural])),
                mean_final_money=float(np.mean([r['final_money'] for r in natural])),
                planets_used_per_game=float(np.mean([r['planets_used'] for r in natural])),
                vouchers_per_game=float(np.mean([r['vouchers_redeemed'] for r in natural])),
                whatif_per_game=float(np.mean([r.get('whatif_taken', 0) for r in natural])),
                actions_per_game={k: v / n for k, v in sorted(total_actions.items(), key=lambda kv: int(kv[0]))})


def paired(reference, other, draws=5000, seed=17):
    """Paired bootstrap on stage and win differences; exact two-sided McNemar on wins."""
    a = {r['index_key']: r for r in reference}
    b = {r['index_key']: r for r in other}
    keys = sorted(set(a) & set(b))
    stage = np.array([b[k]['furthest_cleared'] - a[k]['furthest_cleared'] for k in keys], float)
    win = np.array([int(b[k]['won']) - int(a[k]['won']) for k in keys], float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(len(keys), size=(draws, len(keys)))
    def interval(x):
        means = x[pick].mean(1)
        return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
    gained, lost = int((win > 0).sum()), int((win < 0).sum())
    discordant = gained + lost
    tail = sum(math.comb(discordant, i) for i in range(min(gained, lost) + 1)) / 2 ** discordant if discordant else 1.
    return dict(pairs=len(keys), stage_delta=float(stage.mean()), stage_ci=interval(stage),
                win_delta=float(win.mean()), win_ci=interval(win), wins_gained=gained, wins_lost=lost,
                mcnemar_p=float(min(1., 2 * tail)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--episodes', type=int, default=64, help='identities per deck')
    parser.add_argument('--index-start', type=int, default=50000)
    parser.add_argument('--arms', nargs='+', default=list(ARMS))
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--sample', action='store_true', help='sample instead of argmax')
    args = parser.parse_args(argv)
    from balatro_ai.checkpoint import load_model_checkpoint
    model, state = load_model_checkpoint(args.checkpoint, args.device)
    cfg = state['config']
    identities = [dict(deck=deck, stake=1, index=args.index_start + i,
                       index_key=f'{deck}/{args.index_start + i}',
                       seed=seed_for('validation', deck, 1, args.index_start + i),
                       public_seed=public_seed_for('validation', deck, 1, args.index_start + i))
                  for deck in DECKS for i in range(args.episodes)]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result = dict(protocol='frozen-macro-rules-v1', checkpoint=str(args.checkpoint),
                  checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
                  checkpoint_update=state['progress']['update'], checkpoint_steps=state['progress']['steps'],
                  identities=len(identities), index_start=args.index_start, split='validation',
                  action_selection='sample' if args.sample else 'argmax', arms={}, paired_vs_base={},
                  limitation='hand-written overrides on a frozen policy; a diagnostic, not a trained result')
    episodes = {}
    reference = args.arms[0]
    result['reference_arm'] = reference
    for name in args.arms:
        spec = ARMS7.get(name) or dict(rules=ARMS[name])
        rules = tuple(spec.get('rules', ()))
        rule_options = {key: spec[key] for key in ('threshold', 'kinds', 'reserve', 'discard_threshold',
                                                   'surplus_reserve') if key in spec}
        rows, decisions, seconds = run_arm(model, rules, identities, device=args.device,
                                           threads=args.threads, k=int(cfg.get('candidates', 64)),
                                           preview_budget=int(cfg.get('preview_budget', 16)),
                                           max_steps=int(cfg.get('max_steps', 1500)), sample=args.sample,
                                           native_options=spec.get('env'), rule_options=rule_options)
        episodes[name] = rows
        result['arms'][name] = dict(rules=list(rules), native_options=spec.get('env', {}),
                                    rule_options={k: list(v) if isinstance(v, tuple) else v
                                                  for k, v in rule_options.items()},
                                    decisions=decisions, seconds=seconds, **summarize(rows))
        if name != reference:
            result['paired_vs_base'][name] = paired(episodes[reference], rows)
        s = result['arms'][name]
        print(f"{name:32s} wins {s['wins']:3d}/{s['episodes']} ({100*s['win_rate']:.2f}%)  stage {s['mean_stage']:.2f}  "
              f"reach4 {100*s['reach4']:.1f}% reach6 {100*s['reach6']:.1f}% reach8 {100*s['reach8']:.1f}%  "
              f"steps {s['mean_steps']:.0f}  {seconds:.0f}s", flush=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
        with output.with_suffix('.episodes.jsonl').open('a', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(dict(row, arm=name), ensure_ascii=False) + '\n')
    for name, value in result['paired_vs_base'].items():
        print(f"{name:32s} vs {reference}: stage {value['stage_delta']:+.3f} [{value['stage_ci'][0]:+.3f},{value['stage_ci'][1]:+.3f}]  "
              f"wins +{value['wins_gained']}/-{value['wins_lost']} p={value['mcnemar_p']:.4f}")
    return result


if __name__ == '__main__':
    main()
