"""The search ledger: what is a cheap look-ahead worth, measured against long rollouts.

    python -m balatro_ai.planning.ledger collect --checkpoint X.pt --out runs/search/ledger/NAME
        [--games-per-deck 8] [--index-start 62000] [--worlds 24] [--top-k 4] [--lanes 384] [--threads 3]
    python -m balatro_ai.planning.ledger analyse --out runs/search/ledger/NAME

``collect`` plays validation games greedily with the frozen policy. In each game it keeps one
*round* decision (a play or discard is legal) and one *build* decision (shop, pack, blind choice),
drawn among the decisions where the policy is not sure (top probability under ``--gate``) with
chance proportional to 1 - top probability. The kept state is stored as a world imagined from the
public state, so nothing the real run hides is carried on. At each kept decision the policy's top
``--top-k`` moves are each played in the same ``--worlds`` imagined worlds and the policy then plays
greedily **to the end of the game**. Along every rollout the value and win heads are recorded at
fixed depths and at every shop entry (``worlds.WorldPool``).

One collection therefore holds, for each decision and candidate: a low-noise estimate of what the
move is really worth (the mean result over the worlds), and what every cheaper estimate would have
said (stop at depth d or at the h-th shop and read the head there, on any subset of the worlds).
``analyse`` scores each cheap estimator by its *replicated gain*: pick a move with the estimator on
one half of the worlds, measure the picked move against the policy's own move on the other half
with the full results, swap the halves, average. Under "the estimator knows nothing" this is zero by
construction (the two halves are independent draws of the worlds).

Validation identities only (index 62000 upward here; the test split from 70000 is sealed).

Two samplings for the plug-in of the final model (docs/research/2026-12-search-plugin-design.zh-CN.md):

- ``--ante-targets``: a game gives its build decision from one ante only, drawn from the game's
  public key with chance proportional to 1 / (share of games that reach the ante), so that every
  ante has about the same number of decisions. The root keeps the chance (``target_prob``).
- ``--risk-worlds N``: the round decision of a game is drawn evenly among all its round decisions
  (no gate). The policy's own move is then played in worlds 0..N-1 to the end of the round, and the
  decision is kept only if it fails to beat the blind in at least one of them (it is *at risk*).
  The kept decisions get ``--round-top-k`` candidates. Worlds 0..N-1 of the full collection are the
  screening worlds again: a pick must be made on them and judged on the others, never on a random
  split (the decision was selected on them). ``round.screen.jsonl`` lists every screened decision.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from balatro_ai.evaluation_utils import DECKS, public_seed_for, seed_for
from balatro_ai.planning.worlds import (BUILD_KINDS, DEPTHS, HAND_KINDS, KIND_NAMES, SHOPS, Job, Policy, WorldPool,
                                        env_kwargs, free_commit_gb, salt, top_probability)

BINS = (0.5, 0.7, 0.9, 0.95, 0.98)           # top-probability bins of the census
# Share of the final model's 9,000 validation games that reach ante 1..8 (u3496, 12-09).
ANTE_REACH = (1., 0.933, 0.834, 0.746, 0.640, 0.484, 0.366, 0.308)
MAX_LANES = 256                              # world lanes at most (each lane costs about 2.5 MB of commit)


def below_normal():
    """Run this process at BelowNormal priority (the laptop's training comes first)."""
    if os.name == 'nt':
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)


def decision_class(kinds, legal):
    """'round' if a play or discard is legal, 'build' if every legal move is a build move, else None."""
    k = {int(x) for x in kinds[legal]}
    if len(k) == 0 or int(legal.sum()) < 2:
        return None
    if k & set(HAND_KINDS):
        return 'round'
    return 'build' if k <= set(BUILD_KINDS) else None


def ante_target(tag, key):
    """The ante (1..8) whose build decisions a game gives, and the chance of that draw."""
    chance = np.array([1. / r for r in ANTE_REACH])
    chance /= chance.sum()
    draw = salt(tag, 'ANTE', key) / float(1 << 62)
    k = min(int(np.searchsorted(np.cumsum(chance), draw, side='right')), len(chance) - 1)
    return k + 1, float(chance[k])


def beat_the_blind(trace):
    """Did a rollout get through the blind it started in (it reached a shop, or won the game)?"""
    return bool(trace.won) or trace.shop[0, 3] == 1


def find_roots(policy, config, games, *, threads, gate, top_k, tag, ante_targets=False, round_even=False,
               classes=('round', 'build')):
    """Play ``games`` greedily; keep one round and one build decision of each (weighted reservoir).

    ``top_k``: candidates per class. ``ante_targets``: build decisions of the game's target ante
    only. ``round_even``: every round decision has the same chance (no gate). ``classes``: the
    classes to keep decisions of (a holder env of len(games) lanes is made for each).

    Returns (holders, roots, outcomes, census): holders[class] is an env whose lane g shows game g's
    kept decision of that class (a world imagined from its public state)."""
    from balatro_ai.env import NativeEnv

    n = len(games)
    kwargs = env_kwargs(config, threads)
    env = NativeEnv(num_envs=n, seed=880301, **kwargs)
    packet = env.reset_fixed([g['seed'] for g in games], [g['stake'] for g in games], [g['deck'] for g in games],
                             public_seeds=[g['public_seed'] for g in games])
    holders = {}
    for c, seed in (('round', 880311), ('build', 880312)):
        if c not in classes:
            continue
        holders[c] = NativeEnv(num_envs=n, seed=seed, **kwargs)
        holders[c].reset()
    roots = {c: [None] * n for c in holders}
    weight = {c: np.zeros(n) for c in holders}
    count = {c: np.zeros(n, np.int64) for c in holders}
    census = {c: np.zeros(len(BINS) + 1, np.int64) for c in holders}
    targets = [ante_target(tag, g['index_key']) if ante_targets else (0, 1.) for g in games]
    decisions = 0
    finished = np.zeros(n, bool)
    outcomes = [None] * n
    step = 0
    while not finished.all():
        step += 1
        logits, value, win = policy(packet)
        probs, order = top_probability(logits)
        legal = np.asarray(packet['mask'], bool)
        cand, meta, glob = packet['candidates'], packet['meta'], packet['global']
        actions = logits.argmax(1)
        place = {c: [] for c in holders}
        for g in np.flatnonzero(~finished):
            decisions += 1
            c = decision_class(cand[g, :, 0], legal[g])
            if c not in holders:
                continue
            p_top = float(probs[g, 0])
            census[c][int(np.searchsorted(BINS, p_top, side='right'))] += 1
            even = c == 'round' and round_even
            if c == 'build' and ante_targets and int(meta[g, 3]) != targets[g][0]:
                continue
            if p_top >= gate and not even:
                continue
            w = 1. if even else 1. - p_top
            weight[c][g] += w
            count[c][g] += 1
            draw = salt(tag, 'RESERVOIR', games[g]['index_key'], c, int(count[c][g])) / float(1 << 62)
            if draw >= w / weight[c][g]:
                continue
            k = min(top_k[c], int(legal[g].sum()))
            picks = [int(x) for x in order[g, :k]]
            roots[c][g] = dict(game=int(g), deck=games[g]['deck'], index=games[g]['index'], cls=c, step=step,
                               phase=int(meta[g, 0]), ante=int(meta[g, 3]), rounds=int(meta[g, 4]),
                               money=float(meta[g, 5]), hands_left=int(meta[g, 6]), discards_left=int(meta[g, 7]),
                               stage=int(np.rint(glob[g, 1111] * 24)), legal=int(legal[g].sum()), p_top=p_top,
                               weight=w, target_ante=targets[g][0], target_prob=targets[g][1],
                               cands=picks, kinds=[int(cand[g, a, 0]) for a in picks],
                               probs=[float(x) for x in probs[g, :k]], value=float(value[g]), win_logit=float(win[g]))
            place[c].append((int(g), int(g), salt(tag, 'ROOT', games[g]['index_key'], c, int(count[c][g]))))
        for c, jobs in place.items():
            if jobs:
                holders[c].imagine_from(env, jobs)
        packet = env.step(actions.tolist())
        for e in packet['episodes']:
            g = int(e['env'])
            if not finished[g]:
                finished[g] = True
                outcomes[g] = dict(deck=games[g]['deck'], index=games[g]['index'], won=bool(e.get('won')) and e.get('reason') == 'win',
                                   stage=int(e.get('furthest_cleared', -1)), steps=int(e.get('steps', step)),
                                   reason=str(e.get('reason')))
        if step > 2 * int(config.get('max_steps', 1500)):
            raise RuntimeError('a game did not end')
    for c in holders:
        for g in range(n):
            if roots[c][g] is not None:
                roots[c][g].update(weight_sum=float(weight[c][g]), eligible=int(count[c][g]))
    return holders, roots, outcomes, dict(decisions=decisions, **{c: census[c].tolist() for c in census})


def screen_risk(pool, holder, kept, worlds, tag):
    """Play the policy's own move of every kept round decision in worlds 0..worlds-1 to the end of
    the round; returns how many of them it beat the blind in (-1: a world could not be built)."""
    jobs = [Job(source=r['game'], action=r['cands'][0], salt=salt(tag, 'WORLD', r['deck'], r['index'], 'round', w),
                stop_shops=1, tag=(n, w)) for n, r in enumerate(kept) for w in range(worlds)]
    cleared = np.zeros(len(kept), np.int64)
    for j, t in zip(jobs, pool.run(holder, jobs)):
        if t.refused:
            cleared[j.tag[0]] = -10 ** 6
        else:
            cleared[j.tag[0]] += int(beat_the_blind(t))
    return np.maximum(cleared, -1)


def collect(args):
    below_normal()
    if args.index_start < 62000 or args.index_start + args.games_per_deck > 70000:
        raise SystemExit('validation identities from index 62000 only (the test split from 70000 is sealed)')
    free = free_commit_gb()
    if free is not None and free < args.min_free_gb:
        raise SystemExit(f'only {free:.1f} GB of commit memory free (need {args.min_free_gb}): not starting')
    if bool(args.checkpoint) == bool(args.weights):
        raise SystemExit('give either --checkpoint or --weights')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.weights:                                  # the network in NumPy: no PyTorch, no GPU
        from balatro_ai.planning.numpy_policy import NumpyPolicy

        policy = NumpyPolicy.load(args.weights, chunk=args.forward_chunk)
        config = policy.config
    else:
        import torch
        from balatro_ai.checkpoint import load_model_checkpoint

        torch.set_num_threads(1)
        device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else ('cpu' if args.device == 'auto' else args.device)
        model, state = load_model_checkpoint(args.checkpoint, device)
        config = state['config']
        policy = Policy(model, device, chunk=args.forward_chunk)
    decks = args.decks or list(DECKS)
    games = [dict(deck=d, stake=8, index=args.index_start + i, index_key=f'{d}/{args.index_start + i}',
                  seed=seed_for('validation', d, 8, args.index_start + i),
                  public_seed=public_seed_for('validation', d, 8, args.index_start + i))
             for i in range(args.games_per_deck) for d in decks]
    started = time.perf_counter()
    top_k = dict(build=args.top_k, round=args.round_top_k or args.top_k)
    holders, roots, outcomes, census = find_roots(policy, config, games, threads=args.threads, gate=args.gate,
                                                  top_k=top_k, tag=args.tag, ante_targets=args.ante_targets,
                                                  round_even=bool(args.risk_worlds), classes=tuple(args.classes))
    print(f'{len(games)} greedy games in {time.perf_counter() - started:.0f}s: '
          f"{sum(o['won'] for o in outcomes)} won, mean stage {np.mean([o['stage'] for o in outcomes]):.2f}; "
          f"roots: " + ', '.join(f'{c} {sum(r is not None for r in roots[c])}' for c in roots),
          flush=True)
    (out / 'greedy.jsonl').write_text(''.join(json.dumps(o) + '\n' for o in outcomes), encoding='utf-8')
    (out / 'census.json').write_text(json.dumps(dict(bins=list(BINS), games=len(games), **census)), encoding='utf-8')
    private = 0.
    try:
        import psutil
        private = psutil.Process().memory_info().private / 2 ** 30
    except ImportError:
        pass
    pool = WorldPool(policy, config, lanes=min(args.lanes, MAX_LANES), threads=args.threads)
    for cls in args.classes:
        kept = [r for r in roots[cls] if r is not None]
        if cls == 'round' and args.risk_worlds:
            cleared = screen_risk(pool, holders[cls], kept, args.risk_worlds, args.tag)
            for r, c in zip(kept, cleared):
                r['risk_cleared'] = int(c)
            (out / 'round.screen.jsonl').write_text(''.join(
                json.dumps({k: v for k, v in r.items() if k not in ('cands', 'kinds', 'probs')}) + '\n' for r in kept),
                encoding='utf-8')
            at_risk = [r for r in kept if 0 <= r['risk_cleared'] < args.risk_worlds]
            print(f'round: {len(kept)} decisions screened in {args.risk_worlds} worlds, {len(at_risk)} at risk', flush=True)
            kept = at_risk
        jobs = [Job(source=r['game'], action=a, salt=salt(args.tag, 'WORLD', r['deck'], r['index'], cls, w),
                    tag=(n, c, w))
                for n, r in enumerate(kept) for w in range(args.worlds) for c, a in enumerate(r['cands'])]
        t0 = time.perf_counter()
        before = pool.lane_steps
        traces = pool.run(holders[cls], jobs)
        seconds = time.perf_counter() - t0
        K, W = top_k[cls], args.worlds
        shape = (len(kept), K, W)
        depth = np.full(shape + (len(DEPTHS), 4), np.nan, np.float32)
        shop = np.full(shape + (SHOPS, 4), np.nan, np.float32)
        shop_steps = np.zeros(shape + (SHOPS,), np.int32)
        final = np.full(shape + (4,), np.nan, np.float32)             # won, stage, return, steps
        refused = 0
        for j, t in zip(jobs, traces):
            n, c, w = j.tag
            if t.refused or not t.ended:
                refused += 1
                continue
            depth[n, c, w], shop[n, c, w], shop_steps[n, c, w] = t.depth, t.shop, t.shop_steps
            final[n, c, w] = (float(t.won), t.stage, t.reward, t.steps)
        np.savez_compressed(out / f'{cls}.npz', depth=depth, shop=shop, shop_steps=shop_steps, final=final,
                            depths=np.array(DEPTHS), worlds=W, top_k=K)
        (out / f'{cls}.roots.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in kept), encoding='utf-8')
        print(f'{cls}: {len(kept)} roots, {len(jobs)} jobs, {pool.lane_steps - before} world moves in {seconds:.0f}s '
              f'({(pool.lane_steps - before) / max(seconds, 1e-9):.0f}/s), {refused} jobs without a result', flush=True)
    (out / 'meta.json').write_text(json.dumps(dict(
        checkpoint=str(args.checkpoint), index_start=args.index_start, games_per_deck=args.games_per_deck, decks=decks,
        worlds=args.worlds, top_k=top_k, gate=args.gate, tag=args.tag, lanes=args.lanes, threads=args.threads,
        ante_targets=bool(args.ante_targets), risk_worlds=args.risk_worlds, weights=str(args.weights or ''),
        private_gb_before_pool=private,
        seconds=time.perf_counter() - started, network_rows=policy.rows, world_moves=pool.lane_steps,
        pool_steps=pool.pool_steps, kinds={str(k): v for k, v in KIND_NAMES.items()})), encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    c = sub.add_parser('collect')
    c.add_argument('--checkpoint', help='a .pt checkpoint (loads PyTorch)')
    c.add_argument('--weights', help='weights exported by planning.numpy_policy (no PyTorch, no GPU)')
    c.add_argument('--forward-chunk', type=int, default=64, help='network rows per forward pass')
    c.add_argument('--ante-targets', action='store_true', help='build decisions of one drawn ante per game')
    c.add_argument('--risk-worlds', type=int, default=0, help='keep round decisions at risk in this many worlds')
    c.add_argument('--round-top-k', type=int, default=0, help='candidates of a round decision (default: --top-k)')
    c.add_argument('--out', required=True)
    c.add_argument('--games-per-deck', type=int, default=8)
    c.add_argument('--index-start', type=int, default=62000)
    c.add_argument('--decks', nargs='*')
    c.add_argument('--classes', nargs='+', default=['build', 'round'])
    c.add_argument('--worlds', type=int, default=24)
    c.add_argument('--top-k', type=int, default=4)
    c.add_argument('--gate', type=float, default=0.98)
    c.add_argument('--lanes', type=int, default=384)
    c.add_argument('--threads', type=int, default=3)
    c.add_argument('--device', default='auto')
    c.add_argument('--tag', default='LEDGER1')
    c.add_argument('--min-free-gb', type=float, default=6.)
    a = sub.add_parser('analyse')
    a.add_argument('--out', required=True, nargs='+', help='one or more collected folders')
    a.add_argument('--draws', type=int, default=200, help='random splits of the worlds')
    a.add_argument('--estimators', nargs='*')
    a.add_argument('--worlds', nargs='+', type=int, default=[4, 8, 12])
    a.add_argument('--z', nargs='+', type=float, default=[0., 1., 2.])
    a.add_argument('--reference', default='full:stage')
    a.add_argument('--reference-worlds', type=int, default=12)
    a.add_argument('--reference-z', type=float, default=1.)
    a.add_argument('--save')
    for name, text in (('compare', 'estimators compared head to head'), ('replay', "the planner's rule replayed")):
        b = sub.add_parser(name, help=text)
        b.add_argument('--out', required=True, nargs='+')
        b.add_argument('--classes', nargs='+', default=['build', 'round'])
        b.add_argument('--draws', type=int, default=300)
        b.add_argument('--estimators', nargs='*')
        b.add_argument('--worlds', nargs='+', type=int, default=[4])
        b.add_argument('--z', nargs='+', type=float, default=[0.])
        b.add_argument('--reference', default='shop1:value')
        b.add_argument('--rounds', nargs='+', default=['4', '2+2'], help='replay: worlds per round, e.g. 2+2')
        b.add_argument('--top-k', type=int, default=3)
        b.add_argument('--p-min', type=float, default=0.02)
    args = parser.parse_args(argv)
    if args.command == 'collect':
        return collect(args)
    if args.command == 'analyse':
        from balatro_ai.planning.ledger_analysis import analyse
        return analyse(args)
    from balatro_ai.planning import ledger_replay
    return getattr(ledger_replay, args.command)(args)


if __name__ == '__main__':
    sys.exit(main())
