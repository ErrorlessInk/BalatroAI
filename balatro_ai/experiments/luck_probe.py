"""How much of the luck after a decision can the engine take out? (direction B, first test)

    python -m balatro_ai.experiments.luck_probe --checkpoint X.pt --out runs/luck-probe/NAME
        [--games-per-deck 16] [--worlds 8] [--scouts 3] [--lanes 1024] [--index-start 64000]

The same games and branch points as experiments/twin_probe.py (validation seeds from index
64000; the test split is sealed). Each game plays on WORLDS x (SCOUTS + 1) lanes, alike up to
its build decision; there each world gets fresh luck and the greedy move. From that step on
(the decision included, since it can reveal luck itself, e.g. a pack's contents), at every
step and in every world:
- the world's carrier lane and its scouts are rebuilt from the carrier's public view
  (``scout_many``, native-v8l): the carrier keeps its own luck, each scout gets fresh luck and
  a reshuffled draw pile, i.e. a new draw of what the player cannot see;
- all of them show the same frame, so the frozen policy picks the same move on each (checked);
- after the move, the luck of that step is the carrier's outcome minus the scouts' average:
  ``r + V(next)`` for the return (V = 0 at the end; r is the training objective, as the
  collector forms it, since that is what the value head learned), and ``P(win | next)`` (the
  win head; 1 or 0 at the end) for the win.
With K scouts the average is itself noisy, so even perfect heads leave about 1/K of the luck;
that part (``scout_noise``) is estimated from the scouts' own spread and reported apart from
what the heads miss.
Summed over the rest of the game this is an AIVAT-style luck term: zero on average whatever
the value heads are (the scouts are draws from the same distribution as the real luck), and
the closer the heads are to the truth, the more of the luck it removes. Questions answered:
1. what share of the spread of the outcome across worlds (same state, other luck) the
   corrected outcome still has, for the return and for the win;
2. whether the correction is centred on zero, as it must be.
Nothing here trains; the policy never sees anything hidden.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from balatro_ai.evaluation_utils import DECKS, public_seed_for, seed_for
from balatro_ai.experiments.twin_probe import draw, eligible, plan_for, salt_for


def scout_salt(deck: str, index: int, world: int, step: int, scout: int) -> int:
    return draw(f'LUCK_SCOUT/{deck}/{index}/{world}/{step}/{scout}', 1 << 62)


def summarize(games: list[dict]) -> dict:
    done = [g for g in games if g.get('branched') and not g.get('diverged') and g.get('complete')]
    out = dict(games=len(games), branched=sum(bool(g.get('branched')) for g in games),
               diverged=sum(bool(g.get('diverged')) for g in games), used=len(done),
               frames_apart=int(sum(g.get('frames_apart', 0) for g in games)))
    if len(done) < 2:
        return out
    for name, raw_key, luck_key in (('return', 'G', 'luck_return'), ('win', 'won', 'luck_win')):
        raw = np.array([[w[raw_key] for w in g['worlds']] for g in done], float)
        luck = np.array([[w[luck_key] for w in g['worlds']] for g in done], float)
        fixed = raw - luck
        v_raw, v_fixed = raw.var(1, ddof=1).mean(), fixed.var(1, ddof=1).mean()
        noise = [w.get('noise_' + luck_key[5:]) for g in done for w in g['worlds']]
        scout_noise = float(np.mean(noise)) if noise and None not in noise else None
        out[name] = dict(spread_across_worlds=float(v_raw), spread_after_correction=float(v_fixed),
                         share_left=float(v_fixed / v_raw) if v_raw > 0 else None,
                         scout_noise=scout_noise,
                         scout_noise_share=float(scout_noise / v_raw) if scout_noise is not None and v_raw > 0 else None,
                         luck_mean=float(luck.mean()), luck_mean_se=float(luck.std(ddof=1) / np.sqrt(luck.size)),
                         outcome_mean=float(raw.mean()), corrected_mean=float(fixed.mean()))
    return out


def run_batch(model, device, cfg, games, worlds, scouts, threads, plans=None, trained_steps=0):
    import torch
    from balatro_ai.env import NativeEnv, native_options
    from balatro_ai.model import to_tensors
    from balatro_ai.reward_schedule import effective_progress_scale, transform_rewards

    # The return is the training objective, exactly as the collector forms it (train.py): the
    # value head learned that, so r + V(next) is only a fair control variate in those units.
    base = float(cfg.get('progress_reward_scale', 0.))
    objective = dict(native_scale=base, progress_scale=effective_progress_scale(cfg, trained_steps),
                     terminal_scale=float(cfg.get('terminal_reward_scale', 1.)),
                     progress_power=float(cfg.get('progress_reward_power', 1.)),
                     potential_shaping=bool(cfg.get('potential_shaping', True)))

    native_cfg = cfg.get('env', {})
    k = int(native_cfg.get('candidates', cfg.get('candidates', 64)))
    budget = int(native_cfg.get('preview_budget', cfg.get('preview_budget', 16)))
    max_steps = int(native_cfg.get('max_steps', cfg.get('max_steps', 1500)))
    per_world = scouts + 1
    width = worlds * per_world
    n = width * len(games)
    env = NativeEnv(num_envs=n, num_threads=threads, seed=880301, stakes=[8], decks=list(DECKS),
                    max_steps=max_steps, candidates=k, preview_budget=budget, progress_reward_scale=base,
                    mask_free_moves=bool(cfg.get('mask_free_moves', False)), **native_options(cfg))
    seeds, publics, decks = [], [], []
    for deck, index in games:
        seeds += [seed_for('validation', deck, 8, index)] * width
        publics += [public_seed_for('validation', deck, 8, index)] * width
        decks += [deck] * width
    packet = env.reset_fixed(seeds, [8] * n, decks, public_seeds=publics)
    records = []
    for j, (deck, index) in enumerate(games):
        rounds, ordinal = plans[j] if plans is not None else plan_for(deck, index)
        records.append(dict(deck=deck, index=index, rounds=rounds, ordinal=ordinal, seen=0, branched=False,
                            diverged=False, frames_apart=0,
                            worlds=[dict(done=False, G=0., luck_return=0., luck_win=0.) for _ in range(worlds)]))
    carriers = lambda g: [g * width + w * per_world for w in range(worlds)]

    def heads(p):
        with torch.inference_mode():
            logits, value, win = model(to_tensors(p, device))
        return (logits.float().cpu().numpy(), value.float().cpu().numpy(),
                1 / (1 + np.exp(-win.float().cpu().numpy())))

    steps = 0
    while not all(r['branched'] and all(w['done'] for w in r['worlds']) or r.get('over') for r in records):
        steps += 1
        if steps > max_steps + 2:
            raise RuntimeError('a lane did not end')
        # 1. Rebuild every live world's lanes from its carrier: the carrier with its own luck,
        #    the scouts with fresh draws of what the player cannot see.
        jobs = []
        for g, rec in enumerate(records):
            if not rec['branched']:
                continue
            for w, c in enumerate(carriers(g)):
                if rec['worlds'][w]['done']:
                    continue
                jobs.append((c, c, None))
                jobs += [(c, c + j, scout_salt(rec['deck'], rec['index'], w, steps, j)) for j in range(1, per_world)]
        if jobs:
            env.scout_many(jobs)
            packet = env.observe()
        logits, _, _ = heads(packet)
        mask = np.asarray(packet['mask'], bool)
        actions = np.where(mask, logits, -np.inf).argmax(-1)
        cand, meta = np.asarray(packet['candidates']), np.asarray(packet['meta'])
        # 2. Before the branch: the game's lanes are alike; find its build decision.
        for g, rec in enumerate(records):
            lanes = np.arange(g * width, (g + 1) * width)
            if rec['branched'] or rec.get('over'):
                continue
            if (actions[lanes] != actions[lanes[0]]).any():
                rec['diverged'], rec['over'] = True, True
                continue
            i = lanes[0]
            if int(meta[i, 4]) != rec['rounds'] or not eligible(cand[i, :, 0], mask[i]):
                continue
            rec['seen'] += 1
            if rec['seen'] < rec['ordinal']:
                continue
            rec.update(branched=True, step=steps, ante=int(meta[i, 3]), kind=int(cand[i, actions[i], 0]),
                       scouted_from=steps, branch_stage=int(np.rint(np.asarray(packet['global'])[i, 1111] * 24)))
            for w, c in enumerate(carriers(g)):
                for j in range(per_world):
                    env.reseed(c + j, salt_for(rec['deck'], rec['index'], w))
            # The decision itself can reveal luck (a pack's contents): scout it like any later step.
            # The frames are unchanged by the rebuild, so the chosen moves stay valid.
            env.scout_many([job for w, c in enumerate(carriers(g)) for job in
                            [(c, c, None)] + [(c, c + j, scout_salt(rec['deck'], rec['index'], w, steps, j))
                                              for j in range(1, per_world)]])
        # Every world's lanes must choose alike (they show the same frame).
        for g, rec in enumerate(records):
            if rec['branched'] and rec['step'] != steps:
                for w, c in enumerate(carriers(g)):
                    if not rec['worlds'][w]['done']:
                        rec['frames_apart'] += int((actions[c:c + per_world] != actions[c]).any())
                        actions[c:c + per_world] = actions[c]
        current, packet = packet, env.step(actions)
        ended = {int(e['env']): e for e in packet.get('episodes', [])}
        if any(r['branched'] for r in records):
            _, value, winp = heads(packet)
            rewards = transform_rewards(current, packet, **objective)[0].astype(float)
        # 3. The luck of this step, per live world: carrier minus the scouts' average.
        for g, rec in enumerate(records):
            if not rec['branched']:
                if any(int(lane) in ended for lane in range(g * width, (g + 1) * width)):
                    rec['over'] = True                   # the game ended before its decision
                continue
            for w, c in enumerate(carriers(g)):
                world = rec['worlds'][w]
                if world['done']:
                    continue
                lanes = range(c, c + per_world)
                q = [float(rewards[x]) + (0. if x in ended else float(value[x])) for x in lanes]
                p = [float(bool(ended[x].get('won'))) if x in ended else float(winp[x]) for x in lanes]
                world['luck_return'] += q[0] - float(np.mean(q[1:]))
                world['luck_win'] += p[0] - float(np.mean(p[1:]))
                if scouts > 1:
                    world['noise_return'] = world.get('noise_return', 0.) + float(np.var(q[1:], ddof=1)) / scouts
                    world['noise_win'] = world.get('noise_win', 0.) + float(np.var(p[1:], ddof=1)) / scouts
                world['G'] += float(rewards[c])
                if c in ended:
                    e = ended[c]
                    world.update(done=True, won=int(bool(e.get('won'))), stage=float(e.get('furthest_cleared', 0)),
                                 reason=e.get('reason'))
    for rec in records:
        rec['complete'] = rec['branched'] and all(w['done'] for w in rec['worlds'])
    if hasattr(env, 'close'):
        env.close()
    return records, steps


def main(argv=None) -> int:
    import torch
    from balatro_ai.checkpoint import load_model_checkpoint

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--games-per-deck', type=int, default=16)
    parser.add_argument('--worlds', type=int, default=8)
    parser.add_argument('--scouts', type=int, default=3)
    parser.add_argument('--lanes', type=int, default=1024)
    parser.add_argument('--index-start', type=int, default=64000)
    parser.add_argument('--decks', nargs='*', default=list(DECKS))
    parser.add_argument('--threads', type=int, default=16)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args(argv)
    if args.index_start + args.games_per_deck > 70000:
        raise SystemExit('the test split (index 70000 upwards) is sealed')
    if args.worlds < 2 or args.scouts < 1:
        raise SystemExit('at least two worlds and one scout are needed')
    torch.set_num_threads(1)
    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else ('cpu' if args.device == 'auto' else args.device)
    model, state = load_model_checkpoint(args.checkpoint, device)
    model.eval()
    cfg = state.get('config', {})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    games = [(deck, args.index_start + i) for i in range(args.games_per_deck) for deck in args.decks]
    per_batch = max(1, args.lanes // (args.worlds * (args.scouts + 1)))
    started = time.perf_counter()
    records = []
    with (out / 'luck.jsonl').open('w', encoding='utf-8') as f:
        for start in range(0, len(games), per_batch):
            batch, steps = run_batch(model, device, cfg, games[start:start + per_batch], args.worlds, args.scouts,
                                     args.threads, trained_steps=int(state.get('progress', {}).get('steps', 0)))
            for rec in batch:
                f.write(json.dumps(rec) + '\n')
            f.flush()
            records += batch
            print(json.dumps(dict(batch=start // per_batch, games=len(batch), steps=steps,
                                  seconds=round(time.perf_counter() - started))), flush=True)
    summary = summarize(records)
    summary.update(checkpoint=str(args.checkpoint), checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
                   worlds=args.worlds, scouts=args.scouts, index_start=args.index_start,
                   games_per_deck=args.games_per_deck, seconds=round(time.perf_counter() - started))
    (out / 'summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
