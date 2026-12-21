"""How far is the critic from the true value of a state, with the luck taken out? (frozen checkpoint)

    python -m balatro_ai.experiments.critic_headroom --checkpoint X.pt --out runs/critic-headroom/NAME
        [--states 2048] [--worlds 4] [--lanes 1024] [--index-start 65000] [--horizon 600]

Why: the luck probe (experiments/luck_probe.py) found that the value heads see only about a
third of the luck in the return and a fifth in the win, even with unlimited scouts. Before
changing the critic, this probe splits the gap three ways: (1) the head is not trained as well
as it could be (a refit of the same linear head does much better), (2) a linear head cannot read
it (only a non-linear refit would; the saved features allow that offline), (3) the state token
the heads read does not carry it at all (no refit helps).

How: each validation game (index 65000 upwards; the test split is sealed) plays on WORLDS
lanes, as one game (the same seed and the same sampled move) up to a step drawn uniformly from
1..HORIZON, so the states come from the same mix as training. There lane 0 keeps its luck and
the others are rebuilt from its public view with fresh luck and a reshuffled draw pile
(``scout_many``, native-v8l). From then on every world samples its own moves, as training does,
to the end of the game. The mean of the worlds' returns (the training objective, as the
collector forms it) is an unbiased, low-noise target for the value of that state, and the
spread among the worlds gives the luck that no critic can remove; both enter the measures:
- ``ev_true``: explained variance against the true value E[G | state], estimated as
  1 - (mean squared error to the worlds' mean - within / WORLDS) / between, where within is
  the mean spread among the worlds and between = var(worlds' mean) - within / WORLDS;
- ``ceiling``: between / (between + within), the most a perfect critic can explain of single
  returns, the measure experiments/value_fit.py reports;
for the value head and the win head as they are, for the same heads refitted affinely, and for a
ridge refit on the state token the heads read (one set of weights per phase, as the two value
heads; out-of-fold, with the penalty chosen by an inner cross-validation, so the refit never
scores on data it was fitted on). Nothing here trains; the policy never sees anything hidden.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from balatro_ai.evaluation_utils import DECKS, public_seed_for, seed_for
from balatro_ai.experiments.twin_probe import draw

ALPHAS = (1e-2, 1e-1, 1., 10., 1e2, 1e3, 1e4)


def branch_step(deck: str, index: int, horizon: int) -> int:
    return 1 + draw(f'HEADROOM_AT/{deck}/{index}', horizon)


def world_salt(deck: str, index: int, world: int) -> int:
    return draw(f'HEADROOM_SALT/{deck}/{index}/{world}', 1 << 62)


def noise_corrected(pred, outcomes) -> dict:
    """Accuracy of `pred` [n] against the true value of each state, from `outcomes` [n, worlds]."""
    y, f = np.asarray(outcomes, float), np.asarray(pred, float)
    if y.ndim != 2 or y.shape[1] < 2:
        raise ValueError('at least two worlds per state are needed to tell luck from error')
    n, m = y.shape
    mean = y.mean(1)
    within = float(y.var(1, ddof=1).mean())
    between = float(mean.var(ddof=1) - within / m)
    mse_true = float(((f - mean) ** 2).mean() - within / m)
    spread_f = float(f.var(ddof=1))
    corr = (float(np.cov(f, mean, ddof=1)[0, 1] / math.sqrt(spread_f * between))
            if spread_f > 0 and between > 0 else None)
    return dict(n=int(n), worlds=int(m), within=within, between=between,
                ceiling=between / (between + within) if between + within > 0 else None,
                mse_true=mse_true, ev_true=1. - mse_true / between if between > 0 else None,
                ev_single=float(1. - ((f[:, None] - y) ** 2).mean() / y.var()) if y.var() > 0 else None,
                corr_true=corr, bias=float((f - mean).mean()))


def phase_features(x, hand) -> np.ndarray:
    """One set of weights per phase, as the two value heads: [x if hand, x if build, hand]."""
    x, hand = np.asarray(x, float), np.asarray(hand, bool)[:, None]
    return np.hstack([x * hand, x * ~hand, hand.astype(float)])


def _ridge(x, y, alpha):
    mu, sd = x.mean(0), x.std(0)
    sd = np.where(sd > 0, sd, 1.)
    z, ym = (x - mu) / sd, y.mean()
    beta = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (y - ym))
    return lambda t: ym + ((t - mu) / sd) @ beta


def _folds(n, folds, seed):
    order = np.random.default_rng(seed).permutation(n)
    return [order[k::folds] for k in range(folds)]


def ridge_cv(x, y, folds=5, seed=0, alphas=ALPHAS):
    """Out-of-fold ridge predictions of `y`, the penalty chosen per fold by an inner
    cross-validation on that fold's training part; returns (predictions, chosen penalties)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    out, chosen = np.empty(len(y)), []
    for test in _folds(len(y), folds, seed):
        train = np.setdiff1d(np.arange(len(y)), test)
        best, best_err = alphas[0], math.inf
        if len(alphas) > 1:
            for alpha in alphas:
                err = 0.
                for inner in _folds(len(train), folds - 1, seed + 1):
                    fit_on = np.setdiff1d(np.arange(len(train)), inner)
                    model = _ridge(x[train[fit_on]], y[train[fit_on]], alpha)
                    err += float(((model(x[train[inner]]) - y[train[inner]]) ** 2).sum())
                if err < best_err:
                    best, best_err = alpha, err
        out[test] = _ridge(x[train], y[train], best)(x[test])
        chosen.append(float(best))
    return out, chosen


def _with_spread(pred, y, boot, rng):
    s = noise_corrected(pred, y)
    evs = []
    for _ in range(boot):
        idx = rng.integers(0, len(y), len(y))
        ev = noise_corrected(pred[idx], y[idx])['ev_true']
        if ev is not None:
            evs.append(ev)
    s['ev_true_se'] = float(np.std(evs, ddof=1)) if len(evs) > 1 else None
    return s


def summarize(records: list[dict], features, folds=5, boot=200, seed=0) -> dict:
    use = [i for i, r in enumerate(records)
           if r.get('branched') and r.get('complete') and not r.get('apart')
           and all(w.get('reason') != 'step_limit' for w in r['worlds'])]
    out = dict(states=len(records), branched=sum(bool(r.get('branched')) for r in records),
               over_before_branch=sum(bool(r.get('over')) for r in records),
               apart=sum(bool(r.get('apart')) for r in records),
               step_limit=sum(any(w.get('reason') == 'step_limit' for w in r.get('worlds', [])) for r in records),
               used=len(use))
    if len(use) < 2 * folds:
        return out
    recs = [records[i] for i in use]
    x = np.asarray(features, float)[use]
    hand = np.array([bool(r['hand']) for r in recs])
    out['hand_share'] = float(hand.mean())
    rng = np.random.default_rng(seed)
    for name, key, head_name, head_key in (('return', 'G', 'value head', 'value'), ('win', 'won', 'win head', 'winp')):
        y = np.array([[float(w[key]) for w in r['worlds']] for r in recs])
        head = np.array([float(r[head_key]) for r in recs])
        target = y.mean(1)
        affine, _ = ridge_cv(phase_features(head[:, None], hand), target, folds, seed, alphas=(1e-6,))
        refit, alphas = ridge_cv(phase_features(x, hand), target, folds, seed)
        base = noise_corrected(head, y)
        part = dict(spread=dict(within=base['within'], between=base['between'], ceiling=base['ceiling']))
        for label, pred in ((head_name, head), (head_name + ', affine refit', affine), ('refit on the state token', refit)):
            part[label] = _with_spread(pred, y, boot, rng)
        part['refit penalties'] = alphas
        part[head_name + ' by phase'] = {ph: noise_corrected(head[m], y[m]) for ph, m in (('hand', hand), ('build', ~hand))
                                         if m.sum() >= 3}
        out[name] = part
    return out


def run_batch(model, device, cfg, games, worlds, threads, branch_at=None, trained_steps=0, horizon=600):
    """Play `games` (deck, index) on `worlds` lanes each; returns (records, features, steps), the
    features being the state token the heads read at the branch, one row per game (NaN if the
    game ended before its branch step)."""
    import torch
    from balatro_ai.env import NativeEnv, native_options
    from balatro_ai.model import to_tensors
    from balatro_ai.reward_schedule import effective_progress_scale, transform_rewards

    # The training objective, exactly as the collector forms it (train.py; as in luck_probe.py).
    base = float(cfg.get('progress_reward_scale', 0.))
    objective = dict(native_scale=base, progress_scale=effective_progress_scale(cfg, trained_steps),
                     terminal_scale=float(cfg.get('terminal_reward_scale', 1.)),
                     progress_power=float(cfg.get('progress_reward_power', 1.)),
                     potential_shaping=bool(cfg.get('potential_shaping', True)))
    native_cfg = cfg.get('env', {})
    k = int(native_cfg.get('candidates', cfg.get('candidates', 64)))
    budget = int(native_cfg.get('preview_budget', cfg.get('preview_budget', 16)))
    max_steps = int(native_cfg.get('max_steps', cfg.get('max_steps', 1500)))
    n = worlds * len(games)
    env = NativeEnv(num_envs=n, num_threads=threads, seed=880302, stakes=[8], decks=list(DECKS),
                    max_steps=max_steps, candidates=k, preview_budget=budget, progress_reward_scale=base,
                    mask_free_moves=bool(cfg.get('mask_free_moves', False)), **native_options(cfg))
    seeds, publics, decks = [], [], []
    for deck, index in games:
        seeds += [seed_for('validation', deck, 8, index)] * worlds
        publics += [public_seed_for('validation', deck, 8, index)] * worlds
        decks += [deck] * worlds
    packet = env.reset_fixed(seeds, [8] * n, decks, public_seeds=publics)
    records = [dict(deck=deck, index=index, branched=False, over=False, apart=0,
                    at=int(branch_at[j]) if branch_at is not None else branch_step(deck, index, horizon),
                    worlds=[dict(done=False, G=0., steps=0) for _ in range(worlds)])
               for j, (deck, index) in enumerate(games)]
    first = games[0] if games else ('', 0)
    rng = np.random.default_rng(draw(f'HEADROOM_MOVES/{first[0]}/{first[1]}/{len(games)}', 1 << 62))
    # The state token the value heads read: the critic's when it is separate.
    norm = model.critic.final_norm if getattr(model, 'critic', None) is not None else model.final_norm
    store = {}
    hook = norm.register_forward_hook(lambda module, inputs, output: store.__setitem__('token', output[:, 0]))
    features = None
    try:
        steps = 0
        while not all(r['over'] or (r['branched'] and all(w['done'] for w in r['worlds'])) for r in records):
            steps += 1
            if steps > 2 * max_steps + 2:
                raise RuntimeError('a lane did not end')
            due = [g for g, r in enumerate(records) if not r['branched'] and not r['over'] and r['at'] == steps]
            if due:
                jobs = []
                for g in due:
                    c, rec = g * worlds, records[g]
                    jobs.append((c, c, None))
                    jobs += [(c, c + j, world_salt(rec['deck'], rec['index'], j)) for j in range(1, worlds)]
                env.scout_many(jobs)
                packet = env.observe()
            with torch.inference_mode():
                logits, value, win = model(to_tensors(packet, device))
                token = store['token'][[g * worlds for g in due]].float().cpu().numpy() if due else None
                width = int(store['token'].shape[1])
            logits, value = logits.float().cpu().numpy(), value.float().cpu().numpy()
            winp = 1 / (1 + np.exp(-win.float().cpu().numpy()))
            if features is None:
                features = np.full((len(games), width), np.nan, np.float32)
            mask = np.asarray(packet['mask'], bool)
            greedy = np.where(mask, logits, -np.inf).argmax(-1)
            actions = np.where(mask, logits + rng.gumbel(size=logits.shape), -np.inf).argmax(-1)
            meta, glob = np.asarray(packet['meta']), np.asarray(packet['global'])
            if due:
                for row, g in enumerate(due):
                    i = g * worlds
                    records[g].update(branched=True, phase=int(meta[i, 0]),
                                      hand=bool(int(meta[i, 0]) == int(model.tactical_phase)), ante=int(meta[i, 3]),
                                      branch_stage=int(np.rint(glob[i, 1111] * 24)),
                                      value=float(value[i]), winp=float(winp[i]))
                    features[g] = token[row]
            # Before the branch the worlds of a game are one game: they take lane 0's move,
            # and they must show the same frame (the same greedy move, as in the other probes).
            for g, rec in enumerate(records):
                if rec['branched'] or rec['over']:
                    continue
                c = g * worlds
                rec['apart'] += int((greedy[c:c + worlds] != greedy[c]).any())
                actions[c:c + worlds] = actions[c]
            current, packet = packet, env.step(actions)
            ended = {int(e['env']): e for e in packet.get('episodes', [])}
            rewards = transform_rewards(current, packet, **objective)[0].astype(float)
            for g, rec in enumerate(records):
                c = g * worlds
                if not rec['branched']:
                    if any(x in ended for x in range(c, c + worlds)):
                        rec['over'] = True                   # the game ended before its branch
                    continue
                for j, w in enumerate(rec['worlds']):
                    if w['done']:
                        continue
                    w['G'] += float(rewards[c + j])
                    w['steps'] += 1
                    if c + j in ended:
                        e = ended[c + j]
                        w.update(done=True, won=int(bool(e.get('won'))), stage=float(e.get('furthest_cleared', 0)),
                                 reason=e.get('reason'))
    finally:
        hook.remove()
        if hasattr(env, 'close'):
            env.close()
    for rec in records:
        rec['complete'] = rec['branched'] and all(w['done'] for w in rec['worlds'])
    return records, features, steps


def main(argv=None) -> int:
    import torch
    from balatro_ai.checkpoint import load_model_checkpoint

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--states', type=int, default=2048)
    parser.add_argument('--worlds', type=int, default=4)
    parser.add_argument('--lanes', type=int, default=1024)
    parser.add_argument('--index-start', type=int, default=65000)
    parser.add_argument('--horizon', type=int, default=600)
    parser.add_argument('--decks', nargs='*', default=list(DECKS))
    parser.add_argument('--threads', type=int, default=16)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args(argv)
    per_deck = math.ceil(args.states / len(args.decks))
    if args.index_start < 60000 or args.index_start + per_deck > 70000:
        raise SystemExit('validation seeds only (index 60000 to 69999; the test split from 70000 is sealed)')
    if args.worlds < 2:
        raise SystemExit('at least two worlds per state are needed')
    torch.set_num_threads(1)
    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else ('cpu' if args.device == 'auto' else args.device)
    model, state = load_model_checkpoint(args.checkpoint, device)
    model.eval()
    cfg = state.get('config', {})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    games = [(deck, args.index_start + i) for i in range(per_deck) for deck in args.decks][:args.states]
    per_batch = max(1, args.lanes // args.worlds)
    started = time.perf_counter()
    records, features = [], []
    with (out / 'states.jsonl').open('w', encoding='utf-8') as f:
        for start in range(0, len(games), per_batch):
            batch, feats, steps = run_batch(model, device, cfg, games[start:start + per_batch], args.worlds,
                                            args.threads, trained_steps=int(state.get('progress', {}).get('steps', 0)),
                                            horizon=args.horizon)
            for rec in batch:
                f.write(json.dumps(rec) + '\n')
            f.flush()
            records += batch
            features.append(feats)
            print(json.dumps(dict(batch=start // per_batch, states=len(batch), steps=steps,
                                  branched=sum(r['branched'] for r in batch), seconds=round(time.perf_counter() - started))),
                  flush=True)
    features = np.vstack(features)
    np.savez_compressed(out / 'features.npz', token=features)
    summary = summarize(records, features)
    summary.update(checkpoint=str(args.checkpoint), checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
                   worlds=args.worlds, index_start=args.index_start, horizon=args.horizon,
                   seconds=round(time.perf_counter() - started))
    (out / 'summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
