"""A win-probability head fitted offline on a frozen network (for the live win display).

    python -m balatro_ai.experiments.win_head_fit --checkpoint X.pt --out runs/win-head-fit/NAME
        --headroom runs/critic-headroom/NAME [--lanes 1024] [--steps 3000] [--keep 0.03125]
        [--from-data runs/win-head-fit/OTHER/collected.npz] [--hidden 256] [--epochs 30]

Why: the critic headroom probe found the trained win head well short of what its own state
token supports (a ridge refit on 312 states beat it by 0.12 of explained variance against the
true value). The head learns only from the outcome reservoir: four states of each finished
game, one of them always the opening, at most 1,024 labels an update, seen once, at loss
weight 0.1.

How: the frozen policy plays gold-stake games from the engine's own training-style seeds (never
the validation or test seeds), sampling its moves as training does. A random share `keep` of all
states is kept with the state token the heads read; when a game ends, its kept states get its
outcome. A logistic regression on the token (one set of weights per phase, as the two value
heads) is fitted, its penalty chosen on held-out games, and so is a recalibration of the
trained head's own logit (Platt scaling), and a small network (one hidden layer) on the token
and the phase, to see whether a reading that is not linear finds more. All are then scored,
with the trained head, on the headroom probe's states against their low-noise true win chance
(`noise_corrected`), so the fit never scores on games it saw. The kept states are saved (collected.npz) so that a later
fit can reuse them. Nothing here changes the checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from balatro_ai.evaluation_utils import DECKS
from balatro_ai.experiments.critic_headroom import noise_corrected, phase_features

PENALTIES = (1., 10., 100., 1e3, 1e4)


def _sigmoid(x):
    return 1. / (1. + np.exp(-np.clip(x, -40., 40.)))


def fit_logistic(x, y, penalty, iters=30):
    """L2-penalised logistic regression by Newton steps on standardised features (the intercept
    is not penalised); returns the parameters `predict_logit` needs."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    mu, sd = x.mean(0), x.std(0)
    sd = np.where(sd > 0, sd, 1.)
    z = np.hstack([np.ones((len(x), 1)), (x - mu) / sd])
    p0 = float(np.clip(y.mean(), 1e-4, 1 - 1e-4))
    w = np.zeros(z.shape[1])
    w[0] = np.log(p0 / (1 - p0))
    pen = penalty * np.eye(z.shape[1])
    pen[0, 0] = 0.
    for _ in range(iters):
        p = _sigmoid(z @ w)
        grad = z.T @ (p - y) + pen @ w
        hess = (z * (p * (1 - p))[:, None]).T @ z + pen + 1e-9 * np.eye(z.shape[1])
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return dict(mu=mu, sd=sd, w=w, penalty=float(penalty))


def predict_logit(params, x):
    return params['w'][0] + ((np.asarray(x, float) - params['mu']) / params['sd']) @ params['w'][1:]


def log_loss(logit, y):
    p = np.clip(_sigmoid(logit), 1e-7, 1 - 1e-7)
    y = np.asarray(y, float)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def choose_and_fit(x, y, game, penalties=PENALTIES, held_share=.1, seed=0):
    """Pick the penalty on held-out games (whole games, since a game's states share one
    outcome), then refit on everything; returns (params, held-out log loss per penalty)."""
    game = np.asarray(game)
    ids = np.unique(game)
    held_ids = np.random.default_rng(seed).choice(ids, max(1, int(len(ids) * held_share)), replace=False)
    held = np.isin(game, held_ids)
    losses = {}
    for pen in penalties:
        params = fit_logistic(x[~held], y[~held], pen)
        losses[float(pen)] = log_loss(predict_logit(params, x[held]), y[held])
    best = min(losses, key=losses.get)
    return fit_logistic(x, y, best), losses


def fit_mlp(x, y, game, hidden=256, epochs=30, batch=1024, lr=1e-3, weight_decay=1e-4,
            held_share=.1, seed=0, device='cpu'):
    """A small network (one hidden ReLU layer) on standardised features, trained with AdamW on
    log loss. Whole games are held out; the epoch with the lowest held-out log loss is kept.
    Returns (the network and what `predict_mlp` needs, held-out log loss per epoch)."""
    import torch
    x, y, game = np.asarray(x, np.float32), np.asarray(y, np.float32), np.asarray(game)
    ids = np.unique(game)
    held_games = np.random.default_rng(seed).choice(ids, max(1, int(len(ids) * held_share)), replace=False)
    held = np.isin(game, held_games)
    mu, sd = x[~held].mean(0), x[~held].std(0)
    sd = np.where(sd > 0, sd, 1.).astype(np.float32)
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], hidden), torch.nn.ReLU(),
                              torch.nn.Linear(hidden, 1)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    xt = torch.as_tensor((x[~held] - mu) / sd, device=device)
    yt = torch.as_tensor(y[~held], device=device)
    xh = torch.as_tensor((x[held] - mu) / sd, device=device)
    losses, best, best_state, best_epoch = [], np.inf, None, 0
    for epoch in range(epochs):
        net.train()
        order = torch.randperm(len(xt), device=device)
        for i in range(0, len(xt), batch):
            idx = order[i:i + batch]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(xt[idx]).squeeze(-1), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            held_loss = log_loss(net(xh).squeeze(-1).double().cpu().numpy(), y[held])
        losses.append(held_loss)
        if held_loss < best:
            best, best_epoch = held_loss, epoch
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    return dict(net=net, mu=mu, sd=sd, hidden=int(hidden), epoch=int(best_epoch), held_games=held_games,
                device=device), losses


def predict_mlp(model, x):
    import torch
    z = torch.as_tensor((np.asarray(x, np.float32) - model['mu']) / model['sd'], device=model['device'])
    with torch.no_grad():
        return model['net'](z).squeeze(-1).double().cpu().numpy()


def save_data(path, data, games):
    """The collected states, the token as float16 (about 50 MB for 90,000 states of width 256)."""
    np.savez_compressed(path, games=np.int64(games), **{k: (v.astype(np.float16) if k == 'token' else v)
                                                        for k, v in data.items()})


def load_data(path):
    with np.load(path) as f:
        data = {k: (f[k].astype(np.float32) if k == 'token' else f[k]) for k in f.files if k != 'games'}
        return data, int(f['games'])


def collect(model, device, cfg, lanes, steps, keep, threads, seed=880303):
    """Play `steps` steps on `lanes` lanes; returns tokens, hand flags, the head's win logits,
    outcomes and game ids of the kept states of every game that ended in the window."""
    import torch
    from balatro_ai.env import NativeEnv, native_options
    from balatro_ai.model import to_tensors

    native_cfg = cfg.get('env', {})
    k = int(native_cfg.get('candidates', cfg.get('candidates', 64)))
    budget = int(native_cfg.get('preview_budget', cfg.get('preview_budget', 16)))
    max_steps = int(native_cfg.get('max_steps', cfg.get('max_steps', 1500)))
    env = NativeEnv(num_envs=lanes, num_threads=threads, seed=seed, stakes=[8], decks=list(DECKS),
                    max_steps=max_steps, candidates=k, preview_budget=budget,
                    progress_reward_scale=float(cfg.get('progress_reward_scale', 0.)),
                    mask_free_moves=bool(cfg.get('mask_free_moves', False)), **native_options(cfg))
    norm = model.critic.final_norm if getattr(model, 'critic', None) is not None else model.final_norm
    store = {}
    hook = norm.register_forward_hook(lambda module, inputs, output: store.__setitem__('token', output[:, 0]))
    rng = np.random.default_rng(seed)
    pending = [[] for _ in range(lanes)]
    game_of = np.arange(lanes)
    next_game = lanes
    rows = dict(token=[], hand=[], logit=[], won=[], game=[], stage=[])
    ended_games = 0
    try:
        packet = env.reset()
        for _ in range(steps):
            kept = np.flatnonzero(rng.random(lanes) < keep)
            with torch.inference_mode():
                logits, _, win = model(to_tensors(packet, device))
                token = store['token'][kept].float().cpu().numpy() if len(kept) else None
            logits, win = logits.float().cpu().numpy(), win.float().cpu().numpy()
            mask = np.asarray(packet['mask'], bool)
            actions = np.where(mask, logits + rng.gumbel(size=logits.shape), -np.inf).argmax(-1)
            phase = np.asarray(packet['meta'])[:, 0].astype(int)
            for row, i in enumerate(kept):
                pending[i].append((token[row], bool(phase[i] == int(model.tactical_phase)), float(win[i])))
            packet = env.step(actions)
            for e in packet.get('episodes', []):
                i = int(e['env'])
                if e.get('reason') != 'step_limit':
                    for tok, hand, logit in pending[i]:
                        rows['token'].append(tok)
                        rows['hand'].append(hand)
                        rows['logit'].append(logit)
                        rows['won'].append(int(bool(e.get('won'))))
                        rows['game'].append(int(game_of[i]))
                        rows['stage'].append(float(e.get('furthest_cleared', 0)))
                    ended_games += 1
                pending[i] = []
                game_of[i], next_game = next_game, next_game + 1
    finally:
        hook.remove()
        if hasattr(env, 'close'):
            env.close()
    data = {key: np.asarray(val) for key, val in rows.items()}
    if not len(data['token']):
        data['token'] = np.zeros((0, 1), np.float32)
    return data, ended_games


def score_on_headroom(headroom: Path, predictors: dict) -> dict:
    """`predictors`: name -> function(token [n, d], hand [n], head logit [n]) -> win logit."""
    recs = [json.loads(line) for line in (headroom / 'states.jsonl').open(encoding='utf-8')]
    token = np.load(headroom / 'features.npz')['token']
    use = [i for i, r in enumerate(recs) if r.get('branched') and r.get('complete') and not r.get('apart')
           and all(w.get('reason') != 'step_limit' for w in r['worlds'])]
    recs, token = [recs[i] for i in use], token[use].astype(float)
    hand = np.array([bool(r['hand']) for r in recs])
    winp = np.clip(np.array([float(r['winp']) for r in recs]), 1e-7, 1 - 1e-7)
    head_logit = np.log(winp / (1 - winp))
    y = np.array([[float(w['won']) for w in r['worlds']] for r in recs])
    out = {}
    rng = np.random.default_rng(0)
    preds = {name: _sigmoid(f(token, hand, head_logit)) for name, f in predictors.items()}
    base = preds.get('trained head')
    for name, p in preds.items():
        s = noise_corrected(p, y)
        s['by phase'] = {ph: noise_corrected(p[m], y[m])['ev_true'] for ph, m in (('hand', hand), ('build', ~hand))}
        if base is not None and name != 'trained head':
            diffs = []
            for _ in range(500):
                i = rng.integers(0, len(y), len(y))
                a, b = noise_corrected(p[i], y[i])['ev_true'], noise_corrected(base[i], y[i])['ev_true']
                if a is not None and b is not None:
                    diffs.append(a - b)
            s['minus trained head'] = [float(np.mean(diffs)), *map(float, np.percentile(diffs, [2.5, 97.5]))]
        out[name] = s
    return out


def main(argv=None) -> int:
    import torch
    from balatro_ai.checkpoint import load_model_checkpoint

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--headroom', required=True, help='a critic_headroom output folder of the same checkpoint')
    parser.add_argument('--lanes', type=int, default=1024)
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--keep', type=float, default=1 / 32)
    parser.add_argument('--threads', type=int, default=16)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--from-data', help='reuse the states another run saved (its collected.npz) instead of playing')
    parser.add_argument('--hidden', type=int, default=256, help="the small network's hidden width")
    parser.add_argument('--epochs', type=int, default=30)
    args = parser.parse_args(argv)
    headroom = Path(args.headroom)
    sha = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
    probe = json.loads((headroom / 'summary.json').read_text(encoding='utf-8'))
    if probe.get('checkpoint_sha256') != sha:
        raise SystemExit('the headroom states were measured on another checkpoint')
    torch.set_num_threads(1)
    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else ('cpu' if args.device == 'auto' else args.device)
    model, state = load_model_checkpoint(args.checkpoint, device)
    model.eval()
    cfg = state.get('config', {})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if args.from_data:
        data, games = load_data(args.from_data)
    else:
        data, games = collect(model, device, cfg, args.lanes, args.steps, args.keep, args.threads)
        save_data(out / 'collected.npz', data, games)
    collected = round(time.perf_counter() - started)
    print(json.dumps(dict(states=int(len(data['won'])), games=games, seconds=collected)), flush=True)
    x = phase_features(data['token'], data['hand'])
    fit, losses = choose_and_fit(x, data['won'], data['game'])
    platt, platt_losses = choose_and_fit(phase_features(data['logit'][:, None], data['hand']), data['won'], data['game'],
                                         penalties=(1e-3,))
    np.savez_compressed(out / 'win-head.npz', mu=fit['mu'], sd=fit['sd'], w=fit['w'], penalty=fit['penalty'],
                        platt_mu=platt['mu'], platt_sd=platt['sd'], platt_w=platt['w'])
    with_hand = lambda t, h: np.hstack([t, np.asarray(h, np.float32)[:, None]])
    mlp, mlp_losses = fit_mlp(with_hand(data['token'], data['hand']), data['won'], data['game'],
                              hidden=args.hidden, epochs=args.epochs, device=device)
    torch.save(dict(state=mlp['net'].state_dict(), mu=mlp['mu'], sd=mlp['sd'], hidden=mlp['hidden'],
                    epoch=mlp['epoch']), out / 'win-head-mlp.pt')
    scores = score_on_headroom(headroom, {
        'trained head': lambda t, h, l: l,
        'trained head, Platt-recalibrated': lambda t, h, l: predict_logit(platt, phase_features(l[:, None], h)),
        'logistic fit on the token': lambda t, h, l: predict_logit(fit, phase_features(t, h)),
        'small network on the token': lambda t, h, l: predict_mlp(mlp, with_hand(t, h)),
    })
    summary = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=sha, headroom=str(headroom),
                   states=int(len(data['won'])), games=games, win_rate=float(data['won'].mean()),
                   hand_share=float(data['hand'].mean()), held_out_log_loss=losses, chosen_penalty=fit['penalty'],
                   held_out_log_loss_platt=platt_losses, held_out_log_loss_mlp=mlp_losses,
                   mlp=dict(hidden=mlp['hidden'], epochs=args.epochs, chosen_epoch=mlp['epoch']),
                   from_data=args.from_data, scores_on_headroom_states=scores,
                   lanes=args.lanes, steps=args.steps, keep=args.keep,
                   seconds=round(time.perf_counter() - started), collect_seconds=collected)
    (out / 'summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
