"""The frozen network's forward pass in NumPy: play and search without loading PyTorch.

    python -m balatro_ai.planning.numpy_policy export --checkpoint X.pt --out X.npz
    python -m balatro_ai.planning.numpy_policy check  --checkpoint X.pt --weights X.npz [--games 30]

Why: on the laptop a process that imports the CUDA build of PyTorch commits about 0.8 GB before it
does anything, and the training's memory peaks leave little room; a NumPy process with the same
network holds about 0.3 GB. ``export`` writes the checkpoint's weights and its config to one .npz
(the only step that needs PyTorch). ``NumpyPolicy`` then computes the same masked logits, value and
win logit as ``model.ActorCritic.forward`` for the shared-network architecture
(``entity_transformer_v1`` with the public inventory, optional effect table, discard what-if split,
MLP candidate scorer and feeding-choice head); checkpoints with a separate critic, privileged value
heads, categorical values, candidate attention or the public-arithmetic layer are refused.
``check`` plays games greedily and compares the two forward passes on every state
(``tests/test_numpy_policy.py`` does the same on small random networks).
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

SELECT_BLIND, DISCARD = 2, 1
UNSUPPORTED = ('critic.', 'privileged_', 'value_dist_', 'candidate_attention', 'inventory_counts', 'public_arithmetic',
               'hidden_')


def gelu_tanh(x):
    # 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))), with one temporary.
    t = x * x
    t *= x
    t *= np.float32(0.044715)
    t += x
    t *= np.float32(0.7978845608028654)
    np.tanh(t, out=t)
    t += np.float32(1.)
    t *= x
    t *= np.float32(0.5)
    return t


def linear(x, w, b=None):
    # One matrix product over all leading dimensions (a stacked product would call BLAS per slice).
    y = (x.reshape(-1, x.shape[-1]) @ w).reshape(x.shape[:-1] + (w.shape[1],))
    return y if b is None else y + b


def layer_norm(x, w, b, eps=1e-5):
    mean = x.mean(-1, keepdims=True)
    centered = x - mean
    var = (centered * centered).mean(-1, keepdims=True)
    return centered / np.sqrt(var + eps) * w + b


class NumpyPolicy:
    """Masked logits, value and win logit of a packet (the interface of ``worlds.Policy``)."""

    def __init__(self, weights, info, chunk=64):
        # Weight matrices of linear layers are kept transposed (input x output) and contiguous.
        self.w = {k: (np.ascontiguousarray(np.asarray(v, np.float32).T) if self.is_linear(k, v)
                      else np.asarray(v, np.float32)) for k, v in weights.items()}
        self.info = dict(info)
        self.config = self.info['config']
        self.heads = int(self.info['heads'])
        self.layers = int(self.info['layers'])
        self.tactical_phase = int(self.info['tactical_phase'])
        self.score_prior = float(self.info.get('score_prior', 0.))
        self.whatif_prior = float(self.info.get('whatif_prior', 0.))
        self.chunk = int(chunk)
        self.rows = 0

    @staticmethod
    def is_linear(name, value):
        embeddings = ("center.", "entity_type.", "position.", "card_codes.", "active_blind.", "upcoming_boss.", "phase.",
                      "stake.", "deck.", "action_type.")
        return name.endswith(".weight") and np.ndim(value) == 2 and not name.startswith(embeddings)

    @classmethod
    def load(cls, path, chunk=64):
        data = np.load(path, allow_pickle=False)
        info = json.loads(str(data['__info__']))
        return cls({k: data[k] for k in data.files if k != '__info__'}, info, chunk)

    def has(self, name):
        return name in self.w

    def __call__(self, packet, rows=None):
        n = len(packet['mask'])
        index = np.arange(n) if rows is None else np.asarray(rows)
        logits = np.full((n, packet['mask'].shape[1]), -np.inf, np.float32)
        value, win = np.zeros(n, np.float32), np.zeros(n, np.float32)
        for start in range(0, len(index), self.chunk):
            part = index[start:start + self.chunk]
            lg, v, w = self.forward({k: np.asarray(packet[k])[part] for k in ('global', 'entities', 'inventory',
                                                                                'candidates', 'mask', 'meta') if k in packet})
            logits[part], value[part], win[part] = lg, v, w
        self.rows += len(index)
        return logits, value, win

    def encode_inventory(self, inventory):
        w = self.w
        inventory = np.where(inventory[:, :, 6:7] > 0, inventory, 0.).astype(np.float32)
        centers = w['center.weight']
        center = np.clip(inventory[:, :, 0].astype(np.int64), 0, len(centers) - 1)
        group = centers[center] + linear(inventory[:, :, 5:6], w['inventory_bonus.weight'], w['inventory_bonus.bias'])
        for name, col, scale in (('rank', 1, 14), ('suit', 2, 4), ('edition', 3, 4), ('seal', 4, 4)):
            code = np.clip(np.rint(inventory[:, :, col] * scale).astype(np.int64), 0, scale)
            group = group + w[f'card_codes.{name}.weight'][code]
        group = linear(gelu_tanh(linear(group, w['inventory_group.0.weight'], w['inventory_group.0.bias'])),
                       w['inventory_group.2.weight'], w['inventory_group.2.bias'])
        counts = inventory[:, :, 6:8]
        pooled = np.einsum('bgc,bgw->bcw', counts, group).reshape(len(group), -1)
        return linear(np.concatenate((pooled, counts.sum(1)), -1), w['inventory_pool.weight'])

    def attention(self, x, allowed, i):
        w = self.w
        batch, length, width = x.shape
        d = width // self.heads
        qkv = linear(layer_norm(x, w[f'blocks.{i}.norm1.weight'], w[f'blocks.{i}.norm1.bias']),
                     w[f'blocks.{i}.qkv.weight'], w[f'blocks.{i}.qkv.bias'])
        qkv = qkv.reshape(batch, length, 3, self.heads, d).transpose(2, 0, 3, 1, 4)       # [3, B, H, L, d]
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = (q @ k.transpose(0, 1, 3, 2)) / np.float32(np.sqrt(d))
        scores = np.where(allowed[:, None, None, :], scores, -np.inf)
        scores = scores - scores.max(-1, keepdims=True)
        att = np.exp(scores)
        att /= att.sum(-1, keepdims=True)
        z = (att @ v).transpose(0, 2, 1, 3).reshape(batch, length, width)
        x = x + linear(z, w[f'blocks.{i}.out.weight'], w[f'blocks.{i}.out.bias'])
        h = layer_norm(x, w[f'blocks.{i}.norm2.weight'], w[f'blocks.{i}.norm2.bias'])
        return x + linear(gelu_tanh(linear(h, w[f'blocks.{i}.ff.0.weight'], w[f'blocks.{i}.ff.0.bias'])),
                          w[f'blocks.{i}.ff.2.weight'], w[f'blocks.{i}.ff.2.bias'])

    def forward(self, obs):
        w = self.w
        glob = np.asarray(obs['global'], np.float32)[:, :w['global_token.weight'].shape[0]]
        cand = np.asarray(obs['candidates'], np.float32)[:, :, :w['action_attrs.weight'].shape[0] + 7]
        mask = np.asarray(obs['mask'], bool)
        ent = np.asarray(obs['entities'], np.float32)
        used = np.flatnonzero((ent[:, :, 0] != 0).any(0))
        ent = ent[:, :max(1, int(used[-1]) + 1 if len(used) else 1)]
        batch = len(ent)
        # State encoding (model._encode_state).
        kind = np.clip(ent[:, :, 0].astype(np.int64), 0, 15)
        center = np.clip(ent[:, :, 1].astype(np.int64), 0, len(w['center.weight']) - 1)
        pos = np.clip(ent[:, :, 2].astype(np.int64), 0, len(w['position.weight']) - 1)
        entity = (w['center.weight'][center] + w['entity_type.weight'][kind] + w['position.weight'][pos]
                  + linear(ent[:, :, 3:], w['entity_attrs.weight'], w['entity_attrs.bias']))
        if self.has('effect.weight'):
            entity = entity + linear(w['effects'][center], w['effect.weight'])
        for name, col, scale in (('rank', 3, 14), ('suit', 4, 4), ('edition', 10, 4), ('seal', 11, 4)):
            if ent.shape[2] > col:
                code = np.clip(np.rint(ent[:, :, col] * scale).astype(np.int64), 0, scale)
                entity = entity + w[f'card_codes.{name}.weight'][code]
        token = linear(glob, w['global_token.weight'], w['global_token.bias'])
        if self.has('inventory_pool.weight'):
            inventory = np.asarray(obs['inventory'], np.float32)
            used = np.flatnonzero((inventory[:, :, 6] != 0).any(0))
            token = token + self.encode_inventory(inventory[:, :max(1, int(used[-1]) + 1 if len(used) else 1)])
        if glob.shape[-1] > 252:
            ids = np.clip(np.rint(32 * glob[:, 251:253]).astype(np.int64), 0, 32)
            token = token + w['active_blind.weight'][ids[:, 0]] + w['upcoming_boss.weight'][ids[:, 1]]
        meta = np.asarray(obs['meta'], np.float32)
        phase = np.clip(meta[:, 0].astype(np.int64), 0, 7)
        token = (token + w['phase.weight'][phase] + w['stake.weight'][np.clip(meta[:, 1].astype(np.int64), 0, 8)]
                 + w['deck.weight'][np.clip(meta[:, 2].astype(np.int64), 0, 15)])
        allowed = np.concatenate((np.ones((batch, 1), bool), kind != 0), 1)
        x = np.concatenate((token[:, None], entity), 1).astype(np.float32)
        for i in range(self.layers):
            x = self.attention(x, allowed, i)
        x = layer_norm(x, w['final_norm.weight'], w['final_norm.bias'])
        # Candidates (model.actor_outputs).
        ctx = x[:, 0]
        entities = x[:, 1:] * allowed[:, 1:, None]
        count = entities.shape[1]
        refs = cand[:, :, 1:7].astype(np.int64)
        safe = np.clip(refs, 0, count - 1)
        valid = (refs >= 0) & (refs < count)
        rows = np.arange(batch)[:, None, None]
        gathered = entities[rows, safe] * valid[..., None]                                  # [B, C, 6, W]
        selected = np.einsum('bcsw,sw->bcw', gathered[:, :, 1:], w['slots'])
        selected_pos = pos[rows, safe[:, :, 1:]].astype(np.float32)
        chosen = valid[:, :, 1:]
        n = chosen.sum(-1)
        first = selected_pos[:, :, 0] * chosen[:, :, 0]
        last = np.take_along_axis(selected_pos, np.clip(n - 1, 0, None)[..., None], -1)[..., 0] * (n > 0)
        order = np.stack((n / 5, first / 16, last / 16), -1).astype(np.float32)
        kinds = cand[:, :, 0].astype(np.int64)
        attrs = cand[:, :, 7:]
        split = self.has('discard_attrs.weight')
        if split:
            discard = (kinds == DISCARD)[..., None]
            whatif = cand[:, :, 40:48]
            zero = np.zeros_like(whatif)
            attrs = np.concatenate((attrs[:, :, :33], np.where(discard, zero, whatif), attrs[:, :, 41:]), -1)
        action = w['action_type.weight'][np.clip(kinds, 0, 31)] + linear(attrs, w['action_attrs.weight'], w['action_attrs.bias'])
        if split:
            action = action + linear(np.where(discard, whatif, zero), w['discard_attrs.weight'], w['discard_attrs.bias'])
        parts = np.concatenate((action, gathered[:, :, 0], selected, order), -1).astype(np.float32)
        if self.has('candidate_mlp.0.weight'):
            both = np.concatenate((parts, np.broadcast_to(ctx[:, None], parts.shape[:2] + ctx.shape[-1:])), -1)
            c = linear(gelu_tanh(linear(both, w['candidate_mlp.0.weight'], w['candidate_mlp.0.bias'])),
                       w['candidate_mlp.2.weight'], w['candidate_mlp.2.bias'])
        else:
            c = linear(parts, w['candidate.weight'], w['candidate.bias']) + ctx[:, None]
        c = np.tanh(c)
        hand = phase == self.tactical_phase
        logits = np.where(hand[:, None], linear(c, w['policy_hand.weight'], w['policy_hand.bias'])[..., 0],
                          linear(c, w['policy_macro.weight'], w['policy_macro.bias'])[..., 0])
        if self.score_prior:
            logits = logits + self.score_prior * cand[:, :, 7] * np.clip(cand[:, :, 10], 0, 1)
        if self.whatif_prior:
            logits = logits + self.whatif_prior * cand[:, :, 40] * np.clip(cand[:, :, 41], -1, 1)
        if self.has('choice.weight'):
            select = (kinds == SELECT_BLIND) & mask
            fed, plain = select & valid[:, :, 0], select & ~valid[:, :, 0]
            base = np.where(plain, logits, 0.).sum(-1, keepdims=True)
            share = np.log(np.maximum(fed.sum(-1, keepdims=True), 1).astype(np.float32))
            logits = np.where(fed, base + linear(c, w['choice.weight'], w['choice.bias'])[..., 0] - share, logits)
        value = np.where(hand, linear(ctx, w['value_hand.weight'], w['value_hand.bias'])[..., 0],
                         linear(ctx, w['value_macro.weight'], w['value_macro.bias'])[..., 0])
        win = linear(ctx, w['win.weight'], w['win.bias'])[..., 0]
        return np.where(mask, logits, -np.inf).astype(np.float32), value.astype(np.float32), win.astype(np.float32)


def export_state(model, config):
    """(weights, info) of a loaded ``ActorCritic`` for ``NumpyPolicy``; refuses what it does not compute."""
    state = {k: v.detach().cpu().float().numpy() for k, v in model.state_dict().items()}
    for key in state:
        if key.startswith(UNSUPPORTED):
            raise NotImplementedError(f'NumpyPolicy does not compute {key}')
    if getattr(model, 'effect', None) is not None:
        state['effects'] = model.effects.detach().cpu().float().numpy()
    info = dict(heads=model.blocks[0].heads, layers=len(model.blocks), tactical_phase=int(model.tactical_phase),
                score_prior=float(model.score_prior), whatif_prior=float(model.whatif_prior), config=dict(config))
    return state, info


def export(checkpoint, out):
    from balatro_ai.checkpoint import load_model_checkpoint

    model, state = load_model_checkpoint(checkpoint, 'cpu')
    weights, info = export_state(model, state['config'])
    info['checkpoint'] = str(checkpoint)
    np.savez(out, __info__=np.array(json.dumps(info)), **weights)
    return info


def check(checkpoint, weights, games=30, threads=2):
    """Play ``games`` greedily (by the PyTorch network) and compare both networks on every state."""
    import torch
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.env import NativeEnv
    from balatro_ai.evaluation_utils import DECKS, public_seed_for, seed_for
    from balatro_ai.planning.courtesy import must_leave
    from balatro_ai.planning.worlds import Policy, env_kwargs

    torch.set_num_threads(2)
    model, state = load_model_checkpoint(checkpoint, 'cpu')
    reference, ours = Policy(model, 'cpu', chunk=64), NumpyPolicy.load(weights)
    decks = [DECKS[i % len(DECKS)] for i in range(games)]
    env = NativeEnv(num_envs=games, seed=880301, **env_kwargs(state['config'], threads))
    packet = env.reset_fixed([seed_for('validation', d, 8, 62090 + i) for i, d in enumerate(decks)], [8] * games, decks,
                             public_seeds=[public_seed_for('validation', d, 8, 62090 + i) for i, d in enumerate(decks)])
    finished = np.zeros(games, bool)
    worst = dict(logits=0., value=0., win=0.)
    states = different = 0
    while not finished.all():
        must_leave()
        live = np.flatnonzero(~finished)
        a, b = reference(packet, live), ours(packet, live)
        legal = np.asarray(packet['mask'], bool)[live]
        with np.errstate(invalid="ignore"):         # illegal moves are -inf in both
            worst['logits'] = max(worst['logits'], float(np.abs(np.where(legal, a[0][live] - b[0][live], 0.)).max()))
        worst['value'] = max(worst['value'], float(np.abs(a[1][live] - b[1][live]).max()))
        worst['win'] = max(worst['win'], float(np.abs(a[2][live] - b[2][live]).max()))
        different += int((a[0][live].argmax(1) != b[0][live].argmax(1)).sum())
        states += len(live)
        actions = np.where(~finished, a[0].argmax(1), np.asarray(packet['mask'], bool).argmax(1))
        packet = env.step(actions.tolist())
        for episode in packet['episodes']:
            finished[int(episode['env'])] = True
    return dict(states=states, different_moves=different, **{f'largest_{k}_difference': v for k, v in worst.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    e = sub.add_parser('export')
    e.add_argument('--checkpoint', required=True)
    e.add_argument('--out', required=True)
    c = sub.add_parser('check')
    c.add_argument('--checkpoint', required=True)
    c.add_argument('--weights', required=True)
    c.add_argument('--games', type=int, default=30)
    args = parser.parse_args(argv)
    if args.command == 'export':
        info = export(args.checkpoint, args.out)
        print(json.dumps({k: v for k, v in info.items() if k != 'config'}))
    else:
        print(json.dumps(check(args.checkpoint, args.weights, args.games)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
