"""Test-time search over imagined worlds, with native lanes.

At a decision, the search compares the policy's top candidates. Each is played in the same few
imagined worlds (``NativeEnv.imagine_from``: worlds the player could be in, built from public
information only, their hidden parts -- the luck to come, the order of the draw pile, face-down
cards -- drawn at random): the candidate first, then ``depth - 1`` greedy moves of the policy. A
world scores the rewards met on the way (the training objective's own rewards,
``reward_schedule.transform_rewards`` with the checkpoint's reward settings) plus, where it stops,
the value head's estimate (``leaf='value'``) or, with ``leaf='win'``, the win head's probability
(a run that ended on the way counts 1 or 0). The candidate with the best mean over the worlds is
played; the policy's own choice is kept unless another beats it by more than ``margin``.

Nothing hidden reaches the search: the worlds are built from the public view and the lane's public
reconstruction (``Slot::imagine``, native tests ``imagine_tests``), every candidate of a decision
meets the same worlds (a paired comparison), and the policy playing in them sees only their public
frames, as in a real run.

Cost per searched decision: ``top_k * worlds`` lanes stepped ``depth`` times. ``threshold`` limits
the search to decisions where the policy is unsure (its top probability below the threshold).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class SearchSettings:
    top_k: int = 4
    worlds: int = 4
    depth: int = 6
    leaf: str = 'value'          # 'value' or 'win'
    margin: float = 0.0
    agree: float = 0.0           # and only if it beats the policy's move in at least this share of the worlds
    threshold: float = 1.01      # search when the policy's top probability is below this (1.01: always)
    seed: int = 0

    def __post_init__(self):
        if self.top_k < 1 or self.worlds < 1 or self.depth < 1:
            raise ValueError('top_k, worlds and depth must be at least 1')
        if self.leaf not in ('value', 'win'):
            raise ValueError("leaf must be 'value' or 'win'")


@dataclass
class SearchStats:
    decisions: int = 0           # decisions seen
    searched: int = 0            # decisions searched
    changed: int = 0             # searched decisions where another move than the policy's was played
    world_steps: int = 0         # imagined lane steps
    by_type: dict = field(default_factory=dict)   # changed decisions by candidate type of the policy's move


def reward_settings(config):
    """The reward transform the trainer applies (train.py, collect)."""
    scale = float(config.get('progress_reward_scale', 0.))
    return dict(native_scale=scale, progress_scale=scale,
                terminal_scale=float(config.get('terminal_reward_scale', 1.)),
                progress_power=float(config.get('progress_reward_power', 1.)),
                potential_shaping=bool(config.get('potential_shaping', True)))


def _salt(seed, call, lane, world):
    x = (seed * 0x9E3779B1 + call * 0x85EBCA77 + lane * 0xC2B2AE3D + world * 0x27D4EB2F) & 0xFFFFFFFFFFFF
    return int(x) or 1


class NativeSearch:
    """Search for the lanes of one playing env. ``roots`` is the most lanes searched at once."""

    def __init__(self, model, config, env_kwargs, roots, settings=None, device='cpu', precision='fp32', threads=8):
        from balatro_ai.env import NativeEnv

        self.model = model
        self.settings = settings or SearchSettings()
        self.device, self.precision = device, precision
        self.reward = reward_settings(config)
        self.roots = int(roots)
        self.per_root = self.settings.top_k * self.settings.worlds
        self.world = NativeEnv(num_envs=self.roots * self.per_root, num_threads=threads, seed=880303, **env_kwargs)
        self.world.reset()
        self.stats = SearchStats()
        self.calls = 0

    def forward(self, packet):
        """Masked logits, value and win logit of the model on a packet."""
        from balatro_ai.experiments.macro_rules import legacy_inputs
        from balatro_ai.model import to_tensors
        from balatro_ai.performance import policy_forward

        obs = to_tensors(packet, self.device)
        with torch.inference_mode():
            logits, value, win = policy_forward(self.model, legacy_inputs(self.model, obs), self.precision)
        return logits, value, win

    def candidates(self, logits, legal):
        """The policy's top ``top_k`` legal moves of each lane, best first (padded with the best)."""
        order = np.argsort(-logits, axis=1, kind='stable')[:, :self.settings.top_k]
        best = order[:, :1]
        ok = np.take_along_axis(legal, order, axis=1)
        return np.where(ok, order, best)

    def act(self, env, packet, logits, live=None):
        """The moves to play in ``env`` (whose current packet is ``packet`` and policy logits
        ``logits``): the search's choice where it searched, else the policy's greedy move."""
        s = self.settings
        lg = logits.detach().float().cpu().numpy() if torch.is_tensor(logits) else np.asarray(logits, np.float32)
        legal = np.asarray(packet['mask'], bool)
        n = len(lg)
        live = np.ones(n, bool) if live is None else np.asarray(live, bool)
        greedy = lg.argmax(1)
        actions = greedy.copy()
        shifted = np.where(legal, lg - lg.max(1, keepdims=True), -np.inf)
        probs = np.exp(shifted)
        probs /= probs.sum(1, keepdims=True)
        searchable = live & (legal.sum(1) > 1) & (probs.max(1) < s.threshold)
        self.stats.decisions += int(live.sum())
        roots = np.flatnonzero(searchable)
        self.last_roots = roots
        if len(roots) == 0:
            return actions
        if len(roots) > self.roots:
            raise ValueError(f'{len(roots)} lanes to search, room for {self.roots}')
        K, W = s.top_k, s.worlds
        cand = self.candidates(lg, legal)
        size = self.world.num_envs
        first = np.zeros(size, np.int64)
        used = np.zeros(size, bool)
        jobs = []
        for b, i in enumerate(roots):
            for c in range(K):
                for w in range(W):
                    dst = (b * K + c) * W + w
                    jobs.append((int(i), dst, _salt(s.seed, self.calls, int(i), w)))
                    first[dst] = cand[i, c]
                    used[dst] = True
        self.calls += 1
        self.world.imagine_from(env, jobs)
        p = self.world.observe()
        # Unused lanes take any legal move (their results are never read).
        first[~used] = np.asarray(p['mask'], bool)[~used].argmax(1)
        total = self._roll(p, first, used).reshape(-1)[:len(roots) * K * W].reshape(len(roots), K, W)
        scores = total.mean(2)
        # The share of the (paired) worlds in which a candidate beats the policy's own move.
        beats = (total > total[:, :1, :]).mean(2)
        for b, i in enumerate(roots):
            fair = (scores[b] - scores[b, 0] > s.margin) & (beats[b] >= s.agree)
            fair[0] = True
            best = int(np.where(fair, scores[b], -np.inf).argmax())
            if best != 0:
                actions[i] = cand[i, best]
                self.stats.changed += 1
                kind = int(packet['candidates'][i, cand[i, 0], 0])
                self.stats.by_type[kind] = self.stats.by_type.get(kind, 0) + 1
        self.stats.searched += len(roots)
        return actions

    def _roll(self, p, first, used):
        """Play every world lane: ``first`` then greedy moves; the score of each lane."""
        from balatro_ai.reward_schedule import transform_rewards

        s = self.settings
        size = len(first)
        ret = np.zeros(size, np.float64)
        alive = used.copy()
        ended = np.zeros(size, bool)
        won = np.zeros(size, np.float64)
        act = first
        for d in range(s.depth):
            if d > 0:
                logits, _, _ = self.forward(p)
                act = logits.argmax(-1).cpu().numpy()
            nxt = self.world.step(act.tolist())
            self.stats.world_steps += int(alive.sum())
            reward, _ = transform_rewards(p, nxt, **self.reward)
            ret += np.where(alive, reward, 0.)
            for episode in nxt['episodes']:
                j = int(episode['env'])
                if alive[j]:
                    alive[j] = False
                    ended[j] = True
                    won[j] = 1. if episode.get('won') and episode.get('reason') == 'win' else 0.
            p = nxt
            if not alive.any():
                break
        if s.leaf == 'value':
            leaf = self.forward(p)[1].float().cpu().numpy() if alive.any() else np.zeros(size)
            return ret + np.where(alive, leaf, 0.)
        win = torch.sigmoid(self.forward(p)[2].float()).cpu().numpy() if alive.any() else np.zeros(size)
        return np.where(ended, won, np.where(used, win, 0.))
