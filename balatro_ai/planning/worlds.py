"""Policy rollouts in imagined worlds.

A *world* is a game the player could be in: the lane's screen and what its public reconstruction
knows, with everything hidden (the luck to come, the order of the draw pile, face-down cards) drawn
again from a salt (``NativeEnv.imagine_from``, native ``Slot::imagine``). Nothing of the real run's
hidden state enters a world, so a quantity computed from worlds is a function of public
information and the salts alone.

A *job* plays one candidate move of one source lane in one world and then lets the frozen policy
play on greedily. The policy sees only the world's public frames, exactly as in a real run, so a
job is one sample of "this move, then the policy" under the player's own uncertainty. Candidates of
one decision meet the same worlds (the same salts): common random numbers.

``WorldPool.run`` plays a list of jobs on a fixed set of lanes (a lane takes the next job when its
own ends) and records, for every job:

- at fixed depths (moves played, the candidate included): the reward so far and the value and
  win heads at the state reached;
- at *shop entries* (the state after each cash-out, i.e. after each blind beaten): the same;
- its end if it reached one: won or lost, the furthest blind, the whole return.

A job stops at the end of its game, or earlier at ``stop_shops`` shop entries / ``stop_depth``
moves, whichever comes first.
"""
from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import dataclass, field

import numpy as np

DEPTHS = (1, 2, 4, 8, 16, 32)
SHOPS = 4
CASH_OUT = 4                       # jackdaw-env ActionType::CashOut
HAND_KINDS = (0, 1)                # play, discard
BUILD_KINDS = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 21, 22)
KIND_NAMES = {0: 'play', 1: 'discard', 2: 'select_blind', 3: 'skip_blind', 4: 'cash_out', 5: 'reroll',
              6: 'next_round', 7: 'skip_pack', 8: 'buy', 9: 'sell_joker', 10: 'sell_consumable',
              11: 'use_consumable', 12: 'redeem_voucher', 13: 'open_booster', 14: 'pick_pack_card',
              21: 'reroll_boss', 22: 'buy_and_use'}


from balatro_ai.planning.courtesy import MemoryYield, free_commit_gb, must_leave as yield_if_memory_is_short  # noqa: E402,F401


def salt(*parts) -> int:
    """A deterministic 62-bit salt from a text key (never from anything hidden)."""
    text = '/'.join(str(p) for p in parts)
    return (int(hashlib.sha256(text.encode()).hexdigest()[:16], 16) & ((1 << 62) - 1)) or 1


def reward_settings(config, trained_steps=0):
    """The training objective's reward transform (train.py's collector), for env lanes created
    with ``progress_reward_scale`` set to the config's base scale."""
    from balatro_ai.reward_schedule import effective_progress_scale

    base = float(config.get('progress_reward_scale', 0.))
    return dict(native_scale=base, progress_scale=effective_progress_scale(config, trained_steps),
                terminal_scale=float(config.get('terminal_reward_scale', 1.)),
                progress_power=float(config.get('progress_reward_power', 1.)),
                potential_shaping=bool(config.get('potential_shaping', True)))


def env_kwargs(config, threads, stake=8, decks=None):
    """The native options of a checkpoint's config, for every env of a search (they must agree)."""
    from balatro_ai.env import native_options
    from balatro_ai.evaluation_utils import DECKS

    return dict(num_threads=int(threads), stakes=[int(stake)], decks=list(decks or DECKS),
                max_steps=int(config.get('max_steps', 1500)), candidates=int(config['candidates']),
                preview_budget=int(config['preview_budget']),
                progress_reward_scale=float(config.get('progress_reward_scale', 0.)),
                mask_free_moves=bool(config.get('mask_free_moves', False)), **native_options(config))


class Policy:
    """The frozen network: masked logits, value and win logit of a packet, as NumPy arrays."""

    def __init__(self, model, device='cpu', precision='fp32', chunk=192):
        self.model, self.device, self.precision, self.chunk = model.eval(), device, precision, int(chunk)
        self.rows = 0                                  # network rows evaluated (cost accounting)

    def __call__(self, packet, rows=None):
        import torch
        from balatro_ai.experiments.macro_rules import legacy_inputs
        from balatro_ai.model import to_tensors
        from balatro_ai.performance import policy_forward

        n = len(packet['mask'])
        index = np.arange(n) if rows is None else np.asarray(rows)
        logits = np.full((n, packet['mask'].shape[1]), -np.inf, np.float32)
        value, win = np.zeros(n, np.float32), np.zeros(n, np.float32)
        for start in range(0, len(index), self.chunk):
            part = index[start:start + self.chunk]
            sub = {k: packet[k][part] for k in ('global', 'entities', 'inventory', 'candidates', 'mask', 'meta')
                   if k in packet}
            with torch.inference_mode():
                lg, v, w = policy_forward(self.model, legacy_inputs(self.model, to_tensors(sub, self.device)),
                                          self.precision)
            legal = np.asarray(sub['mask'], bool)
            logits[part] = np.where(legal, lg.cpu().numpy(), -np.inf)
            value[part], win[part] = v.cpu().numpy(), w.cpu().numpy()
        self.rows += len(index)
        return logits, value, win


def top_probability(logits):
    """Softmax over the legal moves: the probabilities, best first, and their indices."""
    shifted = logits - logits.max(-1, keepdims=True)
    p = np.exp(shifted)
    p /= p.sum(-1, keepdims=True)
    order = np.argsort(-logits, axis=-1, kind='stable')
    return np.take_along_axis(p, order, -1), order


@dataclass
class Job:
    source: int                    # lane of the source env
    action: int                    # the candidate move (index into the lane's candidate table)
    salt: int                      # the world
    stop_shops: int = 0            # stop at this many shop entries (0: play to the end)
    stop_depth: int = 0            # stop after this many moves (0: no limit)
    tag: tuple = ()


@dataclass
class Trace:
    """What a job saw. ``depth[i]`` / ``shop[j]`` = (reward so far, value, win logit, alive);
    alive 0 means the game had ended before that point (reward so far is then the whole return)."""
    depth: np.ndarray = field(default_factory=lambda: np.full((len(DEPTHS), 4), np.nan, np.float32))
    shop: np.ndarray = field(default_factory=lambda: np.full((SHOPS, 4), np.nan, np.float32))
    shop_steps: np.ndarray = field(default_factory=lambda: np.zeros(SHOPS, np.int32))
    steps: int = 0
    reward: float = 0.
    ended: bool = False
    won: bool = False
    stage: int = -1
    reason: str = ''
    refused: bool = False          # the world could not be built

    def leaf(self, shops=0, depth=0, head='value'):
        """Reward so far plus the head's estimate at a stopping point (the whole return if the
        game ended first). With ``head='win'``: the win probability there (1/0 if it ended)."""
        row = self.shop[shops - 1] if shops else self.depth[DEPTHS.index(depth)]
        if np.isnan(row[0]):                         # never reached and never ended: no estimate
            return float('nan')
        if head == 'win':
            return float(self.won) if row[3] == 0 else float(1 / (1 + np.exp(-row[2])))
        return float(row[0] + (row[1] if row[3] else 0.))


class WorldPool:
    """A fixed set of lanes that play jobs. One pool serves every search of a run."""

    def __init__(self, policy, config, lanes=256, threads=3, seed=880303, stake=8, decks=None, trained_steps=0):
        from balatro_ai.env import NativeEnv

        self.policy = policy
        self.reward = reward_settings(config, trained_steps)
        self.kwargs = env_kwargs(config, threads, stake, decks)
        self.lanes = int(lanes)
        self.env = NativeEnv(num_envs=self.lanes, seed=seed, **self.kwargs)
        self.packet = self.env.reset()
        self.lane_steps = 0                          # useful world moves played (cost accounting)
        self.pool_steps = 0                          # env steps of the whole pool (idle lanes included)

    def _place(self, source, batch):
        """Imagine the jobs' worlds onto their lanes; returns the jobs that could not be built."""
        try:
            self.env.imagine_from(source, [(j.source, lane, j.salt) for lane, j in batch])
            return []
        except ValueError:
            failed = []
            for lane, j in batch:
                try:
                    self.env.imagine_from(source, [(j.source, lane, j.salt)])
                except ValueError:
                    failed.append((lane, j))
            return failed

    def run(self, source, jobs, check_frames=None):
        """Play ``jobs`` (worlds imagined from the lanes of ``source``); returns their traces.

        ``check_frames``: optional {source lane: candidate table} to assert that an imagined lane
        shows its source lane's frame (the moves keep their indices)."""
        from balatro_ai.reward_schedule import transform_rewards

        traces = [Trace() for _ in jobs]
        pending = deque(range(len(jobs)))
        lane_job = np.full(self.lanes, -1, np.int64)
        fresh = np.zeros(self.lanes, bool)
        shops = np.zeros(self.lanes, np.int64)
        while pending or (lane_job >= 0).any():
            free = np.flatnonzero(lane_job < 0)
            batch = []
            for lane in free:
                if not pending:
                    break
                batch.append((int(lane), pending.popleft()))
            if batch:
                failed = {lane for lane, _ in self._place(source, [(lane, jobs[n]) for lane, n in batch])}
                for lane, n in batch:
                    if lane in failed:
                        traces[n].refused = True
                        continue
                    lane_job[lane], fresh[lane], shops[lane] = n, True, 0
                self.packet = self.env.observe()
                if check_frames is not None:
                    for lane, n in batch:
                        if lane not in failed and not np.array_equal(self.packet["candidates"][lane],
                                                                     check_frames[jobs[n].source]):
                            raise RuntimeError("an imagined lane does not show its source frame")
            active = np.flatnonzero(lane_job >= 0)
            if len(active) == 0:
                continue
            p = self.packet
            thinking = active[~fresh[active]]                        # a fresh lane plays its candidate
            logits, value, win = self.policy(p, thinking)
            actions = np.asarray(p['mask'], bool).argmax(1)          # idle lanes: any legal move
            actions[thinking] = logits[thinking].argmax(1)
            for lane in active:
                n = int(lane_job[lane])
                j, t = jobs[n], traces[n]
                if fresh[lane]:
                    actions[lane] = j.action
                    fresh[lane] = False
                    continue
                # The state this lane shows now was reached after t.steps moves.
                row = (t.reward, value[lane], win[lane], 1.)
                if t.steps in DEPTHS:
                    t.depth[DEPTHS.index(t.steps)] = row
                if 0 < shops[lane] <= SHOPS and np.isnan(t.shop[shops[lane] - 1, 0]):
                    t.shop[shops[lane] - 1] = row
                    t.shop_steps[shops[lane] - 1] = t.steps
                if (j.stop_shops and shops[lane] >= j.stop_shops) or (j.stop_depth and t.steps >= j.stop_depth):
                    lane_job[lane] = -1                              # stopped: the lane is free again
                    actions[lane] = int(np.asarray(p['mask'][lane], bool).argmax())
            still = np.flatnonzero(lane_job >= 0)
            kinds = p['candidates'][np.arange(self.lanes), actions, 0].astype(np.int64)
            nxt = self.env.step(actions.tolist())
            self.pool_steps += self.lanes
            yield_if_memory_is_short()
            self.lane_steps += len(still)
            rewards = transform_rewards(p, nxt, **self.reward)[0]
            ended = {int(e['env']): e for e in nxt['episodes']}
            for lane in still:
                t = traces[int(lane_job[lane])]
                t.steps += 1
                t.reward += float(rewards[lane])
                if kinds[lane] == CASH_OUT:
                    shops[lane] += 1
                if lane in ended:
                    e = ended[lane]
                    t.ended, t.won = True, bool(e.get('won')) and e.get('reason') == 'win'
                    t.stage, t.reason = int(e.get('furthest_cleared', -1)), str(e.get('reason'))
                    final = (t.reward, 0., 0., 0.)
                    t.depth[np.isnan(t.depth[:, 0])] = final
                    t.shop[np.isnan(t.shop[:, 0])] = final
                    lane_job[lane] = -1
            self.packet = nxt
        return traces


class PoolSet:
    """Pools of several sizes. An env steps all its lanes, busy or not, so a small batch of jobs
    on a large pool wastes most of its moves: a batch runs on the smallest pool that takes it in
    about two passes. The worlds are the salts' alone, so which pool plays a job changes nothing."""

    def __init__(self, policy, config, sizes=(16, 64, 256), threads=3, **kwargs):
        self.pools = [WorldPool(policy, config, lanes=size, threads=threads, seed=880303 + size, **kwargs)
                      for size in sorted(sizes)]

    def run(self, source, jobs, check_frames=None):
        pool = self.pools[-1]
        for candidate in self.pools:
            if len(jobs) <= 2 * candidate.lanes:
                pool = candidate
                break
        return pool.run(source, jobs, check_frames)

    @property
    def lane_steps(self):
        return sum(pool.lane_steps for pool in self.pools)

    @property
    def pool_steps(self):
        return sum(pool.pool_steps for pool in self.pools)
