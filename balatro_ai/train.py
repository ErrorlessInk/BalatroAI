"""Train the public-state Transformer with synchronous batched PPO."""
import argparse
import copy
import hashlib
from contextlib import contextmanager
import json
import os
import platform
from pathlib import Path
import random
import signal
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
import torch

from .checkpoint import atomic_copy, load_checkpoint, model_from_config, require_choice_head, save_checkpoint
from .credit import compute_advantages
from .curriculum import Curriculum
from .model import OBS_KEYS, to_tensors
from .ppo import OutcomeReservoir, display_targets, optimize, outcome_targets
from .reward_schedule import (decision_diagnostics, effective_progress_scale, transform_rewards,
                              validate_resume_config, validate_reward_config)

STAT_KEYS = ('decisions', 'meaningful_decisions', 'engine_steps', 'preview_calls', 'refusals', 'overflows',
             'rebuild_errors', 'candidate_pruned')
NATURAL_REASONS = {'win', 'loss', 'won', 'lost'}
ALL_DECKS = ['b_'+name for name in 'red blue yellow green black magic nebula ghost abandoned checkered zodiac painted anaglyph plasma erratic'.split()]


def write_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as f:
        tmp = f.name
        try:
            json.dump(value, f, ensure_ascii=False, allow_nan=False)
            f.write('\n')
        except BaseException:
            f.close()
            Path(tmp).unlink(missing_ok=True)
            raise
    try:
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(.02)
    finally:
        Path(tmp).unlink(missing_ok=True)


def read_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def weighted_stakes(stakes, weights):
    """The list a new episode draws its stake from, uniformly: a stake listed n times is n times as likely.

    ``weights`` is the ``stake_weights`` config entry, e.g. {"1": 2, "2": 1, "3": 1}; a stake it
    does not name counts once.
    """
    weights = {int(stake): weight for stake, weight in (weights or {}).items()}
    if any(stake not in stakes for stake in weights) or any(type(w) is not int or w < 1 for w in weights.values()):
        raise ValueError('stake_weights needs positive whole numbers, and only for stakes that are trained')
    return [stake for stake in stakes for _ in range(weights.get(stake, 1))]


def weighted_decks(decks, weights):
    """The list a new episode draws its deck from, uniformly: a deck listed n times is n times as likely.

    ``weights`` is the ``deck_weights`` config entry, e.g. {"b_plasma": 3, "b_black": 3}; a deck it
    does not name counts once. Only the engine gets this list; everything that reports or
    evaluates by deck keeps the plain one.
    """
    weights = dict(weights or {})
    if any(deck not in decks for deck in weights) or any(type(w) is not int or w < 1 for w in weights.values()):
        raise ValueError('deck_weights needs positive whole numbers, and only for decks that are trained')
    return [deck for deck in decks for _ in range(weights.get(deck, 1))]


class Status:
    def __init__(self, directory):
        self.path = directory/'latest.json'
        self.data = {}
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.started_at = time.time()
        self.update(status='starting', pid=os.getpid(), started_at=self.started_at)
        self.thread = threading.Thread(target=self.heartbeat, daemon=True)
        self.thread.start()

    def update(self, **data):
        with self.lock:
            self.data.update(copy.deepcopy(data), timestamp=time.time())
            write_json(self.path, self.data)
            return dict(self.data)

    def heartbeat(self):
        while not self.stop.wait(5):
            self.update()

    def close(self):
        self.stop.set()
        self.thread.join()


@contextmanager
def run_lock(directory):
    # Windows and POSIX release the lock if the trainer dies. The harmless lock file persists.
    fh = (directory/'trainer.lock').open('a+b')
    try:
        if fh.seek(0, os.SEEK_END) == 0:
            fh.write(b' ')
            fh.flush()
        fh.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as err:
            raise RuntimeError(f'training directory already in use: {directory}') from err
        yield
    finally:
        fh.close()


def empty_summary():
    return {'attempts': 0, 'episodes': 0, 'wins': 0, 'censored_episodes': 0, 'censored_by_reason': {},
            'by_stake': {}, 'by_deck': {}, 'ante_histogram': {}, 'by_reason': {}}


def stake_key(value):
    stake = float(value)
    if not stake.is_integer() or not 1 <= stake <= 8:
        raise ValueError(f'invalid stake in episode statistics: {value!r}')
    return str(int(stake))


def normalize_stake_summary(summary):
    """Merge legacy float-formatted and integer-formatted keys on checkpoint resume."""
    merged = {}
    for key, old in summary['by_stake'].items():
        canonical = stake_key(key)
        if canonical not in merged:
            merged[canonical] = old.copy()
            continue
        aggregate = merged[canonical]
        for field in ('episodes', 'wins', 'ante_sum'):
            aggregate[field] += old[field]
        aggregate['max_ante'] = max(aggregate['max_ante'], old['max_ante'])
    summary['by_stake'] = merged


def add_episode(summary, row):
    reason = row.get('reason', 'unknown')
    if row.get('practice'):
        # A practice restart begins at a saved late blind selection. Its outcome is real, but
        # it is not a full run: keep it out of every full-run count and report it separately.
        practice = summary.setdefault('practice', dict(episodes=0, wins=0, censored=0, stage_gain=0))
        if reason not in NATURAL_REASONS or row.get('truncated', False):
            practice['censored'] += 1
        else:
            practice['episodes'] += 1
            practice['wins'] += int(row['won'])
            practice['stage_gain'] += int(row.get('furthest_cleared', 0)) - int(row.get('start_stage', 0))
        return
    if row.get('replay'):
        # A replay plays a seed this lane lost again, from the first blind: a full run, but on
        # seeds picked for being lost. Keep it out of the full-run counts and report it apart.
        replay = summary.setdefault('replay', dict(episodes=0, wins=0, censored=0))
        if reason not in NATURAL_REASONS or row.get('truncated', False):
            replay['censored'] += 1
        else:
            replay['episodes'] += 1
            replay['wins'] += int(row['won'])
        return
    summary['attempts'] += 1
    summary['by_reason'][reason] = summary['by_reason'].get(reason, 0) + 1
    if reason not in NATURAL_REASONS or row.get('truncated', False):
        summary['censored_episodes'] += 1
        lost = summary['censored_by_reason']
        lost[reason] = lost.get(reason, 0) + 1
        return
    won, ante = int(row['won']), int(row['ante'])
    summary['episodes'] += 1
    summary['wins'] += won
    for key, label in [('by_stake', stake_key(row['stake'])), ('by_deck', str(row['deck']))]:
        d = summary[key].setdefault(label, dict(episodes=0, wins=0, ante_sum=0, max_ante=0))
        d['episodes'] += 1
        d['wins'] += won
        d['ante_sum'] += ante
        d['max_ante'] = max(d['max_ante'], float(row.get('max_ante', ante)))
    label = str(ante)
    summary['ante_histogram'][label] = summary['ante_histogram'].get(label, 0) + 1


def device_for(name):
    return ('cuda' if torch.cuda.is_available() else 'cpu') if name == 'auto' else name


def training_decks(cfg):
    """Universal training covers every deck from its first reset; opt out only for a named diagnostic."""
    decks = ALL_DECKS if cfg.get('universal_decks', True) else cfg.get('decks', ALL_DECKS)
    decks = list(dict.fromkeys(decks))
    if not decks or any(deck not in ALL_DECKS for deck in decks):
        raise ValueError('training decks must name standard Balatro decks')
    return decks.copy()


def validation_command(snapshot, run, stake, cfg, decks):
    return [sys.executable, '-m', 'balatro_ai.evaluate', '--checkpoint', str(snapshot), '--run', str(run),
            '--split', 'validation', '--stakes', str(stake), '--decks', *decks,
            '--episodes', str(cfg.get('eval_episodes', 32)), '--num-envs', str(cfg.get('eval_envs', 16)),
            '--threads', str(cfg.get('eval_threads', 2)), '--device', cfg.get('eval_device', 'cpu')]


def validation_ranking(assessment, stake, progress, objective):
    """Return a new best rank only for the same fully covered validation objective."""
    if not assessment['coverage_complete']:
        return None
    rank = (stake, assessment['mean_rate'], assessment['min_rate'])
    previous = (tuple(progress['best_validation'])
                if progress.get('best_validation_objective') == objective and 'best_validation' in progress
                else (-1, -1., -1.))
    return rank if rank > previous else None


def validation_matches_pending(result, progress):
    """Only the exact scheduled, search-free public policy may change curriculum."""
    from .evaluation_utils import SEED_SCHEMA
    return bool(result and progress.get('pending_eval_sha256')
                and result.get('checkpoint_update') == progress.get('pending_eval', -1)
                and result.get('checkpoint_sha256') == progress['pending_eval_sha256']
                and result.get('stake') == progress.get('pending_eval_stake')
                and result.get('split') == 'validation' and result.get('seed_schema') == SEED_SCHEMA
                and result.get('search_budget') == 0 and result.get('search_simulations', 0) == 0
                and result.get('search_refusals', 0) == 0)


def _count_values(histogram, values):
    keys, counts = np.unique(values, return_counts=True)
    for key, count in zip(keys.tolist(), counts.tolist()):
        label = str(key)
        histogram[label] = histogram.get(label, 0) + count


PACKED_KEYS = ('entities', 'inventory', 'candidates')


def forward_in_chunks(model, frames, device, precision, chunk):
    """The policy on a whole batch of lanes, run `chunk` lanes at a time (zero: all at once).

    The peak GPU memory of collection grows with the lanes in one pass; a chunk bounds it
    without touching what is collected: rows come back in order, as one pass gives them.
    Each pass holds performance.COMPILE_LOCK, so it never runs while the learner compiles a new shape.
    """
    from .performance import COMPILE_LOCK, policy_forward

    def run(part):
        with COMPILE_LOCK:
            return policy_forward(model, part, precision)
    rows = len(frames['mask'])
    if chunk <= 0 or rows <= chunk:
        return run(to_tensors(frames, device))
    parts = [run(to_tensors({k: frames[k][start:start + chunk] for k in OBS_KEYS if k in frames}, device))
             for start in range(0, rows, chunk)]
    return tuple(torch.cat(values) for values in zip(*parts))


class _LaneRows:
    """One field of a frame held as two halves, read one lane at a time without joining them."""

    def __init__(self, first, second, split):
        self.first, self.second, self.split = first, second, split

    def __getitem__(self, lane):
        return self.first[lane] if lane < self.split else self.second[lane - self.split]


class _Lanes:
    """A whole-batch frame seen through its two halves (for OutcomeReservoir.observe)."""

    def __init__(self, first, second, split):
        self.first, self.second, self.split = first, second, split

    def __contains__(self, key):
        return key in self.first

    def __getitem__(self, key):
        return _LaneRows(self.first[key], self.second[key], self.split)


class _Done:
    """A result that is already there, for collect_split without threads."""

    def __init__(self, value):
        self.value = value

    def result(self):
        return self.value


def collect_split(env, packet, model, horizon, device, trace=None, outcome_memory=None, precision='fp32',
                  reward_config=None, effective_scale=None, policy_chunk=0, pack=False, overlap=True):
    """`collect` on a SplitEnv, with one half stepping while the policy runs on the other.

    In every step: the policy acts on half A (while B's previous step finishes), A steps
    while the policy acts on B and the previous step is recorded, then B steps while the
    policy acts on A again. The environment's work is unchanged (SplitEnv's halves are the
    single batch lane for lane), and so is what is recorded: frames, actions, rewards,
    values, episodes and counts come out in the single batch's layout, and the outcome
    reservoir sees whole steps in lane order. What differs from `collect` is only that the
    policy runs, and samples, one half at a time. `overlap=False` runs the same sequence
    without a thread (tests compare the two).
    """
    from concurrent.futures import ThreadPoolExecutor
    from .env import join_packets, split_packet
    from .sparse_rows import SparseRows
    first_env, second_env = env.halves
    split = env.split
    a_frame, b_frame = split_packet(packet, split)
    frames, acts, logps, values, rewards, terms, truncs, valid, outcome, timeout = ([] for _ in range(10))
    stats = dict.fromkeys(STAT_KEYS, 0)
    coverage = {key:{} for key in ('by_phase', 'policy_by_phase', 'by_ante', 'by_deck', 'by_deck_stake')}
    episodes = []
    action_types = {}
    probability_support = dict(discard_actions=0, supported_discard_actions=0)
    reward_components = dict(terminal=0., potential=0., progress=0.)
    stake_counts = np.zeros(9, dtype=np.int64)
    policy_seconds = env_seconds = env_busy = 0.
    worker = ThreadPoolExecutor(max_workers=1) if overlap else None

    def timed_step(half, actions):
        started = time.perf_counter()
        result = half.step(actions)
        return result, time.perf_counter() - started

    def launch(half, actions):
        actions = actions.tolist()
        return worker.submit(timed_step, half, actions) if worker is not None else _Done(timed_step(half, actions))

    def wait(future):
        nonlocal env_seconds, env_busy
        started = time.perf_counter()
        result, busy = future.result()
        env_seconds += time.perf_counter() - started
        env_busy += busy
        return result

    def act(frame):
        nonlocal policy_seconds
        started = time.perf_counter()
        logits, v, _ = forward_in_chunks(model, frame, device, precision, policy_chunk)
        a = torch.multinomial(logits.softmax(-1), 1)
        lp = logits.log_softmax(-1).gather(1, a).squeeze(1)
        out = a.squeeze(1).cpu(), lp.cpu(), v.cpu()
        policy_seconds += time.perf_counter() - started
        return out

    def half_record(current, following, actions, base):
        """What `collect` derives from one step, for the lanes of one half (`base` = first lane)."""
        n = len(current['mask'])
        t = np.asarray(following['terminated'], dtype=bool)
        u = np.asarray(following['truncated'], dtype=bool)
        ok = np.ones(n, bool)
        y = np.full(n, np.nan, np.float32)
        boot = np.zeros(n, np.float32)
        endpoints = following.get('final_observations') or {}
        for row in following['episodes']:
            i = int(row['env'])
            reason = row.get('reason')
            if reason in NATURAL_REASONS and t[i] and not u[i]:
                y[i] = float(row['won'])
            elif reason != 'step_limit' or not u[i] or t[i]:
                ok[i] = False
        for i in np.flatnonzero(u & ~t):
            if i not in endpoints:
                ok[i] = False
        ids = [int(i) for i in np.flatnonzero(u & ~t & ok)]
        if ids:
            finals = {k: np.stack([endpoints[i][k] for i in ids]) for k in OBS_KEYS if k in endpoints[ids[0]]}
            boot[ids] = forward_in_chunks(model, finals, device, precision, policy_chunk)[1].cpu().numpy()
        frames.append({k:(SparseRows.pack(current[k]) if pack and k in PACKED_KEYS else current[k])
                       for k in OBS_KEYS if k in current})
        if reward_config is not None:
            base_scale = float(reward_config.get('progress_reward_scale', 0.))
            reward, components = transform_rewards(current, following, native_scale=base_scale,
                progress_scale=base_scale if effective_scale is None else effective_scale,
                terminal_scale=float(reward_config.get('terminal_reward_scale', 1.)),
                progress_power=float(reward_config.get('progress_reward_power', 1.)),
                potential_shaping=bool(reward_config.get('potential_shaping', True)))
            for key, value in components.items():
                reward_components[key] += value
        else:
            reward = np.asarray(following['rewards'], dtype=np.float32)
        meta = current.get('meta')
        if meta is not None:
            stake_counts[:] += np.bincount(meta[ok, 1].astype(int), minlength=9)[:9]
            m = meta[ok].astype(np.int64)
            _count_values(coverage['by_phase'], m[:, 0])
            _count_values(coverage['by_ante'], m[:, 3])
            deck_names = np.asarray(ALL_DECKS)[m[:, 2]]
            _count_values(coverage['by_deck'], deck_names)
            _count_values(coverage['by_deck_stake'], np.char.add(np.char.add(deck_names, ':'), m[:, 1].astype(str)))
            choice = np.asarray(current['mask'], dtype=bool).sum(1) > 1
            _count_values(coverage['policy_by_phase'], meta[ok & choice, 0].astype(np.int64))
        episodes.extend(dict(row, env=int(row['env']) + base) for row in following['episodes'])
        applied = np.ones(n, bool)
        for episode in following['episodes']:
            if episode.get('reason') == 'refused':
                applied[int(episode['env'])] = False
        chosen_counts, support_counts = decision_diagnostics(current, actions.numpy(), applied)
        for key, count in chosen_counts.items():
            action_types[key] = action_types.get(key, 0) + count
        for key, count in support_counts.items():
            probability_support[key] += count
        for key in stats:
            stats[key] += int(following['stats'].get(key, 0))
        return t, u, ok, y, boot, reward

    def record(step):
        (a_cur, b_cur, a_next, b_next, a_act, b_act, lp, v) = step
        a_part = half_record(a_cur, a_next, a_act, 0)
        b_part = half_record(b_cur, b_next, b_act, split)
        t, u, ok, y, boot, reward = (np.concatenate(pair) for pair in zip(a_part, b_part))
        acts.append(torch.cat((a_act, b_act)))
        logps.append(lp)
        values.append(v)
        rewards.append(reward)
        terms.append(t)
        truncs.append(u)
        valid.append(ok)
        if outcome_memory is not None:
            outcome_memory.observe(_Lanes(a_cur, b_cur, split), t | u, y)
        outcome.append(y)
        timeout.append(boot)

    pending_b = None
    waiting = None      # the step whose half B is still stepping
    try:
        with torch.no_grad():
            for t_idx in range(horizon + 1):
                if t_idx < horizon:
                    a_act, a_lp, a_v = act(a_frame)
                if pending_b is not None:
                    b_next = wait(pending_b)
                    pending_b = None
                    waiting = waiting[:3] + (b_next,) + waiting[4:]
                if t_idx == horizon:
                    record(waiting)
                    b_frame = waiting[3]
                    break
                if trace is not None and t_idx == horizon - 1:
                    public = first_env.inspect(0)
                    public = json.loads(public) if isinstance(public, str) else public
                    idx = int(a_act[0])
                    trace.update(public, env=0, candidate_index=idx, selected=public['candidates'][idx])
                pending_a = launch(first_env, a_act)
                if waiting is not None:
                    record(waiting)
                    b_frame = waiting[3]
                b_act, b_lp, b_v = act(b_frame)
                a_next = wait(pending_a)
                if trace is not None and t_idx == horizon - 1:
                    trace['applied'] = not any(r['env'] == 0 and r['reason'] == 'refused' for r in a_next['episodes'])
                pending_b = launch(second_env, b_act)
                waiting = (a_frame, b_frame, a_next, None, a_act, b_act, torch.cat((a_lp, b_lp)), torch.cat((a_v, b_v)))
                a_frame = a_next
            last_value = torch.cat((forward_in_chunks(model, a_frame, device, precision, policy_chunk)[1].cpu(),
                                    forward_in_chunks(model, b_frame, device, precision, policy_chunk)[1].cpu()))
    finally:
        if worker is not None:
            worker.shutdown(wait=True)
    # env_seconds keeps its meaning (time the environment worked, so env_dps is its speed);
    # env_wait_seconds is how much of it the collection actually waited for.
    stats.update(policy_seconds=policy_seconds, env_seconds=env_busy, env_wait_seconds=env_seconds, coverage=coverage,
                 action_types=action_types, probability_support=probability_support)
    if reward_config is not None:
        stats['reward_components'] = reward_components
    obs = {}
    for k in list(frames[0]):
        pieces = [f.pop(k) for f in frames]
        obs[k] = (SparseRows.from_pieces(pieces) if pack and k in PACKED_KEYS
                  else torch.from_numpy(np.concatenate(pieces, axis=0)))
        del pieces
    obs['mask'] = obs['mask'].bool()
    v = torch.stack(values)
    next_v = torch.cat((v[1:], last_value[None]), 0)
    done, cut, ok, r, y, boot = [torch.from_numpy(np.stack(x)) for x in (terms, truncs, valid, rewards, outcome, timeout)]
    next_v = torch.where(cut, boot, next_v)
    packet = join_packets(a_frame, b_frame, split)
    return packet, dict(obs=obs, actions=torch.cat(acts), old_logp=torch.cat(logps),
                        rewards=r, values=v, next_values=next_v, terminated=done, truncated=cut, valid=ok,
                        outcomes=(outcome_targets(y, done | cut) if outcome_memory is None else torch.full_like(y, torch.nan)),
                        outcome_labels=outcome_targets(y, done | cut),
                        completed_outcomes=(outcome_memory.drain() if outcome_memory is not None else None)), episodes, stats, stake_counts


def collect(env, packet, model, horizon, device, trace=None, outcome_memory=None, precision='fp32',
            reward_config=None, effective_scale=None, policy_chunk=0, pack=False):
    """Retain exact candidate rows and behavior probabilities. Returned last frame starts the next rollout.

    `pack` keeps the slot arrays (entities, inventory, candidates) without their empty rows
    (`sparse_rows.SparseRows`): the same data in a third of the memory.
    """
    from .sparse_rows import SparseRows
    frames, acts, logps, values, rewards, terms, truncs, valid, outcome, timeout = ([] for _ in range(10))
    stats = dict.fromkeys(STAT_KEYS, 0)
    coverage = {key:{} for key in ('by_phase', 'policy_by_phase', 'by_ante', 'by_deck', 'by_deck_stake')}
    episodes = []
    action_types = {}
    probability_support = dict(discard_actions=0, supported_discard_actions=0)
    reward_components = dict(terminal=0., potential=0., progress=0.)
    batch = len(packet['mask'])
    stake_counts = np.zeros(9, dtype=np.int64)
    policy_seconds = env_seconds = 0.
    with torch.no_grad():
        for t_idx in range(horizon):
            t0 = time.perf_counter()
            current = packet
            logits, v, _ = forward_in_chunks(model, current, device, precision, policy_chunk)
            probs = logits.softmax(-1)
            a = torch.multinomial(probs, 1)
            lp = logits.log_softmax(-1).gather(1, a).squeeze(1)
            actions = a.squeeze(1).cpu()
            t1 = time.perf_counter()
            policy_seconds += t1 - t0
            if trace is not None and t_idx == horizon - 1:
                public = env.inspect(0)
                public = json.loads(public) if isinstance(public, str) else public
                idx = int(actions[0])
                trace.update(public, env=0, candidate_index=idx, selected=public['candidates'][idx])
            t1 = time.perf_counter()
            packet = env.step(actions.tolist())
            env_seconds += time.perf_counter() - t1
            if trace is not None and t_idx == horizon - 1:
                trace['applied'] = not any(r['env'] == 0 and r['reason'] == 'refused' for r in packet['episodes'])
            t = np.asarray(packet['terminated'], dtype=bool)
            u = np.asarray(packet['truncated'], dtype=bool)
            ok = np.ones(batch, bool)
            y = np.full(batch, np.nan, np.float32)
            boot = np.zeros(batch, np.float32)
            endpoints = packet.get('final_observations') or {}
            # A refusal or missing last observation is a censored sample, not a loss or a new-run bootstrap.
            for row in packet['episodes']:
                i = int(row['env'])
                reason = row.get('reason')
                if reason in NATURAL_REASONS and t[i] and not u[i]:
                    y[i] = float(row['won'])
                elif reason != 'step_limit' or not u[i] or t[i]:
                    ok[i] = False
            for i in np.flatnonzero(u & ~t):
                if i not in endpoints:
                    ok[i] = False
            ids = [int(i) for i in np.flatnonzero(u & ~t & ok)]
            if ids:
                finals = {k: np.stack([endpoints[i][k] for i in ids]) for k in OBS_KEYS if k in endpoints[ids[0]]}
                boot[ids] = forward_in_chunks(model, finals, device, precision, policy_chunk)[1].cpu().numpy()
            frames.append({k:(SparseRows.pack(current[k]) if pack and k in PACKED_KEYS else current[k])
                           for k in OBS_KEYS if k in current})
            acts.append(actions)
            logps.append(lp.cpu())
            values.append(v.cpu())
            if reward_config is not None:
                base_scale = float(reward_config.get('progress_reward_scale', 0.))
                adjusted, components = transform_rewards(current, packet, native_scale=base_scale,
                    progress_scale=base_scale if effective_scale is None else effective_scale,
                    terminal_scale=float(reward_config.get('terminal_reward_scale', 1.)),
                    progress_power=float(reward_config.get('progress_reward_power', 1.)),
                    potential_shaping=bool(reward_config.get('potential_shaping', True)))
                rewards.append(adjusted)
                for key, value in components.items():
                    reward_components[key] += value
            else:
                rewards.append(np.asarray(packet['rewards'], dtype=np.float32))
            terms.append(t)
            truncs.append(u)
            valid.append(ok)
            if outcome_memory is not None:
                outcome_memory.observe(current, t | u, y)
            outcome.append(y)
            timeout.append(boot)
            meta = current.get('meta')
            if meta is not None:
                stake_counts += np.bincount(meta[ok, 1].astype(int), minlength=9)[:9]
                m = meta[ok].astype(np.int64)
                _count_values(coverage['by_phase'], m[:, 0])
                _count_values(coverage['by_ante'], m[:, 3])
                deck_names = np.asarray(ALL_DECKS)[m[:, 2]]
                _count_values(coverage['by_deck'], deck_names)
                _count_values(coverage['by_deck_stake'], np.char.add(np.char.add(deck_names, ':'), m[:, 1].astype(str)))
                choice = np.asarray(current['mask'], dtype=bool).sum(1) > 1
                _count_values(coverage['policy_by_phase'], meta[ok & choice, 0].astype(np.int64))
            episodes.extend(packet['episodes'])
            applied = np.ones(batch, bool)
            for episode in packet['episodes']:
                if episode.get('reason') == 'refused':
                    applied[int(episode['env'])] = False
            chosen_counts, support_counts = decision_diagnostics(current, actions.numpy(), applied)
            for key, count in chosen_counts.items():
                action_types[key] = action_types.get(key, 0) + count
            for key, count in support_counts.items():
                probability_support[key] += count
            for key in stats:
                stats[key] += int(packet['stats'].get(key, 0))
        last_value = forward_in_chunks(model, packet, device, precision, policy_chunk)[1].cpu()
    stats.update(policy_seconds=policy_seconds, env_seconds=env_seconds, coverage=coverage,
                 action_types=action_types, probability_support=probability_support)
    if reward_config is not None:
        stats['reward_components'] = reward_components
    obs = {}
    for k in list(frames[0]):
        # One kind at a time, and its per-step pieces are released as soon as they are joined:
        # the peak is the rollout plus one kind, not twice the rollout.
        pieces = [f.pop(k) for f in frames]
        obs[k] = (SparseRows.from_pieces(pieces) if pack and k in PACKED_KEYS
                  else torch.from_numpy(np.concatenate(pieces, axis=0)))
        del pieces
    obs['mask'] = obs['mask'].bool()
    v = torch.stack(values)
    next_v = torch.cat((v[1:], last_value[None]), 0)
    done, cut, ok, r, y, boot = [torch.from_numpy(np.stack(x)) for x in (terms, truncs, valid, rewards, outcome, timeout)]
    next_v = torch.where(cut, boot, next_v)
    return packet, dict(obs=obs, actions=torch.cat(acts), old_logp=torch.cat(logps),
                        rewards=r, values=v, next_values=next_v, terminated=done, truncated=cut, valid=ok,
                        outcomes=(outcome_targets(y, done | cut) if outcome_memory is None else torch.full_like(y, torch.nan)),
                        outcome_labels=outcome_targets(y, done | cut),
                        completed_outcomes=(outcome_memory.drain() if outcome_memory is not None else None)), episodes, stats, stake_counts


def explained_variance(values, returns):
    """Share of the variance of the returns that the critic's values account for: 1 is a perfect
    critic, 0 no better than predicting the mean, below 0 worse than that."""
    spread = float(returns.var()) if returns.numel() > 1 else 0.
    return 1. - float((returns - values).var()) / spread if spread > 0 else 0.


class AheadCollector:
    """Collects the next rollout in a background thread while the current one is learned from
    (config async_learn). Collection runs on a copy of the policy (`actor`), refreshed from
    the learner each time a collection starts, so learning never changes weights that are in
    use. The rollout learned from at update k was collected by the policy as it was after
    update k-1 (the first one by the starting policy): one update of lag, which the stored
    behaviour log-probabilities and PPO's clipping account for."""

    def __init__(self, model):
        from concurrent.futures import ThreadPoolExecutor
        self.actor = copy.deepcopy(model)
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.pending = None

    def _sync(self, model):
        with torch.no_grad():
            for mine, theirs in zip(self.actor.parameters(), model.parameters()):
                mine.copy_(theirs)
            for mine, theirs in zip(self.actor.buffers(), model.buffers()):
                mine.copy_(theirs)

    def start(self, model, collect_with):
        """Begin the next collection with the policy as it is now."""
        if self.pending is not None:
            raise RuntimeError('a collection is already running')
        self._sync(model)
        self.pending = self.worker.submit(collect_with, self.actor)

    def take(self, model, collect_with):
        """The rollout for this update: the one collected in the background, or (the first
        time) one collected now with the policy as it is."""
        if self.pending is None:
            self.start(model, collect_with)
        try:
            return self.pending.result()
        finally:
            self.pending = None

    def close(self):
        if self.pending is not None:
            try:
                self.pending.result()
            except Exception:
                pass
            self.pending = None
        self.worker.shutdown(wait=True)


def throughput(stats, wait_seconds, optimize_seconds, elapsed, cfg):
    """Seconds and decisions per second for a training row.

    `collect_seconds` is the collection's own time (`collect_wall_seconds`, measured inside
    the collection job); `wait_seconds` is how long the learner waited for it. Without
    async_learn they are the same. With it the learner waits only for what outlasts the update
    it is doing, often nothing, so a speed from the wait would be meaningless (on 11-27 it
    showed tens of millions of decisions per second).
    """
    own = max(stats.get('collect_wall_seconds', wait_seconds), 1e-12)
    return dict(collect_seconds=own, wait_seconds=wait_seconds, optimize_seconds=optimize_seconds,
                collection_dps=stats['decisions'] / own, meaningful_dps=stats['meaningful_decisions'] / own,
                train_dps=stats['decisions'] / elapsed, meaningful_train_dps=stats['meaningful_decisions'] / elapsed,
                policy_dps=cfg['horizon'] * cfg['num_envs'] / max(stats['policy_seconds'], 1e-12),
                env_dps=stats['decisions'] / max(stats['env_seconds'], 1e-12))


def check_async_config(cfg):
    """async_learn steps the environment from a background thread: nothing else may touch it
    meanwhile. The training loop does so only for stake promotion and validation runs."""
    if cfg.get('async_learn', False):
        if cfg.get('curriculum', True):
            raise ValueError('async_learn needs curriculum false (a stake promotion changes the environment)')
        if cfg.get('eval_every', 50):
            raise ValueError('async_learn needs eval_every 0 (validation runs follow the collection)')


def profiled(fn):
    """Run `fn` under the PyTorch profiler once. Returns its result and where the CPU and the
    GPU spent their time: totals, wall time, and the operations that took the most."""
    from torch.profiler import ProfilerActivity, profile
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
    started = time.perf_counter()
    with profile(activities=activities) as prof:
        result = fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    wall = time.perf_counter() - started
    events = prof.key_averages()

    def device(e):
        return getattr(e, 'self_device_time_total', getattr(e, 'self_cuda_time_total', 0))

    return result, dict(
        wall_seconds=wall, cpu_ms=sum(e.self_cpu_time_total for e in events) / 1e3,
        device_ms=sum(device(e) for e in events) / 1e3,
        top_cpu=[[e.key[:160], round(e.self_cpu_time_total / 1e3, 1), e.count]
                 for e in sorted(events, key=lambda e: -e.self_cpu_time_total)[:25]],
        top_device=[[e.key[:160], round(device(e) / 1e3, 1), e.count]
                    for e in sorted(events, key=device, reverse=True)[:25]])


def display_bootstrap(model, frame, cfg, chunk=4096):
    """The display state head's win probability on a rollout's final frame (one per lane), or None."""
    if frame is None or getattr(model, 'display_state', None) is None:
        return None
    from .performance import autocast_scope, execution_settings
    device = next(model.parameters()).device
    precision = execution_settings(device, cfg)['precision']
    rows = len(frame['mask'])
    parts = []
    with torch.no_grad():
        for start in range(0, rows, chunk):
            obs = to_tensors({k: frame[k][start:start + chunk] for k in OBS_KEYS if k in frame}, device)
            with autocast_scope(device, precision):
                parts.append(model.display_state_logits(obs).float().sigmoid().cpu())
    return torch.cat(parts)


def learn(model, optimizer, batch, cfg, teacher=None):
    """One update from a rollout. ``teacher``: a frozen network the student is also pulled towards
    (balatro_ai/distill.py), with weight ``cfg['distill_coef_now']``."""
    advantage, returns = compute_advantages(batch, cfg)
    ok = batch['valid'].flatten()
    # Censored decisions are left out by index: the rollout is read in place, never copied
    # (12-01: the copy was 3.9 GB of a 2,048-lane rollout; the result is the same bit for bit).
    selection = slice(None) if bool(ok.all()) else ok
    rows = None if bool(ok.all()) else ok.nonzero().squeeze(1)
    if not bool(ok.any()):
        raise RuntimeError('every recorded transition was censored; inspect native refusals/time limits')
    display = None
    if getattr(model, 'display_state', None) is not None and batch.get('outcome_labels') is not None:
        # Display win heads (author 12-04): every decision gets its run's outcome, or for the run still
        # going at the rollout's end the state head's estimate at the final frame.
        ended = batch['terminated'] | batch['truncated']
        display = display_targets(batch['outcome_labels'].float(), ended,
                                  display_bootstrap(model, batch.get('final_frame'), cfg)).flatten()[selection]
    metrics = optimize(model, optimizer, batch['obs'], batch['actions'][selection], batch['old_logp'][selection],
                       advantage.flatten()[selection], returns.flatten()[selection], batch['outcomes'].flatten()[selection], cfg,
                       completed=batch.get('completed_outcomes'), rows=rows, teacher=teacher, display=display)
    metrics['censored'] = int((~ok).sum())
    # How well the critic that collected this batch explained the returns it is now trained towards.
    metrics['value_explained'] = explained_variance(batch['values'].flatten()[selection].float(),
                                                    returns.flatten()[selection].float())
    meta = batch['obs'].get('meta')
    if meta is not None:
        tactical = meta[:, 0].long() == cfg.get('tactical_phase', 1)
        for label, group in (('hand', tactical), ('macro', ~tactical)):
            selected = group & ok
            count = int(selected.sum())
            metrics[f'credit_{label}_samples'] = count
            metrics[f'credit_{label}_advantage_mean'] = float(advantage.flatten()[selected].mean()) if count else 0.
            metrics[f'credit_{label}_return_mean'] = float(returns.flatten()[selected].mean()) if count else 0.
    return metrics


def log_metric(run, row, limit):
    path = run/'metrics.jsonl'
    if path.exists() and path.stat().st_size >= limit:
        os.replace(path, run/'metrics.previous.jsonl')
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')


def main_loop(args, cfg, run, status, stop):
    from .env import NativeEnv, SplitEnv, curriculum_options, native_options
    from .performance import make_optimizer, execution_settings
    validate_reward_config(cfg)
    decks = training_decks(cfg)
    # Persist the effective distribution, not an ignored legacy Red-only config.
    cfg = dict(cfg, decks=decks)
    seed = cfg.get('seed', 643741)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, int(cfg.get('torch_threads', 2))))
    device = device_for(cfg.get('device', 'auto'))
    if device.startswith('cuda'):
        torch.set_float32_matmul_precision('high')
    ckdir = run/'checkpoints'
    ckdir.mkdir(exist_ok=True)
    checkpoint = ckdir/'latest.pt' if args.resume == 'auto' else Path(args.resume) if args.resume else None
    resuming = checkpoint is not None and checkpoint.exists()
    if args.resume and args.resume != 'auto' and not resuming:
        raise FileNotFoundError(checkpoint)
    if not resuming and (ckdir/'latest.pt').exists():
        raise FileExistsError('Existing run already has a checkpoint; use --resume auto')
    if resuming:
        # Read progress before constructing environments so resumed episodes use a new stream.
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        progress = saved['progress']
        for key in STAT_KEYS:
            if key not in progress['stats']:
                progress.setdefault('counter_from_update', {})[key] = progress['update']
                progress['stats'][key] = 0
        summary = progress['train']
        normalize_stake_summary(summary)
        if 'attempts' not in summary:
            reasons = summary.get('by_reason', {})
            natural = sum(v for k, v in reasons.items() if k in NATURAL_REASONS)
            if natural != summary['episodes']:
                # Old aggregates cannot locate historical censored episodes by stake/ante.
                progress['legacy_train_summary'] = summary
                progress['train'] = empty_summary()
                progress['train_summary_from_update'] = progress['update']
            else:
                faults = {k:v for k,v in reasons.items() if k not in NATURAL_REASONS}
                summary.update(attempts=sum(reasons.values()), censored_episodes=sum(faults.values()),
                               censored_by_reason=faults)
        prior_cfg = saved['config']
        validate_resume_config(cfg, prior_cfg)
        del saved
    else:
        progress = dict(update=0, steps=0, meaningful_steps=0, stats=dict.fromkeys(STAT_KEYS, 0),
                        train=empty_summary(), sample_by_stake={}, restarts=0)
    if resuming:
        progress['restarts'] = progress.get('restarts', 0)+1
    stakes = list(range(1,9)) if args.all_stakes else progress.get('stakes', cfg.get('stakes', [1]))
    if cfg.get('resume_stakes'):
        # An explicit change of the training stakes at a restart; without it a resumed run
        # keeps the stake list stored in its checkpoint. New episodes draw a stake uniformly
        # unless stake_weights says otherwise.
        stakes = sorted(set(int(s) for s in cfg['resume_stakes']))
    curriculum = Curriculum(stakes, cfg.get('promotion_episodes', 32), cfg.get('promotion_rate', .55),
                            enabled=cfg.get('curriculum', True) and not args.all_stakes, last_eval=progress.get('last_eval'),
                            required_decks=decks, deck_floor=cfg.get('promotion_deck_floor', .2))
    validation_objective = dict(metric='equal_deck_win_rate_v1', decks=sorted(decks), minimum=curriculum.minimum)
    # Build a new actor batch after restart; stream differs even on repeated stop/resume without updates.
    env_seed = int(np.random.SeedSequence([seed, progress['update'], progress['restarts']]).generate_state(1, dtype=np.uint64)[0])
    # split_collect: the same batch as two halves, one stepping while the policy runs on the
    # other (collect_split). Execution only: the lanes are the same lanes.
    env_class = SplitEnv if cfg.get('split_collect', False) else NativeEnv
    env = env_class(num_envs=cfg['num_envs'], num_threads=cfg['num_threads'], seed=env_seed,
                    stakes=weighted_stakes(curriculum.stakes, cfg.get('stake_weights')), decks=weighted_decks(decks, cfg.get('deck_weights')), max_steps=cfg['max_steps'], candidates=cfg['candidates'], preview_budget=cfg['preview_budget'],
                    progress_reward_scale=float(cfg.get('progress_reward_scale', 0.)),
                    mask_free_moves=bool(cfg.get('mask_free_moves', False)), **native_options(cfg),
                    **curriculum_options(cfg))
    schema = env.spec()
    model = model_from_config(schema, cfg).to(device)
    require_choice_head(model, native_options(cfg))
    opt = make_optimizer(model, cfg)
    if resuming:
        load_checkpoint(checkpoint, model, opt, schema)
    # Distillation (balatro_ai/distill.py): a frozen teacher the student is pulled towards while
    # its own training win rate is below the teacher's.
    teacher = None
    if cfg.get('teacher_checkpoint') and float(cfg.get('distill_coef', 0.) or 0.) > 0:
        from .distill import load_teacher
        teacher = load_teacher(cfg['teacher_checkpoint'], schema, device)
    progress['effective_execution'] = execution_settings(device, cfg, warn=False)
    progress['effective_optimizer'] = {k:opt.param_groups[0][k] for k in ('lr', 'eps', 'weight_decay', 'fused')}
    packet = env.reset()
    capacity = cfg.get('outcome_states_per_episode', 4)
    outcome_memory = (OutcomeReservoir(cfg['num_envs'], capacity, cfg.get('outcome_samples_per_update', 1024),
                                      seed=env_seed) if capacity else None)
    progress.update(stakes=curriculum.stakes, last_eval=curriculum.last_eval, training_decks=decks,
                    validation_objective=validation_objective)
    progress.setdefault('sample_coverage', {})
    status.update(status='running', device=device, gpu=torch.cuda.get_device_name() if device.startswith('cuda') else None,
                  hardware={'cpu':platform.processor() or platform.machine(), 'threads':os.cpu_count()},
                  config=cfg, schema=schema, resume_env='fresh episodes',
                  model_parameters=sum(p.numel() for p in model.parameters()),
                  effective_progress_scale=effective_progress_scale(cfg, progress['steps']),
                  terminal_reward_scale=float(cfg.get('terminal_reward_scale', 1.)), **progress)
    saved_update = progress['update'] if resuming and checkpoint == ckdir/'latest.pt' else None

    def persist():
        nonlocal saved_update
        path = save_checkpoint(ckdir, model, opt, schema, cfg, progress,
                               rotate=(saved_update != progress['update']))
        saved_update = progress['update']
        return path

    if not resuming:
        persist()
    limit = progress['update'] + args.updates if args.updates is not None else cfg.get('max_updates', 0) or float('inf')
    eval_proc = None
    eval_log = None
    last_command = read_json(run/'control.json')
    command_key = ((last_command.get('requested_at'), last_command.get('command'))
                   if float(last_command.get('requested_at', 0)) < status.started_at else (None, None))
    paused = False
    loop_mark = time.perf_counter()
    check_async_config(cfg)
    ahead = AheadCollector(model) if cfg.get('async_learn', False) else None
    try:
        while progress['update'] < limit and not stop.is_set():
            command = read_json(run/'control.json')
            seen = (command.get('requested_at'), command.get('command'))
            if seen != command_key:
                command_key = seen
                if seen[1] == 'stop':
                    stop.set()
                    break
                if seen[1] in ('pause', 'resume'):
                    paused = seen[1] == 'pause'
                    loop_mark = time.perf_counter()
                    if paused:
                        persist()
                    # A paused status is the external barrier for reading latest.pt.
                    status.update(status='paused' if paused else 'running')
            if paused:
                stop.wait(.25)
                continue
            result = read_json(run/'evaluation.json')
            if eval_proc and eval_proc.poll() is not None:
                status.update(validation_exitcode=eval_proc.returncode)
                eval_proc = None
                eval_log.close()
                eval_log = None
            # Only validation from this run's pending immutable snapshot may change training.
            if (validation_matches_pending(result, progress) and result.get('eval_id') != curriculum.last_eval):
                top = max(curriculum.stakes)
                assessment = curriculum.assess(result)
                promoted = curriculum.observe(result)
                candidate = ckdir/'validation_candidate.pt'
                ranking = validation_ranking(assessment, top, progress, validation_objective)
                if ranking is not None and candidate.exists():
                    atomic_copy(candidate, ckdir/'best.pt')
                    progress['best_validation'] = list(ranking)
                    progress['best_validation_objective'] = validation_objective
                if promoted:
                    env.set_curriculum(weighted_stakes(curriculum.stakes, cfg.get('stake_weights')), weighted_decks(decks, cfg.get('deck_weights')))
                progress.update(stakes=curriculum.stakes, last_eval=curriculum.last_eval,
                                validation_coverage=assessment)
            t0 = time.perf_counter()
            inspect_every = int(cfg.get('inspect_every', 10))
            inspect = inspect_every > 0 and (progress['update'] == 0 or (progress['update'] + 1) % inspect_every == 0)
            trace = {} if inspect else None
            effective_scale = effective_progress_scale(cfg, progress['steps'])
            gather = collect_split if isinstance(env, SplitEnv) else collect

            def collection(start, trace, scale):
                """One rollout from `start` by whichever policy copy runs it, with its trace. Its
                own duration goes into its stats (collect_wall_seconds, see `throughput`)."""
                def run(policy):
                    began = time.perf_counter()
                    out = gather(env, start, policy, cfg['horizon'], device, trace, outcome_memory,
                                 cfg.get('precision', 'fp32'), reward_config=cfg, effective_scale=scale,
                                 policy_chunk=int(cfg.get('policy_chunk', 0)),
                                 pack=bool(cfg.get('pack_rollout', False)))
                    out[3]['collect_wall_seconds'] = time.perf_counter() - began
                    return out + (trace,)
                return run

            if ahead is not None:
                # This update's rollout was collected while the previous update learned; the
                # next one is collected, by the policy as it is now, while this one learns.
                packet, batch, episodes, stats, stake_counts, trace = ahead.take(model, collection(packet, trace, effective_scale))
                coming = progress['update'] + 1
                next_trace = {} if inspect_every > 0 and (coming + 1) % inspect_every == 0 else None
                ahead.start(model, collection(packet, next_trace,
                                              effective_progress_scale(cfg, progress['steps'] + stats['decisions'])))
            else:
                packet, batch, episodes, stats, stake_counts, trace = collection(packet, trace, effective_scale)(model)
            batch['final_frame'] = packet        # this rollout's last frame: the display heads' bootstrap
            t1 = time.perf_counter()
            learn_cfg = cfg
            if teacher is not None:
                # lambda and the learning rate follow the student's win rate over the last
                # distill_window updates; both are kept in progress, so a restart goes on from them.
                from .distill import read_scores, schedule, wean, window_win_rate
                distilling = progress.setdefault('distill', {})
                rate = window_win_rate(distilling, episodes, int(cfg.get('distill_window', 32)))
                coef, lr = schedule(rate, cfg)
                if cfg.get('distill_wean_updates'):
                    # Weaning (2026-12-02 design): from the scorer's points, or (distill_wean_gate) once
                    # the student's training win rate is close to the teacher's, lambda falls slowly to
                    # 0 and the learning rate follows the measured per-update KL.
                    coef, lr = wean(distilling, progress['update'], read_scores(cfg['distill_wean_track']), cfg, coef, lr,
                                    win_rate=rate)
                for group in opt.param_groups:
                    group['lr'] = lr
                distilling.update(student_win_rate=rate, coef=coef, lr=lr)
                learn_cfg = dict(cfg, distill_coef_now=coef)
            # profile_update N: the update that becomes number N runs under the profiler once
            # (timing only), and its summary is written next to the checkpoints.
            if cfg.get('profile_update') is not None and progress['update'] + 1 == int(cfg['profile_update']):
                ppo, summary = profiled(lambda: learn(model, opt, batch, learn_cfg, teacher))
                (run/f"profile-u{progress['update'] + 1}.json").write_text(json.dumps(summary, indent=1), encoding='utf-8')
            else:
                ppo = learn(model, opt, batch, learn_cfg, teacher)
            if teacher is not None:
                progress['distill']['last_kl'] = ppo.get('kl')
            del batch
            # release_gpu_cache: hand the learner's cached GPU memory back (12-01, the laptop: on
            # Windows it counts against system memory, 8 GB kept through the next collection).
            # Results are unchanged; the next update allocates it again.
            if cfg.get('release_gpu_cache', False) and torch.cuda.is_available():
                torch.cuda.empty_cache()
            t2 = time.perf_counter()
            progress['update'] += 1
            progress['steps'] += stats['decisions']
            progress['meaningful_steps'] += stats['meaningful_decisions']
            for key in STAT_KEYS:
                progress['stats'][key] = progress['stats'].get(key, 0) + stats[key]
            for group, counts in stats['coverage'].items():
                aggregate = progress['sample_coverage'].setdefault(group, {})
                for key, count in counts.items():
                    aggregate[key] = aggregate.get(key, 0) + count
            for i in range(1, 9):
                if stake_counts[i]:
                    key = str(i)
                    progress['sample_by_stake'][key] = progress['sample_by_stake'].get(key, 0) + int(stake_counts[i])
            for row in episodes:
                add_episode(progress['train'], row)
            if episodes:
                progress['recent_episode'] = dict(episodes[-1])
            update = progress['update']
            every = cfg.get('eval_every', 50)
            launch_eval = bool(every and update % every == 0 and eval_proc is None)
            if launch_eval:
                progress['pending_eval'] = update
            save_every = int(cfg.get('save_every', 10))
            # A long main-line run keeps immutable snapshots so any point can be evaluated or forked later.
            archive_every = int(cfg.get('archive_every', 0))
            archive_now = archive_every > 0 and update % archive_every == 0
            if (save_every > 0 and update % save_every == 0) or launch_eval or archive_now or update == limit:
                latest = persist()
                if archive_now:
                    (ckdir/'archive').mkdir(exist_ok=True)
                    atomic_copy(latest, ckdir/'archive'/f'u{update}.pt')
                if launch_eval:
                    snap = ckdir/'validation_candidate.pt'
                    atomic_copy(latest, snap)
                    progress['pending_eval_sha256'] = hashlib.sha256(snap.read_bytes()).hexdigest()
                    progress['pending_eval_stake'] = max(curriculum.stakes)
                    # Persist the external snapshot identity without changing that
                    # immutable candidate; a restart can safely consume its result.
                    persist()
                    eval_log = (run/'validation.log').open('w', encoding='utf-8')
                    cmd = validation_command(snap, run, max(curriculum.stakes), cfg, decks)
                    eval_proc = subprocess.Popen(cmd, stdout=eval_log, stderr=subprocess.STDOUT)
            if trace is not None:
                write_json(run/'public_view.json', trace)
            now = time.perf_counter()
            elapsed = now - loop_mark
            loop_mark = now
            row = status.update(**progress, status='running', evaluation=result, ppo=ppo,
                                effective_progress_scale=effective_scale,
                                **throughput(stats, t1 - t0, t2 - t1, elapsed, cfg),
                                interval_stats=stats, validation_running=eval_proc is not None)
            log_metric(run, row, cfg.get('metric_bytes', 32*1024*1024))
            print_every = int(cfg.get('print_every', 10))
            if print_every > 0 and (update == 1 or update % print_every == 0):
                print(f"update {update} steps {progress['steps']}  collection {row['collection_dps']:.0f}/s  training {row['train_dps']:.0f}/s", flush=True)
        persist()
        status.update(status='stopped' if stop.is_set() else 'completed', **progress)
    finally:
        if ahead is not None:
            # A rollout collected ahead when the run ends is not learned from.
            ahead.close()
        if eval_proc and eval_proc.poll() is None:
            eval_proc.terminate()
            try:
                eval_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                eval_proc.kill()
                eval_proc.wait()
        if eval_log:
            eval_log.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/laptop.json')
    parser.add_argument('--run', default='runs/laptop')
    parser.add_argument('--updates', type=int, help='additional PPO updates; default runs until stopped')
    parser.add_argument('--resume', nargs='?', const='auto', default=None)
    parser.add_argument('--all-stakes', action='store_true')
    args = parser.parse_args(argv)
    if args.updates is not None and args.updates < 0:
        parser.error('--updates must be nonnegative')
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
    run = Path(args.run).resolve()
    run.mkdir(exist_ok=True, parents=True)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_:stop.set())
    with run_lock(run):
        status = Status(run)
        try:
            main_loop(args, cfg, run, status, stop)
        except BaseException as err:
            status.update(status='error', error=f'{type(err).__name__}: {err}')
            raise
        finally:
            status.close()


if __name__ == '__main__':
    main()
