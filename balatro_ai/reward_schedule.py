"""Explicit, checkpointed reward objectives on top of the native gamma=1 potential.

The native engine already computes terminal +/-1, a telescoping public potential,
and optional high-water progress. Transform only the latter two configured scales;
never multiply the potential, clip negative shaping, or read an autoreset as a terminal.
"""
import math

import numpy as np

NATURAL = {'win', 'loss', 'won', 'lost'}


def validate_reward_config(config):
    if float(config.get('gamma', 1.)) != 1.:
        raise ValueError('native potential shaping requires gamma=1')
    for key, default in (('progress_reward_scale', 0.), ('terminal_reward_scale', 1.)):
        value = float(config.get(key, default))
        if not math.isfinite(value) or (not 0 <= value <= 1 if key.startswith('progress') else value <= 0):
            raise ValueError(f'invalid {key}')
    power = float(config.get('progress_reward_power', 1.))
    if not math.isfinite(power) or not 1 <= power <= 4:
        raise ValueError('invalid progress_reward_power: expected 1 (linear) to 4')
    if not isinstance(config.get('potential_shaping', True), bool):
        raise ValueError('potential_shaping must be true or false')
    schedule = config.get('progress_reward_schedule')
    if schedule is None:
        return
    if not isinstance(schedule, dict) or schedule.get('kind') != 'linear':
        raise ValueError('progress_reward_schedule must be a declared linear schedule')
    start, end = schedule.get('start_steps'), schedule.get('end_steps')
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        raise ValueError('progress_reward_schedule needs 0 <= start_steps < end_steps')
    final = float(schedule.get('final_scale', math.nan))
    if not math.isfinite(final) or not 0 <= final <= 1:
        raise ValueError('progress_reward_schedule final_scale must be in [0,1]')


def effective_progress_scale(config, steps):
    base = float(config.get('progress_reward_scale', 0.))
    schedule = config.get('progress_reward_schedule')
    if schedule is None:
        return base
    fraction = min(1., max(0., (steps - schedule['start_steps']) /
                           (schedule['end_steps'] - schedule['start_steps'])))
    return base + fraction * (float(schedule['final_scale']) - base)


def validate_resume_config(config, previous):
    validate_reward_config(config)
    defaults = dict(width=128, layers=3, heads=4, score_prior=0.,
                    architecture='entity_transformer_v1', public_arithmetic='none', whatif_prior=0.,
                    candidate_scorer='additive', block_gate='residual')
    for key, default in defaults.items():
        if config.get(key, default) != previous.get(key, default):
            raise ValueError(f'--resume changed model setting {key}')
    for key, default in (('progress_reward_scale', 0.), ('terminal_reward_scale', 1.),
                         ('progress_reward_schedule', None), ('progress_reward_power', 1.), ('gamma', 1.),
                         ('potential_shaping', True)):
        if config.get(key, default) != previous.get(key, default):
            raise ValueError(f'--resume changed reward objective {key}; use a new explicit lineage')


def transform_rewards(current, following, *, native_scale=0., progress_scale=0., terminal_scale=1.,
                      progress_power=1., potential_shaping=True):
    """Return reward array and additive aggregate components for one vector step.

    ``progress_power`` shapes the progress part: moving the high-water mark from stage a to
    stage b pays ``progress_scale * ((b/24)**power - (a/24)**power)``. Power 1 is the plain
    reward (every blind worth the same, the unchanged code path); with a larger power later
    blinds pay more, and a whole run still sums to ``progress_scale``.

    ``potential_shaping=False`` leaves out the engine's built-in potential (at most 0.195 over
    a run: paid while the run advances, taken back at its end). Only the terminal reward and
    the progress reward remain, computed directly rather than by subtraction, so with
    ``progress_scale=0`` a run pays exactly +-1 at its last step and nothing before. This is
    for the ablation that trains on the ending alone; the default keeps every path unchanged.
    """
    rewards = np.asarray(following['rewards'], dtype=np.float32)
    batch = len(rewards)
    has_history = current['global'].shape[1] > 1111
    if not has_history and (native_scale or progress_scale):
        raise ValueError('progress reward transformation requires high-water observation history')
    if has_history:
        # Recover exact integer stages from the normalized public observation.
        before = np.rint(current['global'][:, 1111] * 24).astype(np.int32)
        after = np.rint(following['global'][:, 1111] * 24).astype(np.int32)
    else:
        before = after = np.zeros(batch, dtype=np.int32)
    terminal = np.zeros(batch, np.float32)
    valid = np.ones(batch, bool)
    for episode in following['episodes']:
        index = int(episode['env'])
        reason = episode.get('reason')
        if has_history:
            after[index] = int(episode.get('furthest_cleared', before[index]))
        if reason in NATURAL and not episode.get('truncated', False):
            terminal[index] = 1. if episode['won'] else -1.
        elif reason != 'step_limit':
            valid[index] = False
    delta = np.maximum(after - before, 0).astype(np.float32) / 24
    delta[~valid] = 0.
    native_progress = np.float32(native_scale) * delta
    potential = rewards - terminal - native_progress
    potential[~valid] = 0.
    if not potential_shaping:
        if progress_power != 1.:
            top = np.maximum(after, before).astype(np.float64) / 24
            progress = (top ** progress_power - (before.astype(np.float64) / 24) ** progress_power).astype(np.float32)
        else:
            progress = delta
        progress = np.float32(progress_scale) * progress
        result = np.float32(terminal_scale) * terminal + progress
        result[~valid] = 0.
        return result, dict(terminal=float((terminal * terminal_scale).sum(dtype=np.float64)),
                            potential=0., progress=float(progress[valid].sum(dtype=np.float64)))
    if progress_power != 1.:
        top = np.maximum(after, before).astype(np.float64) / 24
        paid = (top ** progress_power - (before.astype(np.float64) / 24) ** progress_power).astype(np.float32)
        paid[~valid] = 0.
        result = rewards - native_progress + np.float32(progress_scale) * paid
        result = result + np.float32(terminal_scale - 1.) * terminal
        result[~valid] = 0.
        return result, dict(terminal=float((terminal * terminal_scale).sum(dtype=np.float64)),
                            potential=float(potential.sum(dtype=np.float64)),
                            progress=float((paid * progress_scale).sum(dtype=np.float64)))
    if native_scale == progress_scale and terminal_scale == 1.:
        result = rewards.copy()
    else:
        result = rewards + np.float32(progress_scale - native_scale) * delta
        result = result + np.float32(terminal_scale - 1.) * terminal
    result[~valid] = 0.
    return result, dict(terminal=float((terminal * terminal_scale).sum(dtype=np.float64)),
                        potential=float(potential.sum(dtype=np.float64)),
                        progress=float((delta * progress_scale).sum(dtype=np.float64)))


def decision_diagnostics(current, actions, active):
    """Chosen action types and exact draw-helper coverage of offered discard rows."""
    candidates = np.asarray(current['candidates'])
    types = candidates[np.arange(len(actions)), np.asarray(actions), 0].astype(np.int64)
    keys, counts = np.unique(types[active], return_counts=True)
    actions_count = {str(k): int(v) for k, v in zip(keys, counts)}
    discard = (candidates[:, :, 0] == 1) & np.asarray(current['mask'], bool) & active[:, None]
    supported = discard & (candidates[:, :, 32] > 0) if candidates.shape[-1] > 32 else np.zeros_like(discard)
    return actions_count, dict(discard_actions=int(discard.sum()), supported_discard_actions=int(supported.sum()))
