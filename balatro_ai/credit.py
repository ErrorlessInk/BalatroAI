"""Whole-run return estimators with explicit observed rollout boundaries.

Macro credit never defers actor samples through optimizer updates. Its partial
tail bootstraps from the actual final public state, including a tactical state.
Free-reorder credit changes only trace decay; reorder actions still consume the
same raw-step rollout horizon and remain actor/critic samples.
"""
import torch

from .ppo import gae


def compute_advantages(batch, cfg):
    mode = cfg.get('credit_assignment', 'primitive')
    if mode not in ('primitive', 'macro', 'free_reorder'):
        raise ValueError(f'unknown credit_assignment: {mode!r}')
    gamma, lam = float(cfg.get('gamma', 1.)), float(cfg.get('gae_lambda', .98))
    if mode in ('macro', 'free_reorder') and gamma != 1.:
        raise ValueError(f'{mode} credit requires gamma=1; primitive-duration discounting is not implemented')
    rewards, values, next_values = (batch[k] for k in ('rewards', 'values', 'next_values'))
    terminated, truncated, valid = (batch[k].bool() for k in ('terminated', 'truncated', 'valid'))
    if mode == 'free_reorder':
        candidates = batch['obs']['candidates']
        actions = batch['actions'].to(device=candidates.device, dtype=torch.long).reshape(-1)
        selected = candidates[torch.arange(actions.numel(), device=candidates.device), actions]
        selected = selected[:, [0, 15]].to(device=values.device)
        kind = selected[:, 0]
        # Both the exact enum and the native free flag must certify this chosen
        # transition. Zero reward and single-choice screens do not imply free.
        free = ((kind >= 15) & (kind <= 20) & (kind == kind.round()) &
                (selected[:, 1] > 0)).reshape_as(valid) & valid
        trace_lambda = torch.full_like(values, lam).masked_fill(free, 1.)
        delta = rewards + gamma * next_values.masked_fill(terminated, 0.) - values
        trace = torch.zeros_like(values[0])
        advantage = torch.empty_like(values)
        for t in range(len(values) - 1, -1, -1):
            carry = ~(terminated[t] | truncated[t])
            trace = (delta[t] + gamma * trace_lambda[t] * trace * carry).masked_fill(~valid[t], 0.)
            advantage[t] = trace
        return advantage, advantage + values
    advantage, returns = gae(rewards, values, next_values, terminated, truncated,
                             gamma=gamma, lam=lam, valid=valid)
    if mode == 'primitive':
        return advantage, returns
    meta = batch['obs'].get('meta')
    if meta is None:
        raise ValueError('macro credit requires public phase meta')
    phase = meta[..., 0].to(device=values.device).reshape_as(valid).long()
    choices = batch['obs']['mask'].sum(-1).to(device=values.device).reshape_as(valid)
    # Single-choice screens have no policy decision and must not add lambda decay.
    # Free rearrangements with alternatives remain decisions; the native budget
    # bounds their chains. Both cases are also reported by the collector.
    macro = valid & (phase != cfg.get('tactical_phase', 1)) & (choices > 1)
    macro_lam = float(cfg.get('macro_gae_lambda', lam))
    if not 0 <= macro_lam <= 1:
        raise ValueError('macro_gae_lambda must lie in [0,1]')
    reward_sum = torch.zeros_like(values[0])
    endpoint_value = torch.zeros_like(values[0])
    next_advantage = torch.zeros_like(values[0])
    for t in range(len(values)-1, -1, -1):
        boundary = terminated[t] | truncated[t]
        boundary = torch.ones_like(boundary) if t == len(values)-1 else boundary | ~valid[t+1]
        # next_values already contains a timeout's final-state value, not its reset.
        # Before a censored action this is the last observed pre-fault state value.
        tail = next_values[t].masked_fill(terminated[t], 0.)
        reward_sum = reward_sum.masked_fill(boundary, 0.)
        endpoint_value = torch.where(boundary, tail, endpoint_value)
        next_advantage = next_advantage.masked_fill(boundary, 0.)
        reward_sum = reward_sum + rewards[t].masked_fill(~valid[t], 0.)
        current = reward_sum + endpoint_value - values[t] + macro_lam * next_advantage
        chosen = macro[t]
        advantage[t] = torch.where(chosen, current, advantage[t])
        returns[t] = advantage[t] + values[t]
        reward_sum = reward_sum.masked_fill(chosen, 0.)
        endpoint_value = torch.where(chosen, values[t], endpoint_value)
        next_advantage = torch.where(chosen, current, next_advantage)
    return advantage, returns
