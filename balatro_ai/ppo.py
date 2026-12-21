"""PPO update and episode-safe advantage/terminal outcome targets."""
from contextlib import nullcontext

import numpy as np
import torch
from torch.nn import functional as F

from .distill import distill_terms
from .performance import (COMPILE_LOCK, autocast_scope, equal_length_classes, execution_settings, forward_by_length,
                          length_classes, policy_forward,
                          stage_rollout)


class OutcomeReservoir:
    """Keep each run's initial observation and a uniform sample of its later decisions."""
    def __init__(self, num_envs, per_episode=4, completed_limit=1024, seed=0):
        if not 1 <= per_episode <= 4 or not 1 <= completed_limit <= 1024:
            raise ValueError('outcome reservoir supports 1–4 states/run and 1–1024 labels/update')
        self.capacity = per_episode
        self.limit = completed_limit
        self.rng = np.random.default_rng(seed)
        self.slots = [[] for _ in range(num_envs)]
        self.seen = np.zeros(num_envs, dtype=np.int64)
        self.ready = []
        self.labels_seen = 0

    def observe(self, frame, ended, wins):
        self.seen += 1
        # Reservoir algorithm R over decisions after the initial state, whose slot is reserved.
        drawn = 1 + self.rng.integers(np.maximum(self.seen-1, 1))
        targets = np.where(self.seen <= self.capacity, self.seen-1, drawn)
        for i in np.flatnonzero(targets < self.capacity):
            slot = int(targets[i])
            entity = frame['entities'][i]
            used = np.flatnonzero(entity[:, 0])
            n = int(used[-1])+1 if len(used) else 1
            row = {'global':frame['global'][i].copy(), 'entities':entity[:n].copy()}
            if 'meta' in frame:
                row['meta'] = frame['meta'][i].copy()
            if 'inventory' in frame:
                inventory = frame['inventory'][i]
                used = np.flatnonzero(inventory[:, 6])
                n = int(used[-1])+1 if len(used) else 1
                row['inventory'] = inventory[:n].copy()
            if slot == len(self.slots[i]):
                self.slots[i].append(row)
            else:
                self.slots[i][slot] = row
        for i in np.flatnonzero(ended):
            if np.isfinite(wins[i]):
                for row in self.slots[i]:
                    self.labels_seen += 1
                    sample = (row, float(wins[i]))
                    if len(self.ready) < self.limit:
                        self.ready.append(sample)
                    else:
                        j = int(self.rng.integers(self.labels_seen))
                        if j < self.limit:
                            self.ready[j] = sample
            self.slots[i] = []
            self.seen[i] = 0

    def drain(self):
        ready, self.ready = self.ready, []
        self.labels_seen = 0
        return ready


def completed_loss(model, samples, device, precision='fp32'):
    rows, labels = zip(*samples)
    if any(row.keys() != rows[0].keys() for row in rows[1:]):
        raise ValueError('inconsistent completed observation schema')
    state = {k:torch.as_tensor(np.stack([r[k] for r in rows]), device=device)
             for k in rows[0] if k not in ('entities', 'inventory')}
    # Each public set was compacted independently when sampled. Never pad inventory
    # to the entity length or infer its presence from the first sample alone.
    for key in ('entities', 'inventory'):
        if key in rows[0]:
            values = [torch.from_numpy(row[key]) for row in rows]
            state[key] = torch.nn.utils.rnn.pad_sequence(values, batch_first=True).to(device)
    target = torch.tensor(labels, dtype=torch.float32, device=device)
    with autocast_scope(device, precision):
        logits = model.outcome_logits(state)
    return F.binary_cross_entropy_with_logits(logits.float(), target)


def gae(rewards, values, next_values, terminated, truncated, gamma=1., lam=.98, valid=None):
    """next_values at timeouts must come from their final observation before autoreset."""
    if valid is None:
        valid = torch.ones_like(terminated, dtype=torch.bool)
    delta = rewards + gamma * next_values.masked_fill(terminated, 0.) - values
    trace = torch.zeros_like(values[0])
    advantages = torch.empty_like(values)
    for t in range(len(values) - 1, -1, -1):
        carry = ~(terminated[t] | truncated[t])
        trace = (delta[t] + gamma * lam * trace * carry).masked_fill(~valid[t], 0.)
        advantages[t] = trace
    return advantages, advantages + values


def outcome_targets(wins, done):
    """Backfill completed natural outcomes within a rollout; NaN denotes an unknown label."""
    future = torch.full_like(wins[0], torch.nan)
    labels = torch.empty_like(wins)
    for t in range(len(wins)-1, -1, -1):
        future = torch.where(done[t], wins[t], future)
        labels[t] = future
    return labels


DISPLAY_PREFIX = 'display_'


def running_at_end(ended):
    """[T, N]: True for the decisions of the run still going when the rollout stops (after each lane's
    last end)."""
    running = torch.empty_like(ended)
    alive = torch.ones_like(ended[0])
    for t in range(len(ended)-1, -1, -1):
        alive = alive & ~ended[t]
        running[t] = alive
    return running


def display_targets(labels, ended, final_probs):
    """Labels of the display win heads (author 12-04): the run's outcome where it ended inside the rollout
    (``labels``, backfilled by `outcome_targets`), else for the run still going at the rollout's end the
    state head's estimate at its last state (``final_probs`` [N]; None leaves those unknown); runs cut by
    the step limit stay NaN."""
    targets = labels.clone()
    if final_probs is not None:
        running = running_at_end(ended)
        targets = torch.where(running, final_probs.to(labels)[None].expand_as(labels), targets)
    return targets


def _masked_mean(values, mask):
    return values.masked_fill(~mask, 0.).sum() / mask.sum().clamp_min(1)


def normalize_actor_advantages(advantages, actor, hand, per_phase=False):
    """Forced transitions retain critic targets but cannot skew policy normalization."""
    advantages = advantages.float()
    result = torch.zeros_like(advantages)
    groups = (actor & hand, actor & ~hand) if per_phase else (actor,)
    for group in groups:
        mean = _masked_mean(advantages, group)
        centered = (advantages-mean).masked_fill(~group, 0.)
        variance = _masked_mean(centered.square(), group)
        result += centered / variance.sqrt().clamp_min(1e-6)
    return result


_COMPILED = {}


def learner_module(model, cfg):
    """What the learner's forward runs through: the model itself, or with ``compile_learner`` a
    ``torch.compile`` wrapper of it (made once per model, sharing its parameters, so the
    optimizer steps what runs; nothing is added to what a checkpoint saves). The compiled
    kernels fuse small operations; the maths is the same and only float rounding differs
    (tests/test_compiled_learner.py). Shapes are fixed (``dynamic=False``; see `optimize`). A model
    with a separate critic is left as it is."""
    if not cfg.get('compile_learner') or getattr(model, 'critic', None) is not None:
        return model
    compiled = _COMPILED.get(id(model))
    if compiled is None or compiled._orig_mod is not model:
        # A long run meets a few entity-list lengths (multiples of 8) and inventory widths
        # (multiples of 16), each compiled once; the default limit of 8 graphs per function
        # stopped compiling after the first few (11-29), so it is raised.
        import torch._dynamo
        for name in ('recompile_limit', 'cache_size_limit'):
            if hasattr(torch._dynamo.config, name):
                setattr(torch._dynamo.config, name, max(int(getattr(torch._dynamo.config, name)), 64))
        if hasattr(torch._dynamo.config, 'accumulated_recompile_limit'):
            torch._dynamo.config.accumulated_recompile_limit = max(torch._dynamo.config.accumulated_recompile_limit, 512)
        compiled = _COMPILED[id(model)] = torch.compile(model, dynamic=False)
    return compiled


def pad_rows(x, multiple):
    """``x`` [batch, rows, ...] with empty (zero) rows added up to a multiple of ``multiple`` rows."""
    extra = -x.shape[1] % multiple
    if not extra:
        return x
    return F.pad(x, (0, 0) * (x.dim() - 2) + (0, extra))


def optimize(model, optimizer, obs, actions, old_logp, advantages, returns, outcomes, cfg, completed=None, rows=None,
             teacher=None, display=None):
    """One PPO update. With ``recompute_activations`` the attention blocks keep no intermediate
    results for the backward pass and recompute them there (model.py, ``recompute``): the same
    gradients with much less GPU memory, at the cost of one more forward pass of the blocks.
    It is on only inside this call, so collection and evaluation never see it.

    ``rows`` (a 1-D index of ``obs``, one per target): train on those rows of the rollout, read in
    place, instead of on a copy of them; the targets are already the chosen rows'. The minibatches
    hold the same rows in the same order and shapes as with the copy, so the result is the same
    bit for bit (tests/test_learner_rows.py).

    ``teacher`` (a frozen network of the same shape) with ``cfg['distill_coef_now']`` > 0 adds the
    teacher-matching terms of balatro_ai/distill.py to every minibatch, weighted by that
    coefficient; without either the update is unchanged.

    ``display`` (one label per target, NaN unknown; `display_targets`): trains the display win heads by
    binary cross-entropy, the state head and the action head on the taken move, times
    ``cfg['display_coef']``. Their features are detached and their gradients clipped on their own, so
    every other weight trains exactly as without them (tests/test_display_heads.py)."""
    switch = bool(cfg.get('recompute_activations', False))
    nets = [m for m in model.modules() if hasattr(m, 'blocks')]
    previous = [getattr(m, 'recompute', False) for m in nets]
    for m in nets:
        m.recompute = switch
    try:
        metrics = _optimize(model, optimizer, obs, actions, old_logp, advantages, returns, outcomes, cfg, completed, rows,
                            teacher, display=display)
    finally:
        for m, was in zip(nets, previous):
            m.recompute = was
    metrics['recompute_activations'] = int(switch)
    return metrics


def _optimize(model, optimizer, obs, actions, old_logp, advantages, returns, outcomes, cfg, completed=None, rows=None,
              teacher=None, display=None):
    device = next(model.parameters()).device
    count = actions.numel()
    if count == 0:
        raise ValueError('no valid decisions to train')
    if rows is not None:
        rows = torch.as_tensor(rows, dtype=torch.long, device='cpu')
        if rows.dim() != 1 or len(rows) != count:
            raise ValueError('rows names one rollout row per target')

    def pick(t):
        return t if rows is None else t[rows.to(t.device)]
    settings = execution_settings(device, cfg)
    actor = pick(obs['mask']).sum(-1) > 1
    hand = (pick(obs['meta'])[:, 0] == getattr(model, 'tactical_phase', 1) if 'meta' in obs
            else torch.ones(count, dtype=torch.bool, device=actor.device))
    advantages = normalize_actor_advantages(advantages, actor, hand,
                                            bool(cfg.get('phase_advantage_norm', False)))
    # Normalize before moving; both arms share masks, order and global trim bound.
    counts = dict(actor_samples=int(actor.sum()), forced_count=int((~actor).sum()),
                  policy_hand_count=int((actor & hand).sum()),
                  policy_macro_count=int((actor & ~hand).sum()),
                  value_hand_count=int(hand.sum()), value_macro_count=int((~hand).sum()))
    # Small CPU metadata preserves per-minibatch attention trimming in both arms.
    # It avoids inspecting a CUDA tensor (and synchronizing) inside the update loop.
    present = pick((obs['entities'][:, :, 0] != 0).cpu())
    entity_limits = (present * torch.arange(1, present.shape[1]+1)).amax(1).clamp_min(1)
    shows = display is not None
    if shows and (getattr(model, 'display_state', None) is None or getattr(model, 'critic', None) is not None):
        raise ValueError('display targets need a model with display heads and no separate critic')
    obs, targets = stage_rollout(obs, (actions.long(), old_logp.float(), advantages.float(),
                                      returns.float(), outcomes.float(), actor, hand)
                                 + ((display.float(),) if shows else ()),
                                device, settings['rollout_device'], rows=rows)
    actions, old_logp, advantages, returns, outcomes, actor, hand = targets[:7]
    # The display heads are clipped on their own, so the shared network's clipping never sees them.
    display_params = [p for n, p in model.named_parameters() if n.startswith(DISPLAY_PREFIX)]
    main_params = [p for n, p in model.named_parameters() if not n.startswith(DISPLAY_PREFIX)]
    display_coef = float(cfg.get('display_coef', 1.))
    display_sums = torch.zeros(2, device=device)
    display_n = torch.zeros((), device=device)
    stored_rows = None if rows is None else rows.to(actions.device)
    names = ('policy_loss', 'value_loss', 'outcome_loss', 'entropy', 'kl', 'clip_fraction', 'grad_norm')
    sums = torch.zeros(len(names), device=device)
    weights = torch.zeros(len(names), device=device)
    phase_sums = torch.zeros((2, 3), device=device)
    phase_weights = torch.zeros((2, 3), device=device)
    samples = steps = epochs = 0
    batch_size = max(1, int(cfg.get('minibatch', 256)))
    clip = cfg.get('clip_ratio', .2)
    entropy_hand = float(cfg.get('entropy_coef', .01))
    entropy_macro = float(cfg.get('entropy_coef_macro', entropy_hand))
    aux_sum = torch.zeros((), device=device)
    aux_n = 0
    num_batches = (count+batch_size-1)//batch_size
    # A separate critic (model.critic) gives the values; the actor still trains its own value
    # head as before, and each network's gradient is clipped on its own.
    critic = getattr(model, 'critic', None)
    if critic is not None:
        from .performance import actor_forward, critic_value
        critic_params = list(critic.parameters())
        critic_ids = {id(p) for p in critic_params}
        actor_params = [p for p in model.parameters() if id(p) not in critic_ids]
        critic_sums = torch.zeros(2, device=device)       # the actor's value loss, the critic's grad norm
        critic_weight = torch.zeros((), device=device)
    learner = learner_module(model, cfg)
    # length_groups N > 1 (performance.length_classes): each minibatch's forward passes run in at most
    # N classes of similar entity count. Not with a separate critic, whose passes are not split.
    length_groups = max(1, int(cfg.get('length_groups', 1) or 1)) if critic is None else 1
    # A compiled step pads entity lists to a multiple of this; with length_groups its classes are equal
    # parts (performance.equal_length_classes), so it still meets only a few shapes.
    length_multiple = max(1, int(cfg.get('length_multiple', 8) or 8))
    # The shapes (rows, entity bound, inventory width) this compiled learner has run: a step meeting a new
    # one may compile, and holds COMPILE_LOCK through its forward passes (collection waits meanwhile).
    shapes_run = learner.__dict__.setdefault('_shapes_run', set()) if learner is not model else set()
    # Categorical value heads (value_dist.py) learn the same returns by cross-entropy.
    dist_bins = int(getattr(model, 'value_bins', 0) or 0) if critic is None else 0
    dist_coef = float(cfg.get('value_dist_coef', 0.1))
    dist_sum = torch.zeros((), device=device)
    dist_n = 0
    # Distillation from a frozen teacher (balatro_ai/distill.py): its outputs on the same minibatch,
    # without gradient, pull the student's move distribution, value and win logit towards its own.
    distill_now = float(cfg.get('distill_coef_now', 0.) or 0.) if teacher is not None else 0.
    if distill_now > 0 and (critic is not None or dist_bins):
        raise ValueError('a teacher needs a model without a separate critic or value-distribution heads')
    distill_sums = torch.zeros(3, device=device)
    distill_n = 0
    for epoch in range(max(1, int(cfg.get('epochs', 2)))):
        # CPU RNG gives exactly the same permutation for both storage devices.
        cpu_order = torch.randperm(count, device='cpu')
        order = cpu_order.to(actions.device)
        epoch_kl = torch.zeros((), device=device)
        epoch_actors = torch.zeros((), device=device)
        for j, (cpu_idx, idx) in enumerate(zip(cpu_order.split(batch_size), order.split(batch_size))):
            bound = int(entity_limits[cpu_idx].max())
            # The compiled kernels get fixed shapes only (a backward kernel failed on shapes that
            # change): full minibatches, entity lists padded up to a multiple of eight (the padding
            # rows are absent entities, masked out as in any shorter row). Others run plain.
            compiled_step = learner is not model and len(idx) == batch_size
            if compiled_step:
                bound = -(-bound // length_multiple) * length_multiple
            at = idx if stored_rows is None else stored_rows[idx]
            batch = {k:(v[at, :bound] if k == 'entities' else v[at]).to(device)
                     for k,v in obs.items()}
            if batch['entities'].shape[1] < bound:
                batch['entities'] = F.pad(batch['entities'], (0, 0, 0, bound - batch['entities'].shape[1]))
            if compiled_step and 'inventory' in batch:
                # The inventory width follows the rollout (the deck's card groups, 55-66 rows and
                # growing within a run); empty rows (count 0) pool to nothing.
                batch['inventory'] = pad_rows(batch['inventory'], 16)
            picked = [x[idx].to(device) for x in targets]
            a, old, adv, target, y, active, is_hand = picked[:7]
            # length_groups: a plain step's rows go through the networks in classes of similar entity
            # count, each padded to its own longest row only (the same minibatch, loss and gradient up
            # to rounding). A compiled step uses equal parts with rounded bounds (fixed shapes), or one
            # pass when the minibatch does not split evenly.
            classes = None
            if length_groups > 1 and not compiled_step:
                classes = [(rows.to(device), limit)
                           for rows, limit in length_classes(entity_limits[cpu_idx], length_groups)]
            elif length_groups > 1 and batch_size % length_groups == 0:
                classes = [(rows.to(device), limit) for rows, limit in
                           equal_length_classes(entity_limits[cpu_idx], length_groups, length_multiple)]
            guard = nullcontext()
            if compiled_step:
                width = batch['inventory'].shape[1] if 'inventory' in batch else 0
                shapes = ({(len(rows), limit, width) for rows, limit in classes} if classes
                          else {(len(idx), bound, width)})
                if shapes - shapes_run:
                    guard = COMPILE_LOCK
                    shapes_run |= shapes
            shown = ()
            if critic is None:
                more = {'display': True} if shows else {}
                with guard:
                    if dist_bins:
                        logits, value, win_logit, value_logits, *shown = forward_by_length(
                            learner if compiled_step else model, batch, settings['precision'], classes,
                            value_dist=True, **more)
                    else:
                        logits, value, win_logit, *shown = forward_by_length(
                            learner if compiled_step else model, batch, settings['precision'], classes, **more)
            else:
                logits, own_value, win_logit = actor_forward(model, batch, settings['precision'])
            log_probs = logits.log_softmax(-1)
            lp = log_probs.gather(1, a[:, None]).squeeze(1)
            log_ratio = lp - old
            ratio = log_ratio.exp()
            row_pi = -torch.minimum(ratio*adv, ratio.clamp(1.-clip, 1.+clip)*adv)
            loss_pi = _masked_mean(row_pi, active)
            if critic is None:
                row_v = .5 * (value-target).square()
                loss_v = row_v.mean()
            if completed is None:
                # Stateless benchmarking can use the local completed-window auxiliary.
                known = y.isfinite()
                aux = F.binary_cross_entropy_with_logits(win_logit, y.nan_to_num(), reduction='none')
                loss_out = (aux * known).sum() / known.sum().clamp_min(1)
            else:
                # Completed run labels get one pass. No historical actor actions or ratios enter PPO.
                examples = (completed[j*len(completed)//num_batches:(j+1)*len(completed)//num_batches]
                            if epoch == 0 else [])
                loss_out = (completed_loss(model, examples, device, settings['precision'])
                            if examples else aux_sum.new_zeros(()))
                aux_sum += loss_out.detach()*len(examples)
                aux_n += len(examples)
            row_entropy = -(log_probs.exp() * log_probs.masked_fill(~batch['mask'], 0.)).sum(-1)
            entropy = _masked_mean(row_entropy, active)
            entropy_bonus = entropy_hand * entropy
            if entropy_macro != entropy_hand:
                # Run-level decisions can carry their own exploration weight (AlphaDefect uses
                # 0.01 in combat and 0.05 outside it); equal weights reduce to the line above.
                weight = torch.where(is_hand, row_entropy.new_tensor(entropy_hand),
                                     row_entropy.new_tensor(entropy_macro))
                entropy_bonus = _masked_mean(row_entropy * weight, active)
            value_coef = cfg.get('value_coef', .5)
            if critic is None:
                loss = loss_pi + value_coef*loss_v + cfg.get('outcome_coef', .1)*loss_out - entropy_bonus
                if dist_bins:
                    from .value_dist import loss as dist_loss
                    loss_dist = dist_loss(value_logits, target, *model.value_range)
                    loss = loss + dist_coef * loss_dist
                    dist_sum += loss_dist.detach() * len(idx)
                    dist_n += len(idx)
                if distill_now > 0:
                    with torch.no_grad():
                        t_logits, t_value, t_win = forward_by_length(teacher, batch, settings['precision'],
                                                                     classes)[:3]
                    d_kl, d_value, d_win = distill_terms(logits, value, win_logit, t_logits, t_value, t_win,
                                                         batch['mask'], active)
                    loss = loss + distill_now * (d_kl + value_coef*d_value + cfg.get('outcome_coef', .1)*d_win)
                    distill_sums += torch.stack((d_kl.detach(), d_value.detach(), d_win.detach())) * len(idx)
                    distill_n += len(idx)
                if shows:
                    labels = picked[7]
                    known = labels.isfinite()
                    labels = labels.nan_to_num()
                    row_state = F.binary_cross_entropy_with_logits(shown[0], labels, reduction='none')
                    taken = shown[1].gather(1, a[:, None]).squeeze(1)
                    row_action = F.binary_cross_entropy_with_logits(taken, labels, reduction='none')
                    loss_state, loss_action = _masked_mean(row_state, known), _masked_mean(row_action, known)
                    loss = loss + display_coef * (loss_state + loss_action)
                    display_sums += torch.stack((loss_state.detach(), loss_action.detach())) * known.sum()
                    display_n += known.sum()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(main_params, cfg.get('max_grad_norm', .5),
                                                      error_if_nonfinite=True)
                if display_params:
                    torch.nn.utils.clip_grad_norm_(display_params, cfg.get('max_grad_norm', .5),
                                                   error_if_nonfinite=True)
            else:
                # The actor's loss (with its own value head, as before the split) goes back first,
                # which frees its activations; then the critic's. The two share no parameter.
                loss_own = (.5 * (own_value-target).square()).mean()
                loss = loss_pi + value_coef*loss_own + cfg.get('outcome_coef', .1)*loss_out - entropy_bonus
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                value = critic_value(model, batch, settings['precision'])
                row_v = .5 * (value-target).square()
                loss_v = row_v.mean()
                (value_coef*loss_v).backward()
                grad = torch.nn.utils.clip_grad_norm_(actor_params, cfg.get('max_grad_norm', .5),
                                                      error_if_nonfinite=True)
                critic_grad = torch.nn.utils.clip_grad_norm_(
                    critic_params, cfg.get('critic_max_grad_norm', cfg.get('max_grad_norm', .5)),
                    error_if_nonfinite=True)
                with torch.no_grad():
                    critic_sums += torch.stack((loss_own.detach(), critic_grad.detach())) * len(idx)
                    critic_weight += len(idx)
            optimizer.step()
            with torch.no_grad():
                kl = _masked_mean((ratio-1)-log_ratio, active)
                frac = _masked_mean(((ratio-1).abs() > clip).float(), active)
                actor_n = active.sum()
                n = value.new_tensor(len(idx))
                weight = torch.stack((actor_n, n, n, actor_n, actor_n, actor_n, n))
                sums += torch.stack([loss_pi, loss_v, loss_out, entropy, kl, frac, grad]) * weight
                weights += weight
                epoch_kl += kl * actor_n
                epoch_actors += actor_n
                for phase, group in enumerate((is_hand, ~is_hand)):
                    policy_group = active & group
                    phase_sums[phase] += torch.stack((row_pi.masked_fill(~policy_group, 0.).sum(),
                                                      row_v.masked_fill(~group, 0.).sum(),
                                                      row_entropy.masked_fill(~policy_group, 0.).sum()))
                    phase_weights[phase] += torch.stack((policy_group.sum(), group.sum(), policy_group.sum()))
            samples += len(idx)
            steps += 1
        epochs = epoch + 1
        if (epoch_kl/epoch_actors.clamp_min(1)).item() > cfg.get('target_kl', .03):
            break
    metrics = {**dict(zip(names, (sums/weights.clamp_min(1)).tolist())),
               'updates':steps, 'epochs':epochs, 'trained_samples':samples, **counts,
               'rollout_cuda':int(settings['rollout_device'] == 'cuda'),
               'bf16':int(settings['precision'] == 'bf16'),
               'fused_optimizer':int(bool(optimizer.defaults.get('fused', False))),
               'compiled_learner':int(learner is not model), 'length_groups':length_groups,
               'phase_advantage_norm':int(bool(cfg.get('phase_advantage_norm', False)))}
    phase_values = (phase_sums/phase_weights.clamp_min(1)).tolist()
    for phase, values in zip(('hand', 'macro'), phase_values):
        metrics.update({f'{name}_{phase}':value for name,value in
                        zip(('policy_loss', 'value_loss', 'entropy'), values)})
    if completed is not None:
        metrics.update(outcome_samples=aux_n, outcome_loss=aux_sum.item()/max(aux_n, 1))
    if distill_n:
        metrics.update(distill_coef=distill_now, **dict(zip(('distill_kl', 'distill_value', 'distill_win'),
                                                            (distill_sums / distill_n).tolist())))
    if dist_bins:
        metrics.update(value_dist_loss=dist_sum.item()/max(dist_n, 1), value_from=model.value_from)
    if shows:
        state_loss, action_loss = (display_sums / display_n.clamp_min(1)).tolist()
        metrics.update(display_state_loss=state_loss, display_action_loss=action_loss,
                       display_samples=int(display_n.item()))
    if critic is not None:
        own_loss, critic_grad = (critic_sums / critic_weight.clamp_min(1)).tolist()
        metrics.update(actor_value_loss=own_loss, critic_grad_norm=critic_grad)
    return metrics
