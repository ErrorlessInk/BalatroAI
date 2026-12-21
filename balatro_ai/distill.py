"""Distilling a trained policy into a fresh network while it trains (kickstarting / QDagger style).

docs/superpowers/specs/2026-12-01-distill-fresh-network-design.md. The student plays and trains
with PPO as usual; at every minibatch a frozen teacher gives its move distribution, value and win
logit for the same states, and the student is also pulled towards them:

    lambda * [ KL(pi_teacher || pi_student) + value_coef * 1/2 (V_s - V_t)^2
               + outcome_coef * KL(Bernoulli(sigmoid(win_t)) || Bernoulli(sigmoid(win_s))) ]

The weight falls as the student catches up (QDagger's gate): lambda = lambda0 * max(0, 1 - W_s / W_t),
W_s the student's win rate over the last `distill_window` updates of training games, W_t the
teacher's, measured the same way on the main line. The learning rate moves with it, from
`distill_lr_high` (imitation targets are low-noise) down to the config's `lr` when lambda is 0.
"""
import torch
import torch.nn.functional as F


def schedule(student_win_rate, cfg):
    """(lambda, learning rate) for a student whose recent training win rate is `student_win_rate`."""
    base = float(cfg.get('lr', 3e-4))
    start = float(cfg.get('distill_coef', 0.) or 0.)
    if start <= 0:
        return 0., base
    teacher = float(cfg['distill_teacher_win_rate'])
    if teacher <= 0:
        raise ValueError('distill_teacher_win_rate must be positive')
    share = max(0., 1. - float(student_win_rate) / teacher)
    coef = start * share
    if share == 0.:
        return 0., base
    if share == 1.:
        return start, float(cfg.get('distill_lr_high', base))
    return coef, base + (float(cfg.get('distill_lr_high', base)) - base) * share


def window_win_rate(state, episodes, size):
    """Add this update's finished games to the rolling window in `state` (a dict saved with the
    run's progress) and return the win rate over the last `size` updates (0.0 with no games)."""
    window = state.setdefault('window', [])
    window.append([sum(1 for row in episodes if row.get('won')), len(episodes)])
    del window[:-max(1, int(size))]
    games = sum(n for _, n in window)
    return sum(w for w, _ in window) / games if games else 0.


def read_scores(path):
    """The scorer's points from its track.json as [(update, win rate)], oldest first; [] when the
    file is missing or half written (the scorer is another process)."""
    import json
    from pathlib import Path
    try:
        snapshots = json.loads(Path(path).read_text(encoding='utf-8')).get('snapshots', {})
        return sorted((int(u), float(row['win_rate'])) for u, row in snapshots.items())
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []


def wean(state, update, scores, cfg, coef, lr, win_rate=None):
    """(lambda, learning rate) once weaning is on (docs/superpowers/specs/2026-12-02-distill-weaning-design.md).

    The scorer's points are read as the mean of the last two (one 600-game point spreads by about
    1.4 points at 14%; the author, 12-02: "这游戏太看运气了"). Before that mean reaches
    `distill_wean_start` (default `distill_teacher_score`), the gate's `coef` and `lr` are returned
    unchanged. From then on lambda falls from its value at the start to 0 over
    `distill_wean_updates` updates, one step per update except while the mean is under
    `distill_wean_hold` (default the teacher's score less `distill_wean_margin`). The learning rate is steered by the last
    update's measured KL (`state['last_kl']`, written by the trainer): x0.9 above 1.5 times the
    target, x1.1 below a 1.5th of it, within [distill_lr_min, distill_lr_max]; the target falls with
    the weaning from `distill_kl_start` to `distill_kl_end`. Everything is kept in `state`.

    With `distill_wean_gate` (12-04, the author: "当大模型接近小模型时就放手让他训练") weaning also starts,
    without any point from the scorer, once `win_rate` (the student's rolling training win rate)
    reaches that share of `distill_teacher_win_rate`. The scorer's points come an hour or more after
    the update they measure, so a weaning started this way does not hold on them: lambda falls at
    every update."""
    steps = int(cfg.get('distill_wean_updates', 0) or 0)
    if steps <= 0:
        return coef, lr
    teacher = float(cfg['distill_teacher_score'])
    start = float(cfg.get('distill_wean_start', teacher))
    hold = float(cfg.get('distill_wean_hold', teacher - float(cfg.get('distill_wean_margin', 0.01))))
    recent = [score for _, score in scores[-2:]]
    mean = sum(recent) / len(recent) if recent else None
    if 'wean_from' not in state:
        by_score = len(recent) == 2 and mean >= start
        gate = float(cfg.get('distill_wean_gate', 0.) or 0.)
        by_gate = (gate > 0 and win_rate is not None
                   and float(win_rate) >= gate * float(cfg['distill_teacher_win_rate']))
        if not (by_score or by_gate):
            return coef, lr
        state.update(wean_from=int(update), wean_coef=float(coef), wean_done=0, wean_lr=float(lr),
                     wean_by='score' if by_score else 'gate')
    holding = state.get('wean_by') != 'gate' and mean is not None and mean < hold
    if not holding:
        state['wean_done'] += 1
    share = min(1., state['wean_done'] / steps)
    target = float(cfg.get('distill_kl_start', 0.011)) + (float(cfg.get('distill_kl_end', 0.004))
                                                         - float(cfg.get('distill_kl_start', 0.011))) * share
    rate = float(state['wean_lr'])
    last = state.get('last_kl')
    if last is not None:
        if last > 1.5 * target:
            rate *= 0.9
        elif last < target / 1.5:
            rate *= 1.1
    rate = min(float(cfg.get('distill_lr_max', 1.2e-4)), max(float(cfg.get('distill_lr_min', 1e-5)), rate))
    state.update(wean_lr=rate, wean_target_kl=target, holding=holding,
                 last_score=scores[-1] if scores else None)
    return float(state['wean_coef']) * (1. - share), rate


def distill_terms(logits, value, win_logit, t_logits, t_value, t_win, mask, active):
    """(KL of the move distributions, half squared value error, Bernoulli KL of the win logits),
    each a mean. The move KL counts only `active` rows (more than one legal move) and only legal
    moves; illegal logits may be -inf on either side."""
    mask = mask.bool()
    lp_s = logits.float().log_softmax(-1)
    lp_t = t_logits.float().log_softmax(-1)
    diff = (lp_t - lp_s).masked_fill(~mask, 0.)
    p_t = lp_t.exp().masked_fill(~mask, 0.)
    row_kl = (p_t * diff).sum(-1)
    active = active.bool()
    kl = (row_kl * active).sum() / active.sum().clamp_min(1)
    value_sq = (.5 * (value.float() - t_value.float()).square()).mean()
    q = torch.sigmoid(t_win.float())
    cross = F.binary_cross_entropy_with_logits(win_logit.float(), q, reduction='none')
    own = F.binary_cross_entropy_with_logits(t_win.float(), q, reduction='none')
    win_kl = (cross - own).mean()
    return kl, value_sq, win_kl


def load_teacher(path, schema, device):
    """The frozen teacher: same observation schema as the student's environment, eval mode, no grad."""
    from .checkpoint import SCHEMA_KEYS, model_from_config
    state = torch.load(path, map_location='cpu', weights_only=False)
    different = [k for k in SCHEMA_KEYS if schema.get(k) != state['schema'].get(k)]
    if different:
        raise ValueError(f'teacher schema differs from the environment schema: {", ".join(different)}')
    model = model_from_config(state['schema'], state['config'])
    model.load_state_dict(state['model'])
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
