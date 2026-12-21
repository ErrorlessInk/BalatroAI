"""Distilling the main line into a fresh network (docs/superpowers/specs/2026-12-01-distill-fresh-network-design.md).

The student trains with PPO plus a teacher-matching term whose weight falls as the student's
training win rate catches up with the teacher's: lambda = lambda0 * max(0, 1 - W_s / W_t), and the
learning rate moves with it from distill_lr_high down to the config's lr."""
import copy

import numpy as np
import pytest
import torch

from balatro_ai.distill import distill_terms, load_teacher, schedule, window_win_rate
from balatro_ai.model import ActorCritic, to_tensors
from balatro_ai.performance import make_optimizer, policy_forward
from balatro_ai.ppo import optimize

SPEC = dict(global_dim=8, entity_count=9, entity_dim=6, candidate_dim=12, candidates=5, schema_version=1, action_version=2)
CFG = dict(distill_coef=1.0, distill_teacher_win_rate=0.1, distill_lr_high=3e-4, lr=7.5e-5)


def test_schedule_endpoints_and_linear():
    assert schedule(0.0, CFG) == (1.0, 3e-4)
    assert schedule(0.1, CFG) == (0.0, 7.5e-5)
    assert schedule(0.25, CFG) == (0.0, 7.5e-5)
    coef, lr = schedule(0.05, CFG)
    assert coef == pytest.approx(0.5) and lr == pytest.approx((3e-4 + 7.5e-5) / 2)


def test_schedule_is_off_without_a_coefficient():
    assert schedule(0.0, dict(lr=1e-4)) == (0.0, 1e-4)


def test_window_rolls_and_keeps_its_size():
    state = {}
    assert window_win_rate(state, [], 2) == 0.0
    window_win_rate(state, [dict(won=True), dict(won=False)], 2)        # 1 of 2
    window_win_rate(state, [dict(won=False)] * 4, 2)                    # 0 of 4
    rate = window_win_rate(state, [dict(won=True)] * 3 + [dict(won=False)], 2)   # 3 of 4, first update dropped
    assert state['window'] == [[0, 4], [3, 4]]
    assert rate == pytest.approx(3 / 8)


def _heads(seed, n=6, k=5):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(n, k, generator=g)
    mask = torch.ones(n, k, dtype=torch.bool)
    mask[:, -1] = False
    mask[0, 1:] = False                                   # a forced move: one legal option
    logits = logits.masked_fill(~mask, float('-inf'))
    return logits, torch.randn(n, generator=g), torch.randn(n, generator=g), mask


def test_terms_are_zero_when_the_student_is_the_teacher():
    logits, value, win, mask = _heads(1)
    active = mask.sum(-1) > 1
    kl, value_sq, win_kl = distill_terms(logits, value, win, logits.clone(), value.clone(), win.clone(), mask, active)
    for term in (kl, value_sq, win_kl):
        assert float(term) == pytest.approx(0.0, abs=1e-6)


def test_terms_are_positive_and_finite_with_illegal_moves():
    logits, value, win, mask = _heads(1)
    t_logits, t_value, t_win, _ = _heads(2)
    t_logits = t_logits.masked_fill(~mask, -1e9)
    logits = logits.clone().requires_grad_(True)
    value = value.clone().requires_grad_(True)
    win = win.clone().requires_grad_(True)
    active = mask.sum(-1) > 1
    kl, value_sq, win_kl = distill_terms(logits, value, win, t_logits, t_value, t_win, mask, active)
    assert float(kl) > 0 and float(value_sq) > 0 and float(win_kl) > 0
    (kl + value_sq + win_kl).backward()
    for g in (logits.grad, value.grad, win.grad):
        assert torch.isfinite(g).all()


def _checkpoint(path, model, spec=SPEC):
    torch.save(dict(format_version=1, schema=spec, config=dict(width=32, layers=1, heads=4),
                    progress=dict(update=1, steps=10), model=model.state_dict()), path)


def test_load_teacher_refuses_another_schema(tmp_path):
    model = ActorCritic(SPEC, width=32, layers=1, heads=4)
    _checkpoint(tmp_path / 't.pt', model)
    teacher = load_teacher(tmp_path / 't.pt', SPEC, 'cpu')
    assert not teacher.training and not any(p.requires_grad for p in teacher.parameters())
    with pytest.raises(ValueError, match='schema'):
        load_teacher(tmp_path / 't.pt', dict(SPEC, candidate_dim=13), 'cpu')


def rollout(n=48, seed=0):
    rng = np.random.default_rng(seed)
    ent = np.zeros((n, 9, 6), np.float32)
    for i, k in enumerate(rng.integers(2, 6, n)):
        ent[i, :k, 0] = 1
        ent[i, :k, 1] = rng.integers(1, 40, k)
        ent[i, :k, 2:] = rng.normal(size=(k, 4))
    cand = np.zeros((n, 5, 12), np.float32)
    cand[:, :, 1:7] = -1
    cand[:, :, 7:] = rng.normal(size=(n, 5, 5))
    cand[:, 4] = 0
    mask = np.ones((n, 5), np.uint8)
    mask[:, 4] = 0
    meta = np.zeros((n, 8), np.float32)
    meta[::2, 0] = 1
    return to_tensors(dict(entities=ent, candidates=cand, meta=meta, mask=mask,
                           **{'global': rng.normal(size=(n, 8)).astype(np.float32)}), compact=False)


def _targets(n, seed=9):
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(0, 4, (n,), generator=g), torch.full((n,), -1.3), torch.randn(n, generator=g),
            torch.randn(n, generator=g), torch.full((n,), float('nan')))


def _train(teacher, coef, seed=3, epochs=1):
    obs = rollout()
    torch.manual_seed(seed)
    model = ActorCritic(SPEC, width=32, layers=1, heads=4)
    opt = make_optimizer(model, dict(lr=1e-3))
    cfg = dict(minibatch=16, epochs=epochs, target_kl=1e9, distill_coef_now=coef)
    actions, old_logp, adv, ret, out = _targets(len(obs['mask']))
    torch.manual_seed(5)
    metrics = optimize(model, opt, obs, actions, old_logp, adv, ret, out, cfg, teacher=teacher)
    return model, metrics, obs


def test_optimize_is_unchanged_without_a_teacher_or_a_coefficient():
    torch.manual_seed(11)
    teacher = ActorCritic(SPEC, width=32, layers=1, heads=4).eval()
    plain, m0, _ = _train(None, 0.0)
    zero, m1, _ = _train(teacher, 0.0)
    for a, b in zip(plain.state_dict().values(), zero.state_dict().values()):
        assert torch.equal(a, b)
    assert 'distill_kl' not in m0 and 'distill_kl' not in m1


def _kl_to(teacher, model, obs):
    with torch.no_grad():
        s = policy_forward(model, obs)
        t = policy_forward(teacher, obs)
    mask = obs['mask'].bool()
    return float(distill_terms(s[0], s[1], s[2], t[0], t[1], t[2], mask, mask.sum(-1) > 1)[0])


def test_training_with_a_teacher_moves_the_student_toward_it():
    torch.manual_seed(11)
    teacher = ActorCritic(SPEC, width=32, layers=1, heads=4).eval()
    with torch.no_grad():
        for p in teacher.parameters():
            p.mul_(3.0)                                    # a confident teacher, far from the student
    obs = rollout()
    torch.manual_seed(3)
    before = _kl_to(teacher, ActorCritic(SPEC, width=32, layers=1, heads=4), obs)
    student, metrics, obs = _train(teacher, 1.0, epochs=20)
    alone, _, _ = _train(None, 0.0, epochs=20)            # the same PPO updates without the teacher
    after, control = _kl_to(teacher, student, obs), _kl_to(teacher, alone, obs)
    assert metrics['distill_coef'] == 1.0 and metrics['distill_kl'] > 0
    assert after < 0.75 * before and after < 0.75 * control


def test_a_teacher_is_refused_for_a_model_with_a_separate_critic():
    obs = rollout()
    torch.manual_seed(3)
    model = ActorCritic(SPEC, width=32, layers=1, heads=4, separate_critic=True)
    teacher = ActorCritic(SPEC, width=32, layers=1, heads=4).eval()
    opt = make_optimizer(model, dict(lr=1e-3))
    actions, old_logp, adv, ret, out = _targets(len(obs['mask']))
    with pytest.raises(ValueError, match='teacher'):
        optimize(model, opt, obs, actions, old_logp, adv, ret, out, dict(minibatch=16, epochs=1, distill_coef_now=1.0),
                 teacher=teacher)


# Weaning (docs/superpowers/specs/2026-12-02-distill-weaning-design.md): once the scorer's last two
# points reach the teacher's score, lambda falls linearly to 0 over distill_wean_updates updates, held
# while the last score is more than distill_wean_margin below the teacher; the learning rate is then
# steered by the measured per-update KL towards a target that falls from distill_kl_start to distill_kl_end.
from balatro_ai.distill import read_scores, wean

WEAN = dict(CFG, distill_wean_updates=4, distill_teacher_score=0.14, distill_wean_start=0.13, distill_wean_hold=0.12,
            distill_kl_start=0.011, distill_kl_end=0.004, distill_lr_min=1e-5, distill_lr_max=1.2e-4)


# 12-02, the author: "打分14%太难了 ... 这游戏太看运气了". One 600-game point has a spread of about 1.4
# points at 14%, so the rules read the mean of the last two points (about 1 point) against thresholds
# below the teacher's 14.0%: start at 13%, hold below 12%.
def test_wean_is_off_without_its_settings_and_before_the_mean_of_two_points_reaches_the_start():
    state = {}
    assert wean(state, 10, [(64, 0.15), (96, 0.15)], CFG, 0.2, 1.2e-4) == (0.2, 1.2e-4)
    assert wean(state, 10, [(96, 0.15)], WEAN, 0.2, 1.2e-4) == (0.2, 1.2e-4)
    assert wean(state, 11, [(64, 0.13), (96, 0.125)], WEAN, 0.2, 1.2e-4) == (0.2, 1.2e-4)
    assert 'wean_from' not in state


def test_wean_starts_on_the_mean_of_two_points_and_falls_linearly_to_zero():
    state = {'last_kl': 0.011}
    scores = [(64, 0.12), (96, 0.125), (128, 0.135)]          # one point under 13%, the mean of the last two at it
    coefs = [wean(state, u, scores, WEAN, 0.2, 1.2e-4)[0] for u in range(200, 206)]
    assert state['wean_from'] == 200 and state['wean_coef'] == 0.2
    assert coefs == pytest.approx([0.15, 0.1, 0.05, 0.0, 0.0, 0.0])


def test_wean_holds_while_the_mean_of_two_points_is_under_the_hold_line():
    state = {'last_kl': 0.011}
    wean(state, 200, [(96, 0.13), (128, 0.135)], WEAN, 0.2, 1.2e-4)              # starts: 0.15
    held = wean(state, 201, [(96, 0.13), (128, 0.135), (160, 0.10)], WEAN, 0.2, 1.2e-4)[0]
    assert held == pytest.approx(0.15) and state['holding']                    # mean 0.1175
    back = wean(state, 202, [(96, 0.13), (128, 0.135), (160, 0.10), (192, 0.14)], WEAN, 0.2, 1.2e-4)[0]
    assert back == pytest.approx(0.1) and not state['holding']                # mean 0.12


def test_wean_steers_the_learning_rate_by_the_measured_kl():
    state = {'last_kl': 0.03}                                    # far above the 0.011 target: down
    lr = wean(state, 200, [(96, 0.14), (128, 0.14)], WEAN, 0.2, 1.0e-4)[1]
    assert lr == pytest.approx(0.9e-4)
    state['last_kl'] = 0.001                                     # far below: up
    assert wean(state, 201, [(96, 0.14), (128, 0.14)], WEAN, 0.2, 1.0e-4)[1] == pytest.approx(0.99e-4)
    state['last_kl'] = state['wean_target_kl']                   # on target: unchanged
    assert wean(state, 202, [(96, 0.14), (128, 0.14)], WEAN, 0.2, 1.0e-4)[1] == pytest.approx(0.99e-4)
    assert state['wean_target_kl'] == pytest.approx(0.011 + (0.004 - 0.011) * 3 / 4)
    state.update(last_kl=1.0, wean_lr=1.05e-5)                   # never below the floor
    assert wean(state, 203, [(96, 0.14), (128, 0.14)], WEAN, 0.2, 1.0e-4)[1] == pytest.approx(1e-5)


def test_read_scores_sorts_by_update_and_survives_a_missing_file(tmp_path):
    assert read_scores(tmp_path / 'none.json') == []
    (tmp_path / 'track.json').write_text('{"snapshots": {"96": {"win_rate": 0.1383}, "64": {"win_rate": 0.13}}}')
    assert read_scores(tmp_path / 'track.json') == [(64, 0.13), (96, 0.1383)]
    (tmp_path / 'bad.json').write_text('{"snapshots": ')
    assert read_scores(tmp_path / 'bad.json') == []


# 12-04, the author: "我们需要当大模型接近小模型时就放手让他训练". The scorer's points come an hour or more
# after the update they measure (and not at all while the laptop is off), and on 12-02 the student's
# training win rate stalled at about 80% of the teacher's (its moves are more spread out) while its score
# had already caught up. So weaning also starts, without waiting for the scorer, once the student's
# rolling training win rate reaches distill_wean_gate of the teacher's.
GATED = dict(WEAN, distill_wean_gate=0.75)                       # the teacher's training win rate is 0.1


def test_wean_also_starts_when_the_training_win_rate_reaches_the_gate_share_of_the_teachers():
    state = {'last_kl': 0.011}
    assert wean(state, 60, [], GATED, 0.26, 1.07e-4, win_rate=0.074) == (0.26, 1.07e-4)
    assert 'wean_from' not in state
    coefs = [wean(state, u, [], GATED, 0.25, 1.06e-4, win_rate=0.076)[0] for u in range(61, 67)]
    assert state['wean_from'] == 61 and state['wean_coef'] == 0.25 and state['wean_by'] == 'gate'
    assert coefs == pytest.approx([0.1875, 0.125, 0.0625, 0.0, 0.0, 0.0])


def test_a_wean_started_by_the_gate_goes_on_whatever_the_scorer_says():
    # Its points describe the student of an hour ago, before it was close: they do not hold it.
    state = {'last_kl': 0.011}
    scores = [(32, 0.05), (64, 0.10)]                            # mean far under the 0.12 hold line
    coefs = [wean(state, u, scores, GATED, 0.25, 1.06e-4, win_rate=0.08)[0] for u in range(70, 74)]
    assert coefs == pytest.approx([0.1875, 0.125, 0.0625, 0.0]) and not state['holding']
    # A later drop of the training win rate does not undo it either.
    assert wean(state, 74, scores, GATED, 0.9, 2e-4, win_rate=0.01)[0] == 0.0


def test_the_gate_start_needs_its_setting_and_a_win_rate():
    state = {}
    assert wean(state, 60, [], WEAN, 0.1, 1e-4, win_rate=0.09) == (0.1, 1e-4)      # no distill_wean_gate
    assert wean(state, 60, [], dict(GATED, distill_wean_gate=0), 0.1, 1e-4, win_rate=0.09) == (0.1, 1e-4)
    assert wean(state, 60, [], GATED, 0.1, 1e-4) == (0.1, 1e-4)                    # no win rate given
    assert 'wean_from' not in state


def test_a_wean_started_by_the_scores_still_holds_on_them_with_the_gate_setting_on():
    state = {'last_kl': 0.011}
    wean(state, 200, [(96, 0.13), (128, 0.135)], GATED, 0.5, 1.2e-4, win_rate=0.05)   # starts by score: 0.375
    assert state['wean_by'] == 'score'
    held = wean(state, 201, [(96, 0.13), (128, 0.135), (160, 0.10)], GATED, 0.5, 1.2e-4, win_rate=0.09)[0]
    assert held == pytest.approx(0.375) and state['holding']
