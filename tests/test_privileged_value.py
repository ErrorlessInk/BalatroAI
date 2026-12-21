"""AlphaDefect-style privileged value head (config privileged_value): no separate network; the
shared network's value heads get a small MLP over [state summary, hidden summary] whose last
layer starts at zero. The hidden summary is the next draws (position-weighted, as AlphaDefect's
draw-pile channel) and the next-blind summary. The policy never reads the hidden rows."""
import json
from pathlib import Path

import pytest
import torch

from balatro_ai.env import NativeEnv

ROOT = Path(__file__).resolve().parents[1]
MAINLINE = dict(free_moves=False, exhaustive_preview=True, lookahead_samples=2)


def env(n=8, **extra):
    try:
        return NativeEnv(num_envs=n, num_threads=2, seed=3, stakes=[8], decks=['b_red', 'b_plasma'], max_steps=1500,
                         candidates=64, preview_budget=16, **MAINLINE, **extra)
    except TypeError as error:
        if 'hidden_' in str(error):
            pytest.skip('needs a native module with the hidden options')
        raise


def smoke_config(**extra):
    cfg = json.loads((ROOT / 'configs' / 'smoke.json').read_text(encoding='utf-8'))
    cfg.update(curriculum=False, inspect_every=0, eval_every=0, print_every=0, **MAINLINE, **extra)
    return cfg


PV = dict(privileged_value=True, hidden_draws=16, hidden_blind=True)


def test_the_privileged_value_starts_as_the_plain_value_and_never_reaches_the_policy():
    from balatro_ai.checkpoint import model_from_config
    from balatro_ai.model import ActorCritic, to_tensors
    source = env(hidden_draws=16, hidden_blind=True)
    obs = to_tensors(source.reset())
    spec = source.spec()
    with pytest.raises(ValueError, match='policy must never read'):
        ActorCritic(spec, width=32, layers=1, heads=4, hidden_draws=16)
    torch.manual_seed(0)
    plain = model_from_config(spec, smoke_config()).eval()
    pv = model_from_config(spec, smoke_config(**PV)).eval()
    missing = pv.load_state_dict(plain.state_dict(), strict=False).missing_keys
    assert missing and all(k.startswith('privileged_') for k in missing)
    assert pv.critic is None                                           # no second network
    other = dict(obs, hidden=obs['hidden'].flip(1), hidden_blind=torch.rand_like(obs['hidden_blind']))
    without = {k: v for k, v in obs.items() if k not in ('hidden', 'hidden_blind')}
    mask = obs['mask']
    with torch.no_grad():
        a, b, c, d = plain(obs), pv(obs), pv(other), pv(without)
    for x in (b, c, d):
        assert torch.equal(x[0][mask], a[0][mask]) and torch.equal(x[1], a[1]) and torch.equal(x[2], a[2])
    with torch.no_grad():
        for head in (pv.privileged_hand, pv.privileged_macro):
            torch.nn.init.normal_(head[-1].weight, std=.5)
        e, f = pv(obs), pv(other)
    assert torch.equal(e[0][mask], f[0][mask]) and torch.equal(e[2], f[2])   # the policy and win head: no
    assert not torch.equal(e[1], f[1])                                          # the value: yes
    # The value's gradient reaches the shared network, as in AlphaDefect (no stop-gradient).
    pv.train()
    pv(obs)[1].sum().backward()
    assert any(q.grad is not None and q.grad.abs().sum() > 0 for q in pv.blocks[0].parameters())


def test_surgery_adds_the_privileged_value_and_training_reads_the_rows(tmp_path):
    from balatro_ai import train
    from balatro_ai.experiments import surgery
    env(2, hidden_draws=4, hidden_blind=True)                          # skips without the native options
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(smoke_config()), encoding='utf-8')
    train.main(['--config', str(config), '--run', str(tmp_path / 'plain'), '--updates', '1'])
    source = tmp_path / 'plain' / 'checkpoints' / 'latest.pt'
    target = tmp_path / 'pv.pt'
    state = surgery.add_privileged_value(source, target, draws=16)
    assert state['config']['privileged_value'] is True and state['config']['hidden_draws'] == 16
    assert state['config']['hidden_blind'] is True and not state['config'].get('separate_critic')
    assert not state['model']['privileged_hand.2.weight'].any()
    worst = surgery.max_difference(source, target, MAINLINE, steps=10, lanes=8)
    assert worst['logits'] == 0. and worst['value'] == 0. and worst['win'] == 0.
    resumed = tmp_path / 'resumed.json'
    resumed.write_text(json.dumps(dict(state['config'], print_every=0)), encoding='utf-8')
    train.main(['--config', str(resumed), '--run', str(tmp_path / 'run'), '--resume', str(target), '--updates', '2'])
    after = torch.load(tmp_path / 'run' / 'checkpoints' / 'latest.pt', map_location='cpu', weights_only=False)
    assert after['model']['privileged_hand.2.weight'].any() or after['model']['privileged_macro.2.weight'].any()


def test_the_next_blind_part_can_be_taken_out_keeping_the_policy_and_the_draws(tmp_path):
    """The author (11-27): the next-blind summary costs environment time; take it off, keep the draws."""
    from balatro_ai import train
    from balatro_ai.checkpoint import load_model_checkpoint, model_from_config
    from balatro_ai.experiments import surgery
    from balatro_ai.model import to_tensors
    env(2, hidden_draws=4, hidden_blind=True)                          # skips without the native options
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(smoke_config(**PV)), encoding='utf-8')
    train.main(['--config', str(config), '--run', str(tmp_path / 'pv'), '--updates', '2'])
    source = tmp_path / 'pv' / 'checkpoints' / 'latest.pt'
    target = tmp_path / 'draws.pt'
    state = surgery.remove_hidden_blind(source, target)
    assert 'hidden_blind' not in state['config'] and state['config']['hidden_draws'] == 16
    assert state['config']['privileged_value'] is True
    assert not any(k.startswith('privileged_blind_in') for k in state['model'])
    before = torch.load(source, map_location='cpu', weights_only=False)
    old_names = [n for n, _ in model_from_config(before['schema'], before['config']).named_parameters()]
    new_names = [n for n, _ in model_from_config(state['schema'], state['config']).named_parameters()]
    assert len(state['optimizer']['param_groups'][0]['params']) == len(new_names)
    name = 'privileged_hand.0.weight'
    assert torch.equal(state['optimizer']['state'][new_names.index(name)]['exp_avg_sq'],
                       before['optimizer']['state'][old_names.index(name)]['exp_avg_sq'])
    # The policy is untouched; the value is the old head's value without the summary.
    old, _ = load_model_checkpoint(source)
    new, _ = load_model_checkpoint(target)
    obs = to_tensors(env(hidden_draws=16, hidden_blind=True).reset())
    without = {k: v for k, v in obs.items() if k != 'hidden_blind'}
    with torch.no_grad():
        a, b = old(without), new(obs)
    mask = obs['mask']
    assert torch.equal(a[0][mask], b[0][mask]) and torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])
    resumed = tmp_path / 'resumed.json'
    resumed.write_text(json.dumps(dict(state['config'], print_every=0)), encoding='utf-8')
    train.main(['--config', str(resumed), '--run', str(tmp_path / 'run'), '--resume', str(target), '--updates', '1'])


def test_the_privileged_value_can_be_taken_out_keeping_the_policy_and_the_plain_value(tmp_path):
    """The author (11-27: "如果本机证明了收益是负的或者不明显可以拆掉"); 11-28, two seeds pooled on
    14,400 games: +308/-273 wins (p 0.16), stage -0.19. The head comes off without going back in
    time: the shared network, its value heads and their Adam moments carry on; the value is what
    the model gave without the hidden rows."""
    from balatro_ai import train
    from balatro_ai.checkpoint import load_model_checkpoint, model_from_config
    from balatro_ai.experiments import surgery
    from balatro_ai.model import to_tensors
    env(2, hidden_draws=4)                                             # skips without the native options
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(smoke_config(privileged_value=True, hidden_draws=16)), encoding='utf-8')
    train.main(['--config', str(config), '--run', str(tmp_path / 'pv'), '--updates', '2'])
    source = tmp_path / 'pv' / 'checkpoints' / 'latest.pt'
    target = tmp_path / 'plain.pt'
    state = surgery.remove_privileged_value(source, target)
    assert state['config']['privileged_value'] is False
    assert 'hidden_draws' not in state['config'] and 'hidden_blind' not in state['config']
    assert not any(k.startswith('privileged_') for k in state['model'])
    assert state['progress']['surgery'][-1]['kind'] == 'remove_privileged_value'
    before = torch.load(source, map_location='cpu', weights_only=False)
    old_names = [n for n, _ in model_from_config(before['schema'], before['config']).named_parameters()]
    new_names = [n for n, _ in model_from_config(state['schema'], state['config']).named_parameters()]
    assert len(state['optimizer']['param_groups'][0]['params']) == len(new_names) < len(old_names)
    name = new_names[-1]
    assert torch.equal(state['optimizer']['state'][new_names.index(name)]['exp_avg_sq'],
                       before['optimizer']['state'][old_names.index(name)]['exp_avg_sq'])
    with pytest.raises(ValueError, match='no privileged value'):
        surgery.remove_privileged_value(target, tmp_path / 'again.pt')
    old, _ = load_model_checkpoint(source)
    new, _ = load_model_checkpoint(target)
    obs = to_tensors(env(hidden_draws=16).reset())
    without = {k: v for k, v in obs.items() if k not in ('hidden', 'hidden_blind')}
    with torch.no_grad():
        a, b = old(without), new(without)
    mask = obs['mask']
    assert torch.equal(a[0][mask], b[0][mask]) and torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])
    resumed = tmp_path / 'resumed.json'
    resumed.write_text(json.dumps(dict(state['config'], print_every=0)), encoding='utf-8')
    train.main(['--config', str(resumed), '--run', str(tmp_path / 'run'), '--resume', str(target), '--updates', '1'])
    after = torch.load(tmp_path / 'run' / 'checkpoints' / 'latest.pt', map_location='cpu', weights_only=False)
    assert after['progress']['update'] == before['progress']['update'] + 1
