"""The separate critic: a second network that only estimates values, split off the shared one.

The actor keeps everything it had, its own value head and value loss included, so at the split
its outputs and its training are unchanged; the only change is that advantages and returns
come from the critic, which from then on trains on its own and is clipped on its own.
"""
import json
from pathlib import Path

import pytest
import torch

from balatro_ai.env import NativeEnv

ROOT = Path(__file__).resolve().parents[1]
MAINLINE = dict(free_moves=False, exhaustive_preview=True, lookahead_samples=2)


def smoke_config(**extra):
    cfg = json.loads((ROOT / 'configs' / 'smoke.json').read_text(encoding='utf-8'))
    cfg.update(curriculum=False, inspect_every=0, eval_every=0, print_every=0, **MAINLINE, **extra)
    return cfg


def test_a_critic_copied_from_the_shared_network_changes_no_output_and_takes_only_value_gradients():
    from balatro_ai.checkpoint import model_from_config
    from balatro_ai.model import critic_from_shared, to_tensors
    env = NativeEnv(num_envs=8, num_threads=2, seed=3, stakes=[8], decks=['b_red'], max_steps=1500,
                    candidates=64, preview_budget=16, **MAINLINE)
    obs = to_tensors(env.reset())
    torch.manual_seed(0)
    old = model_from_config(env.spec(), smoke_config()).eval()
    new = model_from_config(env.spec(), smoke_config(separate_critic=True)).eval()
    new.load_state_dict(critic_from_shared(old.state_dict(), new))
    with torch.no_grad():
        a, b = old(obs), new(obs)
        own = new.actor_outputs(obs)
    mask = obs['mask']
    assert torch.equal(a[0][mask], b[0][mask]) and torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])
    assert torch.equal(own[1], a[1])                                   # the actor keeps its own value head
    # The critic holds only what estimating a value needs.
    assert new.critic.candidate is None and new.critic.policy_hand is None and new.critic.win is None
    new.train()
    new(obs)[1].sum().backward()
    actor_grads = [p.grad for n, p in new.named_parameters() if not n.startswith('critic.')]
    critic_grads = [p.grad for n, p in new.named_parameters() if n.startswith('critic.')]
    assert all(g is None or not g.any() for g in actor_grads)
    assert any(g is not None and g.any() for g in critic_grads)
    new.zero_grad(set_to_none=True)
    logits = new(obs)[0]
    logits.masked_fill(~mask, 0.).sum().backward()
    assert all(p.grad is None or not p.grad.any() for n, p in new.named_parameters() if n.startswith('critic.'))


def test_the_main_line_recipe_trains_with_a_separate_critic(tmp_path):
    """Collection and learning at the same time, two half-batches, and the separate critic."""
    import os
    import subprocess
    import sys
    cfg = dict(device='cpu', num_envs=4, num_threads=1, torch_threads=1, horizon=2,
               minibatch=4, width=32, layers=1, heads=4, epochs=1, candidates=32,
               preview_budget=0, max_steps=128, score_prior=0., gamma=1.,
               inspect_every=0, print_every=0, save_every=0, eval_every=0, curriculum=False,
               outcome_states_per_episode=0, universal_decks=True, stakes=[8], async_learn=True,
               split_collect=True, separate_critic=True)
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(cfg))
    run = tmp_path / 'run'
    result = subprocess.run([sys.executable, '-m', 'balatro_ai.train', '--config', str(path), '--run', str(run),
                             '--updates', '3'], capture_output=True, text=True,
                            env={**os.environ, 'OMP_NUM_THREADS': '1'}, timeout=120)
    assert result.returncode == 0, result.stderr
    status = json.loads((run / 'latest.json').read_text())
    assert status['status'] == 'completed' and status['update'] == 3
    assert status['ppo']['critic_grad_norm'] > 0
    saved = torch.load(run / 'checkpoints' / 'latest.pt', map_location='cpu', weights_only=False)
    assert any(k.startswith('critic.') for k in saved['model'])


def test_surgery_splits_the_critic_without_changing_an_output_and_the_critic_then_trains_on_its_own(tmp_path):
    from balatro_ai import train
    from balatro_ai.experiments import surgery
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(smoke_config()), encoding='utf-8')
    train.main(['--config', str(config), '--run', str(tmp_path / 'plain'), '--updates', '1'])
    source = tmp_path / 'plain' / 'checkpoints' / 'latest.pt'
    split = tmp_path / 'split.pt'
    state = surgery.add_separate_critic(source, split)
    assert state['config']['separate_critic'] is True
    assert state['progress']['surgery'][-1]['kind'] == 'add_separate_critic'
    weights = state['model']
    critic = [k for k in weights if k.startswith('critic.')]
    assert critic and all(torch.equal(weights[k], weights[k[len('critic.'):]]) for k in critic)
    # Adam's moments are carried to the critic's copy of each parameter.
    from balatro_ai.checkpoint import model_from_config
    order = [n for n, _ in model_from_config(state['schema'], state['config']).named_parameters()]
    moments = state['optimizer']['state']
    copied = 0
    for i, name in enumerate(order):
        j = order.index(name[len('critic.'):]) if name.startswith('critic.') else None
        if j is not None and j in moments:
            assert torch.equal(moments[i]['exp_avg_sq'], moments[j]['exp_avg_sq'])
            assert moments[i]['exp_avg_sq'] is not moments[j]['exp_avg_sq']
            copied += 1
    assert copied > 10
    assert len(state['optimizer']['param_groups'][0]['params']) == len(order)
    worst = surgery.max_difference(source, split, MAINLINE, steps=20, lanes=16)
    assert worst['logits'] == 0. and worst['value'] == 0. and worst['win'] == 0.
    resumed = tmp_path / 'resumed.json'
    resumed.write_text(json.dumps(dict(state['config'], print_every=0)), encoding='utf-8')
    train.main(['--config', str(resumed), '--run', str(tmp_path / 'run'), '--resume', str(split), '--updates', '1'])
    after = torch.load(tmp_path / 'run' / 'checkpoints' / 'latest.pt', map_location='cpu', weights_only=False)
    trained = after['model']
    assert after['config']['separate_critic'] is True
    assert any(not torch.equal(trained[k], trained[k[len('critic.'):]]) for k in critic)   # they part ways
    row = json.loads((tmp_path / 'run' / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()[-1])
    ppo = row['ppo']
    assert ppo['critic_grad_norm'] > 0 and ppo['actor_value_loss'] >= 0


def test_taking_the_critic_out_keeps_the_policy_and_its_own_value_head_and_training_goes_on(tmp_path):
    """Withdrawing the separate critic (and the hidden rows it read) without going back in time:
    the shared network, which kept training its own value head, carries on alone."""
    from balatro_ai import train
    from balatro_ai.checkpoint import load_model_checkpoint, model_from_config
    from balatro_ai.experiments import surgery
    from balatro_ai.model import to_tensors
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(smoke_config(separate_critic=True)), encoding='utf-8')
    train.main(['--config', str(config), '--run', str(tmp_path / 'split'), '--updates', '2'])
    split = tmp_path / 'split' / 'checkpoints' / 'latest.pt'
    with_rows = tmp_path / 'rows.pt'
    surgery.add_hidden_draws(split, with_rows, draws=8)
    merged = tmp_path / 'merged.pt'
    state = surgery.remove_separate_critic(with_rows, merged)
    assert state['config']['separate_critic'] is False
    assert 'hidden_draws' not in state['config'] and 'hidden_blind' not in state['config']   # gone, not zero
    assert not any(k.startswith('critic.') for k in state['model'])
    assert state['progress']['surgery'][-1]['kind'] == 'remove_separate_critic'
    # Adam's moments stay with their parameters.
    before = torch.load(with_rows, map_location='cpu', weights_only=False)
    old_names = [n for n, _ in model_from_config(before['schema'], before['config']).named_parameters()]
    new_names = [n for n, _ in model_from_config(state['schema'], state['config']).named_parameters()]
    assert len(state['optimizer']['param_groups'][0]['params']) == len(new_names)
    for name in ('value_hand.weight', 'blocks.0.attn.in_proj_weight', 'policy_macro.weight'):
        if name in new_names and old_names.index(name) in before['optimizer']['state']:
            assert torch.equal(state['optimizer']['state'][new_names.index(name)]['exp_avg_sq'],
                               before['optimizer']['state'][old_names.index(name)]['exp_avg_sq'])
    # The policy and the network's own value head are exactly what they were.
    old, _ = load_model_checkpoint(with_rows)
    new, _ = load_model_checkpoint(merged)
    assert new.critic is None
    obs = to_tensors(NativeEnv(num_envs=8, num_threads=2, seed=7, stakes=[8], decks=['b_red'], max_steps=1500,
                               candidates=64, preview_budget=16, **MAINLINE).reset())
    with torch.no_grad():
        a, b = old.actor_outputs(obs), new(obs)
    mask = obs['mask']
    assert torch.equal(a[0][mask], b[0][mask]) and torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])
    resumed = tmp_path / 'resumed.json'
    resumed.write_text(json.dumps(dict(state['config'], print_every=0)), encoding='utf-8')
    train.main(['--config', str(resumed), '--run', str(tmp_path / 'run'), '--resume', str(merged), '--updates', '1'])
    after = torch.load(tmp_path / 'run' / 'checkpoints' / 'latest.pt', map_location='cpu', weights_only=False)
    assert not any(k.startswith('critic.') for k in after['model'])
