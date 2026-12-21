"""Hidden information for the separate critic (collector-only native options): the next cards
the real run will draw (hidden_draws) and what the next blind does with the real run's future
(hidden_blind). Only the critic reads them; its readers start at zero."""
import json
from pathlib import Path

import numpy as np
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


def test_the_environment_hands_out_hidden_rows_only_when_asked():
    plain = env().reset()
    assert 'hidden' not in plain
    packet = env(hidden_draws=16).reset()
    assert packet['hidden'].shape == (8, 16, 8)
    assert (packet['hidden'][:, :, 0] == 1).all()                      # a full deck has 16 cards to come
    assert ((packet['hidden'][:, :, 3] >= 2) & (packet['hidden'][:, :, 3] <= 14)).all()
    for key in ('global', 'entities', 'candidates', 'mask'):
        assert np.array_equal(plain[key], packet[key])                 # nothing else changes


def test_two_half_batches_carry_the_same_hidden_rows_as_one_batch():
    from balatro_ai.env import SplitEnv
    env(2, hidden_draws=4)                                             # skips without the native option
    config = dict(num_envs=8, num_threads=2, seed=5, stakes=[8], decks=['b_red'], max_steps=1500, candidates=64,
                  preview_budget=16, hidden_draws=12, **MAINLINE)
    whole, halves = NativeEnv(**config), SplitEnv(**config)
    a, b = whole.reset(), halves.reset()
    assert np.array_equal(a['hidden'], b['hidden'])
    actions = np.zeros(8, np.int64)
    a, b = whole.step(actions), halves.step(actions)
    assert np.array_equal(a['hidden'], b['hidden'])


def test_the_policy_never_reads_hidden_rows_and_the_critic_reader_starts_at_zero():
    from balatro_ai.checkpoint import model_from_config
    from balatro_ai.model import ActorCritic, critic_from_shared, to_tensors
    source = env(hidden_draws=16)
    obs = to_tensors(source.reset())
    spec = source.spec()
    with pytest.raises(ValueError, match='separate critic'):
        ActorCritic(spec, width=32, layers=1, heads=4, hidden_draws=16)
    torch.manual_seed(0)
    shared = model_from_config(spec, smoke_config()).eval()
    split = model_from_config(spec, smoke_config(separate_critic=True)).eval()
    split.load_state_dict(critic_from_shared(shared.state_dict(), split))
    reader = model_from_config(spec, smoke_config(separate_critic=True, hidden_draws=16)).eval()
    missing = reader.load_state_dict(split.state_dict(), strict=False).missing_keys
    assert missing and all(k.startswith('critic.hidden_') for k in missing)
    assert not any('hidden' in name for name, _ in reader.named_parameters() if not name.startswith('critic.'))
    scrambled = dict(obs, hidden=obs['hidden'].flip(1))
    with torch.no_grad():
        before, after, other = split(obs), reader(obs), reader(scrambled)
        without = reader({k: v for k, v in obs.items() if k != 'hidden'})
    mask = obs['mask']
    for x in (after, other, without):
        assert torch.equal(x[0][mask], before[0][mask]) and torch.equal(x[1], before[1])
    # Once the reader has learned something the value depends on the rows; the policy still not.
    with torch.no_grad():
        torch.nn.init.normal_(reader.critic.hidden_out.weight, std=.5)
        a, b = reader(obs), reader(scrambled)
    assert torch.equal(a[0][mask], b[0][mask]) and torch.equal(a[2], b[2])
    assert not torch.equal(a[1], b[1])


def test_surgery_adds_the_reader_and_training_reads_the_rows(tmp_path):
    from balatro_ai import train
    from balatro_ai.experiments import surgery
    env(2, hidden_draws=4)                                             # skips without the native option
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(smoke_config(separate_critic=True)), encoding='utf-8')
    train.main(['--config', str(config), '--run', str(tmp_path / 'split'), '--updates', '1'])
    source = tmp_path / 'split' / 'checkpoints' / 'latest.pt'
    plain = tmp_path / 'plain.json'
    plain.write_text(json.dumps(smoke_config()), encoding='utf-8')
    train.main(['--config', str(plain), '--run', str(tmp_path / 'plain'), '--updates', '1'])
    with pytest.raises(ValueError, match='split a critic'):
        surgery.add_hidden_draws(tmp_path / 'plain' / 'checkpoints' / 'latest.pt', tmp_path / 'bad.pt')
    target = tmp_path / 'reader.pt'
    state = surgery.add_hidden_draws(source, target, draws=16)
    assert state['config']['hidden_draws'] == 16
    assert not state['model']['critic.hidden_out.weight'].any()
    resumed = tmp_path / 'resumed.json'
    resumed.write_text(json.dumps(dict(state['config'], print_every=0)), encoding='utf-8')
    train.main(['--config', str(resumed), '--run', str(tmp_path / 'run'), '--resume', str(target), '--updates', '2'])
    after = torch.load(tmp_path / 'run' / 'checkpoints' / 'latest.pt', map_location='cpu', weights_only=False)
    assert after['model']['critic.hidden_out.weight'].any()             # the rows reached the critic
    assert after['config']['hidden_draws'] == 16


def test_the_main_line_recipe_trains_with_hidden_rows(tmp_path):
    import os
    import subprocess
    import sys
    env(2, hidden_draws=4)                                             # skips without the native option
    cfg = dict(device='cpu', num_envs=4, num_threads=1, torch_threads=1, horizon=2, minibatch=4, width=32,
               layers=1, heads=4, epochs=1, candidates=32, preview_budget=0, max_steps=128, score_prior=0.,
               gamma=1., inspect_every=0, print_every=0, save_every=0, eval_every=0, curriculum=False,
               outcome_states_per_episode=0, universal_decks=True, stakes=[8], async_learn=True,
               split_collect=True, separate_critic=True, hidden_draws=8, hidden_blind=True)
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(cfg))
    result = subprocess.run([sys.executable, '-m', 'balatro_ai.train', '--config', str(path), '--run',
                             str(tmp_path / 'run'), '--updates', '3'], capture_output=True, text=True,
                            env={**os.environ, 'OMP_NUM_THREADS': '1'}, timeout=180)
    assert result.returncode == 0, result.stderr
    status = json.loads((tmp_path / 'run' / 'latest.json').read_text())
    assert status['status'] == 'completed' and status['update'] == 3


def test_the_next_blind_summary_comes_only_when_asked_and_reaches_only_the_critic():
    from balatro_ai.checkpoint import model_from_config
    from balatro_ai.model import critic_from_shared, to_tensors
    plain = env().reset()
    assert 'hidden_blind' not in plain
    source = env(hidden_blind=True)
    packet = source.reset()
    assert packet['hidden_blind'].shape == (8, 6)
    assert (packet['hidden_blind'][:, 0] == 1).all()                  # measured at every first blind selection
    assert set(np.unique(packet['hidden_blind'][:, 1])) <= {0., 1.}
    for key in ('global', 'entities', 'candidates', 'mask'):
        assert np.array_equal(plain[key], packet[key])
    obs = to_tensors(packet)
    spec = source.spec()
    torch.manual_seed(0)
    shared = model_from_config(spec, smoke_config()).eval()
    split = model_from_config(spec, smoke_config(separate_critic=True)).eval()
    split.load_state_dict(critic_from_shared(shared.state_dict(), split))
    reader = model_from_config(spec, smoke_config(separate_critic=True, hidden_blind=True)).eval()
    missing = reader.load_state_dict(split.state_dict(), strict=False).missing_keys
    assert sorted(missing) == ['critic.hidden_blind_in.bias', 'critic.hidden_blind_in.weight']
    other = dict(obs, hidden_blind=torch.rand_like(obs['hidden_blind']))
    mask = obs['mask']
    with torch.no_grad():
        before, after, changed = split(obs), reader(obs), reader(other)
    for x in (after, changed):
        assert torch.equal(x[0][mask], before[0][mask]) and torch.equal(x[1], before[1])
    with torch.no_grad():
        torch.nn.init.normal_(reader.critic.hidden_blind_in.weight, std=.5)
        a, b = reader(obs), reader(other)
    assert torch.equal(a[0][mask], b[0][mask]) and not torch.equal(a[1], b[1])


def test_surgery_adds_the_summary_reader_and_training_reads_the_summary(tmp_path):
    from balatro_ai import train
    from balatro_ai.experiments import surgery
    env(2, hidden_blind=True)                                          # skips without the native option
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(smoke_config(separate_critic=True)), encoding='utf-8')
    train.main(['--config', str(config), '--run', str(tmp_path / 'split'), '--updates', '1'])
    target = tmp_path / 'summary.pt'
    state = surgery.add_hidden_blind(tmp_path / 'split' / 'checkpoints' / 'latest.pt', target)
    assert state['config']['hidden_blind'] is True and not state['model']['critic.hidden_blind_in.weight'].any()
    resumed = tmp_path / 'resumed.json'
    resumed.write_text(json.dumps(dict(state['config'], print_every=0)), encoding='utf-8')
    train.main(['--config', str(resumed), '--run', str(tmp_path / 'run'), '--resume', str(target), '--updates', '2'])
    after = torch.load(tmp_path / 'run' / 'checkpoints' / 'latest.pt', map_location='cpu', weights_only=False)
    assert after['model']['critic.hidden_blind_in.weight'].any()


def test_switched_off_hidden_options_are_not_passed_to_the_native_module():
    """A config may carry hidden_draws 0 / hidden_blind false (a checkpoint the critic was taken
    out of): a native module older than those options must still start (11-27 23:02 it did not)."""
    from balatro_ai.env import curriculum_options
    assert curriculum_options({'hidden_draws': 0, 'hidden_blind': False, 'practice_fraction': .1}) == {'practice_fraction': .1}
    assert curriculum_options({'hidden_draws': 32, 'hidden_blind': True}) == {'hidden_draws': 32, 'hidden_blind': True}
