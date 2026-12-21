"""Collection and learning at the same time (config async_learn; train.AheadCollector).

The next rollout is collected in a background thread by a copy of the policy while the
current one is learned from. The rollout learned from at update k was collected by the
policy as it was after update k-1 (the first by the starting policy): one update of lag.
"""
import json
import os
import subprocess
import sys

import pytest
import torch


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.version = torch.nn.Parameter(torch.zeros(()), requires_grad=False)


def test_each_rollout_comes_from_the_policy_one_update_earlier():
    from balatro_ai.train import AheadCollector
    model = Tiny()
    ahead = AheadCollector(model)
    used = []

    def collect_with(actor):
        return float(actor.version)

    try:
        for update in range(5):
            used.append(ahead.take(model, collect_with))
            ahead.start(model, collect_with)
            with torch.no_grad():
                model.version += 1.          # "learning" moves the policy to the next version
    finally:
        ahead.close()
    assert used == [0., 0., 1., 2., 3.]


def test_the_actor_is_a_copy_learning_does_not_touch_while_it_collects():
    from balatro_ai.train import AheadCollector
    model = Tiny()
    ahead = AheadCollector(model)
    try:
        assert ahead.actor is not model
        ahead.start(model, lambda actor: None)
        with torch.no_grad():
            model.version += 7.
        ahead.take(model, lambda actor: None)
        assert float(ahead.actor.version) == 0.
    finally:
        ahead.close()


def test_async_learn_refuses_what_would_touch_the_environment_from_two_threads(tmp_path):
    from balatro_ai.train import check_async_config
    check_async_config(dict(async_learn=True, curriculum=False, eval_every=0))
    for bad in (dict(curriculum=True, eval_every=0), dict(curriculum=False, eval_every=50)):
        with pytest.raises(ValueError, match='async_learn'):
            check_async_config(dict(async_learn=True, **bad))


def test_a_short_training_run_with_async_learn_completes(tmp_path):
    cfg = dict(device='cpu', num_envs=2, num_threads=1, torch_threads=1, horizon=2,
               minibatch=4, width=32, layers=1, heads=4, epochs=1, candidates=32,
               preview_budget=0, max_steps=128, score_prior=0., gamma=1.,
               inspect_every=0, print_every=0, save_every=0, eval_every=0, curriculum=False,
               outcome_states_per_episode=0, universal_decks=True, stakes=[1], async_learn=True)
    path = tmp_path/'config.json'
    path.write_text(json.dumps(cfg))
    run = tmp_path/'run'
    result = subprocess.run([sys.executable, '-m', 'balatro_ai.train', '--config', str(path),
                             '--run', str(run), '--updates', '3'], capture_output=True, text=True,
                            env={**os.environ, 'OMP_NUM_THREADS': '1'}, timeout=60)
    assert result.returncode == 0, result.stderr
    status = json.loads((run/'latest.json').read_text())
    assert status['status'] == 'completed' and status['update'] == 3 and status['steps'] == 12
    assert (run/'checkpoints'/'latest.pt').exists()
