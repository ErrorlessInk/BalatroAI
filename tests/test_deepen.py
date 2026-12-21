"""Identity-initialised deepening (surgery.deepen): new attention blocks after the existing ones,
their output projections at zero, so every output of the checkpoint is unchanged at the start;
Adam's moments stay with the old parameters, and the new blocks learn from the first update."""
import json
from pathlib import Path

import torch

from balatro_ai.env import NativeEnv

ROOT = Path(__file__).resolve().parents[1]
MAINLINE = dict(free_moves=False, exhaustive_preview=True, lookahead_samples=2)
ZEROED = ('out.weight', 'out.bias', 'ff.2.weight', 'ff.2.bias')


def smoke_config(**extra):
    cfg = json.loads((ROOT / 'configs' / 'smoke.json').read_text(encoding='utf-8'))
    cfg.update(curriculum=False, inspect_every=0, eval_every=0, print_every=0, **MAINLINE, **extra)
    return cfg


def test_deepening_keeps_every_output_and_the_old_moments(tmp_path):
    from balatro_ai import train
    from balatro_ai.checkpoint import load_model_checkpoint, model_from_config
    from balatro_ai.experiments import surgery
    from balatro_ai.model import to_tensors
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(smoke_config()), encoding='utf-8')
    train.main(['--config', str(config), '--run', str(tmp_path / 'plain'), '--updates', '1'])
    source = tmp_path / 'plain' / 'checkpoints' / 'latest.pt'
    target = tmp_path / 'deep.pt'
    state = surgery.deepen(source, target, 2)
    before = torch.load(source, map_location='cpu', weights_only=False)
    layers = before['config'].get('layers', 3)
    assert state['config']['layers'] == layers + 2
    record = state['progress']['surgery'][-1]
    assert record['kind'] == 'deepen' and record['function_preserving'] is True
    new_blocks = (f'blocks.{layers}.', f'blocks.{layers + 1}.')
    assert record['added'] and all(k.startswith(new_blocks) for k in record['added'])
    for prefix in new_blocks:
        for key in ZEROED:
            assert not state['model'][prefix + key].any()
        assert state['model'][prefix + 'qkv.weight'].any()             # the rest starts as built
    # Adam's slots stay with their parameters; the new ones have none.
    old_names = [n for n, _ in model_from_config(before['schema'], before['config']).named_parameters()]
    new_names = [n for n, _ in model_from_config(state['schema'], state['config']).named_parameters()]
    assert len(state['optimizer']['param_groups'][0]['params']) == len(new_names)
    for i, name in enumerate(old_names):
        if i in before['optimizer']['state']:
            assert torch.equal(state['optimizer']['state'][new_names.index(name)]['exp_avg_sq'],
                               before['optimizer']['state'][i]['exp_avg_sq'])
    assert not any(new_names.index(k) in state['optimizer']['state'] for k in record['added'] if k in new_names)
    # Every output is the same, bit for bit.
    old, _ = load_model_checkpoint(source)
    new, _ = load_model_checkpoint(target)
    env = NativeEnv(num_envs=8, num_threads=2, seed=3, stakes=[8], decks=['b_red', 'b_plasma'], max_steps=1500,
                    candidates=64, preview_budget=16, **MAINLINE)
    obs = to_tensors(env.reset())
    with torch.no_grad():
        a, b = old.eval()(obs), new.eval()(obs)
    mask = obs['mask']
    assert torch.equal(a[0][mask], b[0][mask]) and torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])
    worst = surgery.max_difference(source, target, MAINLINE, steps=10, lanes=8)
    assert worst['logits'] == 0. and worst['value'] == 0. and worst['win'] == 0.
    # Training goes on from it, and the new blocks move away from zero.
    resumed = tmp_path / 'resumed.json'
    resumed.write_text(json.dumps(dict(state['config'], print_every=0)), encoding='utf-8')
    train.main(['--config', str(resumed), '--run', str(tmp_path / 'run'), '--resume', str(target), '--updates', '2'])
    after = torch.load(tmp_path / 'run' / 'checkpoints' / 'latest.pt', map_location='cpu', weights_only=False)
    assert all(after['model'][prefix + 'out.weight'].any() for prefix in new_blocks)


def test_deepening_refuses_nothing_to_add(tmp_path):
    import pytest
    from balatro_ai.experiments import surgery
    with pytest.raises(ValueError):
        surgery.deepen(tmp_path / 'missing.pt', tmp_path / 'x.pt', 0)
