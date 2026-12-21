"""Feeding the Ceremonial Dagger as a choice: the model's extra head and its surgery.

What the lane offers and executes is tested in the native crate; here the Python side:
how a variant is scored, that adding the head changes no existing output, that an old
checkpoint refuses the switch, and the diagnostic option that deals a joker at the start.
"""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from balatro_ai.env import NATIVE_OPTION_KEYS, NativeEnv

pytestmark = pytest.mark.skipif('order_choices' not in NATIVE_OPTION_KEYS, reason='this build has no order_choices')
ROOT = Path(__file__).resolve().parents[1]
MAINLINE = dict(free_moves=False, exhaustive_preview=True, lookahead_samples=2)


def dagger_lanes(n=8, **extra):
    """Lanes at their first blind selection holding a Dagger and a plain joker."""
    return NativeEnv(num_envs=n, num_threads=2, seed=3, stakes=[1], decks=['b_red'], max_steps=1500, candidates=64,
                     preview_budget=16, **MAINLINE, auto_order=True, order_choices=True,
                     start_jokers=['j_ceremonial', 'j_joker'], **extra)


def smoke_config(**extra):
    cfg = json.loads((ROOT / 'configs' / 'smoke.json').read_text(encoding='utf-8'))
    cfg.update(curriculum=False, inspect_every=0, eval_every=0, print_every=0, **MAINLINE, **extra)
    return cfg


def variants(packet):
    kinds, targets = packet['candidates'][:, :, 0], packet['candidates'][:, :, 1]
    select = (kinds == 2) & packet['mask'].astype(bool)
    return select & (targets >= 0), select & (targets < 0)


def test_start_jokers_put_a_dagger_in_every_lane_and_variants_appear():
    packet = dagger_lanes().reset()
    fed, plain = variants(packet)
    assert (fed.sum(1) == 1).all() and (plain.sum(1) == 1).all()


def test_a_variant_scores_like_plain_select_blind_minus_two_and_others_do_not_move():
    from balatro_ai.checkpoint import model_from_config
    from balatro_ai.model import CHOICE_BIAS, to_tensors
    env = dagger_lanes()
    packet = env.reset()
    torch.manual_seed(0)
    old = model_from_config(env.spec(), smoke_config()).eval()
    new = model_from_config(env.spec(), smoke_config(order_choices=True)).eval()
    assert new.load_state_dict(old.state_dict(), strict=False).missing_keys == ['choice.weight', 'choice.bias']
    assert CHOICE_BIAS == -2.0 and float(new.choice.bias.detach()) == -2.0 and not new.choice.weight.detach().any()
    obs = to_tensors(packet)
    with torch.no_grad():
        a, b = old(obs)[0], new(obs)[0]
    fed, plain = (torch.from_numpy(x) for x in variants(packet))
    legal = obs['mask']
    assert torch.equal(b[legal & ~fed[:, :b.shape[1]]], a[legal & ~fed[:, :a.shape[1]]])
    base = torch.where(plain[:, :a.shape[1]], a, torch.zeros_like(a)).sum(1)   # the one plain selection per lane
    assert torch.allclose(b[fed[:, :b.shape[1]]], base - 2.0, atol=1e-6)


def test_the_new_head_learns():
    from balatro_ai.checkpoint import model_from_config
    from balatro_ai.model import to_tensors
    env = dagger_lanes()
    packet = env.reset()
    model = model_from_config(env.spec(), smoke_config(order_choices=True))
    fed, _ = variants(packet)
    logits = model(to_tensors(packet))[0]
    logits[torch.from_numpy(fed[:, :logits.shape[1]])].sum().backward()
    assert model.choice.weight.grad.abs().sum() > 0


def test_surgery_keeps_every_existing_output_and_the_run_resumes(tmp_path):
    from balatro_ai import train
    from balatro_ai.experiments import surgery
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(smoke_config()), encoding='utf-8')
    train.main(['--config', str(config), '--run', str(tmp_path / 'plain'), '--updates', '1'])
    source = tmp_path / 'plain' / 'checkpoints' / 'latest.pt'
    target = tmp_path / 'choices.pt'
    state = surgery.add_order_choices(source, target)
    assert state['config']['order_choices'] is True and state['config']['auto_order'] is True
    assert float(state['model']['choice.bias']) == -2.0 and not state['model']['choice.weight'].any()
    assert state['progress']['surgery'][-1]['kind'] == 'add_order_choices'
    worst = surgery.max_difference(source, target, dict(MAINLINE, auto_order=True), steps=20, lanes=16)
    assert worst['logits'] == 0. and worst['value'] == 0. and worst['win'] == 0.
    resumed = tmp_path / 'resumed.json'
    resumed.write_text(json.dumps(dict(state['config'], print_every=0)), encoding='utf-8')
    train.main(['--config', str(resumed), '--run', str(tmp_path / 'run'), '--resume', str(target), '--updates', '1'])
    after = torch.load(tmp_path / 'run' / 'checkpoints' / 'latest.pt', map_location='cpu', weights_only=False)
    assert 'choice.weight' in after['model'] and after['config']['order_choices'] is True


def test_an_old_checkpoint_refuses_the_switch():
    from balatro_ai.checkpoint import model_from_config, require_choice_head
    env = NativeEnv(num_envs=2, num_threads=1, seed=3, stakes=[1], decks=['b_red'], max_steps=1500, candidates=64,
                    preview_budget=16, **MAINLINE)
    old = model_from_config(env.spec(), smoke_config())
    require_choice_head(old, dict(MAINLINE, auto_order=True))
    with pytest.raises(ValueError):
        require_choice_head(old, dict(MAINLINE, auto_order=True, order_choices=True))
    require_choice_head(model_from_config(env.spec(), smoke_config(order_choices=True)), dict(order_choices=True))


def test_the_chance_of_feeding_at_first_does_not_grow_with_the_number_of_jokers_on_offer():
    """All feeding choices of one decision together start two log-units below the plain blind
    selection, however many jokers could be fed (review 2026-11-26: with -2 on each row, five
    victims made a fresh head feed four times in ten instead of about one in ten)."""
    from balatro_ai.checkpoint import model_from_config
    from balatro_ai.model import to_tensors
    for jokers, expected in ((['j_ceremonial', 'j_joker'], 1), (['j_ceremonial', 'j_joker', 'j_cavendish', 'j_blue_joker'], 3)):
        env = NativeEnv(num_envs=6, num_threads=2, seed=3, stakes=[1], decks=['b_red'], max_steps=1500, candidates=64,
                        preview_budget=16, **MAINLINE, auto_order=True, order_choices=True, start_jokers=jokers)
        packet = env.reset()
        fed, plain = variants(packet)
        assert (fed.sum(1) == expected).all() and (plain.sum(1) == 1).all()
        torch.manual_seed(0)
        model = model_from_config(env.spec(), smoke_config(order_choices=True)).eval()
        with torch.no_grad():
            logits = model(to_tensors(packet))[0]
        fed, plain = (torch.from_numpy(x)[:, :logits.shape[1]] for x in (fed, plain))
        base = torch.where(plain, logits, torch.zeros_like(logits)).sum(1)
        together = torch.logsumexp(logits.masked_fill(~fed, -torch.inf), dim=1)
        assert torch.allclose(together - base, torch.full_like(base, -2.0), atol=1e-5)
        assert torch.allclose(logits[fed], (base - 2.0 - np.log(expected)).repeat_interleave(expected), atol=1e-5)
