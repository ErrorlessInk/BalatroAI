"""The effect table: what it holds, how the model reads it, and the surgery that adds it."""
import json
from pathlib import Path

import pytest
import torch

from balatro_ai import effects_table as et
from balatro_ai.env import NATIVE_OPTION_KEYS, NativeEnv

ROOT = Path(__file__).resolve().parents[1]
MAINLINE = dict(free_moves=False, exhaustive_preview=True, lookahead_samples=2)


def smoke_config(**extra):
    cfg = json.loads((ROOT / 'configs' / 'smoke.json').read_text(encoding='utf-8'))
    cfg.update(curriculum=False, inspect_every=0, eval_every=0, print_every=0, **MAINLINE, **extra)
    return cfg


def value(key, column):
    return et.rows()[key].get(column, 0.0)


def test_every_item_the_engine_knows_has_a_row_and_nothing_else_does():
    centers = et.centers()
    assert len(centers) == 299 and [c['id'] for c in centers] == list(range(299))
    described = {c['key'] for c in centers if c['set'] in ('Joker', 'Tarot', 'Planet', 'Spectral', 'Voucher', 'Booster')}
    assert set(et.rows()) == described and len(described) == 266
    table = et.matrix(324)
    assert table.shape == (324, et.E) and et.E == len(et.COLS) == len(set(et.COLS))
    assert not table[0].any() and not table[300:].any()             # "no center" and the tag rows
    nonzero = {i for i in range(324) if table[i].any()}
    assert nonzero == {c['id'] + 1 for c in centers if c['key'] in described}


def test_rows_say_what_the_cards_say():
    assert value('j_joker', 'mult') == pytest.approx(0.4) and value('j_joker', 'on_hand') == 1.0   # +4 Mult
    assert value('j_cavendish', 'xmult') == pytest.approx(2.0)      # X3
    assert value('j_cavendish', 'can_eternal') == 0.0 and value('j_joker', 'can_eternal') == 1.0
    assert value('j_blueprint', 'copies') == 1.0 and value('j_blueprint', 'pos_right') == 1.0
    assert value('j_brainstorm', 'pos_leftmost') == 1.0
    assert value('j_ceremonial', 'destroys_jokers') == 1.0 and value('j_ceremonial', 'on_blind') == 1.0
    assert value('j_baron', 'r_13') == 1.0 and value('j_baron', 'on_held') == 1.0
    assert value('c_mercury', 'h_pair') == 1.0 and value('c_mercury', 'levels_hand') == 1.0
    assert value('v_grabber', 'hands') == pytest.approx(0.5)
    assert value('j_joker', 'cost') == pytest.approx(0.2) and value('j_blueprint', 'rare') == 1.0
    jokers = [c['key'] for c in et.centers() if c['set'] == 'Joker']
    assert all(sum(value(k, r) for r in et.RARITIES) >= 1.0 for k in jokers)


needs_native = pytest.mark.skipif('order_choices' not in NATIVE_OPTION_KEYS, reason='needs the start_jokers diagnostic')


@needs_native
def test_the_model_reads_the_table_through_a_layer_that_starts_at_zero():
    from balatro_ai.checkpoint import model_from_config
    from balatro_ai.model import to_tensors
    env = NativeEnv(num_envs=8, num_threads=2, seed=3, stakes=[1], decks=['b_red'], max_steps=1500, candidates=64,
                    preview_budget=16, **MAINLINE, start_jokers=['j_cavendish', 'j_joker'])
    obs = to_tensors(env.reset())
    torch.manual_seed(0)
    old = model_from_config(env.spec(), smoke_config()).eval()
    new = model_from_config(env.spec(), smoke_config(effect_table=True)).eval()
    missing = new.load_state_dict(old.state_dict(), strict=False).missing_keys
    assert sorted(missing) == ['effect.weight', 'effects']
    assert not new.effect.weight.detach().any() and torch.equal(new.effects, et.matrix(new.effects.shape[0]))
    with torch.no_grad():
        a, b = old(obs), new(obs)
    assert all(torch.equal(x[obs['mask']] if x.ndim == 2 else x, y[obs['mask']] if y.ndim == 2 else y) for x, y in zip(a, b))
    new.train()
    new(obs)[1].sum().backward()
    assert new.effect.weight.grad.abs().sum() > 0                  # the held jokers' rows reach the value


def test_surgery_adds_the_table_without_changing_an_output_and_works_with_the_choice_head(tmp_path):
    from balatro_ai import train
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.experiments import surgery
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(smoke_config()), encoding='utf-8')
    train.main(['--config', str(config), '--run', str(tmp_path / 'plain'), '--updates', '1'])
    source = tmp_path / 'plain' / 'checkpoints' / 'latest.pt'
    with_table = tmp_path / 'table.pt'
    state = surgery.add_effect_table(source, with_table)
    assert state['config']['effect_table'] is True and not state['model']['effect.weight'].any()
    assert state['progress']['surgery'][-1]['kind'] == 'add_effect_table'
    worst = surgery.max_difference(source, with_table, MAINLINE, steps=20, lanes=16)
    assert worst['logits'] == 0. and worst['value'] == 0. and worst['win'] == 0.
    both = tmp_path / 'both.pt'
    if 'order_choices' in NATIVE_OPTION_KEYS:
        chosen = tmp_path / 'chosen.pt'
        surgery.add_order_choices(source, chosen)                  # the other order: choice head first
        state = surgery.add_effect_table(chosen, both)
        model, _ = load_model_checkpoint(both)
        assert model.choice is not None and model.effect is not None
    else:
        both = with_table
    resumed = tmp_path / 'resumed.json'
    resumed.write_text(json.dumps(dict(state['config'], print_every=0)), encoding='utf-8')
    train.main(['--config', str(resumed), '--run', str(tmp_path / 'run'), '--resume', str(both), '--updates', '1'])
    after = torch.load(tmp_path / 'run' / 'checkpoints' / 'latest.pt', map_location='cpu', weights_only=False)
    assert 'effect.weight' in after['model'] and after['config']['effect_table'] is True
