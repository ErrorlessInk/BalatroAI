"""Observable arithmetic contracts: no hidden game object or policy overrides."""
import math

import pytest
import torch

from balatro_ai.checkpoint import model_from_config, save_checkpoint, load_model_checkpoint
from balatro_ai.env import NativeEnv
from balatro_ai.model import to_tensors


def observations():
    ent = torch.zeros(1, 5, 57)
    ent[0, :4, 0] = 1
    # Gold/Blue King, Steel/Red Queen, Glass Ace, ordinary purple-seal Two.
    ent[0, :4, 1] = torch.tensor([273, 271, 270, 267])
    ent[0, :4, 3] = torch.tensor([13/14, 12/14, 1., 2/14])
    ent[0, :4, 11] = torch.tensor([.5, .25, 0., 1.])
    ent[0, 4, 0] = 4
    ent[0, 4, 8] = math.log1p(5)
    ent[0, 4, 9] = math.log1p(2)
    c = torch.zeros(1, 4, 40)
    c[:, :, 1:7] = -1
    c[0, :, 0] = torch.tensor([8, 9, 0, 5])
    c[0, :2, 1] = 4
    c[0, 2, 2:4] = torch.tensor([2, 3])
    c[0, 2, 7:11] = torch.tensor([1., math.log1p(250), math.log1p(500), .5])
    c[0, 2, 13] = 1
    g = torch.zeros(1, 1171)
    g[0, 23] = .25
    g[0, 21] = .5
    g[0, 1082] = math.log1p(1.)
    return {'global':g, 'entities':ent, 'candidates':c, 'mask':torch.ones(1,4,dtype=torch.bool),
            'meta':torch.tensor([[1.,1.,0.,1.,0.,25.,2.,1.]]),
            'inventory':torch.zeros(1,128,8)}


def arithmetic(obs):
    from balatro_ai.public_calculators import public_action_arithmetic, PUBLIC_ARITHMETIC_NAMES
    return dict(zip(PUBLIC_ARITHMETIC_NAMES, public_action_arithmetic(obs)[0].T))


def test_quoted_price_arithmetic_crosses_interest_tier_without_predicting_triggers():
    f = arithmetic(observations())
    assert f['quoted_cash_known'].tolist() == [1.,1.,0.,1.]
    assert float(f['interest_before'][0]) == 1  # $25 -> $5, divided by5.
    assert float(f['quoted_interest_after'][0]) == pytest.approx(.8)
    assert float(f['quoted_interest_delta'][0]) == pytest.approx(-.2)
    assert float(f['quoted_balance_log'][0]) == pytest.approx(math.log1p(20)/4)
    assert float(f['quoted_balance_log'][1]) == pytest.approx(math.log1p(27)/4)
    assert float(f['quoted_cash_delta_log'][3]) == pytest.approx(-math.log1p(5)/4)


def test_green_deck_debt_and_fractional_balance_interest_are_explicit():
    obs = observations()
    obs['meta'][0,2] = 3  # public DECKS order: Green.
    f = arithmetic(obs)
    assert torch.equal(f['quoted_interest_after'], torch.zeros(4))
    obs['meta'][0,2] = 0
    obs['meta'][0,5] = 9.75
    f = arithmetic(obs)
    assert float(f['interest_before'][0]) == pytest.approx(.2)
    assert float(f['quoted_interest_after'][0]) == 0
    obs['meta'][0,5] = -2
    f = arithmetic(obs)
    assert float(f['quoted_interest_after'][0]) == 0
    assert float(f['quoted_debt_log'][0]) == pytest.approx(-math.log1p(7)/4)


@pytest.mark.parametrize(('after', 'gap_dollars'), [
    (-7., 12.), (-5., 10.), (-1., 6.), (-.5, 5.5),
    (0., 5.), (4., 1.), (5., 5.), (20., 5.), (25., 0.),
])
@pytest.mark.parametrize('interest_amount', [1., 2.])
def test_quoted_next_interest_gap_includes_debt_before_the_next_bank_tier(after, gap_dollars, interest_amount):
    obs = observations()
    obs['meta'][0,5] = after + 5  # The public quote for candidate0 is a $5 purchase.
    obs['global'][0,1082] = math.log1p(interest_amount)
    f = arithmetic(obs)
    assert float(f['quoted_cash_known'][0]) == 1
    assert float(f['interest_formula_known'][0]) == 1
    # To the Moon changes dollars paid per tier, not the distance to the tier.
    assert float(f['quoted_next_interest_gap'][0]) == pytest.approx(gap_dollars/5)


@pytest.mark.parametrize('after', [-5., 0., 20.])
@pytest.mark.parametrize('disabled_by', ['green_deck', 'zero_cap'])
def test_quoted_interest_gap_is_zero_when_interest_is_disabled(after, disabled_by):
    obs = observations()
    obs['meta'][0,5] = after + 5
    if disabled_by == 'green_deck':
        obs['meta'][0,2] = 3
    else:
        obs['global'][0,23] = 0
    f = arithmetic(obs)
    assert float(f['quoted_cash_known'][0]) == 1
    assert float(f['quoted_next_interest_gap'][0]) == 0


@pytest.mark.parametrize('unsupported_by', ['missing_target', 'inexact_price', 'large_balance', 'padding'])
def test_quoted_interest_gap_respects_unknown_and_padding_masks(unsupported_by):
    obs = observations()
    obs['meta'][0,5] = 0  # A supported $5 quote would leave a negative balance.
    if unsupported_by == 'missing_target':
        obs['candidates'][0,0,1] = -1
    elif unsupported_by == 'inexact_price':
        obs['entities'][0,4,8] = math.log1p(5.5)
    elif unsupported_by == 'large_balance':
        obs['meta'][0,5] = 2e6
    else:
        obs['mask'][0,0] = False
    f = arithmetic(obs)
    assert float(f['quoted_cash_known'][0]) == 0
    assert float(f['interest_formula_known'][0]) == 0
    assert float(f['quoted_next_interest_gap'][0]) == 0


def test_native_public_credit_card_sale_in_debt_has_a_ten_dollar_interest_gap():
    from jackdaw.core import GameBuilder
    from balatro_ai.env import encode_public

    game = (GameBuilder(seed='DEBT_GAP_AUDIT').joker('j_credit_card')
            .joker('j_joker').money(-6).build())
    packet = encode_public(game.player_view(1709), seed='DEBT_GAP_PUBLIC', preview_budget=0)
    index = next(i for i, choice in enumerate(packet['choices'])
                 if choice['action_type'] == 9 and choice['entity_target'] == 1)
    assert packet['mask'][0,index]
    f = arithmetic(to_tensors(packet))
    assert float(f['quoted_cash_known'][index]) == 1
    assert float(f['interest_formula_known'][index]) == 1
    assert float(f['quoted_cash_delta_log'][index]) == pytest.approx(math.log1p(1)/4)
    assert float(f['quoted_balance_log'][index]) == pytest.approx(-math.log1p(5)/4)
    assert float(f['quoted_interest_after'][index]) == 0
    assert float(f['quoted_next_interest_gap'][index]) == 2  # -$5 -> +$5, divided by5.


def test_quoted_spendable_preserves_the_prequote_interest_tier():
    obs = observations()
    obs['meta'][0,5] = 27
    f = arithmetic(obs)
    assert float(f['quoted_balance_log'][0]) == pytest.approx(math.log1p(22)/4)
    assert float(f['interest_before'][0]) == 1
    assert float(f['quoted_interest_after'][0]) == pytest.approx(.8)
    # The quote already crossed below the original $25 bank threshold, leaving
    # no further budget that preserves that prequote tier (not a $2 buffer).
    assert float(f['quoted_spendable_log'][0]) == 0


def test_public_interest_multiplier_changes_income_but_not_bank_threshold():
    obs = observations()
    obs['global'][0,1082] = math.log1p(2.)
    f = arithmetic(obs)
    assert float(f['interest_before'][0]) == pytest.approx(2.)  # $10 /5.
    assert float(f['quoted_interest_after'][0]) == pytest.approx(1.6)
    assert float(f['quoted_interest_delta'][0]) == pytest.approx(-.4)
    assert float(f['quoted_spendable_log'][0]) == 0
    assert float(f['quoted_next_interest_gap'][0]) == 1


def test_selected_and_retained_visible_resources_are_counts_not_predicted_payouts():
    f = arithmetic(observations())
    assert float(f['visible_hand_complete'][2]) == 1
    for key in ('retained_gold', 'retained_blue', 'retained_steel', 'selected_glass',
                'retained_red', 'retained_kings', 'retained_queens', 'selected_aces', 'selected_purple'):
        assert float(f[key][2]) == pytest.approx(1/8), key
    assert float(f['selected_gold'][2]) == 0
    obs = observations()
    obs['entities'][0,0,5] = 1
    f = arithmetic(obs)
    assert float(f['visible_hand_complete'][2]) == 0
    assert float(f['retained_gold'][2]) == 0  # Unknown resources are never fabricated.


def test_certified_and_conditional_preview_remain_distinct():
    f = arithmetic(observations())
    assert float(f['preview_present'][2]) == 1
    assert float(f['preview_certified'][2]) == 0
    assert float(f['preview_chance_varies'][2]) == 1
    assert float(f['preview_ratio_times_hands'][2]) == 1


def test_inputs_immutable_padding_neutral_and_extreme_quotes_unavailable():
    obs = observations()
    before = {k:v.clone() for k,v in obs.items()}
    arithmetic(obs)
    for k in obs:
        assert torch.equal(obs[k],before[k])
    obs['mask'][0,1] = False
    obs['candidates'][0,1] = torch.inf
    obs['entities'][0,4,8] = 70
    from balatro_ai.public_calculators import public_action_arithmetic
    f = public_action_arithmetic(obs)
    assert torch.isfinite(f).all()
    assert not f[0,1].any()
    assert not arithmetic(obs)['quoted_cash_known'][0]


def test_adapter_zero_initialization_preserves_policy_and_learns():
    env = NativeEnv(num_envs=2, num_threads=1, candidates=64, preview_budget=4)
    packet = env.reset()
    obs = to_tensors(packet)
    cfg = dict(width=32,layers=1,heads=4,score_prior=4.)
    base = model_from_config(env.spec(),cfg)
    extended = model_from_config(env.spec(),dict(cfg,public_arithmetic='v1'))
    result = extended.load_state_dict(base.state_dict(),strict=False)
    assert result.missing_keys == ['public_arithmetic.weight']
    for a,b in zip(base(obs),extended(obs)):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    # Native initial blind selection has no quote/resource arithmetic. Use actual
    # public observations from a shop-shaped example to exercise the projection.
    fixture = observations()
    out = extended(fixture)[0]
    (out[0,0]-out[0,1]).backward()
    assert extended.public_arithmetic.weight.grad.abs().sum() > 0


def test_adapter_checkpoint_and_resume_configuration_are_bound(tmp_path):
    env = NativeEnv(num_envs=1,num_threads=1,candidates=64,preview_budget=0)
    cfg = dict(width=32,layers=1,heads=4,public_arithmetic='v1')
    model = model_from_config(env.spec(),cfg)
    path = save_checkpoint(tmp_path,model,torch.optim.AdamW(model.parameters()),env.spec(),cfg,{})
    loaded,_ = load_model_checkpoint(path)
    assert loaded.public_arithmetic is not None
    from balatro_ai.reward_schedule import validate_resume_config
    with pytest.raises(ValueError,match='public_arithmetic'):
        validate_resume_config(dict(cfg,public_arithmetic='none'),cfg)


def test_rejects_unknown_adapter_mode():
    env = NativeEnv(num_envs=1,num_threads=1,candidates=64,preview_budget=0)
    with pytest.raises(ValueError,match='public_arithmetic'):
        model_from_config(env.spec(),dict(public_arithmetic='invented'))
