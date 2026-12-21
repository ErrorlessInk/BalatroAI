"""Hand-written rules used to probe a frozen policy on gold stake."""
import math
from types import SimpleNamespace

import torch

from balatro_ai.experiments import macro_rules


class FixedPolicy:
    """Returns the same logits whatever it is shown."""

    def __init__(self, logits, global_dim, candidate_dim):
        self.logits = logits
        self.global_token = SimpleNamespace(in_features=global_dim)
        self.action_attrs = SimpleNamespace(in_features=candidate_dim - 7)

    def __call__(self, obs):
        return (self.logits,)


def shop(money, kinds, prices, reroll_cost=5.):
    """One lane in a shop: candidate i has type kinds[i] and, when it buys, the price prices[i]."""
    k = len(kinds)
    candidates = torch.zeros(1, k, 48)
    candidates[0, :, 0] = torch.tensor(kinds, dtype=torch.float32)
    candidates[0, :, 1] = torch.arange(k, dtype=torch.float32)          # each targets its own entity row
    entities = torch.zeros(1, k, 16)
    entities[0, :, 8] = torch.tensor([math.log1p(p) for p in prices])
    meta = torch.zeros(1, 8)
    meta[0, 5] = money
    glob = torch.zeros(1, 32)
    glob[0, 21] = reroll_cost / 10
    return dict(candidates=candidates, mask=torch.ones(1, k, dtype=torch.bool), entities=entities, meta=meta, **{'global': glob})


def test_the_saving_rule_refuses_purchases_that_leave_less_than_the_floor():
    # buy for 5, buy for 2, reroll for 5, open a pack for 4, leave the shop, sell a joker
    obs = shop(12., kinds=[8, 8, 5, 13, 6, 9], prices=[5., 2., 0., 4., 0., 0.])
    eager = FixedPolicy(torch.tensor([[9., 3., 8., 7., 1., 0.]]), 32, 48)
    plain, _, _ = macro_rules.choose(eager, obs, ())
    assert plain.tolist() == [0]                                        # as trained: the 5-dollar purchase
    saved, kind, _ = macro_rules.choose(eager, obs, ('save',), save_floor=10.)
    assert saved.tolist() == [1] and kind.tolist() == [8]               # only the 2-dollar one keeps 10
    saved, _, _ = macro_rules.choose(eager, obs, ('save',), save_floor=11.)
    assert saved.tolist() == [4]                                        # nothing affordable: leave (sale ranks lower)
    saved, _, _ = macro_rules.choose(eager, obs, ('save',), save_floor=0.)
    assert saved.tolist() == [0]                                        # a floor of zero changes nothing


def test_the_saving_rule_never_leaves_a_lane_without_an_action():
    obs = shop(3., kinds=[8, 22], prices=[5., 4.])
    policy = FixedPolicy(torch.tensor([[1., 2.]]), 32, 48)
    saved, _, _ = macro_rules.choose(policy, obs, ('save',), save_floor=25.)
    assert saved.tolist() == [1]                                        # all options spend: the engine's legal set stands


def test_the_no_skip_rule_takes_skipping_a_blind_off_the_table():
    obs = shop(4., kinds=[3, 2, 9], prices=[0., 0., 0.])              # skip blind, select blind, sell a joker
    skipper = FixedPolicy(torch.tensor([[5., 1., 0.]]), 32, 48)
    assert macro_rules.choose(skipper, obs, ())[0].tolist() == [0]
    assert macro_rules.choose(skipper, obs, ('noskip',))[0].tolist() == [1]


def test_the_voucher_rule_can_be_limited_to_named_vouchers():
    # leave the shop, redeem Hieroglyph, redeem Grabber, redeem Paint Brush; 25 dollars, each costs 10
    obs = shop(25., kinds=[6, 12, 12, 12], prices=[0., 10., 10., 10.])
    from balatro_ai.experiments.macro_rules import voucher_centers
    obs['entities'][0, 1:, 1] = torch.tensor([float(c) for c in voucher_centers(('v_hieroglyph', 'v_grabber', 'v_paint_brush'))])
    leaver = FixedPolicy(torch.tensor([[5., 0., 0., 0.]]), 32, 48)
    assert macro_rules.choose(leaver, obs, ())[0].tolist() == [0]                      # as trained: leave
    assert macro_rules.choose(leaver, obs, ('voucher',), voucher_reserve=0.)[0].tolist() == [1]   # any voucher: the first
    named = macro_rules.choose(leaver, obs, ('voucher',), voucher_reserve=0., voucher_keys=['v_grabber', 'v_paint_brush'])
    assert named[0].tolist() == [2]                                                    # Hieroglyph is not on the list
    assert macro_rules.choose(leaver, obs, ('voucher',), voucher_reserve=16., voucher_keys=['v_grabber'])[0].tolist() == [0]
    # The strong list names real vouchers only.
    assert len(voucher_centers(macro_rules.STRONG_VOUCHERS)) == len(macro_rules.STRONG_VOUCHERS)


def test_the_joker_rule_buys_only_jokers_of_the_named_classes():
    from balatro_ai.effects_table import centers
    from balatro_ai.experiments.macro_rules import joker_centers
    from balatro_ai.experiments.shop_audit import joker_class
    ids = {c['key']: c['id'] + 1 for c in centers()}
    flat = next(k for k in ids if k.startswith('j_') and joker_class(k) == 'flat')
    scaling = next(k for k in ids if k.startswith('j_') and joker_class(k) == 'scaling')
    assert ids[scaling] in joker_centers(('scaling',)) and ids[flat] not in joker_centers(('scaling',))
    # leave the shop, buy the flat joker, buy the scaling joker, buy a tarot; 12 dollars, each costs 6
    obs = shop(12., kinds=[6, 8, 8, 8], prices=[0., 6., 6., 6.])
    obs['entities'][0, 1:, 1] = torch.tensor([float(ids[flat]), float(ids[scaling]), float(ids['c_fool'])])
    leaver = FixedPolicy(torch.tensor([[5., 0., 0., 0.]]), 32, 48)
    assert macro_rules.choose(leaver, obs, ('joker',), joker_classes=['scaling'])[0].tolist() == [2]
    assert macro_rules.choose(leaver, obs, ('joker',), joker_classes=['scaling'], joker_reserve=7.)[0].tolist() == [0]
    assert macro_rules.choose(leaver, obs, ('joker',), joker_classes=['economy'])[0].tolist() == [0]


def test_explained_variance_does_not_depend_on_the_scale_of_the_returns():
    """A value loss shrinks with the square of the reward scale; this measure must not."""
    import numpy as np
    from balatro_ai.experiments.value_fit import explained
    rng = np.random.default_rng(0)
    returns = rng.normal(size=4000)
    values = returns + rng.normal(scale=0.5, size=4000)            # a critic with noise half the signal
    big, small = explained(returns, values), explained(-1 + 0.02 * returns, -1 + 0.02 * values)
    assert abs(big['explained_variance'] - small['explained_variance']) < 1e-9
    assert 0.70 < big['explained_variance'] < 0.80                 # 1 - 0.25
    assert small['rmse'] < 0.02 and big['rmse'] > 0.4              # the loss itself looks "collapsed"
    assert explained(returns, np.full(4000, returns.mean()))['explained_variance'] == 0.
    assert abs(explained(returns, returns)['explained_variance'] - 1.) < 1e-12
