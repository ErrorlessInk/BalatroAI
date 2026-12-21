"""Cheap arithmetic on the already-public observation; no game/simulator access.

Cash values describe the quoted transaction component and the current interest
formula held fixed. They do not predict purchase/sale triggers or future income.
Resource columns count currently visible, non-debuffed cards, not payouts.
Preview columns retain the native exactness/uncertainty flags; low/high are
scenarios and are never promoted into guaranteed clearance or expected score.
"""
from __future__ import annotations

import torch


PUBLIC_ARITHMETIC_NAMES = (
    'quoted_cash_known', 'quoted_cash_delta_log', 'quoted_balance_log',
    'interest_formula_known', 'interest_before', 'quoted_interest_after',
    'quoted_interest_delta', 'quoted_spendable_log', 'quoted_debt_log',
    'target_rental_change', 'quoted_next_interest_gap', 'target_negative_change',
    'visible_hand_complete', 'selected_gold', 'retained_gold', 'selected_blue',
    'retained_blue', 'selected_purple', 'retained_steel', 'selected_glass',
    'retained_red', 'retained_kings', 'retained_queens', 'selected_aces',
    'preview_present', 'preview_certified', 'preview_conditional',
    'preview_chance_varies', 'preview_remaining_ratio', 'preview_ratio_times_hands',
    'preview_linear_budget_margin', 'preview_log_scenario_difference',
)
PUBLIC_ARITHMETIC_DIM = len(PUBLIC_ARITHMETIC_NAMES)


def _signed_log(value):
    return value.sign() * value.abs().log1p() / 4.


@torch.no_grad()
def public_action_arithmetic(obs):
    """Return [batch,candidates,32] finite public arithmetic, without mutation.

    Schema5/6 fixes the center vocabulary (Jackdaw0.3.2). At high or inexact
    quoted prices the economic support flag is zero rather than manufacturing
    an interest-tier claim from lossy log features. Runtime observations already
    exclude hidden card attributes; completeness requires a face-up hand.
    """
    c = torch.where(obs['mask'][..., None], obs['candidates'].float(), 0.)
    raw_ent = obs['entities'].float()
    ent = torch.where(raw_ent[..., :1] > 0, raw_ent, 0.)
    meta, global_values = obs['meta'].float(), obs['global'].float()
    if c.shape[-1] < 40 or ent.shape[-1] != 57 or meta.shape[-1] != 8 or global_values.shape[-1] < 1171:
        raise ValueError('public arithmetic v1 requires the schema5/6 public layout or a wider one')
    c = c[..., :40]   # schema 7 appends its columns after the inherited forty
    b, k, _ = c.shape
    count = ent.shape[1]
    offset = torch.arange(b, device=c.device)[:, None] * count
    target_ref = c[:, :, 1].long()
    target_ok = (target_ref >= 0) & (target_ref < count)
    target = ent.flatten(0, 1)[offset + target_ref.clamp(0, count-1)]
    target_ok &= target[:, :, 0] > 0
    kind = c[:, :, 0].long()
    buy = (kind == 8) | (kind == 12) | (kind == 13) | (kind == 22)
    sale = (kind == 9) | (kind == 10)
    reroll = kind == 5
    quoted_log = torch.where(sale, target[:, :, 9], target[:, :, 8])
    estimated_price = quoted_log.sign() * quoted_log.abs().clamp(max=20).expm1()
    price = estimated_price.round()
    representable = ((estimated_price-price).abs() < .01) & (price.abs() <= 10000)
    price = torch.where(reroll, (global_values[:, 21:22]*10).round(), price)
    # The current round's displayed reroll cost already includes free rerolls.
    cash = meta[:, 5:6].expand(-1, k)
    known = (((buy | sale) & target_ok & representable) | reroll) & (cash.abs() <= 1e6)
    delta = torch.where(sale, price, -price)
    delta = torch.where(known, delta, 0.)
    after = cash + delta
    cap = (global_values[:, 23:24]*100).round().clamp_min(0)
    no_interest = meta[:, 2:3].long() == 3  # Green Deck.
    cap = torch.where(no_interest, 0., cap)
    tiers = (cap/5).floor()
    interest = torch.minimum(cash.clamp_min(0).div(5).floor(), tiers)
    interest_after = torch.minimum(after.clamp_min(0).div(5).floor(), tiers)
    # Public passive effects (e.g. To the Moon) multiply dollars per tier;
    # bank thresholds themselves still occur every five dollars.
    amount_log = global_values[:,1082:1083]
    amount = amount_log.sign()*amount_log.abs().clamp(max=20).expm1()
    # Debt must be repaid before reaching the first positive bank threshold.
    gap = 5*(after.clamp_min(0).div(5).floor()+1)-after
    gap = torch.where(interest_after < tiers, gap, 0.)
    # Spendable is the remaining budget preserving the PRE-quote interest tier;
    # a quote that already crosses below that bank threshold leaves no buffer.
    economic = [known.float(), _signed_log(delta), _signed_log(after), known.float(),
                interest*amount/5, interest_after*amount/5, (interest_after-interest)*amount/5,
                _signed_log((after-5*interest).clamp_min(0)), _signed_log(after.clamp_max(0)),
                torch.where(sale,-target[:,:,13],torch.where(buy,target[:,:,13],0.)),
                gap/5, torch.where(sale,-(target[:,:,10] == 1).float(),
                                  torch.where(buy,(target[:,:,10] == 1).float(),0.))]
    economic = [torch.where(known,x,0.) for x in economic]

    hand = ent[:, :, 0] == 1
    visible = hand & (ent[:, :, 5] == 0)
    active = visible & (ent[:, :, 6] == 0)
    center = ent[:, :, 1].long()
    rank = (14*ent[:, :, 3]).round().long()
    seal = (4*ent[:, :, 11]).round().long()
    # Center IDs are native CenterId+1: Glass270, Steel271, Gold273.
    attributes = torch.stack((center == 273, seal == 2, seal == 4, center == 271,
                              center == 270, seal == 1, rank == 13, rank == 12, rank == 14),-1)
    resources = (attributes & active[:,:,None]).float()
    refs = c[:, :, 2:7].long()
    valid_refs = (refs >= 0) & (refs < count)
    chosen = resources.flatten(0,1)[offset[:,:,None] + refs.clamp(0,count-1)]
    selected = (chosen*valid_refs[:,:,:,None]).sum(2)
    retained = (resources.sum(1)[:,None,:]-selected).clamp_min(0)
    selection = (kind == 0) | (kind == 1)
    complete = (visible.sum(1) == hand.sum(1))[:,None] & (hand.sum(1) > 0)[:,None] & selection
    resource_values = [complete.float(), selected[:,:,0]/8, retained[:,:,0]/8,
                       selected[:,:,1]/8, retained[:,:,1]/8, selected[:,:,2]/8,
                       retained[:,:,3]/8, selected[:,:,4]/8, retained[:,:,5]/8,
                       retained[:,:,6]/8, retained[:,:,7]/8, selected[:,:,8]/8]
    resource_values = [torch.where(complete,x,0.) for x in resource_values]

    preview = (kind == 0) & (c[:,:,7] > 0)
    ratio = c[:,:,10].clamp(0,4)
    linear_budget = ratio * meta[:,6:7].clamp_min(0)
    preview_values = [preview.float(), c[:,:,19], c[:,:,12], c[:,:,13], ratio,
                      linear_budget.clamp(max=8), (linear_budget-1).clamp(-4,4),
                      (c[:,:,9]-c[:,:,8]).clamp(-16,16)/4]
    preview_values = [torch.where(preview,x,0.) for x in preview_values]
    result = torch.stack(economic+resource_values+preview_values,-1)
    return torch.where(obs['mask'][...,None],result,0.)
