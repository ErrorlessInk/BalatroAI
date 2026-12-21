"""The shop audit: what a policy was offered, what it could have bought, and what it bought."""
from balatro_ai.experiments.shop_audit import Visits, compact, joker_class, report_decks, summarise


def card(identity, key, cost, **stickers):
    return {'id': identity, 'key': key, 'cost': cost,
            'stickers': {'eternal': False, 'perishable': False, 'rental': False, 'perish_tally': None, **stickers}}


def view(round_, dollars, offers=(), held=(), slots=5, boosters=(), vouchers=(), ante=1):
    return {'game': {'round': round_, 'dollars': dollars, 'joker_slots': slots, 'ante': ante, 'bankrupt_at': 0},
            'jokers': [{'key': key, 'stickers': {}} for key in held],
            'shop': {'jokers': list(offers), 'boosters': list(boosters), 'vouchers': list(vouchers)}}


def one_visit():
    seen = Visits()
    seen.observe(view(3, 10, [card(1, 'j_joker', 2), card(2, 'j_cavendish', 9)], held=['j_blue_joker'], ante=2), ['BuyCard', 0])
    seen.observe(view(3, 8, [card(2, 'j_cavendish', 9)], held=['j_blue_joker', 'j_joker'], ante=2), ['Reroll'])
    seen.observe(view(3, 3, [card(3, 'c_mars', 3), card(4, 'j_egg', 4, rental=True)], held=['j_blue_joker', 'j_joker'], ante=2),
                 ['BuyAndUse', 0])
    seen.observe(view(3, 0, [card(4, 'j_egg', 4, rental=True)], held=['j_blue_joker', 'j_joker'], ante=2), ['NextRound'])
    return seen.finish()


def test_a_visit_records_what_was_on_offer_what_could_be_bought_and_what_was():
    (visit,) = one_visit()
    assert (visit['round'], visit['ante'], visit['money_in'], visit['money_out']) == (3, 2, 10, 0)
    assert (visit['rerolls'], visit['decisions'], visit['jokers_in'], visit['slots']) == (1, 4, 1, 5)
    items = visit['items']
    assert {k: (v['key'], v['kind']) for k, v in items.items()} == {
        '1': ('j_joker', 'joker'), '2': ('j_cavendish', 'joker'), '3': ('c_mars', 'consumable'), '4': ('j_egg', 'joker')}
    assert [items[k]['bought'] for k in '1234'] == [True, False, True, False]
    assert [items[k]['could_buy'] for k in '1234'] == [True, True, True, False]      # the egg always cost more than was held
    assert items['4']['stickers'] == ['rental'] and items['1']['stickers'] == []


def test_a_pack_opened_mid_visit_does_not_split_it_and_a_new_round_starts_a_new_visit():
    seen = Visits()
    seen.observe(view(3, 9, boosters=[card(7, 'p_buffoon_normal_1', 4)]), ['OpenBooster', 0])
    seen.observe(view(3, 5, vouchers=[card(8, 'v_seed_money', 10)]), ['NextRound'])     # back from the pack
    seen.observe(view(4, 12, vouchers=[card(8, 'v_seed_money', 10)]), ['RedeemVoucher', 0])
    first, second = seen.finish()                              # the second visit never reached "next round"
    assert (first['round'], first['decisions'], first['money_in'], first['money_out']) == (3, 2, 9, 5)
    assert first['items']['7'] == dict(key='p_buffoon_normal_1', kind='pack', cost=4, stickers=[], affordable=True,
                                       could_buy=True, bought=True)
    assert first['items']['8']['could_buy'] is False and second['items']['8']['bought'] is True
    assert second['round'] == 4


def test_a_joker_with_no_free_slot_is_affordable_but_could_not_be_bought():
    seen = Visits()
    seen.observe(view(5, 20, [card(1, 'j_cavendish', 4)], held=['j_joker', 'j_egg'], slots=2), ['NextRound'])
    (visit,) = seen.finish()
    assert visit['items']['1']['affordable'] is True and visit['items']['1']['could_buy'] is False


def test_jokers_are_classed_by_what_their_text_does():
    assert joker_class('j_cavendish') == 'xmult'
    assert joker_class('j_hologram') == 'xmult'               # a growing multiplier is still a multiplier
    assert joker_class('j_green_joker') == 'scaling'
    assert joker_class('j_golden') == 'economy'
    assert joker_class('j_blue_joker') == 'flat' and joker_class('j_joker') == 'flat'
    assert joker_class('j_not_a_joker') == 'other'


def test_summary_counts_offers_chances_and_purchases():
    visits = one_visit()
    seen = Visits()
    seen.observe(view(6, 30, [card(9, 'j_cavendish', 4, eternal=True), card(10, 'j_golden', 6)], held=['j_joker'], ante=2), ['NextRound'])
    visits += seen.finish()
    s = summarise(visits)
    assert s['by_key']['j_cavendish'] == dict(offered=2, could_buy=2, bought=0)
    assert s['by_key']['j_joker'] == dict(offered=1, could_buy=1, bought=1)
    assert s['by_class']['xmult'] == dict(offered=2, could_buy=2, bought=0)
    assert s['by_class']['economy'] == dict(offered=2, could_buy=1, bought=0)        # the egg and the golden joker
    assert s['by_class']['flat'] == dict(offered=1, could_buy=1, bought=1)
    assert s['by_sticker']['rental'] == dict(offered=1, could_buy=0, bought=0)
    assert s['by_sticker']['eternal'] == dict(offered=1, could_buy=1, bought=0)
    assert s['by_sticker']['plain'] == dict(offered=3, could_buy=3, bought=1)
    assert s['by_kind']['consumable'] == dict(offered=1, could_buy=1, bought=1)
    ante = s['by_ante'][2]
    assert ante['visits'] == 2 and ante['money_in'] == 20 and ante['money_out'] == 15 and ante['rerolls'] == 0.5
    assert ante['jokers_bought'] == 0.5
    assert ante['left_a_joker'] == 1.0          # both visits ended with a joker they could have bought still on offer
    assert ante['bought_nothing'] == 0.5


def test_a_groups_shopping_fits_on_one_line():
    row = compact(one_visit())
    assert (row['visits'], row['money_in'], row['money_out'], row['rerolls']) == (1, 10, 0, 1)
    # Two jokers could be bought and one was; the one consumable was; no pack or voucher was on offer.
    assert (row['buy_joker'], row['buy_consumable'], row['buy_pack'], row['buy_voucher']) == (.5, 1., None, None)
    # The plain Joker (flat mult) was bought, Cavendish (a multiplier) was left.
    assert (row['joker_flat'], row['joker_xmult'], row['joker_scaling']) == (1., 0., None)
    empty = compact([])
    assert empty['visits'] == 0 and empty['buy_joker'] is None and empty['money_in'] == 0


def test_decks_are_listed_from_the_one_that_gets_furthest():
    visits = one_visit()
    text = report_decks({'b_black': dict(compact(visits), games=1, mean_stage=8.7),
                         'b_blue': dict(compact(visits), games=1, mean_stage=13.5)})
    lines = text.splitlines()
    assert lines[1].split()[0] == 'blue' and lines[2].split()[0] == 'black'
    assert '50%' in lines[1] and '100%' in lines[1] and ' - ' in lines[1]



def test_vouchers_are_counted_by_name():
    seen = Visits()
    seen.observe(view(4, 12, vouchers=[card(20, 'v_directors_cut', 10)]), ['RedeemVoucher', 0])
    seen.observe(view(4, 2), ['NextRound'])
    seen.observe(view(5, 6, vouchers=[card(21, 'v_directors_cut', 10)]), ['NextRound'])
    s = summarise(seen.finish())
    assert s['by_voucher']['v_directors_cut'] == dict(offered=2, could_buy=1, bought=1)
    assert 'v_directors_cut' not in s['by_key']          # by_key stays the jokers' table
