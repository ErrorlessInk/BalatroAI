from balatro_ai.experiments import special_use_audit as sua


def card(rank, suit='Spades', debuff=False, face_down=False):
    return dict(rank=rank, suit=suit, debuff=debuff, face_down=face_down)


def view(hand, **round_):
    current = dict(hands_played=0, discards_used=0, discards_left=3, hands_left=4)
    current.update(round_)
    return dict(hand=hand, current_round=current)


def test_mail_in_rebate_counts_a_discard_with_the_shown_rank():
    v = view([card('5'), card('9'), card('King'), card('5', 'Hearts')], mail_card={'rank': '5'})
    r = sua.judge('j_mail', v, ['Discard', [1, 3]], [['Discard', [0]]])
    assert r['discard'] and r['does'] and r['offered']
    assert abs(r['chance'] - (1 - 1 / 6)) < 1e-9   # 2 of 4 cards match, 2 discarded: 1 - C(2,2)/C(4,2)
    r = sua.judge('j_mail', v, ['Discard', [1, 2]], [])
    assert r['discard'] and not r['does'] and not r['offered']
    r = sua.judge('j_mail', v, ['PlayHand', [0, 3]], [['Discard', [0]]])
    assert not r['discard'] and not r['does'] and r['chance'] is None


def test_nothing_to_judge_without_a_match_or_a_discard_left():
    assert sua.judge('j_mail', view([card('9')], mail_card={'rank': '5'}), ['Discard', [0]], []) is None
    assert sua.judge('j_hit_the_road', view([card('Jack')], discards_left=0), ['PlayHand', [0]], []) is None


def test_a_debuffed_or_face_down_card_is_no_match():
    v = view([card('Jack', debuff=True), card('Jack', face_down=True), card('3')])
    assert sua.judge('j_hit_the_road', v, ['Discard', [0, 1]], []) is None


def test_castle_matches_the_shown_suit():
    v = view([card('3', 'Hearts'), card('4', 'Clubs')], castle_card={'suit': 'Hearts'})
    assert sua.judge('j_castle', v, ['Discard', [0]], [])['does']
    assert not sua.judge('j_castle', v, ['Discard', [1]], [])['does']


def test_faceless_needs_three_face_cards_in_one_discard():
    v = view([card('Jack'), card('Queen'), card('King'), card('2')])
    r = sua.judge('j_faceless', v, ['Discard', [0, 1, 2]], [])
    assert r['does'] and abs(r['chance'] - 1 / 4) < 1e-9   # three of four cards, all three faces: 1 / C(4,3)
    assert not sua.judge('j_faceless', v, ['Discard', [0, 1, 3]], [])['does']
    assert sua.judge('j_faceless', view([card('Jack'), card('Queen'), card('2')]), ['Discard', [0, 1]], []) is None


def test_trading_card_asks_for_a_lone_first_discard():
    v = view([card('2'), card('3')])
    assert sua.judge('j_trading', v, ['Discard', [0]], [])['does']
    assert not sua.judge('j_trading', v, ['Discard', [0, 1]], [])['does']
    assert sua.judge('j_trading', view([card('2')], discards_used=1), ['Discard', [0]], []) is None


def test_sixth_sense_asks_for_a_lone_six_as_the_first_hand():
    v = view([card('6'), card('9')])
    r = sua.judge('j_sixth_sense', v, ['PlayHand', [0]], [['PlayHand', [0]]])
    assert r['does'] and r['offered'] and not r['discard']
    assert not sua.judge('j_sixth_sense', v, ['PlayHand', [0, 1]], [])['does']
    assert sua.judge('j_sixth_sense', view([card('6')], hands_played=1), ['PlayHand', [0]], []) is None


def test_dna_asks_for_a_lone_card_as_the_first_hand():
    v = view([card('6'), card('9')])
    assert sua.judge('j_dna', v, ['PlayHand', [1]], [])['does']
    assert not sua.judge('j_dna', v, ['Discard', [1]], [])['does']
    assert sua.judge('j_dna', view([card('6')], hands_played=2), ['PlayHand', [0]], []) is None


def test_tally_reads_rates_and_rounds():
    t = sua.Tally()
    t.add(dict(discard=True, does=True, offered=True, chance=0.5), ('lane0', 1))
    t.add(dict(discard=True, does=False, offered=True, chance=0.25), ('lane0', 1))
    t.add(dict(discard=False, does=False, offered=True, chance=None), ('lane1', 1))
    row = t.row()
    assert row['decisions'] == 3 and row['offered'] == 1.0 and abs(row['discarded'] - 2 / 3) < 1e-9
    assert row['does'] == 1 / 3 and row['does_of_discards'] == 0.5 and row['chance_of_discards'] == 0.375
    assert row['rounds'] == 2 and row['rounds_paid'] == 0.5
