"""The paired split of a joker ban: games that never met a banned joker against games that did."""
from balatro_ai.experiments.ban_split import met, held, split

BAN = {'j_hologram', 'j_supernova'}


def row(key, won, offers=(), events=(), cleared=10, steps=100):
    return {'index_key': key, 'won': won, 'furthest_cleared': cleared, 'steps': steps,
            'offers': [list(o) for o in offers], 'joker_events': [list(e) for e in events]}


def test_an_offer_or_a_gain_is_a_meeting_and_only_a_gain_is_holding():
    offered = row('a', False, offers=[(2, 3, 'shop', 'j_hologram', 0)])
    gained = row('b', False, events=[(3, 5, 'pack', 'gained', 'j_supernova', True)])
    other = row('c', False, offers=[(2, 3, 'shop', 'j_joker', 0)], events=[(2, 3, 'shop', 'gained', 'j_joker', True)])
    assert met(offered, BAN) and not held(offered, BAN)
    assert met(gained, BAN) and held(gained, BAN)
    assert not met(other, BAN) and not held(other, BAN)


def test_split_counts_identical_games_and_the_paired_change_per_group():
    plain = {'a': row('a', True, events=[(2, 3, 'shop', 'gained', 'j_hologram', True)]),
             'b': row('b', False, offers=[(2, 3, 'shop', 'j_supernova', 0)]),
             'c': row('c', True)}
    banned = {'a': row('a', False, cleared=12),
              'b': row('b', False),
              'c': row('c', True)}
    groups = {g['group']: g for g in split(plain, banned, BAN)}
    assert groups['no contact with either']['games'] == 1
    assert groups['no contact with either']['identical'] == 1
    assert groups['met one or both']['games'] == 2
    assert groups['met one or both']['identical'] == 1
    assert groups['held at some time']['win_plain'] == 100.0
    assert groups['held at some time']['win_banned'] == 0.0
    assert groups['held at some time']['share_of_change'] == 100.0


def test_split_refuses_runs_of_different_games():
    plain = {'a': row('a', True)}
    banned = {'b': row('b', True)}
    try:
        split(plain, banned, BAN)
    except ValueError:
        return
    raise AssertionError('runs over different games were accepted')
