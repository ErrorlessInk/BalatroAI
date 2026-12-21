"""The real-game replay exporter (balatro_ai/experiments/real_replay.py).

The fixtures are two engine tapes of the general model at gold stake (2026-12-03, native-v8p4): K8V4MXRL takes Onyx
Agate from a pack and buys jokers with the automatic joker order behind them, B5Y6UGFE re-orders its jokers around a
play. The in-game Replay Viewer applies a move's calls in one frame, so a joker re-order written behind a buy, a pick,
a sale or a play reached the game before the card had moved or the hand had scored ("rearrange: a permutation of 5
for 4 cards", the author's log of 2026-12-02).

real_replay_tapes_s08.json holds two tapes played with Steamodded's rolls for Sigil, Grim, Familiar and Incantation
(native-v8p6, set_smods_s08): only our jackdaw build (runtime/jackdaw-s08) with the same mode replays them.
"""
import json
from pathlib import Path

import pytest

pytest.importorskip('jackdaw')

from balatro_ai.experiments import real_replay as rr  # noqa: E402

TAPES = {t['seed']: t for t in json.loads((Path(__file__).parent/'data'/'real_replay_tapes.json').read_text())}


@pytest.fixture(scope='module', params=sorted(TAPES))
def run(request):
    t = TAPES[request.param]
    moves, end, decisions = rr.to_moves(t['seed'], t['deck'], t['stake'], t['tape'], None)
    return t, moves, end, decisions


def joker_order(call):
    return call[0] == 'rearrange' and 'jokers' in call[1]


def test_the_tape_still_ends_as_recorded(run):
    t, moves, end, _ = run
    assert rr.upstream_won(end) == t['won'] and int(end['ante_num']) == t['ante']


def test_nothing_follows_a_moves_own_call(run):
    """Joker re-orders come first in a move; the move's own call (play, buy, pick ...) is its last."""
    _, moves, _, _ = run
    for mv in moves:
        calls = mv['rpc']
        assert all(joker_order(c) for c in calls[:-1]), (mv['i'], mv['words'], calls)


def test_one_move_per_decision(run):
    t, moves, _, decisions = run
    assert decisions == sum(1 for a in t['tape'] if not rr.is_drag(a))
    assert len(moves) == decisions + sum(1 for mv in moves if all(joker_order(c) for c in mv['rpc']))


def test_the_order_after_a_pick_opens_the_next_move():
    t = TAPES['K8V4MXRL']
    moves, _, _ = rr.to_moves(t['seed'], t['deck'], t['stake'], t['tape'], None)
    k = next(i for i, mv in enumerate(moves) if mv['words'] == 'takes Onyx Agate from the pack')
    assert [c[0] for c in moves[k]['rpc']] == ['pack']
    nxt = moves[k + 1]['rpc']
    assert joker_order(nxt[0]) and len(nxt[0][1]['jokers']) == 2 and not joker_order(nxt[-1])


def test_the_moves_play_on_the_bot_port_to_the_recorded_end(run):
    t, moves, _, _ = run
    end, risks = rr.check_moves(t['seed'], t['deck'], t['stake'], moves)
    assert rr.upstream_won(end) == t['won'] and int(end['ante_num']) == t['ante']
    assert all({'move', 'id', 'what'} <= set(r) for r in risks)


def test_check_moves_refuses_a_call_behind_a_moves_own_call():
    t = TAPES['K8V4MXRL']
    moves, _, _ = rr.to_moves(t['seed'], t['deck'], t['stake'], t['tape'], None)
    k = next(i for i, mv in enumerate(moves) if mv['words'] == 'takes Onyx Agate from the pack')
    bad = [dict(mv) for mv in moves]
    bad[k]['rpc'] = moves[k]['rpc'] + moves[k + 1]['rpc'][:1]   # the old layout: the order behind the pick
    bad[k + 1]['rpc'] = moves[k + 1]['rpc'][1:]
    with pytest.raises(ValueError, match='move 9'):
        rr.check_moves(t['seed'], t['deck'], t['stake'], bad)


def test_the_header_asks_for_every_card_unlocked(tmp_path, run):
    t, moves, _, decisions = run
    report = {'won': t['won'], 'ante': t['ante'], 'furthest_cleared': t['furthest_cleared']}
    d = rr.write_replay(tmp_path, t['seed'], t['deck'], t['stake'], 'ck.pt', report, moves, [])
    r = json.loads((d/'replay.json').read_text(encoding='utf-8'))
    assert r['schema'] == 'balatro-replay/2'
    assert r['header']['profile'] == {'unlock_mode': 'full'}
    assert r['header']['result']['moves'] == len(moves) and r['moves'] == moves


def view(state, jokers=(), hand=0, limit=8, deck=40, blind=None, chips=0):
    v = {'state': state, 'jokers': {'cards': list(jokers)}, 'hand': {'cards': [{}]*hand, 'limit': limit},
         'cards': {'cards': [{}]*deck}, 'round': {'chips': chips}}
    if blind is not None:
        v['blinds'] = {'small': {'status': 'CURRENT', 'score': blind}}
    return v


def perishable(left, debuff=False, key='j_egg'):
    return {'key': key, 'modifier': {'perishable': left}, 'state': {'debuff': debuff}}


def test_s09_only_where_the_perishable_tally_or_its_order_matters():
    end = view('ROUND_EVAL', chips=900)
    at = view('SELECTING_HAND', blind=600)
    assert not rr.s09_risk({**at, 'jokers': {'cards': [perishable(3)]}}, end)
    assert rr.s09_risk({**at, 'jokers': {'cards': [perishable(3, debuff=True, key='j_joker')]}}, end)
    assert rr.s09_risk({**at, 'jokers': {'cards': [perishable(1)]}}, end)          # Egg's last +$3 is lost live
    assert not rr.s09_risk({**at, 'jokers': {'cards': [perishable(1, key='j_8_ball')]}}, end)
    assert not rr.s09_risk({**at, 'jokers': {'cards': [perishable(1, key='j_mr_bones')]}}, end)
    assert rr.s09_risk({**at, 'jokers': {'cards': [perishable(1, key='j_mr_bones')]}}, view('ROUND_EVAL', chips=200))
    assert not rr.s09_risk({**at, 'jokers': {'cards': [perishable(0, debuff=True)]}}, end)
    assert not rr.s09_risk({**at, 'jokers': {'cards': [perishable(1)]}}, view('SELECTING_HAND'))


def manacle(v):
    v['blinds'] = {'boss': {'status': 'CURRENT', 'name': 'The Manacle', 'score': 2000}}
    return v


def test_s04_only_where_steamodded_draws_otherwise():
    assert not rr.s04_risk(view('SELECTING_HAND', hand=8, limit=8), view('SELECTING_HAND', hand=9, limit=9))
    assert rr.s04_risk(view('SELECTING_HAND', hand=6, limit=8), view('SELECTING_HAND', hand=7, limit=9))
    assert not rr.s04_risk(view('SELECTING_HAND', hand=6, limit=8), view('SELECTING_HAND', hand=6, limit=7))
    assert rr.s04_risk(manacle(view('SELECTING_HAND', hand=7, limit=7)), view('SELECTING_HAND', hand=8, limit=8))
    assert rr.s04_risk(view('BLIND_SELECT', limit=8), view('SELECTING_HAND', hand=7, limit=7))
    assert not rr.s04_risk(view('BLIND_SELECT', limit=8), manacle(view('SELECTING_HAND', hand=7, limit=7)))
    assert rr.s04_risk(view('BLIND_SELECT', limit=8), manacle(view('SELECTING_HAND', hand=6, limit=6)))
    assert not rr.s04_risk(view('BLIND_SELECT', limit=8), view('SELECTING_HAND', hand=8, limit=8))
    assert not rr.s04_risk(view('BLIND_SELECT', limit=8), view('SELECTING_HAND', hand=9, limit=9))  # Riff-raff's Juggler
    assert not rr.s04_risk(view('BLIND_SELECT', limit=8), manacle(view('SELECTING_HAND', hand=8, limit=8)))


def test_s10_only_within_a_chip_of_the_blind():
    assert rr.s10_risk(view('SELECTING_HAND', blind=300), view('ROUND_EVAL', chips=300.5))
    assert not rr.s10_risk(view('SELECTING_HAND', blind=300), view('ROUND_EVAL', chips=420))


# --- S08: Sigil, Grim, Familiar and Incantation rolled as Steamodded does (both engines, or neither) ---

def test_s08_rolls_need_both_engines():
    assert rr.choose_smods(True, True)
    assert not rr.choose_smods(True, False)      # native-v8p6 with the upstream jackdaw wheel
    assert not rr.choose_smods(False, True)      # an older native module with our jackdaw build
    assert not rr.choose_smods(True, True, vanilla=True)


def test_a_tape_replays_only_under_its_own_rolls():
    rr.require_mode({'won': False}, False)
    rr.require_mode({'smods_s08': True}, True)
    with pytest.raises(ValueError, match='smods_s08=True'):
        rr.require_mode({'smods_s08': True}, False)
    with pytest.raises(ValueError, match='smods_s08=False'):
        rr.require_mode({}, True)


class _Always:
    def active(self, ctx):
        return True

    def veto(self, ctx):
        return None


def test_s08_is_no_risk_when_both_engines_roll_it_steamoddeds_way():
    from types import SimpleNamespace
    ctx = SimpleNamespace(method='use', pre_view={}, post_view={})
    entries = {i: _Always() for i in rr.CATALOG_TRIGGERS + rr.CATALOG_VETOES}
    assert 'S08' in rr.risks_at(ctx, entries)
    assert 'S08' not in rr.risks_at(ctx, entries, smods=True)
    assert set(rr.risks_at(ctx, entries)) - {'S08'} == set(rr.risks_at(ctx, entries, smods=True))


def test_the_header_names_the_rolls(tmp_path):
    t = TAPES['K8V4MXRL']
    report = {'won': t['won'], 'ante': t['ante'], 'furthest_cleared': t['furthest_cleared']}
    plain = json.loads((rr.write_replay(tmp_path/'a', t['seed'], t['deck'], t['stake'], 'ck.pt', report, [], [])
                        /'replay.json').read_text(encoding='utf-8'))['header']
    s08 = json.loads((rr.write_replay(tmp_path/'b', t['seed'], t['deck'], t['stake'], 'ck.pt', report, [], [], True)
                      /'replay.json').read_text(encoding='utf-8'))['header']
    assert 'rules' not in plain
    assert s08['rules'] == {'S08': 'steamodded'}


def test_vanilla_rolls_still_flag_s08_where_a_suit_spectral_is_used():
    """B5Y6UGFE (native-v8p4, vanilla rolls) uses one of the four cards: S08 is listed from that move."""
    t = TAPES['B5Y6UGFE']
    moves, _, _ = rr.to_moves(t['seed'], t['deck'], t['stake'], t['tape'], None)
    _, risks = rr.check_moves(t['seed'], t['deck'], t['stake'], moves)
    assert any(r['id'] == 'S08' for r in risks)


S08_TAPES_FILE = Path(__file__).parent/'data'/'real_replay_tapes_s08.json'
S08_TAPES = json.loads(S08_TAPES_FILE.read_text())


def test_vanilla_rolls_cannot_replay_an_s08_tape():
    """The S08 fixtures (native-v8p6, mode on, 2026-12-03): B5Y6UGFE takes Familiar, V352XS86 takes Grim. Rolled the
    vanilla way those cards come out in another suit and the tape soon asks for a move that is not there."""
    for t in S08_TAPES:
        with pytest.raises(ValueError):
            rr.to_moves(t['seed'], t['deck'], t['stake'], t['tape'], None)


def _s08_ready():
    try:
        return rr.smods_support() == (True, True)
    except ImportError:
        return False


@pytest.mark.skipif(not _s08_ready(), reason='needs native-v8p6 and our jackdaw build (runtime/jackdaw-s08)')
def test_an_s08_tape_replays_on_both_engines_without_the_s08_risk():
    """Tapes played by native-v8p6 with the mode on: our jackdaw build with the mode replays them to the native
    ending, the bot port walks the moves to it too, and S08 is not listed."""
    for t in S08_TAPES:
        assert t['smods_s08'] is True
        moves, end, _ = rr.to_moves(t['seed'], t['deck'], t['stake'], t['tape'], None, smods=True)
        assert rr.upstream_won(end) == t['won'] and int(end['ante_num']) == t['ante'], t['seed']
        walked, risks = rr.check_moves(t['seed'], t['deck'], t['stake'], moves, smods=True)
        assert rr.upstream_won(walked) == t['won'] and int(walked['ante_num']) == t['ante'], t['seed']
        assert not any(r['id'] == 'S08' for r in risks), (t['seed'], risks)
        assert any(mv['kind'] in ('use', 'pick') and any(k in mv['words'] for k in ('Sigil', 'Grim', 'Familiar',
                                                                                     'Incantation'))
                   for mv in moves), f"{t['seed']}: no suit Spectral used, the tape shows nothing"
