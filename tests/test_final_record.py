"""The recorded validation run of the final model (balatro_ai/experiments/final_record.py): what a
game's record holds, that recording does not change the games, and the tables made from the records."""
import collections
import json

import numpy as np
import pytest

from balatro_ai.experiments import final_record


def game(deck, index, won, blinds, plays=None, **extra):
    return dict(deck=deck, index=index, index_key=f'{deck}/{index}', won=won, reason='win' if won else 'loss',
                furthest_cleared=24 if won else 3 * (blinds[-1]['ante'] - 1), ante=blinds[-1]['ante'], decisions=50,
                blinds=blinds, plays=plays or {}, final_jokers=blinds[-1]['jokers'], hand_column_differs=0, **extra)


def entry(ante, slot, jokers, blind='bl_small'):
    return dict(ante=ante, slot=slot, blind=blind, need=300, jokers=list(jokers), money=4, hands=4, discards=3,
                win_logit=0., value=0.)


def test_joker_table_compares_games_with_and_without_a_joker_at_the_start_of_an_ante():
    rows = [
        game('b_red', 60000, True, [entry(1, 'Small', []), entry(2, 'Small', ['j_a']), entry(2, 'Big', ['j_a', 'j_b'])]),
        game('b_red', 60001, True, [entry(1, 'Small', []), entry(2, 'Big', ['j_a'])]),          # skipped the small blind
        game('b_red', 60002, False, [entry(1, 'Small', []), entry(2, 'Small', ['j_b'])]),
        game('b_red', 60003, False, [entry(1, 'Small', []), entry(2, 'Small', [])]),
        game('b_red', 60004, False, [entry(1, 'Small', ['j_a'])]),                               # never reached ante 2
    ]
    table = final_record.joker_table(rows, antes=(2, 3))
    two = table['2']
    assert two['games'] == 4 and two['wins'] == 2
    a = two['jokers']['j_a']
    assert (a['with_games'], a['with_wins'], a['without_games'], a['without_wins']) == (2, 2, 2, 0)
    assert a['difference'] == pytest.approx(1.0)
    b = two['jokers']['j_b']                  # held at the FIRST blind entered in the ante, not later in it
    assert (b['with_games'], b['with_wins'], b['without_games'], b['without_wins']) == (1, 0, 3, 2)
    assert table['3'] == dict(games=0, wins=0, jokers={})
    assert final_record.joker_table(rows, antes=(1,))['1']['jokers']['j_a']['with_games'] == 1


def test_hand_routes_group_games_by_their_most_played_hand():
    rows = [
        game('b_red', 60000, True, [entry(1, 'Small', [])], plays={'Pair': 8, 'Flush': 2}),
        game('b_red', 60001, False, [entry(1, 'Small', [])], plays={'Pair': 2, 'Flush': 6}),
        game('b_red', 60002, False, [entry(1, 'Small', [])], plays={'Pair': 5, 'High Card': 5}),   # exactly half
        game('b_red', 60003, False, [entry(1, 'Small', [])], plays={}),
    ]
    routes = final_record.hand_routes(rows)
    assert routes['by_main_hand']['Pair'] == dict(games=2, wins=1)
    assert routes['by_main_hand']['Flush'] == dict(games=1, wins=0)
    assert routes['pair_share']['at_least_half'] == dict(games=2, wins=1)
    assert routes['pair_share']['below_half'] == dict(games=1, wins=0)
    assert routes['games_without_plays'] == 1
    assert routes['plays_share']['Pair'] == pytest.approx(15 / 28)


def test_death_table_counts_where_lost_games_end():
    rows = [
        game('b_red', 60000, True, [entry(8, 'Boss', [], blind='bl_final_bell')]),
        game('b_red', 60001, False, [entry(1, 'Small', []), entry(1, 'Boss', [], blind='bl_hook')]),
        game('b_blue', 60001, False, [entry(1, 'Boss', [], blind='bl_hook')]),
        game('b_blue', 60002, False, [entry(3, 'Big', [], blind='bl_big')]),
    ]
    deaths = final_record.death_table(rows)
    assert deaths['lost'] == 3
    assert deaths['by_ante_slot'] == {'1/Boss': 2, '3/Big': 1}
    assert deaths['by_blind'] == {'bl_hook': 2, 'bl_big': 1}
    assert deaths['by_deck_ante'] == {'b_red': {'1': 1}, 'b_blue': {'1': 1, '3': 1}}


def test_only_validation_games_can_be_recorded(tmp_path):
    base = ['--weights', 'unused.npz', '--out', str(tmp_path / 'out'), '--min-free-gb', '0']
    for extra in (['--index-start', '70000'], ['--index-start', '69999', '--games-per-deck', '2'],
                  ['--index-start', '59999'], ['--index-start', '60000', '--split', 'test'],
                  ['--index-start', '70000', '--unseal-test-split']):
        with pytest.raises(SystemExit):
            final_record.main(base + extra)
    assert not (tmp_path / 'out').exists()


# ---- with the engine and a small random network ----

CONFIG = dict(candidates=64, preview_budget=16, max_steps=1500, progress_reward_scale=0.5, free_moves=False,
              exhaustive_preview=True, lookahead_samples=2, auto_order=True, order_choices=True,
              no_sales_between_rounds=True, money_columns=True, special_witnesses=True)


@pytest.fixture(scope='module')
def small_policy():
    pytest.importorskip('balatro_native')
    torch = pytest.importorskip('torch')
    from balatro_ai.env import NativeEnv
    from balatro_ai.model import ActorCritic
    from balatro_ai.planning.numpy_policy import NumpyPolicy, export_state
    from balatro_ai.planning.worlds import env_kwargs

    spec = NativeEnv(num_envs=1, seed=3, **env_kwargs(CONFIG, 1, decks=['b_red'])).spec()
    torch.manual_seed(11)
    model = ActorCritic(spec, width=32, layers=2, heads=4).eval()
    with torch.no_grad():
        for _, p in model.named_parameters():
            if p.abs().sum() == 0:
                p.normal_(0., 0.2)
    return NumpyPolicy(*export_state(model, CONFIG))


def test_offer_table_splits_games_by_whether_a_joker_was_offered_and_taken_before_an_ante():
    def run(index, won, offers, events):
        blinds = [dict(entry(a, 'Small', []), round=n) for a, n in ((1, 1), (2, 4), (3, 7))]
        return game('b_red', index, won, blinds, offers=offers, joker_events=events)

    rows = [
        run(1, True, [[1, 1, 'shop', 'j_a', 5]], [[1, 1, 'shop', 'gained', 'j_a', True]]),           # taken
        run(2, False, [[2, 4, 'pack', 'j_a', 0]], []),                                               # offered, passed
        run(3, False, [[1, 1, 'shop', 'j_b', 4]], []),                                               # j_a never offered
        run(4, True, [[3, 7, 'shop', 'j_a', 5]], [[3, 7, 'shop', 'gained', 'j_a', True]]),           # only from ante 3 on
        run(5, True, [], [[2, 5, 'blind_select', 'gained', 'j_a', False]]),                          # held without an offer
        game('b_red', 6, False, [dict(entry(1, 'Small', []), round=1)], offers=[[1, 1, 'shop', 'j_a', 5]], joker_events=[]),
    ]
    table = final_record.offer_table(rows, antes=(3,))['3']
    assert table['games'] == 5 and table['wins'] == 3    # game 6 never entered ante 3
    a = table['jokers']['j_a']
    assert a['taken'] == dict(games=2, wins=2)           # games 1 and 5
    assert a['offered_not_taken'] == dict(games=1, wins=0)
    assert a['never_offered'] == dict(games=2, wins=1)   # games 3 and 4: nothing of it before ante 3
    assert table['jokers']['j_b']['offered_not_taken'] == dict(games=1, wins=0)
    assert table['jokers']['j_b']['never_offered'] == dict(games=4, wins=3)


def test_recording_keeps_the_games_and_holds_what_the_tables_need(small_policy):
    from balatro_ai.experiments.planner_eval import identities, play

    games = identities(3, 69000, ['b_red', 'b_plasma'])
    plain, _ = play(small_policy, small_policy.config, games, threads=2)
    rows, decisions, _ = final_record.record(small_policy, small_policy.config, games, threads=2)
    assert len(rows) == len(games) == 6
    for a, b in zip(plain, rows):                      # reading the public view does not change a game
        assert all(a[k] == b[k] for k in ('index_key', 'seed', 'won', 'furthest_cleared', 'ante', 'reason', 'steps', 'decisions'))
    hands = set(final_record.HAND_NAMES)
    for r in rows:
        assert r['split'] == 'validation' and r['hand_column_differs'] >= 0
        assert r['blinds'] and r['blinds'][0]['ante'] == 1
        for b in r['blinds']:
            assert set(b) >= {'ante', 'slot', 'round', 'blind', 'need', 'jokers', 'editions', 'money', 'hands', 'discards',
                              'levels', 'vouchers', 'skips', 'hidden', 'win_logit', 'value'}
            assert b['slot'] in ('Small', 'Big', 'Boss') and all(isinstance(j, str) for j in b['jokers'])
        rounds = [b['round'] for b in r['blinds']]      # one entry per blind, in the order they were entered
        assert rounds == sorted(set(rounds))
        assert set(r['plays']) <= hands and isinstance(r['final_jokers'], list)
        for ante, number, where, key, cost in r['offers']:            # jokers shown in shop slots and opened packs
            assert 1 <= ante <= 9 and where in ('shop', 'pack') and key.startswith('j_') and cost >= 0
        held = collections.Counter()                                  # gained minus lost is what the game ends with
        for ante, number, phase, what, key, from_offer in r['joker_events']:
            assert what in ('gained', 'lost') and isinstance(from_offer, bool)
            held[key] += 1 if what == 'gained' else -1
        assert +held == collections.Counter(r['final_jokers'])
        offered = {o[3] for o in r['offers']}
        assert all(e[4] in offered for e in r['joker_events'] if e[5])
    game_of = decisions['game']
    assert set(decisions) == {'game', 'ante', 'phase', 'kind', 'win_logit', 'value'}
    assert len({len(v) for v in decisions.values()}) == 1
    assert [int((game_of == i).sum()) for i in range(6)] == [r['decisions'] for r in rows]
    assert np.isfinite(decisions['win_logit']).all() and decisions['ante'].min() >= 1
    for i, r in enumerate(rows):                       # the engine's count, read at the last decision: without that play
        kinds = decisions['kind'][game_of == i]
        assert sum(r['plays'].values()) == int((kinds == 0).sum()) - int(kinds[-1] == 0)


@pytest.fixture
def engine_options(monkeypatch):
    """The options every environment is made with; the ban is taken out again, so a module without it plays."""
    import balatro_ai.env as env_module

    seen, real = [], env_module.NativeEnv

    def make(*args, **kwargs):
        seen.append(dict(kwargs))
        kwargs.pop('banned_jokers', None)
        return real(*args, **kwargs)

    monkeypatch.setattr(env_module, 'NativeEnv', make)
    return seen


def test_a_ban_reaches_the_engine_and_is_written_in_every_row(small_policy, engine_options):
    from balatro_ai.experiments.planner_eval import identities

    games = identities(2, 69000, ['b_red'])
    rows, _, _ = final_record.record(small_policy, small_policy.config, games, threads=2, banned=['j_supernova', 'j_hologram'])
    assert engine_options[-1]['banned_jokers'] == ['j_hologram', 'j_supernova']
    assert all(r['banned'] == ['j_hologram', 'j_supernova'] for r in rows)
    rows, _, _ = final_record.record(small_policy, small_policy.config, games, threads=2)
    assert 'banned_jokers' not in engine_options[-1]     # no ban: no option, any module plays it
    assert all(r['banned'] == [] for r in rows)


def test_a_ban_names_jokers_and_a_folder_holds_one_ban(small_policy, engine_options, tmp_path, monkeypatch):
    from balatro_ai.planning import numpy_policy

    monkeypatch.setattr(numpy_policy.NumpyPolicy, 'load', classmethod(lambda cls, path, chunk=96: small_policy))
    base = ['--weights', 'unused.npz', '--decks', 'b_red', '--index-start', '69000', '--games-per-deck', '2',
            '--chunk', '2', '--threads', '2', '--min-free-gb', '0']
    with pytest.raises(SystemExit):
        final_record.main(base + ['--out', str(tmp_path / 'x' / 'b_red'), '--ban', 'c_fool'])
    banned = tmp_path / 'banned'
    assert final_record.main(base + ['--out', str(banned / 'b_red'), '--ban', 'j_hologram']) == 0
    with pytest.raises(SystemExit):                      # the same folder with another ban, or with none
        final_record.main(base + ['--out', str(banned / 'b_red'), '--ban', 'j_supernova'])
    with pytest.raises(SystemExit):
        final_record.main(base + ['--out', str(banned / 'b_red')])
    assert final_record.main(base + ['--out', str(banned / 'b_red'), '--ban', 'j_hologram']) == 0
    report = final_record.report(banned, expect=2)
    assert report['banned'] == ['j_hologram'] and report['banned_seen'] == 0
    assert final_record.main(base + ['--out', str(banned / 'b_blue'), '--decks', 'b_blue']) == 0     # a deck without the ban
    with pytest.raises(SystemExit):
        final_record.report(banned)


def test_the_report_counts_banned_jokers_that_were_seen_all_the_same():
    blinds = [dict(entry(1, 'Small', []), round=1)]
    rows = [game('b_red', 1, False, blinds, banned=['j_a'], offers=[[1, 1, 'shop', 'j_a', 5], [1, 1, 'shop', 'j_b', 5]],
                 joker_events=[[1, 1, 'shop', 'gained', 'j_a', True]])]
    assert final_record.banned_seen(rows) == 2


FINAL = 'runs/search/weights/u3496.npz'


@pytest.mark.skipif(not __import__('os').path.exists(FINAL), reason='the final model is not on this machine')
def test_the_final_model_s_shops_are_logged():
    """A random network never reaches a shop; the final model does. Jokers it buys carry the offered card's id."""
    from balatro_ai.experiments.planner_eval import identities
    from balatro_ai.planning.numpy_policy import NumpyPolicy

    policy = NumpyPolicy.load(FINAL, chunk=64)
    rows, _, _ = final_record.record(policy, policy.config, identities(4, 60000, ['b_red']), threads=2)
    offers = [o for r in rows for o in r['offers']]
    gained = [e for r in rows for e in r['joker_events'] if e[3] == 'gained']
    assert len(offers) >= 8 and {o[2] for o in offers} <= {'shop', 'pack'}
    assert gained and sum(e[5] for e in gained) >= len(gained) // 2
    for r in rows:
        assert len(r['joker_events']) <= 60                # ids are stable: no joker is gained again at every decision
        for b in r['blinds']:                              # what is held at a blind was gained before it
            before = collections.Counter()
            for e in r['joker_events']:
                if e[1] < b['round']:
                    before[e[4]] += 1 if e[3] == 'gained' else -1
            if not b['hidden']:
                assert not collections.Counter(b['jokers']) - +before or b['round'] == 0


def test_chunks_are_written_once_and_the_report_reads_them(small_policy, tmp_path, monkeypatch):
    from balatro_ai.planning import numpy_policy

    monkeypatch.setattr(numpy_policy.NumpyPolicy, 'load', classmethod(lambda cls, path, chunk=96: small_policy))
    out = tmp_path / 'run'
    for deck in ('b_red', 'b_plasma'):
        args = ['--weights', 'unused.npz', '--out', str(out / deck), '--decks', deck, '--index-start', '69000',
                '--games-per-deck', '4', '--chunk', '2', '--threads', '2', '--min-free-gb', '0']
        assert final_record.main(args) == 0
    assert sorted(p.name for p in (out / 'b_red').iterdir()) == [
        'decisions.69000-2.npz', 'decisions.69002-2.npz', 'games.69000-2.jsonl', 'games.69002-2.jsonl']
    first = (out / 'b_red' / 'games.69000-2.jsonl').read_text(encoding='utf-8')

    def never(*a, **k):
        raise AssertionError('a finished chunk was played again')

    monkeypatch.setattr(final_record, 'record', never)
    assert final_record.main(args) == 0                 # everything is there: nothing is played

    rows = [json.loads(line) for p in sorted(out.glob('*/games.*.jsonl')) for line in p.read_text(encoding='utf-8').splitlines()]
    stored = tmp_path / 'stored.jsonl'                   # a stored scoring that agrees, but for one game
    wrong = dict(rows[0], won=not rows[0]['won'])
    stored.write_text(''.join(json.dumps({k: r[k] for k in ('index_key', 'won', 'furthest_cleared')}) + '\n'
                              for r in [wrong] + rows[1:]), encoding='utf-8')
    save = tmp_path / 'summary.json'
    assert final_record.main(['--report', str(out), '--compare-rows', str(stored), '--expect', '8', '--save', str(save)]) == 0
    report = json.loads(save.read_text(encoding='utf-8'))
    assert report['games'] == 8 and report['decks'] == ['b_plasma', 'b_red']
    assert report['differs_from_stored'] == dict(games=8, different=1, keys=[rows[0]['index_key']])
    assert report['hand_column_differs'] >= 0 and report['plays'] == sum(sum(r['plays'].values()) for r in rows)
    assert set(report) >= {'wins', 'jokers', 'offers', 'hands', 'deaths', 'calibration', 'final_jokers_in_wins'}
    assert report['banned'] == []
    assert report['calibration']['games'] == 8 and report['calibration']['overall']['decisions'] == sum(r['decisions'] for r in rows)
    assert (out / 'b_red' / 'games.69000-2.jsonl').read_text(encoding='utf-8') == first
    with pytest.raises(SystemExit):                      # an incomplete run is not reported as complete
        final_record.main(['--report', str(out), '--expect', '9000'])
