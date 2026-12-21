"""The acceptance summary of the search plug-in on made-up games."""
import json

import pytest

from balatro_ai.experiments import planner_accept
from balatro_ai.experiments.planner_eval import differences, stored_rows


def row(deck, index, won, stage, ante=3, **more):
    return dict(deck=deck, index=index, index_key=f'{deck}/{index}', won=won, furthest_cleared=stage, ante=ante,
                reason='win' if won else 'loss', **more)


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')


def test_the_summary_pairs_the_arms_game_by_game(tmp_path, capsys):
    greedy = [row('b_red', 60000 + i, i < 2, 10 + i) for i in range(10)] + [row('b_blue', 60000 + i, False, 5) for i in range(10)]
    write(tmp_path / 'stored.jsonl', greedy)
    # The plug-in wins every red game and the first four blue ones; one more blind everywhere.
    for deck, wins in (('b_red', 10), ('b_blue', 4)):
        rows = [row(deck, 60000 + i, i < wins, (10 + i if deck == 'b_red' else 5) + 1, ante=8 if i < wins else 2,
                    searched_build=30, changed_build=10, searched_round=4, changed_round=1, decisions=180) for i in range(10)]
        write(tmp_path / 'full' / deck / 'search.60000-5.jsonl', rows[:5])
        write(tmp_path / 'full' / deck / 'search.60005-5.jsonl', rows[5:])
        for name in ('search.60000-5.time.json', 'search.60005-5.time.json'):
            (tmp_path / 'full' / deck / name).write_text(json.dumps(dict(seconds=50., world_moves=5000, network_rows=9000)))
        write(tmp_path / 'early' / deck / 'search.60000-5.jsonl', [row(deck, 60000 + i, i < 2, 7) for i in range(5)])
    save = tmp_path / 'summary.json'
    assert planner_accept.main(['--greedy-rows', str(tmp_path / 'stored.jsonl'), '--full', str(tmp_path / 'full'),
                                '--a-only', str(tmp_path / 'early'), '--expect', '20', '--save', str(save)]) == 0
    report = json.loads(save.read_text(encoding='utf-8'))
    main = report['full_vs_greedy']
    assert main['pairs'] == 20 and main['wins_gained'] == 12 and main['wins_lost'] == 0
    assert main['win_delta'] == pytest.approx(0.6) and main['stage_delta'] == pytest.approx(1.)
    assert main['win_ci'][0] > 0. and report['accepted'] is True
    assert report['by_deck'] == {'b_red': [10, 2, 10], 'b_blue': [10, 0, 4]}
    assert report['a_only_vs_greedy']['pairs'] == 10 and report['full_vs_a_only']['pairs'] == 10
    assert report['a_only_vs_greedy']['wins_gained'] == 2 and report['a_only_accepted'] is False   # two wins in ten: reaches zero
    assert report['verdict_level'] == 97.5 and report['win_ci_verdict'][0] > 0. and report['a_only_win_ci_verdict'][0] == 0.
    assert report['full_cost']['seconds_per_game'] == pytest.approx(10.)
    assert report['full_cost']['world_moves_per_game'] == pytest.approx(1000.)
    assert report['full_cost']['searched_round_per_game'] == pytest.approx(4.)
    assert report['deaths']['full']['won'] == pytest.approx(0.7) and report['deaths']['full']['2'] == pytest.approx(0.3)
    assert 'ACCEPTED' in capsys.readouterr().out
    # An incomplete arm is refused.
    with pytest.raises(SystemExit):
        planner_accept.main(['--greedy-rows', str(tmp_path / 'stored.jsonl'), '--full', str(tmp_path / 'full'), '--expect', '21'])


def test_no_difference_is_not_confirmed(tmp_path, capsys):
    greedy = [row('b_red', 60000 + i, i % 2 == 0, 9) for i in range(40)]
    write(tmp_path / 'stored.jsonl', greedy)
    write(tmp_path / 'full' / 'b_red' / 'search.60000-40.jsonl', [row('b_red', 60000 + i, i % 2 == 1, 9) for i in range(40)])
    assert planner_accept.main(['--greedy-rows', str(tmp_path / 'stored.jsonl'), '--full', str(tmp_path / 'full')]) == 0
    assert 'NOT CONFIRMED' in capsys.readouterr().out


def test_the_verdict_interval_is_wider_when_two_arms_are_judged():
    # Four wins gained in 100 games and none lost: a resample holds none of the four with chance
    # 0.96^100 = 1.7%, between the two levels' tails (2.5% and 1.25%).
    result = dict(pairs=100, wins_gained=4, wins_lost=0)
    assert planner_accept.win_interval(result, 95.)[0] > 0.
    assert planner_accept.win_interval(result, 97.5)[0] == 0.
    assert planner_accept.verdict('an arm', result, 95.)[0] is True and planner_accept.verdict('an arm', result, 97.5)[0] is False
    # The same interval as resampling the games one by one (the pairing module's own bootstrap).
    from balatro_ai.experiments.planner_eval import paired
    a = [row('b_red', i, i % 4 == 0, 9) for i in range(2000)]
    b = [row('b_red', i, i % 4 == 0 or i % 10 == 1, 9) if i % 16 else row('b_red', i, False, 9) for i in range(2000)]
    slow = paired(a, b)
    fast = planner_accept.win_interval(slow, 95.)
    assert abs(fast[0] - slow['win_ci'][0]) < 0.002 and abs(fast[1] - slow['win_ci'][1]) < 0.002


def test_the_greedy_arm_can_be_the_games_played_next_to_the_search_games(tmp_path, capsys):
    """The test split has no stored scoring: both arms are in the folder ``planner_eval`` wrote."""
    stored = tmp_path / 'stored.jsonl'
    write(stored, [])
    for deck in ('b_red', 'b_blue'):
        write(tmp_path / 'test' / deck / 'greedy.70000-10.jsonl',
              [dict(row(deck, 70000 + i, i < 2, 10), split='test') for i in range(10)])
        write(tmp_path / 'test' / deck / 'search.70000-10.jsonl',
              [dict(row(deck, 70000 + i, i < 7, 11, searched_build=8, changed_build=3, searched_round=7, changed_round=2,
                        decisions=190), split='test') for i in range(10)])
        (tmp_path / 'test' / deck / 'greedy.70000-10.time.json').write_text(json.dumps(dict(seconds=10., network_rows=1900)))
        (tmp_path / 'test' / deck / 'search.70000-10.time.json').write_text(json.dumps(dict(seconds=70., world_moves=22000,
                                                                                           network_rows=23000)))
    save = tmp_path / 'summary.json'
    folder = str(tmp_path / 'test')
    assert planner_accept.main(['--greedy-arm', folder, '--full', folder, '--expect', '20', '--verdict-level', '95',
                                '--save', str(save)]) == 0
    report = json.loads(save.read_text(encoding='utf-8'))
    main = report['full_vs_greedy']
    assert main['pairs'] == 20 and main['wins_gained'] == 10 and main['wins_lost'] == 0
    assert report['verdict_level'] == 95 and report['accepted'] is True and report['splits'] == ['test']
    assert report['greedy_cost']['seconds_per_game'] == pytest.approx(1.) and report['full_cost']['seconds_per_game'] == pytest.approx(7.)
    assert 'split test' in capsys.readouterr().out
    # One source for the greedy arm, not none and not two.
    with pytest.raises(SystemExit):
        planner_accept.main(['--full', folder])
    with pytest.raises(SystemExit):
        planner_accept.main(['--greedy-rows', str(stored), '--greedy-arm', folder, '--full', folder])
    # A greedy arm that is not complete is refused.
    (tmp_path / 'test' / 'b_blue' / 'greedy.70000-10.jsonl').unlink()
    with pytest.raises(SystemExit):
        planner_accept.main(['--greedy-arm', folder, '--full', folder, '--expect', '20'])


def test_arms_of_two_splits_are_not_compared(tmp_path):
    write(tmp_path / 'a' / 'b_red' / 'greedy.60000-2.jsonl', [dict(row('b_red', 60000 + i, False, 5), split='validation') for i in range(2)])
    write(tmp_path / 'a' / 'b_red' / 'search.60000-2.jsonl', [dict(row('b_red', 60000 + i, True, 9), split='test') for i in range(2)])
    with pytest.raises(SystemExit):
        planner_accept.main(['--greedy-arm', str(tmp_path / 'a'), '--full', str(tmp_path / 'a')])


def test_differences_from_the_stored_games(tmp_path):
    stored = [row('b_red', 60000, True, 24), row('b_red', 60001, False, 7), row('b_red', 60002, False, 3)]
    write(tmp_path / 'stored.jsonl', stored)
    played = [row('b_red', 60000, True, 24), row('b_red', 60001, False, 8), row('b_red', 60002, True, 24)]
    assert differences(played, stored_rows(tmp_path / 'stored.jsonl')) == ['b_red/60001', 'b_red/60002']
