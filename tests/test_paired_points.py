import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_script():
    spec = importlib.util.spec_from_file_location('paired_points', ROOT / 'scripts' / 'paired_points.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_point(folder, name, games):
    with (folder / f'{name}.episodes.jsonl').open('w', encoding='utf-8') as f:
        for key, (won, cleared) in games.items():
            f.write(json.dumps(dict(index_key=key, won=won, furthest_cleared=cleared)) + '\n')


def test_groups_are_averaged_per_game_and_compared_on_shared_games(tmp_path, monkeypatch, capsys):
    pp = load_script()
    monkeypatch.setattr(pp, 'EVALS', str(tmp_path))
    write_point(tmp_path, 'u1', {'a': (True, 24), 'b': (False, 10), 'c': (False, 6)})
    write_point(tmp_path, 'u2', {'a': (False, 12), 'b': (False, 10), 'c': (True, 24)})
    write_point(tmp_path, 'u3', {'a': (True, 24), 'b': (True, 24)})          # game c was censored here
    first, second = pp.group(['u1', 'u2']), pp.group(['u3'])
    assert first == {'a': (0.5, 18.0), 'b': (0.0, 10.0), 'c': (0.5, 15.0)}
    assert second == {'a': (1.0, 24.0), 'b': (1.0, 24.0)}
    ((win, win_half), (blinds, blinds_half)), n = pp.compare(first, second)
    assert n == 2                                                            # only the games both groups played
    assert abs(win - 0.75) < 1e-9 and abs(blinds - 10.0) < 1e-9
    assert win_half > 0 and blinds_half > 0
    pp.main(['u1,u2', 'u3'])
    out = capsys.readouterr().out
    assert 'u3 minus u1,u2: win +75.00' in out and 'blinds +10.00' in out and '(2 games)' in out


def test_a_point_with_a_folder_is_read_from_that_folder(tmp_path, monkeypatch, capsys):
    # 12-05: the Yellow specialist and its control have points of the same names in two folders
    pp = load_script()
    monkeypatch.setattr(pp, 'EVALS', str(tmp_path / 'nowhere'))
    one, two = tmp_path / 'control-eval', tmp_path / 'yellow-eval'
    one.mkdir(), two.mkdir()
    write_point(one, 'u2408', {'a': (False, 10), 'b': (False, 8)})
    write_point(two, 'u2408', {'a': (True, 24), 'b': (False, 8)})
    first, second = f'{one.as_posix()}/u2408', f'{two.as_posix()}/u2408'
    ((win, _), (blinds, _)), n = pp.compare(pp.group([first]), pp.group([second]))
    assert (win, blinds, n) == (0.5, 7.0, 2)
    pp.main([first, second])
    assert 'win +50.00' in capsys.readouterr().out


def test_same_group_differs_by_nothing(tmp_path, monkeypatch):
    pp = load_script()
    monkeypatch.setattr(pp, 'EVALS', str(tmp_path))
    write_point(tmp_path, 'u1', {'a': (True, 24), 'b': (False, 3)})
    ((win, win_half), (blinds, blinds_half)), n = pp.compare(pp.group(['u1']), pp.group(['u1']))
    assert (win, win_half, blinds, blinds_half, n) == (0.0, 0.0, 0.0, 0.0, 2)
