"""The joker-ban probe (author 12-11 「先做诊断」): the final model plays validation games in which some
jokers never appear; the options it passes and the games it may play."""
import pytest

from balatro_ai.experiments import ban_probe


CONFIG = dict(candidates=64, preview_budget=16, max_steps=1500, exhaustive_preview=True, lookahead_samples=2)


def test_the_ban_reaches_the_engine_options_next_to_the_checkpoints_own():
    from balatro_ai.planning.worlds import env_kwargs

    got = ban_probe.env_options(CONFIG, 2, ['j_hologram', 'j_supernova'])
    want = env_kwargs(CONFIG, 2)
    assert got.pop('banned_jokers') == ['j_hologram', 'j_supernova']
    assert got == want


def test_an_empty_ban_passes_no_option_so_any_module_runs_it():
    assert 'banned_jokers' not in ban_probe.env_options(CONFIG, 2, [])


def test_only_validation_games():
    with pytest.raises(SystemExit):
        ban_probe.main(['--weights', 'x.npz', '--out', 'o', '--ban', 'j_hologram',
                        '--index-start', '69990', '--games-per-deck', '20'])


def test_a_ban_must_name_jokers():
    with pytest.raises(SystemExit):
        ban_probe.main(['--weights', 'x.npz', '--out', 'o', '--ban', 'c_fool'])
