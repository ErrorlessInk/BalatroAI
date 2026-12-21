import json
from pathlib import Path

import numpy as np
import pytest

from balatro_ai import env as env_module
from balatro_ai.env import NativeEnv
from balatro_ai.train import ALL_DECKS, weighted_decks


def test_deck_weights_repeat_a_deck_in_the_sampling_list():
    assert weighted_decks(['b_red', 'b_blue'], None) == ['b_red', 'b_blue']
    assert weighted_decks(['b_red', 'b_blue', 'b_black'], {'b_black': 3}) == ['b_red', 'b_blue', 'b_black', 'b_black', 'b_black']
    for bad in ({'b_plasma': 2}, {'b_red': 0}, {'b_red': 1.5}):
        with pytest.raises(ValueError):
            weighted_decks(['b_red', 'b_blue'], bad)


def test_the_engine_draws_a_repeated_deck_as_often_as_it_is_listed():
    env = NativeEnv(num_envs=400, num_threads=2, seed=11, stakes=[8], decks=weighted_decks(['b_red', 'b_blue'], {'b_blue': 9}))
    decks = np.asarray(env.reset()['meta'])[:, 2].astype(int)
    blue = np.mean(decks == ALL_DECKS.index('b_blue'))
    assert 0.83 < blue < 0.97


def test_training_hands_the_weighted_list_to_the_engine_and_records_the_plain_one(tmp_path, monkeypatch):
    from balatro_ai import train
    seen = []
    for name in ('NativeEnv', 'SplitEnv'):
        original = getattr(env_module, name)

        class Recording(original):
            def __init__(self, *args, **kwargs):
                seen.append(kwargs.get('decks'))
                super().__init__(*args, **kwargs)
        monkeypatch.setattr(env_module, name, Recording)
    cfg = json.loads((Path(__file__).resolve().parents[1] / 'configs' / 'smoke.json').read_text(encoding='utf-8'))
    cfg.update(curriculum=False, inspect_every=0, eval_every=0, print_every=0, universal_decks=False,
               decks=['b_red', 'b_black'], deck_weights={'b_black': 3})
    (tmp_path / 'config.json').write_text(json.dumps(cfg), encoding='utf-8')
    train.main(['--config', str(tmp_path / 'config.json'), '--run', str(tmp_path / 'run'), '--updates', '1'])
    assert ['b_red', 'b_black', 'b_black', 'b_black'] in seen
    status = json.loads((tmp_path / 'run' / 'latest.json').read_text(encoding='utf-8'))
    assert sorted(status['training_decks']) == ['b_black', 'b_red']
