"""The offline win head (experiments/win_head_fit.py): the fit, the penalty choice, the scoring
on headroom states, and a small collection on the engine."""
import json
from pathlib import Path

import numpy as np
import pytest

from balatro_ai.experiments import win_head_fit as wf

ROOT = Path(__file__).resolve().parents[1]


def _logistic_data(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 5))
    truth = 2. * x[:, 0] - x[:, 1] + .5
    y = (rng.random(n) < 1 / (1 + np.exp(-truth))).astype(float)
    return x, y, truth


def test_the_fit_recovers_a_logistic_truth():
    x, y, truth = _logistic_data()
    params = wf.fit_logistic(x, y, penalty=1.)
    fitted = wf.predict_logit(params, x)
    assert np.corrcoef(fitted, truth)[0, 1] > .99
    assert wf.log_loss(fitted, y) == pytest.approx(wf.log_loss(truth, y), abs=.01)
    assert wf.log_loss(fitted, y) < wf.log_loss(np.zeros_like(y), y) - .1


def test_the_penalty_is_chosen_on_whole_held_out_games():
    x, y, _ = _logistic_data(n=4000)
    game = np.arange(4000) // 8                         # eight states a game
    params, losses = wf.choose_and_fit(x, y, game)
    assert set(losses) == set(wf.PENALTIES)
    assert params['penalty'] == min(losses, key=losses.get)


def test_the_small_network_reads_what_a_linear_fit_cannot():
    rng = np.random.default_rng(4)
    n = 20000
    x = rng.normal(size=(n, 5))
    truth = 3. * x[:, 0] * x[:, 1] - 1.                 # a product: no linear fit can read it
    y = (rng.random(n) < 1 / (1 + np.exp(-truth))).astype(float)
    game = np.arange(n) // 4
    net, losses = wf.fit_mlp(x, y, game, hidden=64, epochs=15, seed=0)
    assert len(losses) == 15 and net['epoch'] == int(np.argmin(losses))
    held = np.isin(game, net['held_games'])
    linear, _ = wf.choose_and_fit(x[~held], y[~held], game[~held])
    mlp_loss = wf.log_loss(wf.predict_mlp(net, x[held]), y[held])
    assert mlp_loss < wf.log_loss(wf.predict_logit(linear, x[held]), y[held]) - .05
    assert np.corrcoef(wf.predict_mlp(net, x[held]), truth[held])[0, 1] > .9


def test_collected_states_survive_a_save_and_load(tmp_path):
    rng = np.random.default_rng(5)
    data = dict(token=rng.normal(size=(50, 8)).astype(np.float32), hand=rng.random(50) < .3,
                logit=rng.normal(size=50), won=rng.integers(0, 2, 50), game=np.arange(50) // 5,
                stage=rng.integers(0, 24, 50).astype(float))
    wf.save_data(tmp_path / 'collected.npz', data, 10)
    back, games = wf.load_data(tmp_path / 'collected.npz')
    assert games == 10 and set(back) == set(data)
    assert np.allclose(back['token'], data['token'], atol=1e-2)       # kept as float16
    for key in ('hand', 'logit', 'won', 'game', 'stage'):
        assert np.array_equal(back[key], data[key])


def test_scoring_on_headroom_states(tmp_path):
    rng = np.random.default_rng(3)
    n, worlds = 2000, 4
    chance = rng.uniform(.05, .6, n)
    records = [dict(branched=True, complete=True, apart=0, hand=bool(i % 3 == 0), winp=float(c),
                    worlds=[dict(won=int(rng.random() < c), reason='loss') for _ in range(worlds)])
               for i, c in enumerate(chance)]
    (tmp_path / 'states.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records), encoding='utf-8')
    np.savez_compressed(tmp_path / 'features.npz', token=rng.normal(size=(n, 6)).astype(np.float32))
    scores = wf.score_on_headroom(tmp_path, {'trained head': lambda t, h, l: l,
                                             'always a third': lambda t, h, l: np.full(len(l), np.log(.5))})
    assert scores['trained head']['ev_true'] == pytest.approx(1., abs=.25)
    assert scores['always a third']['ev_true'] < .1
    assert set(scores['trained head']['by phase']) == {'hand', 'build'}
    assert len(scores['always a third']['minus trained head']) == 3
    json.dumps(scores)


def test_collection_labels_each_kept_state_with_its_games_outcome(tmp_path):
    import torch
    from balatro_ai import train
    from balatro_ai.checkpoint import load_model_checkpoint
    cfg = json.loads((ROOT / 'configs' / 'smoke.json').read_text(encoding='utf-8'))
    cfg.update(curriculum=False, inspect_every=0, eval_every=0, print_every=0,
               free_moves=False, exhaustive_preview=True, lookahead_samples=2)
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(cfg), encoding='utf-8')
    train.main(['--config', str(config), '--run', str(tmp_path / 'run'), '--updates', '1'])
    model, state = load_model_checkpoint(tmp_path / 'run' / 'checkpoints' / 'latest.pt', 'cpu')
    with torch.no_grad():
        data, games = wf.collect(model.eval(), 'cpu', state['config'], 8, 200, .5, 2)
    assert games >= 1 and len(data['won']) > 0
    assert data['token'].shape[1] == int(state['config']['width']) and np.isfinite(data['token']).all()
    assert set(np.unique(data['won'])) <= {0, 1}
    for g in np.unique(data['game']):                    # one game, one outcome
        assert len(set(data['won'][data['game'] == g])) == 1
    assert len(data['hand']) == len(data['logit']) == len(data['won'])
