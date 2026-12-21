"""The fork verdict (experiments/fork_verdict.py): training-run noise and scoring noise apart,
the arm-against-control difference with both in its error, and the two-round decision."""
import json

import numpy as np
import pytest

from balatro_ai.experiments import fork_verdict as fv


def _runs(groups=20, per_group=2, games=2400, run_sd=.15, luck_sd=2., shift=None, seed=0):
    """Runs of equal recipes in groups; every run plays the same games (shared game effects)."""
    rng = np.random.default_rng(seed)
    game = rng.normal(13., 5., games)
    runs, names = {}, []
    for g in range(groups):
        members = []
        for r in range(per_group):
            name = f'g{g}-r{r}'
            level = rng.normal(0., run_sd) + (shift or {}).get(g, 0.)
            stage = game + level + rng.normal(0., luck_sd, games)
            runs[name] = dict(stage=stage, wins=(stage > 20.).astype(float))
            members.append(name)
        names.append(members)
    return runs, names


def test_training_noise_and_scoring_noise_are_told_apart():
    runs, groups = _runs()
    noise = fv.training_noise(runs, groups)
    assert noise['stage']['training_sd'] == pytest.approx(.15, abs=.05)
    assert noise['stage']['scoring_sd'] == pytest.approx(2. / np.sqrt(2400), rel=.05)
    assert noise['stage']['df'] == 20 and noise['games'] == 2400


def test_a_difference_between_recipes_is_not_counted_as_noise():
    runs, groups = _runs(shift={g: 3. for g in range(0, 20, 2)})      # half the groups 3 blinds up
    assert fv.training_noise(runs, groups)['stage']['training_sd'] == pytest.approx(.15, abs=.05)


def test_the_error_of_a_difference_counts_both_noises():
    noise = dict(stage=dict(training_sd=.13, scoring_sd=.083, df=6), wins=dict(training_sd=.005, scoring_sd=.0045, df=6))
    runs, groups = _runs(groups=2, per_group=2, run_sd=0., luck_sd=2.)
    out = fv.compare(runs, groups[0], groups[1], noise)
    se = np.sqrt((.13 ** 2 + .083 ** 2) * (1 / 2 + 1 / 2))
    assert out['stage']['se'] == pytest.approx(se, rel=1e-6)
    assert out['stage']['z'] == pytest.approx(out['stage']['difference'] / se, rel=1e-6)


@pytest.mark.parametrize('z_stage, z_wins, seeds, decision', [
    (.4, .2, 2, 'drop'),
    (1.4, .3, 2, 'round 2'),
    (.2, 1.6, 2, 'round 2'),            # wins alone can carry an arm into round 2
    (2.7, .1, 2, 'propose'),
    (2.7, -1.5, 2, 'round 2'),          # a strong gain in one, a clear loss in the other
    (1.8, .5, 4, 'drop'),
    (2.2, -.5, 4, 'propose'),
    (-2.4, .3, 2, 'worse'),
    (-2.4, 2.3, 2, 'trade-off'),
])
def test_the_two_round_decision(z_stage, z_wins, seeds, decision):
    assert fv.decide(z_stage, z_wins, seeds) == decision


def test_runs_are_read_on_the_games_they_all_played(tmp_path):
    def write(path, keys, offset):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps(dict(index_key=k, furthest_cleared=i % 24 + offset, won=i % 7 == 0)) + '\n'
                                for i, k in enumerate(keys)), encoding='utf-8')
    keys = [f'b_red/{60000 + i}' for i in range(30)]
    write(tmp_path / 'track' / 'arm-a' / 'u3904.episodes.jsonl', keys, 1)
    write(tmp_path / 'track' / 'arm-b' / 'u3904.episodes.jsonl', keys[:20], 0)
    write(tmp_path / 'extra' / 'arm-a' / 'u3904.episodes.jsonl', [f'b_red/{60030 + i}' for i in range(5)], 0)
    runs = fv.load_runs(['arm-a', 'arm-b'], [tmp_path / 'track', tmp_path / 'extra'], 'u3904')
    assert len(runs['arm-a']['stage']) == len(runs['arm-b']['stage']) == 20      # the common games only
    assert runs['arm-a']['stage'][0] == 1. and runs['arm-b']['stage'][0] == 0.
    assert set(np.unique(runs['arm-a']['wins'])) <= {0., 1.}


def test_the_command_writes_a_verdict(tmp_path):
    rng = np.random.default_rng(7)
    game = rng.normal(13., 5., 400)
    keys = [f'b_blue/{60000 + i}' for i in range(400)]
    for name, level in (('arm-a', .3), ('arm-b', .3), ('ctrl-a', 0.), ('ctrl-b', 0.), ('x-a', 0.), ('x-b', 0.)):
        path = tmp_path / 'track' / name / 'u3904.episodes.jsonl'
        path.parent.mkdir(parents=True)
        stage = np.clip(np.round(game + level + rng.normal(0., 2., 400)), 0, 24)
        path.write_text(''.join(json.dumps(dict(index_key=k, furthest_cleared=float(s), won=bool(s >= 24))) + '\n'
                                for k, s in zip(keys, stage)), encoding='utf-8')
    out = tmp_path / 'verdict.json'
    fv.main(['--arm', 'arm-a', 'arm-b', '--control', 'ctrl-a', 'ctrl-b', '--group', 'x-a', 'x-b',
             '--track', str(tmp_path / 'track'), '--update', 'u3904', '--out', str(out)])
    verdict = json.loads(out.read_text(encoding='utf-8'))
    assert verdict['decision'] in fv.DECISIONS
    assert verdict['noise']['stage']['df'] == 3 and verdict['games'] == 400
    assert set(verdict['stage']) >= {'arm', 'control', 'difference', 'se', 'z'}
