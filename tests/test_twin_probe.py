"""Same-luck twins (experiments/twin_probe.py): the statistics, and a small run on the engine.

The engine part needs a module with ``reseed`` (native-v8k or later).
"""
import json
from pathlib import Path

import numpy as np
import pytest

from balatro_ai.experiments import twin_probe

ROOT = Path(__file__).resolve().parents[1]


def _supports_reseed():
    try:
        from balatro_ai.env import NativeEnv
        env = NativeEnv(num_envs=1, num_threads=1)
        env.reset()                       # a fresh env has no lanes until its first reset
        env.reseed(0, 1)
        return True
    except (AttributeError, TypeError):
        return False


def group(base, alt, **extra):
    return dict(dict(branched=True, diverged=False, complete=True, greedy_kind=6, alt_kind=8,
                     base=[dict(won=int(s >= 24), stage=s) for s in base],
                     alt=[dict(won=int(s >= 24), stage=s) for s in alt]), **extra)


def test_build_decisions_are_those_without_a_hand_play():
    legal = np.array([True, True, False])
    assert twin_probe.eligible(np.array([6, 8, 0]), legal)           # leave the shop or buy
    assert not twin_probe.eligible(np.array([0, 1, 8]), legal)       # a hand: play or discard
    assert not twin_probe.eligible(np.array([4, 0, 0]), np.array([True, False, False]))  # no choice


def test_the_same_luck_removes_the_noise_of_the_luck():
    # Alt is always two blinds better in the same world; the worlds themselves differ a lot.
    groups = [group([4, 9, 14, 6], [6, 11, 16, 8]), group([10, 3, 7, 12], [12, 5, 9, 14]),
              group([5, 5, 5, 5], [5, 5, 5, 5], diverged=True),            # left out
              group([5, 5, 5, 5], [5, 5, 5, 5], branched=False)]           # left out
    s = twin_probe.summarize(groups, 4)
    assert (s['groups'], s['used'], s['diverged']) == (4, 2, 1)
    stage = s['stage']
    assert stage['noise_coupled'] == 0 and stage['noise_ratio'] is None and stage['noise_independent'] > 10
    assert stage['second_choice_minus_greedy'] == 2 and stage['second_choice_better_in_every_world'] == 2
    assert stage['same_result_coupled'] == 0
    assert stage['luck_share_after_the_decision'] > 0


def test_the_critic_is_set_against_the_twins():
    def audited(base, alt, critic_gap):
        g = group(base, alt)
        g['critic'] = dict(base_value=[0.] * 4, alt_value=[critic_gap] * 4, base_win=[.1] * 4, alt_win=[.1 + critic_gap / 10] * 4)
        return g
    # The critic's ranking follows the twins' in sign but not in size.
    groups = [audited([4, 5, 6, 7], [6, 7, 8, 9], .3), audited([4, 5, 6, 7], [3, 4, 5, 6], -.2),
              audited([4, 5, 6, 7], [5, 6, 7, 8], .1), audited([8, 8, 8, 8], [8, 8, 8, 8], .4)]
    critic = twin_probe.summarize(groups, 4)['critic']
    assert critic['groups'] == 4
    assert critic['sign_agreement_on_stage'] == 1.0          # the tie (last game) is left out
    assert critic['value_vs_twin_stage'] is not None and critic['win_head_vs_twin_wins'] is None  # no wins at all


def test_the_draws_are_fixed_by_the_game():
    assert twin_probe.plan_for('b_red', 64000) == twin_probe.plan_for('b_red', 64000)
    assert 0 <= twin_probe.plan_for('b_red', 64001)[0] < 12 and 1 <= twin_probe.plan_for('b_red', 64001)[1] <= 3
    assert twin_probe.salt_for('b_red', 64000, 0) != twin_probe.salt_for('b_red', 64000, 1)


def test_the_test_split_stays_sealed(tmp_path):
    with pytest.raises(SystemExit):
        twin_probe.main(['--checkpoint', str(tmp_path / 'x.pt'), '--out', str(tmp_path / 'o'),
                         '--index-start', '69990', '--games-per-deck', '16'])


@pytest.mark.skipif(not _supports_reseed(), reason='native module has no reseed')
def test_twins_play_alike_until_the_branch_and_each_world_is_its_own(tmp_path):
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
    games = [('b_red', 64000 + i) for i in range(6)]
    # Four games branch at the first blind choice (select or skip); two never branch.
    plans = [(0, 1)] * 4 + [(99, 1)] * 2
    with torch.no_grad():
        records, _ = twin_probe.run_batch(model.eval(), 'cpu', state['config'], games, 3, 2, plans=plans)
    assert len(records) == 6 and not any(r['diverged'] for r in records)
    assert all(r['complete'] for r in records)
    branched = records[:4]
    assert all(r['branched'] and r['step'] == 1 for r in branched)
    for r in branched:
        assert {r['greedy_kind'], r['alt_kind']} <= twin_probe.BUILD_KINDS and r['greedy_kind'] != 1
        assert r['p_greedy'] >= r['p_alt']
    # A game that never branched is the same game on every lane: no luck was changed.
    for r in records[4:]:
        assert not r['branched']
        assert len({(x['won'], x['stage'], x['reason']) for x in r['base'] + r['alt']}) == 1
    # (That the worlds differ after a reseed is the engine's test: reseed_tests in simulation.rs.)
    # With the luck realigned at every blind the same games play through just as cleanly.
    with torch.no_grad():
        again, _ = twin_probe.run_batch(model.eval(), 'cpu', state['config'], games, 3, 2, plans=plans, realign=True)
    assert all(r['complete'] and not r['diverged'] for r in again)
    assert [r['branched'] for r in again] == [r['branched'] for r in records]
    assert twin_probe.realign_salt('b_red', 1, 0, 3) != twin_probe.realign_salt('b_red', 1, 1, 3)
