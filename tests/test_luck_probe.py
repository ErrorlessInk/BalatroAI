"""Engine luck terms (experiments/luck_probe.py): the statistics, and a small run on the engine.

The engine part needs a module with ``scout_many`` and ``observe`` (native-v8l or later).
"""
import json
from pathlib import Path

import numpy as np
import pytest

from balatro_ai.experiments import luck_probe

ROOT = Path(__file__).resolve().parents[1]


def _supports_scouts():
    try:
        from balatro_ai.env import NativeEnv
        env = NativeEnv(num_envs=2, num_threads=1)
        env.reset()
        env.scout_many([(0, 1, 5)])
        env.observe()
        return True
    except (AttributeError, TypeError):
        return False


def test_a_correction_that_matches_the_luck_removes_the_spread():
    def game(raw, luck):
        return dict(branched=True, diverged=False, complete=True,
                    worlds=[dict(G=g, luck_return=l, won=int(g > 1), luck_win=0.) for g, l in zip(raw, luck)])
    games = [game([1., 3., 0., 2.], [-.5, 1.5, -1.5, .5]),      # the spread is all luck: G - luck = 1.5
             game([2., 2., 2., 2.], [0., 0., 0., 0.]),
             dict(branched=False, diverged=False, complete=False, worlds=[])]
    s = luck_probe.summarize(games)
    assert (s['games'], s['used']) == (3, 2)
    assert s['return']['spread_after_correction'] == 0 and s['return']['share_left'] == 0
    assert s['return']['luck_mean'] == 0
    assert s['win']['share_left'] == 1                     # no win correction: all the spread stays
    assert s['return']['scout_noise'] is None              # one scout per world: not estimated
    for g in games[:2]:
        for w in g['worlds']:
            w.update(noise_return=.25, noise_win=0.)
    s = luck_probe.summarize(games)
    assert s['return']['scout_noise'] == .25
    assert s['return']['scout_noise_share'] == pytest.approx(.25 / s['return']['spread_across_worlds'])


@pytest.mark.skipif(not _supports_scouts(), reason='native module has no scouts')
def test_scouts_choose_alike_and_the_luck_is_measured(tmp_path):
    import torch
    from balatro_ai import train
    from balatro_ai.checkpoint import load_model_checkpoint
    cfg = json.loads((ROOT / 'configs' / 'smoke.json').read_text(encoding='utf-8'))
    cfg.update(curriculum=False, inspect_every=0, eval_every=0, print_every=0,
               free_moves=False, exhaustive_preview=True, lookahead_samples=2,
               progress_reward_scale=.5, progress_reward_power=2., potential_shaping=False)
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(cfg), encoding='utf-8')
    train.main(['--config', str(config), '--run', str(tmp_path / 'run'), '--updates', '1'])
    model, state = load_model_checkpoint(tmp_path / 'run' / 'checkpoints' / 'latest.pt', 'cpu')
    games = [('b_red', 64000 + i) for i in range(3)]
    with torch.no_grad():
        records, _ = luck_probe.run_batch(model.eval(), 'cpu', state['config'], games, 2, 2, 2, plans=[(0, 1)] * 3)
    assert all(r['branched'] and r['complete'] and not r['diverged'] for r in records)
    assert sum(r['frames_apart'] for r in records) == 0, 'scouts of one lane showed different frames'
    json.dumps(records)                                  # the CLI writes them as JSON lines
    # The branch step is scouted too: its luck (a pack's contents, say) is in the terms.
    assert all(r['scouted_from'] == r['step'] for r in records)
    for r in records:
        for w in r['worlds']:
            assert np.isfinite([w['G'], w['luck_return'], w['luck_win']]).all()
            assert w['reason'] in ('win', 'loss', 'step_limit')
            # The return is the training objective (what the value head learned), not the
            # engine's bare reward: +-1 at the end plus .5 x the squared stage gained since the
            # decision (no potential here).
            if w['reason'] != 'step_limit':
                gained = .5 * ((w['stage'] / 24) ** 2 - (r['branch_stage'] / 24) ** 2)
                assert w['G'] == pytest.approx((1. if w['won'] else -1.) + gained, abs=1e-4)
    # Some step had luck in it (a deal, a draw): not every term is zero.
    assert any(w['luck_return'] != 0 or w['luck_win'] != 0 for r in records for w in r['worlds'])
