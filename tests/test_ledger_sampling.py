"""The ledger's two samplings for the plug-in: build decisions by ante, round decisions at risk."""
import numpy as np
import pytest
import torch

balatro_native = pytest.importorskip('balatro_native')
if not hasattr(balatro_native.NativeBatch, 'imagine_from'):
    pytest.skip('this native module has no imagined lanes (native-v8o or later)', allow_module_level=True)

from balatro_ai.env import NativeEnv  # noqa: E402
from balatro_ai.evaluation_utils import public_seed_for, seed_for  # noqa: E402
from balatro_ai.model import ActorCritic  # noqa: E402
from balatro_ai.planning import ledger  # noqa: E402
from balatro_ai.planning.worlds import Job, Policy, WorldPool, env_kwargs, salt  # noqa: E402

CONFIG = dict(candidates=64, preview_budget=16, max_steps=1500, progress_reward_scale=0.5, progress_reward_power=2.0,
              terminal_reward_scale=1.0, free_moves=False, exhaustive_preview=True, lookahead_samples=2, auto_order=True,
              no_sales_between_rounds=True, money_columns=True, special_witnesses=True)
TOP_K = dict(build=4, round=8)


def games(n, first=63900):
    return [dict(deck='b_red', stake=8, index=first + i, index_key=f'b_red/{first + i}',
                 seed=seed_for('validation', 'b_red', 8, first + i),
                 public_seed=public_seed_for('validation', 'b_red', 8, first + i)) for i in range(n)]


@pytest.fixture(scope='module')
def policy():
    torch.manual_seed(5)
    spec = NativeEnv(num_envs=1, seed=3, **env_kwargs(CONFIG, 2)).spec()
    return Policy(ActorCritic(spec, width=32, layers=1, heads=2).eval(), 'cpu')


def test_ante_targets_are_repeatable_and_follow_their_chances():
    draws = [ledger.ante_target('T', f'b_red/{i}') for i in range(4000)]
    assert draws[7] == ledger.ante_target('T', 'b_red/7')
    antes = np.array([a for a, _ in draws])
    assert antes.min() == 1 and antes.max() == 8
    chance = {a: p for a, p in draws}
    assert sum(chance.values()) == pytest.approx(1.)
    for a, p in chance.items():                       # rarer antes are drawn more often
        assert abs((antes == a).mean() - p) < 0.03
    assert chance[8] > chance[5] > chance[1]


def test_build_roots_come_from_the_target_ante_only(policy, monkeypatch):
    # Every game targets ante 1: each gives a build decision, and it is an ante-1 decision.
    monkeypatch.setattr(ledger, 'ANTE_REACH', (1.,) + (1e12,) * 7)
    _, roots, outcomes, _ = ledger.find_roots(policy, CONFIG, games(6), threads=2, gate=1.01, top_k=TOP_K, tag='T',
                                              ante_targets=True, round_even=True)
    assert all(o is not None for o in outcomes)
    build = [r for r in roots['build'] if r is not None]
    assert build and all(r['ante'] == 1 == r['target_ante'] for r in build)
    assert all(r['target_prob'] == pytest.approx(1., abs=1e-6) for r in build)
    # Round decisions: every one has the same chance, so the weights count the decisions.
    rounds = [r for r in roots['round'] if r is not None]
    assert rounds and all(r['weight'] == 1. and r['weight_sum'] == r['eligible'] for r in rounds)
    assert all(len(r['cands']) <= 8 for r in rounds) and any(len(r['cands']) > 4 for r in rounds)
    # No game targets ante 1: a game that never leaves ante 1 gives no build decision.
    monkeypatch.setattr(ledger, 'ANTE_REACH', (1e12,) + (1.,) * 7)
    _, roots, outcomes, _ = ledger.find_roots(policy, CONFIG, games(6), threads=2, gate=1.01, top_k=TOP_K, tag='T',
                                              ante_targets=True)
    for r in roots['build']:
        assert r is None or (r['ante'] == r['target_ante'] != 1)


def test_the_risk_screen_plays_the_first_worlds_of_the_collection(policy):
    holders, roots, _, _ = ledger.find_roots(policy, CONFIG, games(5), threads=2, gate=1.01, top_k=TOP_K, tag='S',
                                             round_even=True)
    kept = [r for r in roots['round'] if r is not None]
    pool = WorldPool(policy, CONFIG, lanes=32, threads=2)
    cleared = ledger.screen_risk(pool, holders['round'], kept, 3, 'S')
    assert len(cleared) == len(kept) and ((0 <= cleared) & (cleared <= 3)).all()
    # The same salts played to the end of the game: the blind is beaten in exactly the same worlds.
    jobs = [Job(source=r['game'], action=r['cands'][0], salt=salt('S', 'WORLD', r['deck'], r['index'], 'round', w),
                tag=(n, w)) for n, r in enumerate(kept) for w in range(3)]
    again = np.zeros(len(kept), np.int64)
    for j, t in zip(jobs, pool.run(holders['round'], jobs)):
        again[j.tag[0]] += int(ledger.beat_the_blind(t))
    assert (again == cleared).all()
