"""Shop-aligned rollout search (balatro_ai/planning; native-v8o or later for imagined lanes)."""
import numpy as np
import pytest
import torch

balatro_native = pytest.importorskip('balatro_native')
if not hasattr(balatro_native.NativeBatch, 'imagine_from'):
    pytest.skip('this native module has no imagined lanes (native-v8o or later)', allow_module_level=True)

from balatro_ai.env import NativeEnv  # noqa: E402
from balatro_ai.model import ActorCritic  # noqa: E402
from balatro_ai.planning.planner import Gate, Planner, Settings, decision_class  # noqa: E402
from balatro_ai.planning.worlds import DEPTHS, Job, Policy, WorldPool, env_kwargs, salt, top_probability  # noqa: E402

CONFIG = dict(candidates=64, preview_budget=16, max_steps=1500, progress_reward_scale=0.5, progress_reward_power=2.0,
              terminal_reward_scale=1.0, free_moves=False, exhaustive_preview=True, lookahead_samples=2, auto_order=True,
              no_sales_between_rounds=True, money_columns=True, special_witnesses=True)
KEYS = ('global', 'entities', 'inventory', 'candidates', 'mask', 'meta')
ALWAYS = Gate(p_top=1.01, p_min=0., top_k=3, shops=1, rounds=(2, 2), z=0., keep_z=-1e9)


def env(n, seed=3):
    return NativeEnv(num_envs=n, seed=seed, **env_kwargs(CONFIG, 2, decks=['b_red']))


def playing(n=3, steps=4):
    """A playing env a few moves into its games (the first legal move each time): round decisions."""
    root = env(n)
    packet = root.reset_fixed([f'PLAN{i:04d}' for i in range(n)], [8] * n, ['b_red'] * n)
    for _ in range(steps):
        packet = root.step(np.asarray(packet['mask'], bool).argmax(1).tolist())
    return root, packet


@pytest.fixture(scope='module')
def policy():
    torch.manual_seed(5)
    return Policy(ActorCritic(env(1).spec(), width=32, layers=1, heads=2).eval(), 'cpu')


def pool_for(policy, lanes=24):
    return WorldPool(policy, CONFIG, lanes=lanes, threads=2, decks=['b_red'])


def test_salts_are_repeatable_and_distinct():
    assert salt('a', 1, 2) == salt('a', 1, 2) != salt('a', 1, 3)
    assert 0 < salt('x') < 1 << 62


def test_rollouts_stop_at_a_shop_entry_or_at_the_end(policy):
    root, packet = playing()
    pool = pool_for(policy)
    logits, _, _ = policy(packet)
    jobs = [Job(source=i, action=int(logits[i].argmax()), salt=salt('t', i, w), stop_shops=1)
            for i in range(3) for w in range(3)]
    traces = pool.run(root, jobs, check_frames={i: packet['candidates'][i] for i in range(3)})
    for t in traces:
        assert not t.refused
        reached = t.shop[0, 3] == 1
        assert reached or t.ended
        assert np.isfinite(t.leaf(shops=1))
        assert 0. <= t.leaf(shops=1, head='win') <= 1.
        if not reached:
            assert t.leaf(shops=1) == pytest.approx(t.reward)      # an ended game scores its own return
    assert pool.lane_steps == sum(t.steps for t in traces)


def test_full_rollouts_end_and_fill_every_stopping_point(policy):
    root, packet = playing(n=2)
    pool = pool_for(policy)
    logits, _, _ = policy(packet)
    jobs = [Job(source=i, action=int(logits[i].argmax()), salt=salt('f', i, w)) for i in range(2) for w in range(2)]
    for t in pool.run(root, jobs):
        assert t.ended and t.reason
        assert np.isfinite(t.depth).all() and np.isfinite(t.shop).all()
        for d in DEPTHS:
            assert np.isfinite(t.leaf(depth=d))


def test_candidates_of_a_decision_meet_the_same_worlds(policy):
    """The same move in the same world gives the same rollout: the worlds are the salts' alone."""
    root, packet = playing(n=2)
    pool = pool_for(policy)
    logits, _, _ = policy(packet)
    move = int(logits[0].argmax())
    jobs = [Job(source=0, action=move, salt=salt('same', 1), stop_shops=1) for _ in range(3)] + \
           [Job(source=0, action=move, salt=salt('same', 2), stop_shops=1)]
    a, b, c, d = pool.run(root, jobs)
    assert a.reward == b.reward == c.reward and a.steps == b.steps == c.steps
    assert np.array_equal(a.shop, b.shop, equal_nan=True)
    assert d.steps > 0


def test_a_search_leaves_the_playing_games_alone(policy):
    root, packet = playing()
    planner = Planner(pool_for(policy), Settings(build=ALWAYS, round=ALWAYS))
    logits, _, _ = policy(packet)
    planner.act(root, packet, logits, ['a', 'b', 'c'], np.zeros(3, np.int64))
    again = root.observe()
    for key in KEYS:
        assert np.array_equal(again[key], packet[key]), key
    assert planner.stats.searched['round'] + planner.stats.searched['build'] > 0 and planner.stats.jobs > 0


def test_the_search_plays_a_top_move_and_is_repeatable(policy):
    root, packet = playing()
    logits, _, _ = policy(packet)
    _, order = top_probability(logits)
    results = []
    for _ in range(2):
        planner = Planner(pool_for(policy), Settings(build=ALWAYS, round=ALWAYS, seed=4))
        actions, details = planner.act(root, packet, logits, ['a', 'b', 'c'], np.zeros(3, np.int64))
        results.append((actions.tolist(), {i: d['lead'] for i, d in details.items()}))
        for i, a in enumerate(actions):
            assert a in order[i, :3]
    assert results[0] == results[1]
    # A pool that has been used gives the same answer as a fresh one.
    planner = Planner(pool_for(policy), Settings(build=ALWAYS, round=ALWAYS, seed=4))
    planner.act(root, packet, logits, ['x', 'y', 'z'], np.ones(3, np.int64))
    actions, details = planner.act(root, packet, logits, ['a', 'b', 'c'], np.zeros(3, np.int64))
    assert (actions.tolist(), {i: d['lead'] for i, d in details.items()}) == results[0]


def test_the_search_does_not_depend_on_the_hidden_state(policy):
    """Information boundary: replace everything the playing game hides (the order of the draw pile,
    the luck to come, face-down cards) and the search must return the same numbers and moves."""
    root, packet = playing()
    other = env(3, seed=11)
    other.reset()
    other.imagine_from(root, [(i, i, 99991 + i) for i in range(3)])      # same screens, other hidden states
    seen = other.observe()
    for key in KEYS:
        assert np.array_equal(seen[key], packet[key]), key
    logits, _, _ = policy(packet)
    answers = []
    for source, frames in ((root, packet), (other, seen)):
        planner = Planner(pool_for(policy), Settings(build=ALWAYS, round=ALWAYS, seed=7))
        actions, details = planner.act(source, frames, logits, ['a', 'b', 'c'], np.zeros(3, np.int64))
        answers.append((actions.tolist(), {i: (d['cands'], d['lead'], d['pick']) for i, d in details.items()}))
    assert answers[0] == answers[1]
    assert answers[0][1], 'nothing was searched'
    # Teeth: the two envs really hide different things. The same moves lead to different screens.
    discard = []
    for i in range(3):
        kinds, legal = packet['candidates'][i, :, 0], np.asarray(packet['mask'][i], bool)
        options = np.flatnonzero(legal & (kinds == 1))
        discard.append(int(options[0]) if len(options) else int(legal.argmax()))
    after_a, after_b = root.step(discard), other.step(discard)
    assert any(not np.array_equal(after_a[key], after_b[key]) for key in ('entities', 'candidates'))


def test_an_unreachable_margin_keeps_the_policys_moves(policy):
    root, packet = playing()
    never = Gate(p_top=1.01, p_min=0., top_k=3, shops=1, rounds=(2,), z=float('inf'), keep_z=-1e9)
    planner = Planner(pool_for(policy), Settings(build=never, round=never))
    logits, _, _ = policy(packet)
    actions, details = planner.act(root, packet, logits, ['a', 'b', 'c'], np.zeros(3, np.int64))
    assert actions.tolist() == logits.argmax(1).tolist()
    assert details and all(d['pick'] == 0 for d in details.values())
    assert planner.stats.changed == dict(build=0, round=0)


def test_a_closed_gate_searches_nothing(policy):
    root, packet = playing()
    closed = Gate(p_top=0.)
    planner = Planner(pool_for(policy), Settings(build=closed, round=closed))
    logits, _, _ = policy(packet)
    actions, details = planner.act(root, packet, logits, ['a', 'b', 'c'], np.zeros(3, np.int64))
    assert details == {} and planner.stats.jobs == 0
    assert actions.tolist() == logits.argmax(1).tolist()


def test_decision_classes():
    kinds = np.array([0, 1, 8, 6, 15])
    assert decision_class(kinds, np.array([True, True, False, False, False])) == 'round'
    assert decision_class(kinds, np.array([False, False, True, True, False])) == 'build'
    assert decision_class(kinds, np.array([False, False, True, False, False])) is None       # a single move
    assert decision_class(kinds, np.array([False, False, True, False, True])) is None        # a free reorder among them


def test_the_risk_gate_plays_the_policys_move_alone_first(policy):
    """With a risk gate the challengers are played only where the policy's move failed a world."""
    root, packet = playing()
    risky = Gate(p_top=1.01, p_min=0., top_k=3, shops=1, leaf='clear', risk_worlds=2, rounds=())
    planner = Planner(pool_for(policy), Settings(build=risky, round=risky))
    logits, _, _ = policy(packet)
    actions, details = planner.act(root, packet, logits, ['a', 'b', 'c'], np.zeros(3, np.int64))
    assert details and planner.stats.jobs >= 2 * len(details)
    for i, d in details.items():
        if not d['searched']:
            assert d['pick'] == 0 and actions[i] == logits[i].argmax() and d['lead'] == {}
        else:
            assert d['worlds'] == 2 and set(d['lead']) <= {1, 2}
            for mean, se in d['lead'].values():
                assert -1. <= mean <= 1.
    assert planner.stats.searched['round'] + planner.stats.searched['build'] == sum(d['searched'] for d in details.values())


def test_several_gates_of_a_class_take_the_first_that_fits(policy):
    """Early and late antes can be searched in different ways: the first gate whose ante range,
    top probability and move kinds fit the decision is used, and no later one."""
    root, packet = playing()
    logits, _, _ = policy(packet)
    ante = int(packet['meta'][0, 3])
    late = Gate(p_top=1.01, p_min=0., top_k=2, min_ante=ante + 1)
    here = Gate(p_top=1.01, p_min=0., top_k=3, min_ante=ante, max_ante=ante)
    wide = Gate(p_top=1.01, p_min=0., top_k=4)
    planner = Planner(pool_for(policy), Settings(build=(late, here, wide), round=(late, here, wide)))
    chosen = planner.candidates(packet, logits)
    assert chosen and all(gate is here and len(cands) == 3 for _, gate, cands in chosen.values())
    # A gate that fits but finds no challenger ends the matching: the wide gate is not tried.
    alone = Gate(p_top=1.01, p_min=2., top_k=3)
    assert Planner(pool_for(policy), Settings(build=(alone, wide), round=(alone, wide))).candidates(packet, logits) == {}
    # From the command line: a list of gates per class.
    from balatro_ai.experiments.planner_eval import settings_from
    s = settings_from('{"build": [{"max_ante": 4}, {"min_ante": 5, "leaf": "win", "shops": 0}], "round": {"risk_worlds": 4}}')
    assert [g.max_ante for g in s.gates('build')] == [4, 8] and s.gates('build')[1].leaf == 'win'
    assert s.gates('round')[0].risk_worlds == 4 and s.gates('round')[0].on


def test_candidates_are_legal_moves_only(policy):
    """With no probability floor the search must still never play a move the game does not offer."""
    root, packet = playing()
    logits, _, _ = policy(packet)
    legal = np.asarray(packet['mask'], bool)
    few = legal.copy()
    for i in range(len(few)):                          # leave two legal moves per lane
        few[i, np.flatnonzero(few[i])[2:]] = False
    masked = np.where(few, logits, -np.inf)
    planner = Planner(pool_for(policy), Settings(build=Gate(p_top=1.01, p_min=0., top_k=8),
                                                 round=Gate(p_top=1.01, p_min=0., top_k=8)))
    chosen = planner.candidates(dict(packet, mask=few), masked)
    assert chosen
    for i, (_, _, cands) in chosen.items():
        assert len(cands) == 2 and all(few[i, a] for a in cands)


class ScriptedPool:
    """A pool whose rollouts are written down: {(candidate rank, world): (beats the blind, value there)}."""

    def __init__(self, script):
        self.script = script

    def run(self, source, jobs, check_frames=None):
        from balatro_ai.planning.worlds import Trace

        traces = []
        for j in jobs:
            beaten, value = self.script[j.tag[1], j.tag[2]]
            t = Trace()
            if beaten:
                t.shop[0] = (0., value, 0., 1.)
            else:
                t.ended, t.reward = True, value
                t.shop[:] = (value, 0., 0., 0.)
            traces.append(t)
        return traces


def test_the_safety_search_needs_strictly_more_cleared_worlds_and_breaks_ties_by_value(policy):
    root, packet = playing(n=1)
    logits, _, _ = policy(packet)
    _, order = top_probability(logits)

    def play(script, tie):
        gate = Gate(p_top=1.01, p_min=0., top_k=3, shops=1, leaf='clear', risk_worlds=2, rounds=(), tie=tie)
        planner = Planner(ScriptedPool(script), Settings(build=gate, round=gate))
        actions, details = planner.act(root, packet, logits, ['a'], np.zeros(1, np.int64))
        return int(actions[0]), details[0]

    # The policy's move fails world 0; both challengers beat the blind in both worlds.
    script = {(0, 0): (False, -1.), (0, 1): (True, 0.), (1, 0): (True, 0.1), (1, 1): (True, 0.1),
              (2, 0): (True, 0.9), (2, 1): (True, 0.9)}
    move, detail = play(script, 'value')
    assert detail['searched'] and detail['pick'] == 2 and move == order[0, 2]      # the higher value reading
    move, detail = play(script, 'order')
    assert detail['pick'] == 1 and move == order[0, 1]                             # the policy's order
    # A challenger that only equals the policy's move is not played.
    level = {**script, (1, 0): (False, -1.), (2, 1): (False, -1.)}
    move, detail = play(level, 'value')
    assert detail['searched'] and detail['pick'] == 0 and move == order[0, 0]
    # The policy's move beats the blind in every world: nothing else is played.
    safe = {**script, (0, 0): (True, 0.)}
    move, detail = play(safe, 'value')
    assert not detail['searched'] and detail['pick'] == 0 and move == order[0, 0]


def test_the_safety_search_with_more_worlds_keeps_every_challenger_when_told_to(policy):
    """The ledger's variants with extra pick worlds compare all candidates on all worlds: a challenger
    level with the policy's move on the screening worlds stays in (``drop=False``)."""
    root, packet = playing(n=1)
    logits, _, _ = policy(packet)
    _, order = top_probability(logits)
    # Beats the blind in worlds: the policy's move 1 of 4, challenger 1 level at first and 3 of 4 in
    # the end, challenger 2 ahead at first and 2 of 4 in the end.
    beats = {0: (False, True, False, False), 1: (False, True, True, True), 2: (True, True, False, False)}
    script = {(c, w): (b, 0.) for c, row in beats.items() for w, b in enumerate(row)}

    def play(drop):
        gate = Gate(p_top=1.01, p_min=0., top_k=3, shops=1, leaf='clear', tie='value', risk_worlds=2, rounds=(2,), drop=drop)
        planner = Planner(ScriptedPool(script), Settings(build=gate, round=gate))
        actions, details = planner.act(root, packet, logits, ['a'], np.zeros(1, np.int64))
        return int(actions[0]), details[0]

    move, detail = play(False)
    assert detail['worlds'] == 4 and detail['pick'] == 1 and move == order[0, 1]
    move, detail = play(True)                              # dropped after the screening worlds: only challenger 2 is left
    assert detail['worlds'] == 4 and detail['pick'] == 2 and move == order[0, 2]


def test_a_tie_within_rounding_noise_is_no_lead(policy):
    """Two candidates that reach the same state read the same value up to the last bits (the batch
    the network runs in): such a lead must not move the search, whatever its sign."""
    root, packet = playing(n=1)
    logits, _, _ = policy(packet)
    _, order = top_probability(logits)
    gate = Gate(p_top=1.01, p_min=0., top_k=3, shops=1, rounds=(2,), z=0., keep_z=0.)
    for noise in (3e-6, -3e-6):
        script = {(c, w): (True, 0.5 + (noise if c == 1 else 0.)) for c in range(3) for w in range(2)}
        planner = Planner(ScriptedPool(script), Settings(build=gate, round=gate))
        actions, details = planner.act(root, packet, logits, ['a'], np.zeros(1, np.int64))
        assert details[0]['pick'] == 0 and actions[0] == order[0, 0]
    # A real lead still moves it, and of two leads within the noise the policy's order decides.
    script = {(c, w): (True, 0.5 + (0.2 if c == 1 else 0.2 + 3e-6 if c == 2 else 0.)) for c in range(3) for w in range(2)}
    planner = Planner(ScriptedPool(script), Settings(build=gate, round=gate))
    actions, details = planner.act(root, packet, logits, ['a'], np.zeros(1, np.int64))
    assert details[0]['pick'] == 1 and actions[0] == order[0, 1]
