"""Collection with the batch run as two halves (balatro_ai.env.SplitEnv, train.collect_split).

The halves are lanes 0..h-1 and h..n-1 of one batch (native ``lane_offset``). Three things
must hold for the overlap to be a pure speed change:
  1. given the same actions, the halves side by side give exactly the single batch's frames,
     rewards, episodes, final observations and counts;
  2. with a policy whose choice does not depend on a random draw, collect_split records
     exactly what collect records, field for field, including the outcome reservoir;
  3. the threaded overlap records exactly what the same sequence without a thread records.
"""
import numpy as np
import pytest
import torch

from balatro_ai.env import LANE_ARRAYS, NativeEnv, SplitEnv
from balatro_ai.evaluation_utils import DECKS

OPTIONS = dict(num_threads=2, seed=31, stakes=[8], decks=list(DECKS), max_steps=1500, candidates=64,
               preview_budget=16, free_moves=False, exhaustive_preview=True, lookahead_samples=2, auto_order=True,
               no_sales_between_rounds=True, progress_reward_scale=0.5)
REWARD = dict(gamma=1., progress_reward_scale=.5, progress_reward_power=2., terminal_reward_scale=1.)


def batches(lanes):
    try:
        return NativeEnv(num_envs=lanes, **OPTIONS), SplitEnv(num_envs=lanes, **OPTIONS)
    except TypeError:
        pytest.skip('this native module has no lane_offset')


def same_packet(a, b):
    # 'hidden' is there only when the batch makes hidden rows; both sides must agree on that.
    assert [k for k in LANE_ARRAYS if k in a] == [k for k in LANE_ARRAYS if k in b]
    for key in LANE_ARRAYS:
        if key in a:
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)
    assert a['episodes'] == b['episodes']
    assert sorted(a['final_observations']) == sorted(b['final_observations'])
    for lane, row in a['final_observations'].items():
        for key in LANE_ARRAYS:
            if key in row:
                np.testing.assert_array_equal(row[key], b['final_observations'][lane][key], err_msg=f'final {key}')


@pytest.mark.parametrize('lanes', [6, 5])
def test_the_two_halves_are_the_single_batch(lanes):
    single, split = batches(lanes)
    a, b = single.reset(), split.reset()
    same_packet(a, b)
    rng = np.random.default_rng(7)
    ended = 0
    for _ in range(150):
        actions = [int(rng.choice(np.flatnonzero(row))) for row in a['mask']]
        a, b = single.step(actions), split.step(actions)
        same_packet(a, b)
        assert a['stats'] == b['stats']
        ended += len(a['episodes'])
    assert ended >= 3, 'the walk should finish some runs, so that resets are compared too'


class FirstLegal(torch.nn.Module):
    """Always the first offered candidate, so no random draw decides anything; its value reads
    the frame, so bootstraps and values are compared too."""

    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(()))

    def forward(self, obs):
        mask = obs['mask']
        first = mask & (mask.long().cumsum(-1) == 1)
        logits = torch.where(first, torch.zeros_like(mask, dtype=torch.float32), torch.full_like(mask, -torch.inf, dtype=torch.float32))
        value = obs['global'][:, :16].sum(-1) * .01 + obs['entities'][:, :, 0].sum(-1) * .001 + self.bias
        return logits, value, value * 0.


class Varied(FirstLegal):
    """A policy that does draw at random (logits from the candidate rows)."""

    def forward(self, obs):
        logits = obs['candidates'][:, :, 7:12].sum(-1) * .5 + obs['candidates'][:, :, 0] * .1
        _, value, win = super().forward(obs)
        return logits.masked_fill(~obs['mask'], -torch.inf), value, win


def same_batch(x, y):
    from balatro_ai.sparse_rows import SparseRows
    assert set(x) == set(y)
    for key in x:
        a, b = x[key], y[key]
        if key == 'obs':
            assert set(a) == set(b)
            for k in a:
                if isinstance(a[k], SparseRows):
                    for part in ('offsets', 'slots', 'data'):
                        assert torch.equal(getattr(a[k], part), getattr(b[k], part)), (k, part)
                else:
                    assert torch.equal(a[k], b[k]), k
        elif key == 'completed_outcomes':
            assert (a is None) == (b is None)
            if a is not None:
                assert len(a) == len(b)
                for (row_a, label_a), (row_b, label_b) in zip(a, b):
                    assert label_a == label_b and set(row_a) == set(row_b)
                    for k in row_a:
                        np.testing.assert_array_equal(row_a[k], row_b[k])
        else:
            assert torch.equal(torch.nan_to_num(a, 12345.), torch.nan_to_num(b, 12345.)), key


def run(gather, env, model, **kwargs):
    from balatro_ai.ppo import OutcomeReservoir
    packet = env.reset()
    memory = OutcomeReservoir(env.num_envs, 4, 64, seed=3)
    out = []
    for _ in range(3):          # three rollouts: the returned packet starts the next one
        torch.manual_seed(11)
        packet, batch, episodes, stats, stake_counts = gather(env, packet, model, 24, 'cpu', None, memory, 'fp32',
                                                              reward_config=REWARD, pack=True, **kwargs)
        out.append((batch, episodes, stats, stake_counts))
    return out


def test_split_collection_records_what_single_collection_records():
    from balatro_ai.train import collect, collect_split
    single, split = batches(6)
    model = FirstLegal()
    a = run(collect, single, model)
    b = run(collect_split, split, model)
    ended = 0
    for (batch_a, ep_a, stats_a, counts_a), (batch_b, ep_b, stats_b, counts_b) in zip(a, b):
        same_batch(batch_a, batch_b)
        assert ep_a == ep_b
        np.testing.assert_array_equal(counts_a, counts_b)
        for key in ('decisions', 'meaningful_decisions', 'engine_steps', 'refusals', 'rebuild_errors', 'preview_calls',
                    'overflows', 'candidate_pruned', 'coverage', 'action_types', 'probability_support'):
            assert stats_a[key] == stats_b[key], key
        for key, value in stats_a['reward_components'].items():
            assert stats_b['reward_components'][key] == pytest.approx(value, abs=1e-5)
        ended += len(ep_a)
    assert ended >= 2


def test_the_overlap_changes_nothing():
    from balatro_ai.train import collect_split
    _, first = batches(6)
    _, second = batches(6)
    model = Varied()
    threaded = run(collect_split, first, model, overlap=True)
    plain = run(collect_split, second, model, overlap=False)
    for (batch_a, ep_a, stats_a, counts_a), (batch_b, ep_b, stats_b, counts_b) in zip(threaded, plain):
        same_batch(batch_a, batch_b)
        assert ep_a == ep_b
        np.testing.assert_array_equal(counts_a, counts_b)
