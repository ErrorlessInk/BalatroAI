"""A rollout may be stored without its empty slot rows; everything read from it is unchanged."""
import numpy as np
import pytest
import torch

from balatro_ai.model import ActorCritic

SPEC = dict(global_dim=8, entity_count=5, entity_dim=6, candidate_dim=12,
            candidates=4, schema_version=1, action_version=2)


def same_bits(a, b):
    a, b = (np.ascontiguousarray(x.numpy() if isinstance(x, torch.Tensor) else x) for x in (a, b))
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a.view(np.int32), b.view(np.int32))


def example(rows=40, slots=7, features=5, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(rows, slots, features)).astype(np.float32)
    a[rng.random((rows, slots)) > 0.35] = 0
    a[3] = 0                               # a decision with nothing in any slot
    a[5, 2] = -0.0                         # negative zeros are data: kept bit for bit
    a[6, 4] = 0
    a[6, 4, 3] = np.nan                    # so is a lone NaN
    a[7] = 0
    a[7, 6, 1] = 2.5                       # occupied slots need not be a prefix
    return a


def test_rows_come_back_bit_for_bit_in_every_form_the_trainer_reads():
    from balatro_ai.sparse_rows import SparseRows
    a = example()
    dense = torch.from_numpy(a)
    packed = SparseRows.from_blocks([a[:13], a[13:14], a[14:]])
    assert len(packed) == 40 and tuple(packed.shape) == (40, 7, 5)
    assert packed[:] is packed and packed.to('cpu') is packed
    idx = torch.tensor([39, 0, 3, 3, 7, 5, 6, 21, 13, 14])
    assert same_bits(packed[idx], dense[idx])
    assert same_bits(packed[idx, :3], dense[idx, :3])
    assert same_bits(packed[idx, :99], dense[idx, :99])
    assert same_bits(packed[:, :, 0], dense[:, :, 0])
    assert same_bits(packed[:, :, 4], dense[:, :, 4])
    narrow = packed[:, :4]
    assert tuple(narrow.shape) == (40, 4, 5) and len(narrow) == 40
    assert same_bits(narrow[idx], dense[:, :4][idx])
    assert same_bits(narrow[idx, :6], dense[:, :4][idx, :6])
    assert same_bits(narrow[:, :, 1], dense[:, :4, 1])
    assert same_bits(narrow[:, :2][idx], dense[:, :2][idx])
    assert tuple(packed.shape) == (40, 7, 5)               # trimming made a view; the store is whole
    keep = torch.zeros(40, dtype=torch.bool)
    keep[[0, 3, 5, 6, 7, 20, 39]] = True
    part = packed[keep]
    assert len(part) == 7 and same_bits(part[torch.arange(7)], dense[keep])
    assert same_bits(part[:, :, 1], dense[keep][:, :, 1])
    assert same_bits(packed[torch.zeros(0, dtype=torch.long)], dense[:0])


def test_only_occupied_rows_are_stored():
    from balatro_ai.sparse_rows import SparseRows
    a = example()
    packed = SparseRows.from_blocks([a])
    occupied = int((a.view(np.int32) != 0).any(axis=2).sum())
    assert packed.data.shape == (occupied, 5)
    assert packed.nbytes < a.nbytes / 2


def test_reads_the_trainer_does_not_make_are_refused():
    from balatro_ai.sparse_rows import SparseRows
    packed = SparseRows.from_blocks([example()])
    with pytest.raises(TypeError):
        packed[3]
    with pytest.raises(TypeError):
        packed[:, 2]
    with pytest.raises(NotImplementedError):
        packed.to('cuda')
    with pytest.raises(ValueError):
        SparseRows.from_blocks([np.zeros((2, 300, 3), np.float32)])     # slots are stored in a byte


def test_whole_rollout_trimming_treats_packed_rows_like_dense_ones():
    from balatro_ai.performance import compact_observations
    from balatro_ai.sparse_rows import SparseRows
    entities = example(rows=30, slots=9, features=6, seed=2)
    entities[:, 6:] = 0                                    # nothing beyond slot 5 in the whole rollout
    inventory = example(rows=30, slots=12, features=8, seed=3)
    inventory[:, :, 6] = 0
    inventory[:, :4, 6] = 1                                # column 6 marks used inventory rows
    other = {'global': torch.zeros(30, 8), 'mask': torch.ones(30, 4, dtype=torch.bool)}
    dense = compact_observations({'entities': torch.from_numpy(entities), 'inventory': torch.from_numpy(inventory), **other})
    packed = compact_observations({'entities': SparseRows.from_blocks([entities]),
                                   'inventory': SparseRows.from_blocks([inventory]), **other})
    idx = torch.arange(30)
    for key in ('entities', 'inventory'):
        assert tuple(packed[key].shape) == tuple(dense[key].shape)
        assert same_bits(packed[key][idx], dense[key])
    assert tuple(dense['inventory'].shape) == (30, 4, 8)


class Changing:
    """Six lanes whose entities, candidates and rewards differ at every step."""

    def __init__(self):
        self.rng = np.random.default_rng(4)

    def packet(self):
        n = 6
        entities = np.zeros((n, 5, 6), np.float32)
        for lane, count in enumerate(self.rng.integers(1, 6, n)):
            entities[lane, :count, 0] = 1
            entities[lane, :count, 1] = self.rng.integers(1, 50, count)
            entities[lane, :count, 2:] = self.rng.normal(size=(count, 4))
        candidates = np.zeros((n, 4, 12), np.float32)
        candidates[:, :2, 1:7] = -1
        candidates[:, 0, 2] = 0
        candidates[:, 1, 2] = 1
        candidates[:, :2, 7:] = self.rng.normal(size=(n, 2, 5))
        return dict(entities=entities, candidates=candidates, mask=np.tile([1, 1, 0, 0], (n, 1)),
                    **{'global': self.rng.normal(size=(n, 8)).astype(np.float32)})

    def step(self, actions):
        return {**self.packet(), 'rewards': self.rng.normal(size=6).astype(np.float32),
                'terminated': np.zeros(6, bool), 'truncated': np.zeros(6, bool), 'final_observations': {},
                'episodes': [], 'stats': {'decisions': 6}}


def rollout_and_update(pack):
    from balatro_ai.train import collect, learn
    torch.manual_seed(7)
    model = ActorCritic(SPEC, width=32, layers=1, heads=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    env = Changing()
    torch.manual_seed(9)
    _, batch, *_ = collect(env, env.packet(), model, 5, 'cpu', pack=pack)
    torch.manual_seed(11)
    metrics = learn(model, optimizer, batch, dict(epochs=2, minibatch=7))
    return batch, metrics, [p.detach().clone() for p in model.parameters()]


def test_a_packed_rollout_holds_the_same_data_and_trains_exactly_like_the_dense_one():
    from balatro_ai.sparse_rows import SparseRows
    dense_batch, dense_metrics, dense_weights = rollout_and_update(pack=False)
    packed_batch, packed_metrics, packed_weights = rollout_and_update(pack=True)
    every = torch.arange(30)
    for key, value in dense_batch['obs'].items():
        stored = packed_batch['obs'][key]
        if key in ('entities', 'candidates'):
            assert isinstance(stored, SparseRows) and isinstance(value, torch.Tensor)
            assert same_bits(stored[every], value)
        else:
            assert torch.equal(stored, value)
    for key in ('actions', 'old_logp', 'rewards', 'values', 'next_values'):
        assert torch.equal(dense_batch[key], packed_batch[key])
    assert dense_metrics == packed_metrics
    assert all(torch.equal(a, b) for a, b in zip(dense_weights, packed_weights))
