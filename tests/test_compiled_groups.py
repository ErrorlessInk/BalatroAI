"""The compiled learner in length groups (12-04, the author: "试一下" after "最近更新算瓶颈吗").

The learner is what limits the 12x512 student's speed (89 s of a 91 s update). The compiled learner
(``compile_learner``) needs fixed shapes, so the plain learner's length classes (``length_classes``, sizes
chosen by the data) cannot go through it. ``equal_length_classes`` gives fixed shapes instead: the minibatch's
rows sorted by entity count and cut into equal parts, each padded to its longest row rounded up to a multiple.

The first compile of a shape traces Python code while the background collection (async_learn) runs the
policy; on 12-04 that once failed with "module is not installed as a submodule". ``COMPILE_LOCK`` keeps the two
apart: the learner holds it through a forward pass whose shapes it has not run yet, collection through each
policy pass."""
import threading
import time

import numpy as np
import pytest
import torch

from balatro_ai.model import ActorCritic, to_tensors
from balatro_ai.performance import COMPILE_LOCK, equal_length_classes, make_optimizer

SPEC = dict(global_dim=8, entity_count=9, entity_dim=6, candidate_dim=12, candidates=5, schema_version=1, action_version=2)


def test_equal_classes_split_the_rows_by_length_into_equal_parts():
    lengths = torch.tensor([3, 9, 4, 4, 12, 7, 1, 30, 5, 5, 2, 6])
    classes = equal_length_classes(lengths, 3, 4)
    assert [len(rows) for rows, _ in classes] == [4, 4, 4]
    assert sorted(torch.cat([rows for rows, _ in classes]).tolist()) == list(range(12))
    # The shortest rows first; a class's bound is its longest row rounded up to the multiple.
    assert [sorted(lengths[rows].tolist()) for rows, _ in classes] == [[1, 2, 3, 4], [4, 5, 5, 6], [7, 9, 12, 30]]
    assert [bound for _, bound in classes] == [4, 8, 32]


def test_ties_keep_the_minibatchs_order_and_one_group_keeps_every_row_in_place():
    lengths = torch.tensor([5, 5, 5, 5, 1, 1])
    (a, _), (b, _) = equal_length_classes(lengths, 2, 8)
    assert a.tolist() == [4, 5, 0] and b.tolist() == [1, 2, 3]
    (rows, bound), = equal_length_classes(torch.tensor([3, 9, 4, 17]), 1, 8)
    assert rows.tolist() == [0, 1, 2, 3] and bound == 24


def test_rows_that_do_not_divide_into_equal_parts_are_refused():
    with pytest.raises(ValueError, match='equal'):
        equal_length_classes(torch.arange(1, 11), 4, 8)


def _blocked(then):
    """Whether ``then()`` waits while another thread holds the lock (it must finish once released)."""
    held, release, done = threading.Event(), threading.Event(), threading.Event()

    def holder():
        with COMPILE_LOCK:
            held.set()
            release.wait(5)
    t = threading.Thread(target=holder)
    t.start()
    held.wait(5)
    worker = threading.Thread(target=lambda: (then(), done.set()))
    worker.start()
    waited = not done.wait(.3)
    release.set()
    worker.join(5)
    t.join(5)
    assert done.is_set()
    return waited


def rollout(n=64, seed=0):
    rng = np.random.default_rng(seed)
    ent = np.zeros((n, 9, 6), np.float32)
    for i, k in enumerate(rng.integers(1, 10, n)):
        ent[i, :k, 0] = 1
        ent[i, :k, 1] = rng.integers(1, 40, k)
        ent[i, :k, 2:] = rng.normal(size=(k, 4))
    cand = np.zeros((n, 5, 12), np.float32)
    cand[:, :, 1:7] = -1
    cand[:, :, 7:] = rng.normal(size=(n, 5, 5))
    cand[:, 4] = 0
    mask = np.ones((n, 5), np.uint8)
    mask[:, 4] = 0
    meta = np.zeros((n, 8), np.float32)
    meta[::2, 0] = 1
    return to_tensors(dict(entities=ent, candidates=cand, meta=meta, mask=mask,
                           **{'global': rng.normal(size=(n, 8)).astype(np.float32)}), compact=False)


def test_a_collection_policy_pass_waits_while_the_learner_compiles():
    from balatro_ai.train import forward_in_chunks
    model = ActorCritic(SPEC, width=16, layers=1, heads=2)
    frames = {k: v.numpy() for k, v in rollout(8).items()}
    assert _blocked(lambda: forward_in_chunks(model, frames, torch.device('cpu'), 'fp32', 0))


class Recorder(torch.nn.Module):
    """Stands in for the compiled learner (``_orig_mod`` like torch.compile's wrapper): runs the model and
    records, per call, the entity-list shape and whether this thread held the lock."""

    def __init__(self, model):
        super().__init__()
        self._orig_mod = model
        self.calls = []

    def forward(self, obs, **kwargs):
        self.calls.append((tuple(obs['entities'].shape[:2]), COMPILE_LOCK._is_owned()))
        return self._orig_mod(obs, **kwargs)


def _train_with_recorder(monkeypatch, groups, minibatch=16, epochs=2):
    from balatro_ai import ppo
    obs = rollout()
    torch.manual_seed(3)
    model = ActorCritic(SPEC, width=32, layers=2, heads=4)
    recorder = Recorder(model)
    monkeypatch.setattr(ppo, 'learner_module', lambda m, cfg: recorder)
    cfg = dict(minibatch=minibatch, epochs=epochs, target_kl=1e9, length_groups=groups, compile_learner=True)
    g = torch.Generator().manual_seed(9)
    n = len(obs['mask'])
    actions, old_logp = torch.randint(0, 4, (n,), generator=g), torch.full((n,), -1.3)
    adv, ret, out = torch.randn(n, generator=g), torch.randn(n, generator=g), torch.full((n,), float('nan'))
    metrics = ppo.optimize(model, make_optimizer(model, dict(lr=1e-3)), obs, actions, old_logp, adv, ret, out, cfg)
    return recorder.calls, metrics


def test_a_compiled_step_runs_equal_groups_of_fixed_shapes(monkeypatch):
    calls, metrics = _train_with_recorder(monkeypatch, 2)
    assert metrics['compiled_learner'] == 1 and metrics['length_groups'] == 2
    assert len(calls) == 2 * 2 * (64 // 16)                       # two groups per step, 4 steps, 2 epochs
    assert {rows for (rows, _), _ in calls} == {8}
    assert all(bound % 8 == 0 for (_, bound), _ in calls)


def test_the_learner_holds_the_lock_only_on_steps_with_a_shape_it_has_not_run(monkeypatch):
    calls, _ = _train_with_recorder(monkeypatch, 2)
    seen, flags = set(), []
    for step in zip(calls[0::2], calls[1::2]):                   # the two groups of one step
        shapes, locked = {shape for shape, _ in step}, {flag for _, flag in step}
        assert locked == {bool(shapes - seen)}, (shapes, locked)
        seen |= shapes
        flags += locked
    assert any(flags) and not all(flags)


def test_a_compiled_step_whose_rows_do_not_split_evenly_runs_in_one_group(monkeypatch):
    calls, metrics = _train_with_recorder(monkeypatch, 3, minibatch=16, epochs=1)
    assert {rows for (rows, _), _ in calls} == {16}
