"""Durable checkpoint replacement and the externally visible pause boundary."""
from argparse import Namespace
import errno
from pathlib import Path
import threading
import time

import pytest
import torch

import balatro_ai.checkpoint as checkpoint


def saved_generations(directory):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())

    def save(update):
        return checkpoint.save_checkpoint(directory, model, optimizer, {}, {}, {'update': update})

    save(0)
    save(1)
    return save


def block_replacement(monkeypatch, destination, *, failures=None, error=None):
    replace = checkpoint.os.replace
    original = destination.read_bytes()
    attempts, delays = [], []

    def blocked(source, target):
        if Path(target) == destination:
            attempts.append(Path(source))
            assert Path(source).is_file()
            assert destination.read_bytes() == original, 'the durable target must survive retries'
            if failures is None or len(attempts) <= failures:
                raise error or PermissionError(errno.EACCES, 'reader temporarily holds the target', str(target))
        return replace(source, target)

    def sleep(delay):
        delays.append(delay)
        assert len(delays) <= 10, 'replacement retries must be bounded'

    monkeypatch.setattr(checkpoint.os, 'replace', blocked)
    monkeypatch.setattr(time, 'sleep', sleep)
    return attempts, delays


@pytest.mark.parametrize('target', ['latest.pt', 'previous.pt'])
def test_checkpoint_retries_transient_reader_locks_without_losing_generations(tmp_path, monkeypatch, target):
    save = saved_generations(tmp_path)
    attempts, delays = block_replacement(monkeypatch, tmp_path/target, failures=2)
    latest = save(2)
    assert torch.load(latest, weights_only=False)['progress']['update'] == 2
    assert torch.load(tmp_path/'previous.pt', weights_only=False)['progress']['update'] == 1
    assert len(attempts) == 3 and len(set(attempts)) == 1
    assert len(delays) == 2 and all(0 < delay <= .25 for delay in delays)
    assert {path.name for path in tmp_path.iterdir()} == {'latest.pt', 'previous.pt'}


@pytest.mark.parametrize('target', ['latest.pt', 'previous.pt'])
def test_checkpoint_permanent_permission_failure_preserves_latest_and_cleans_staging(tmp_path, monkeypatch, target):
    save = saved_generations(tmp_path)
    durable = (tmp_path/'latest.pt').read_bytes()
    attempts, delays = block_replacement(monkeypatch, tmp_path/target)
    with pytest.raises(PermissionError):
        save(2)
    assert (tmp_path/'latest.pt').read_bytes() == durable
    assert torch.load(tmp_path/'latest.pt', weights_only=False)['progress']['update'] == 1
    assert 2 <= len(attempts) <= 10 and len(delays) == len(attempts)-1
    assert max(delays) <= .25 and sum(delays) <= 1.1
    assert {path.name for path in tmp_path.iterdir()} == {'latest.pt', 'previous.pt'}


def test_atomic_copy_retries_without_removing_its_source_or_old_destination(tmp_path, monkeypatch):
    source, destination = tmp_path/'source.pt', tmp_path/'destination.pt'
    source.write_bytes(b'new complete checkpoint')
    destination.write_bytes(b'old complete checkpoint')
    attempts, delays = block_replacement(monkeypatch, destination, failures=2)
    checkpoint.atomic_copy(source, destination)
    assert source.read_bytes() == destination.read_bytes() == b'new complete checkpoint'
    assert len(attempts) == 3 and len(delays) == 2
    assert set(tmp_path.iterdir()) == {source, destination}


def test_atomic_copy_permanent_failure_keeps_both_durable_files_and_cleans_temp(tmp_path, monkeypatch):
    source, destination = tmp_path/'source.pt', tmp_path/'destination.pt'
    source.write_bytes(b'new complete checkpoint')
    destination.write_bytes(b'old complete checkpoint')
    attempts, delays = block_replacement(monkeypatch, destination)
    with pytest.raises(PermissionError):
        checkpoint.atomic_copy(source, destination)
    assert source.read_bytes() == b'new complete checkpoint'
    assert destination.read_bytes() == b'old complete checkpoint'
    assert 2 <= len(attempts) <= 10 and len(delays) == len(attempts)-1
    assert set(tmp_path.iterdir()) == {source, destination}


def test_checkpoint_does_not_retry_other_io_failures(tmp_path, monkeypatch):
    save = saved_generations(tmp_path)
    attempts, delays = block_replacement(monkeypatch, tmp_path/'latest.pt',
                                        error=OSError(errno.EIO, 'permanent I/O error'))
    with pytest.raises(OSError) as failure:
        save(2)
    assert failure.value.errno == errno.EIO
    assert len(attempts) == 1 and not delays
    assert torch.load(tmp_path/'latest.pt', weights_only=False)['progress']['update'] == 1
    assert {path.name for path in tmp_path.iterdir()} == {'latest.pt', 'previous.pt'}


@pytest.mark.parametrize('fail_pause_save', [False, True])
def test_paused_status_is_published_only_after_the_current_update_is_durable(tmp_path, monkeypatch, fail_pause_save):
    pytest.importorskip('balatro_native')
    import balatro_ai.train as train

    cfg = dict(device='cpu', num_envs=1, num_threads=1, torch_threads=1, horizon=2,
               minibatch=2, width=8, layers=1, heads=2, epochs=1, candidates=23,
               preview_budget=0, max_steps=128, gamma=1., save_every=0, eval_every=0,
               inspect_every=0, print_every=0, curriculum=False, outcome_states_per_episode=0,
               universal_decks=False, decks=['b_red'], stakes=[1])
    stop = threading.Event()
    status = train.Status(tmp_path)
    update_status, replace = status.update, checkpoint.os.replace
    latest = tmp_path/'checkpoints'/'latest.pt'
    paused_snapshots = []

    def observe_status(**data):
        row = update_status(**data)
        if data.get('status') == 'running' and data.get('update') == 1:
            train.write_json(tmp_path/'control.json',
                             {'command': 'pause', 'requested_at': status.started_at+1})
        if data.get('status') == 'paused':
            durable = torch.load(latest, map_location='cpu', weights_only=False)
            paused_snapshots.append((row['update'], durable['progress']['update']))
            stop.set()
        return row

    def blocked_pause_save(source, target):
        if fail_pause_save and Path(target) == latest:
            candidate = torch.load(source, map_location='cpu', weights_only=False)
            if candidate['progress']['update'] == 1:
                raise PermissionError(errno.EACCES, 'persistent checkpoint lock', str(target))
        return replace(source, target)

    monkeypatch.setattr(status, 'update', observe_status)
    monkeypatch.setattr(checkpoint.os, 'replace', blocked_pause_save)
    monkeypatch.setattr(time, 'sleep', lambda _: None)
    args = Namespace(resume=None, updates=2, all_stakes=False)
    try:
        if fail_pause_save:
            with pytest.raises(PermissionError):
                train.main_loop(args, cfg, tmp_path, status, stop)
            assert not paused_snapshots
            assert status.data['status'] != 'paused'
            assert torch.load(latest, weights_only=False)['progress']['update'] == 0
        else:
            train.main_loop(args, cfg, tmp_path, status, stop)
            assert paused_snapshots == [(1, 1)]
            assert torch.load(latest, weights_only=False)['progress']['update'] == 1
    finally:
        status.close()
