"""The rules that keep a search run out of the laptop training's way (balatro_ai/planning/courtesy.py)."""
import importlib

import pytest

from balatro_ai.planning import courtesy


def test_a_deck_trainer_is_recognised_by_its_command_line():
    assert courtesy.is_deck_trainer(r'python.exe -u -m balatro_ai.train --config E:\x\runs\gold\deck-b_blue\config-u363.json')
    assert courtesy.is_deck_trainer('python -u -m balatro_ai.train --config runs/gold/deck-b_red/config.json')
    assert not courtesy.is_deck_trainer('python -m balatro_ai.train --config runs/gold/gold-main/config.json')
    assert not courtesy.is_deck_trainer('python -m balatro_ai.experiments.mainline --run runs/gold/deck-b_blue')


def test_the_queue_waits_when_its_log_ends_with_the_waiting_line(tmp_path):
    log = tmp_path / 'deck-specialists.log'
    assert courtesy.last_line(log) == '' and not courtesy.queue_is_waiting(log)
    log.write_text('12-02 18:36 deck specialists queue started\n12-02 18:40 b_blue: not enough free memory, waiting\n', encoding='utf-8')
    assert courtesy.queue_is_waiting(log)
    with log.open('a', encoding='utf-8') as f:
        f.write('update 480 steps 1  collection 6000/s  training 6000/s\n\n')
    assert courtesy.last_line(log).startswith('update 480') and not courtesy.queue_is_waiting(log)


def test_a_run_leaves_when_the_queue_waits_and_when_memory_is_short(tmp_path, monkeypatch):
    log = tmp_path / 'queue.log'
    log.write_text('b_blue: not enough free memory, waiting\n', encoding='utf-8')
    monkeypatch.setenv('SEARCH_QUEUE_LOG', str(log))
    module = importlib.reload(courtesy)
    try:
        monkeypatch.setattr(module, 'free_commit_gb', lambda: 20.)
        assert module.reason_to_leave() == 'the deck queue is waiting for memory'
        with pytest.raises(module.MemoryYield):
            module._checked[0] = 0.
            module.must_leave()
        # The queue no longer waits, but no deck trainer runs: still a reason to leave.
        log.write_text('update 1\n', encoding='utf-8')
        monkeypatch.setattr(module, 'deck_trainer_running', lambda: False)
        module._checked[0] = 0.
        assert module.reason_to_leave() == 'no deck trainer is running'
        monkeypatch.setattr(module, 'deck_trainer_running', lambda: True)
        module._checked[0] = 0.
        assert module.reason_to_leave() is None
        # Short memory is checked every time, whatever the queue says.
        monkeypatch.setattr(module, 'free_commit_gb', lambda: 0.9)
        assert 'commit memory free' in module.reason_to_leave()
    finally:
        monkeypatch.delenv('SEARCH_QUEUE_LOG')
        importlib.reload(courtesy)


def test_without_a_queue_log_only_memory_counts(monkeypatch):
    monkeypatch.setattr(courtesy, 'QUEUE_LOG', '')
    monkeypatch.setattr(courtesy, 'free_commit_gb', lambda: 20.)
    monkeypatch.setattr(courtesy, 'deck_trainer_running', lambda: False)
    assert courtesy.reason_to_leave() is None
    courtesy.must_leave()
