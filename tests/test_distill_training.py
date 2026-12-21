"""The trainer with a teacher (balatro_ai/distill.py, config teacher_checkpoint): each update it
updates the student's rolling training win rate, sets lambda and the learning rate from it, logs
them, and keeps them in the checkpoint's progress so a restart goes on from there."""
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def _config(tmp_path, name, **extra):
    cfg = json.loads((ROOT / 'configs' / 'smoke.json').read_text(encoding='utf-8'))
    cfg.update(curriculum=False, inspect_every=0, eval_every=0, print_every=0, **extra)
    path = tmp_path / f'{name}.json'
    path.write_text(json.dumps(cfg), encoding='utf-8')
    return path


def _train(tmp_path, run, updates, name, resume=False, **extra):
    from balatro_ai import train
    args = ['--config', str(_config(tmp_path, name, **extra)), '--run', str(run), '--updates', str(updates)]
    train.main(args + (['--resume', 'auto'] if resume else []))
    return run / 'checkpoints' / 'latest.pt'


def test_distillation_run_logs_its_schedule_and_resumes_it(tmp_path):
    teacher = _train(tmp_path, tmp_path / 'teacher', 1, 'teacher')
    distill = dict(teacher_checkpoint=str(teacher), distill_coef=1.0, distill_teacher_win_rate=0.1,
                   distill_lr_high=3e-4, lr=1e-4, seed=99)
    run = tmp_path / 'student'
    latest = _train(tmp_path, run, 2, 'student', **distill)
    rows = [json.loads(line) for line in (run / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(rows) == 2
    for row in rows:
        assert row['ppo']['distill_kl'] >= 0 and row['ppo']['distill_coef'] == 1.0
        # No game is won in a few smoke steps: the student is at 0 against the teacher's 10%.
        assert row['distill']['coef'] == 1.0 and row['distill']['lr'] == 3e-4
    state = torch.load(latest, map_location='cpu', weights_only=False)
    assert all(group['lr'] == 3e-4 for group in state['optimizer']['param_groups'])
    assert len(state['progress']['distill']['window']) == 2
    _train(tmp_path, run, 1, 'student', resume=True, **distill)
    state = torch.load(latest, map_location='cpu', weights_only=False)
    assert state['progress']['update'] == 3
    assert len(state['progress']['distill']['window']) == 3


def test_without_a_teacher_nothing_about_distillation_is_logged(tmp_path):
    run = tmp_path / 'plain'
    _train(tmp_path, run, 1, 'plain')
    row = json.loads((run / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()[0])
    assert 'distill' not in row and 'distill_kl' not in row['ppo']


def test_weaning_starts_from_the_scores_and_lowers_lambda_each_update(tmp_path):
    teacher = _train(tmp_path, tmp_path / 'teacher', 1, 'teacher')
    track = tmp_path / 'track.json'
    track.write_text(json.dumps({'snapshots': {'64': {'win_rate': 0.15}, '96': {'win_rate': 0.142}}}), encoding='utf-8')
    distill = dict(teacher_checkpoint=str(teacher), distill_coef=1.0, distill_teacher_win_rate=0.1,
                   distill_lr_high=3e-4, lr=1e-4, seed=99, distill_wean_track=str(track), distill_wean_updates=4,
                   distill_teacher_score=0.14, distill_wean_margin=0.01, distill_kl_start=0.011, distill_kl_end=0.004,
                   distill_lr_min=1e-5, distill_lr_max=1.2e-4)
    run = tmp_path / 'student'
    latest = _train(tmp_path, run, 2, 'student', **distill)
    rows = [json.loads(line) for line in (run / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [row['distill']['coef'] for row in rows] == [0.75, 0.5]
    assert rows[0]['distill']['wean_from'] == 0 and rows[0]['distill']['lr'] == 1.2e-4   # lr_high capped at lr_max
    assert rows[1]['distill']['last_kl'] == rows[1]['ppo']['kl']
    _train(tmp_path, run, 1, 'student', resume=True, **distill)
    state = torch.load(latest, map_location='cpu', weights_only=False)
    assert state['progress']['distill']['wean_done'] == 3 and state['progress']['distill']['coef'] == 0.25


def test_weaning_starts_from_the_training_win_rate_without_any_score(tmp_path, monkeypatch):
    # 12-04: with distill_wean_gate the student is let go once its rolling training win rate reaches
    # that share of the teacher's; no scoring point is needed (there is no track file here).
    from balatro_ai import distill as distill_module
    monkeypatch.setattr(distill_module, 'window_win_rate', lambda state, episodes, size: 0.08)
    teacher = _train(tmp_path, tmp_path / 'teacher', 1, 'teacher')
    distill = dict(teacher_checkpoint=str(teacher), distill_coef=1.0, distill_teacher_win_rate=0.1,
                   distill_lr_high=2e-4, lr=1e-4, seed=99, distill_wean_track=str(tmp_path / 'none.json'),
                   distill_wean_updates=4, distill_wean_gate=0.75, distill_teacher_score=0.14,
                   distill_kl_start=0.011, distill_kl_end=0.004, distill_lr_min=1e-5, distill_lr_max=1.2e-4)
    run = tmp_path / 'student'
    _train(tmp_path, run, 2, 'student', **distill)
    rows = [json.loads(line) for line in (run / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [row['distill']['wean_by'] for row in rows] == ['gate', 'gate']
    # The gate gave lambda 0.2 (1 - 0.08 / 0.1); it falls by a quarter of that per update.
    assert [round(row['distill']['coef'], 6) for row in rows] == [0.15, 0.1]
    assert rows[0]['distill']['wean_from'] == 0
