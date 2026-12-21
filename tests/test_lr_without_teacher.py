"""A run without a teacher trains at the config's `lr`, and a restart with another `lr` in its config trains at
that one, whatever rate the saved optimizer carried (checkpoint.load_checkpoint). The Yellow specialist trained from
zero (12-05) relies on it: the old main line's fixed 7.5e-5 first, then the pinned quarter step 4.4e-6 that the
specialist converted from the general model ends on. (With a teacher the rate is steered by balatro_ai/distill.py.)"""
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
MAINLINE = dict(free_moves=False, exhaustive_preview=True, lookahead_samples=2)


def smoke_config(**extra):
    cfg = json.loads((ROOT / 'configs' / 'smoke.json').read_text(encoding='utf-8'))
    cfg.update(curriculum=False, inspect_every=0, eval_every=0, print_every=0, **MAINLINE, **extra)
    return cfg


def saved_rate(run):
    state = torch.load(run / 'checkpoints' / 'latest.pt', map_location='cpu', weights_only=False)
    return state['optimizer']['param_groups'][0]['lr'], state['progress']['effective_optimizer']['lr']


def test_without_a_teacher_a_restart_trains_at_the_rate_its_config_gives(tmp_path):
    from balatro_ai import train
    run = tmp_path / 'run'
    # distill_coef 0 with a teacher named, as the from-zero run's config has it: no teacher is loaded
    first = tmp_path / 'first.json'
    first.write_text(json.dumps(smoke_config(lr=7.5e-5, distill_coef=0.0, teacher_checkpoint='not-there.pt',
                                             distill_lr_min=4.4e-6, distill_lr_max=4.4e-6)), encoding='utf-8')
    train.main(['--config', str(first), '--run', str(run), '--updates', '1'])
    assert saved_rate(run) == (7.5e-5, 7.5e-5)                    # the pin of the lines with a teacher is not read
    cut = tmp_path / 'cut.json'
    cut.write_text(json.dumps(smoke_config(lr=4.4e-6, distill_coef=0.0)), encoding='utf-8')
    train.main(['--config', str(cut), '--run', str(run), '--resume', 'auto', '--updates', '2'])
    assert saved_rate(run) == (4.4e-6, 4.4e-6)                    # over the 7.5e-5 the saved optimizer carried
    rows = [json.loads(r) for r in (run / 'metrics.jsonl').read_text(encoding='utf-8').splitlines() if r.strip()]
    assert [r['update'] for r in rows] == [1, 2, 3]
