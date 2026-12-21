"""paper/scripts/hyperparameters.py: the settings the final model was trained with, read from the training log
of its last update, written as a table for the appendix."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('hyperparameters', ROOT / 'paper/scripts/hyperparameters.py')
hp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hp)

RECORD = {'update': 3496, 'model_parameters': 4108038,
          'effective_optimizer': {'lr': 7.5e-5, 'eps': 1e-5, 'weight_decay': 0.001, 'fused': True},
          'distill': {'lr': 4.4e-6, 'coef': 0.0},
          'config': {'num_envs': 8192, 'horizon': 128, 'minibatch': 2048, 'epochs': 1, 'layers': 6, 'width': 256,
                     'heads': 4, 'gamma': 1.0, 'gae_lambda': 0.98, 'clip_ratio': 0.2, 'value_coef': 16.0,
                     'outcome_coef': 0.1, 'entropy_coef': 0.01, 'max_grad_norm': 0.5, 'candidates': 64,
                     'exact_top': 48, 'lookahead_samples': 2, 'progress_reward_scale': 0.5,
                     'progress_reward_power': 2, 'archive_every': 4, 'max_steps': 1500, 'precision': 'bf16',
                     'outcome_states_per_episode': 4, 'outcome_samples_per_update': 1024,
                     'phase_advantage_norm': True, 'async_learn': True, 'seed': 20261201,
                     'distill_lr_min': 4.4e-6, 'distill_lr_max': 4.4e-6, 'lr': 7.5e-5, 'distill_lr_high': 3e-4,
                     'distill_teacher_win_rate': 0.1058, 'distill_window': 32, 'distill_wean_updates': 128,
                     'distill_kl_start': 0.011, 'distill_kl_end': 0.004}}


def test_values_come_from_the_record():
    v = hp.values(RECORD)
    assert v['decisions_per_update'] == 8192 * 128
    assert v['optimiser_steps_per_update'] == 8192 * 128 // 2048 == 512
    assert v['learning_rate'] == 4.4e-6
    assert v['parameters'] == 4108038 and v['eps'] == 1e-5 and v['weight_decay'] == 0.001


def test_a_learning_rate_that_was_not_fixed_is_refused():
    record = json.loads(json.dumps(RECORD))
    record['config']['distill_lr_max'] = 1.2e-4
    try:
        hp.values(record)
    except ValueError:
        return
    raise AssertionError('the table states a fixed rate; a steered one must not pass')


def test_table_states_the_main_settings():
    text = hp.table(hp.values(RECORD))
    for needle in ('AdamW', '$10^{-5}$', '0.001', '2{,}048', '512', '$4.4 \\times 10^{-6}$', '16', '0.1',
                   '0.01', '0.5', '0.98', '0.2', '64', '48', '1{,}500', '4{,}108{,}038', 'tab:hyperparameters'):
        assert needle in text, needle


def test_committed_table_is_current():
    record = hp.record()
    assert (ROOT / 'paper/data/hyperparameters.tex').read_text(encoding='utf-8') == hp.table(hp.values(record))
