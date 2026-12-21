"""The settings the final model was trained with, as a table for the appendix.

    python paper/scripts/hyperparameters.py

Reads the training log record of update 3,496 (runs/gold/deck-general-quarter/metrics.jsonl: the run's
config, the optimiser as built, the parameter count) and, for the student's first 363 updates, the
distillation settings of the same config with the controller constants of balatro_ai/distill.py, checked
against paper/data/lineage.json. Writes paper/data/hyperparameters.tex. Nothing is played or trained.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / 'runs/gold/deck-general-quarter/metrics.jsonl'
LAST = 3496
OUT = ROOT / 'paper/data/hyperparameters.tex'
KL_LR_BOUNDS = (1e-5, 1.2e-4)          # distill.py defaults, in force from update 234 to 2,375 (lineage S3, G1-G7)


def record(path: Path = LOG, update: int = LAST) -> dict:
    for line in open(path, encoding='utf-8'):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get('update') == update and 'config' in r:
            return r
    raise ValueError(f'update {update} not in {path}')


def values(r: dict) -> dict:
    c = r['config']
    if c['distill_lr_min'] != c['distill_lr_max'] or r['distill']['lr'] != c['distill_lr_max']:
        raise ValueError('the learning rate was not fixed at this update')
    decisions = c['num_envs'] * c['horizon']
    return {**c, 'update': r['update'], 'parameters': r['model_parameters'], 'eps': r['effective_optimizer']['eps'],
            'weight_decay': r['effective_optimizer']['weight_decay'], 'learning_rate': r['distill']['lr'],
            'decisions_per_update': decisions, 'optimiser_steps_per_update': decisions // c['minibatch'] * c['epochs']}


def num(n: float) -> str:
    return f'{n:,}'.replace(',', '{,}')


def power(x: float) -> str:
    mantissa, exponent = f'{x:.1e}'.split('e')
    mantissa = mantissa.rstrip('0').rstrip('.')
    return f'$10^{{{int(exponent)}}}$' if mantissa == '1' else f'${mantissa} \\times 10^{{{int(exponent)}}}$'


def table(v: dict) -> str:
    low, high = KL_LR_BOUNDS
    rows = [
        ('\\multicolumn{2}{l}{\\emph{Final recipe (student, updates 2{,}375 to 3{,}496)}}', None),
        ('Network', f"pre-norm entity transformer, {v['layers']} layers, width {v['width']}, {v['heads']} heads; "
                    f"{num(v['parameters'])} parameters"),
        ('Optimiser', f"AdamW ($\\beta_1 = 0.9$, $\\beta_2 = 0.999$), $\\epsilon = {power(v['eps']).strip('$')}$, "
                      f"weight decay {v['weight_decay']}; gradient norm clipped at {v['max_grad_norm']}; "
                      f"{v['precision']} arithmetic"),
        ('Learning rate', f"{power(v['learning_rate'])}, fixed"),
        ('Batch', f"{num(v['num_envs'])} games $\\times$ {v['horizon']} steps = {num(v['decisions_per_update'])} "
                  f"decisions per update; one pass in minibatches of {num(v['minibatch'])}, "
                  f"{v['optimiser_steps_per_update']} optimiser steps per update"),
        ('Collection', 'overlaps learning: update $k$ learns from data collected with the weights after update $k-1$'),
        ('PPO', f"clip ratio {v['clip_ratio']}; $\\gamma = {v['gamma']:g}$, GAE $\\lambda = {v['gae_lambda']}$; "
                'advantages normalised separately for play and build decisions, forced moves left out'),
        ('Loss weights', f"policy 1, value {v['value_coef']:g}, win probability {v['outcome_coef']}, "
                         f"entropy bonus {v['entropy_coef']}"),
        ('Win-probability targets', f"final outcomes of completed games: up to {v['outcome_states_per_episode']} "
                                    f"states kept per game, {num(v['outcome_samples_per_update'])} per update"),
        ('Progress reward', f"scale {v['progress_reward_scale']}, power {v['progress_reward_power']} "
                            '(Appendix~\\ref{app:system})'),
        ('Candidates', f"at most {v['candidates']} per decision; {v['exact_top']} plays scored exactly after a "
                       f"joker-aware ranking; {v['lookahead_samples']} sampled hands per build feature"),
        ('Game length', f"at most {num(v['max_steps'])} decisions"),
        ('Snapshots', f"every {v['archive_every']} updates; the final model averages the weights of the four "
                      'at updates 3{,}484 to 3{,}496'),
        ('\\multicolumn{2}{l}{\\emph{Student before the fixed learning rate (updates 0 to 2{,}375)}}', None),
        ('Pull to the teacher', f"$\\lambda = \\max(0, 1 - w / {v['distill_teacher_win_rate']})$, $w$ the student's "
                                f"win rate in its training games over the last {v['distill_window']} updates; "
                                f"$\\lambda$ times (KL from the teacher's move distribution over legal moves "
                                f"$+ {v['value_coef']:g} \\cdot \\tfrac12$ squared value difference "
                                f"$+ {v['outcome_coef']} \\cdot$ KL of the win outputs)"),
        ('Rate before weaning', f"{power(v['lr'])} $+ ({power(v['distill_lr_high']).strip('$')} - "
                                       f"{power(v['lr']).strip('$')})(1 - w / {v['distill_teacher_win_rate']})$"),
        ('Weaning', f"from update 234, $\\lambda$ falls linearly to 0 over {v['distill_wean_updates']} updates"),
        ('KL controller', 'after each update the rate is multiplied by 0.9 if the measured KL exceeded 1.5 times '
                          'the target and by 1.1 if it was below two thirds of it, within '
                          f"{power(low)} to {power(high)}; the target falls from {v['distill_kl_start']} to "
                          f"{v['distill_kl_end']} during weaning and then stays at {v['distill_kl_end']}"),
    ]
    lines = ['\\begin{table}[ht]', '\\centering', '\\small',
             '\\begin{tabular}{@{}p{3.6cm}p{11.4cm}@{}}', '\\toprule', 'Setting & Value \\\\', '\\midrule']
    for name, value in rows:
        if value is None:
            lines.append(f'{name} \\\\')
        else:
            lines.append(f'{name} & {value} \\\\')
    lines += ['\\bottomrule', '\\end{tabular}',
              '\\caption{Training settings of the final model, read from the training log of its last update. '
              "Learning rates, batches and recipe changes of earlier segments, the teacher's included, are in "
              'Table~\\ref{tab:segments}.}',
              '\\label{tab:hyperparameters}', '\\end{table}', '']
    return '\n'.join(lines)


def check_lineage() -> None:
    segments = {s['id']: s for s in json.loads((ROOT / 'paper/data/lineage.json').read_text(encoding='utf-8'))['segments']}
    if 'bounds 1e-5 to 1.2e-4' not in segments['G1']['learning_rate']:
        raise ValueError('the KL controller bounds differ from the lineage record')


def main() -> None:
    check_lineage()
    OUT.write_text(table(values(record())), encoding='utf-8')
    print(f'{OUT.relative_to(ROOT)} from update {LAST}')


if __name__ == '__main__':
    main()
