"""The queue runner reads its plan again before each step, so a step added while it runs is not left for later."""
import json
import sys

from balatro_ai.experiments import queue_runner

# A step module that records its name and, the first time, puts a new step at the front of the plan.
STEP = '''
import json, sys
from pathlib import Path
plan_path, name = Path(sys.argv[1]), sys.argv[2]
with open('order.txt', 'a') as f:
    f.write(name + '\\n')
if name == 'a':
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    plan.insert(0, {'name': 'inserted', 'module': 'step_mod', 'args': [str(plan_path), 'inserted']})
    plan_path.write_text(json.dumps(plan), encoding='utf-8')
'''


def write_plan(tmp_path, names):
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps([{'name': n, 'module': 'step_mod', 'args': [str(plan), n]} for n in names]),
                    encoding='utf-8')
    return plan


def test_step_added_to_the_front_runs_next(tmp_path, monkeypatch):
    (tmp_path / 'step_mod.py').write_text(STEP, encoding='utf-8')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('PYTHONPATH', str(tmp_path))
    plan = write_plan(tmp_path, ['a', 'c'])
    queue_runner.main([str(plan)])
    assert (tmp_path / 'order.txt').read_text().split() == ['a', 'inserted', 'c']
    state = json.loads(plan.with_suffix('.state.json').read_text(encoding='utf-8'))
    assert {name: s['exit_code'] for name, s in state.items()} == {'a': 0, 'inserted': 0, 'c': 0}


def test_completed_steps_are_skipped_on_a_new_start(tmp_path, monkeypatch):
    (tmp_path / 'step_mod.py').write_text(STEP, encoding='utf-8')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('PYTHONPATH', str(tmp_path))
    plan = write_plan(tmp_path, ['b', 'c'])
    plan.with_suffix('.state.json').write_text(json.dumps({'b': {'status': 'completed', 'exit_code': 0}}),
                                               encoding='utf-8')
    queue_runner.main([str(plan)])
    assert (tmp_path / 'order.txt').read_text().split() == ['c']


def test_a_failed_step_ends_the_run(tmp_path, monkeypatch):
    (tmp_path / 'step_mod.py').write_text(STEP + '\nif name == "b": sys.exit(3)\n', encoding='utf-8')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('PYTHONPATH', str(tmp_path))
    plan = write_plan(tmp_path, ['b', 'c'])
    try:
        queue_runner.main([str(plan)])
    except SystemExit as e:
        assert e.code == 3
    else:
        raise AssertionError('the runner should stop at the failed step')
    assert (tmp_path / 'order.txt').read_text().split() == ['b']
