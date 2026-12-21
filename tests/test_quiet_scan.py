"""Pausing our own training runs around a measurement, and always resuming them."""
import json
import threading
import time

import pytest

from balatro_ai.experiments import quiet_scan


class FakeTrainer:
    """Follows control.json the way the trainer does: a newer pause or resume changes its status."""

    def __init__(self, run, status='running'):
        self.run = run
        run.mkdir(parents=True)
        self.write(status)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def write(self, status):
        (self.run / 'latest.json').write_text(json.dumps(dict(status=status)), encoding='utf-8')

    def loop(self):
        seen = None
        while not self.stop.wait(.01):
            try:
                command = json.loads((self.run / 'control.json').read_text(encoding='utf-8'))
            except (FileNotFoundError, json.JSONDecodeError):
                continue
            key = (command['requested_at'], command['command'])
            if key != seen and quiet_scan.status(self.run) in ('running', 'paused'):
                seen = key
                self.write('paused' if command['command'] == 'pause' else 'running')

    def close(self):
        self.stop.set()
        self.thread.join()


@pytest.fixture
def trainers(tmp_path):
    made = [FakeTrainer(tmp_path / 'a'), FakeTrainer(tmp_path / 'b'), FakeTrainer(tmp_path / 'idle', status='finished')]
    yield made
    for trainer in made:
        trainer.close()


def test_the_running_runs_are_paused_during_the_work_and_running_again_after(trainers, tmp_path):
    runs = [t.run for t in trainers] + [tmp_path / 'absent']
    during = quiet_scan.quiet(runs, lambda: [quiet_scan.status(run) for run in runs], timeout=5, poll=.01)
    assert during == ['paused', 'paused', 'finished', None]
    assert [quiet_scan.status(run) for run in runs] == ['running', 'running', 'finished', None]
    assert not (tmp_path / 'idle' / 'control.json').exists() and not (tmp_path / 'absent').exists()


def test_a_failing_measurement_still_resumes_the_runs(trainers):
    def work():
        raise ValueError('scan broke')
    with pytest.raises(ValueError):
        quiet_scan.quiet([t.run for t in trainers], work, timeout=5, poll=.01)
    assert [quiet_scan.status(t.run) for t in trainers] == ['running', 'running', 'finished']


def test_a_run_that_never_pauses_stops_the_measurement_and_everything_resumes(trainers):
    trainers[1].close()                      # this one no longer follows control.json
    called = []
    with pytest.raises(TimeoutError):
        quiet_scan.quiet([t.run for t in trainers], lambda: called.append(1), timeout=.3, poll=.01)
    assert not called
    assert quiet_scan.status(trainers[0].run) == 'running'
    assert json.loads((trainers[1].run / 'control.json').read_text(encoding='utf-8'))['command'] == 'resume'


def test_the_plan_runs_every_cell_between_pause_and_resume(trainers, tmp_path):
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps(dict(cells=[['--one'], ['--two']])), encoding='utf-8')
    seen = []

    def run_cell(arguments):
        seen.append((arguments, quiet_scan.status(trainers[0].run)))
        return 0
    quiet_scan.main(['--plan', str(plan), '--pause', str(trainers[0].run), '--timeout', '5'], run_cell=run_cell)
    assert seen == [(['--one'], 'paused'), (['--two'], 'paused')]
    log = plan.with_suffix('.log').read_text(encoding='utf-8')
    assert 'cell 1 exit 0' in log and 'cell 2 exit 0' in log and log.rstrip().endswith('QUIET SCAN DONE')
    assert quiet_scan.status(trainers[0].run) == 'running'
