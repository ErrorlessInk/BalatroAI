"""Which updates the remote evaluation loop scores (experiments/avg_track_loop.py)."""


def test_an_update_is_due_when_its_four_snapshots_exist_and_it_is_not_scored():
    from balatro_ai.experiments.avg_track_loop import due_updates
    archived = {736, 752, 768, 784, 800, 816, 832}
    assert due_updates(archived, done=set(), every=32, start=736) == [800, 832]
    assert due_updates(archived, done={'800'}, every=32, start=736) == [832]
    # u768 lacks u720 here; u864 has no snapshot yet.
    assert due_updates(archived | {864}, done={'800', '832'}, every=32, start=736) == []
    assert due_updates(archived | {848, 864}, done={'800', '832'}, every=32, start=736) == [864]


def test_updates_before_the_start_are_left_alone():
    from balatro_ai.experiments.avg_track_loop import due_updates
    archived = set(range(640, 900, 16))
    assert due_updates(archived, done=set(), every=32, start=800) == [800, 832, 864, 896]


def test_with_prune_the_loop_removes_what_its_scores_no_longer_need(tmp_path, monkeypatch):
    import json
    from balatro_ai.experiments import avg_track_loop, mainline_track
    from balatro_ai.experiments import average_weights
    archive = tmp_path / 'run' / 'checkpoints' / 'archive'
    archive.mkdir(parents=True)
    for u in range(6160, 6288, 16):
        (archive / f'u{u}.pt').write_bytes(b'x')
    out = tmp_path / 'eval'
    out.mkdir()
    (out / 'track.json').write_text(json.dumps(dict(snapshots={'6208': {}, '6240': {}})), encoding='utf-8')

    def fake_score(argv):
        u = argv[argv.index('--only') + 1]
        track = json.loads((out / 'track.json').read_text(encoding='utf-8'))
        track['snapshots'][u] = {}
        (out / 'track.json').write_text(json.dumps(track), encoding='utf-8')

    monkeypatch.setattr(avg_track_loop, 'below_normal_priority', lambda: None)
    monkeypatch.setattr(average_weights, 'average', lambda parts, target: open(target, 'wb').close())
    monkeypatch.setattr(avg_track_loop, 'score_point', fake_score)
    avg_track_loop.main(['--run', str(tmp_path / 'run'), '--output', str(out), '--start', '6208', '--once', '--prune'])
    left = sorted(int(p.stem[1:]) for p in archive.glob('u*.pt'))
    assert left == [6256, 6272], left


def test_each_point_is_scored_in_a_child_process_that_gives_its_memory_back(monkeypatch):
    """12-02 on the laptop: scored in the loop's own process, a point left 3 GB of memory held
    between points; the laptop student could not start again for want of it."""
    import subprocess
    import sys
    from balatro_ai.experiments import avg_track_loop
    seen = []
    monkeypatch.setattr(subprocess, 'run', lambda command, check: seen.append((command, check)))
    avg_track_loop.score_point(['--archive', 'a', '--only', '64'])
    assert seen == [([sys.executable, '-m', 'balatro_ai.experiments.mainline_track', '--archive', 'a', '--only', '64'], True)]
