"""Archived snapshots the main line's scoring no longer needs (experiments/prune_archive.py)."""
import json

from balatro_ai.experiments.prune_archive import main, removable


def test_a_snapshot_goes_only_when_every_point_it_belongs_to_is_scored():
    archived = range(6160, 6400, 16)
    # Points (multiples of 32) use u-48, u-32, u-16 and u; 6208, 6240 and 6272 are scored.
    gone = removable(archived, {6208, 6240, 6272}, keep_every=128)
    # 6160 belongs to 6208 only; 6176 to 6208; 6192 to 6208 and 6240; 6224 to 6240 and 6272;
    # 6240 to 6240, 6272 (scored) -- all scored; 6256 to 6272 and 6304 (not scored): kept.
    assert gone == [6160, 6176, 6192, 6208, 6224, 6240]
    assert 6256 not in gone and 6272 not in gone


def test_milestones_and_unscored_snapshots_stay():
    archived = range(6400, 6656, 16)
    scored = set(range(6432, 6600, 32))
    gone = removable(archived, scored, keep_every=128)
    assert 6400 not in gone and 6528 not in gone          # multiples of 128
    assert all(s + 48 <= 6592 or s in (6560, 6576) for s in gone)
    assert 6640 not in gone and 6624 not in gone          # their points are not scored yet


def test_kept_snapshots_stay_evenly_spaced_within_a_budget():
    from balatro_ai.experiments.prune_archive import kept_interval
    # A run from u6144: 128-update spacing while that keeps at most 40 milestones, then 256, 512...
    assert kept_interval(6144, 6144 + 128 * 30, 128, 40) == 128
    assert kept_interval(6144, 6144 + 128 * 60, 128, 40) == 256
    assert kept_interval(6144, 6144 + 128 * 200, 128, 40) == 1024
    archived = range(6160, 6144 + 128 * 60 + 16, 16)
    scored = set(range(6208, 6144 + 128 * 60 - 64, 32))
    gone = set(removable(archived, scored, keep_every=128, budget=40))
    kept_old = [s for s in archived if s not in gone and s < 6144 + 128 * 60 - 128]
    # What stays of the scored past is every 256th update: evenly spread, at most the budget.
    assert kept_old == [s for s in archived if s % 256 == 0 and s < 6144 + 128 * 60 - 128]
    assert len(kept_old) <= 40


def test_nothing_is_removed_without_apply(tmp_path):
    archive = tmp_path / 'run' / 'checkpoints' / 'archive'
    archive.mkdir(parents=True)
    for u in range(6160, 6288, 16):
        (archive / f'u{u}.pt').write_bytes(b'x' * 10)
    track = tmp_path / 'eval'
    track.mkdir()
    (track / 'track.json').write_text(json.dumps(dict(snapshots={'6208': {}, '6240': {}})), encoding='utf-8')
    gone = main(['--run', str(tmp_path / 'run'), '--track', str(track)])
    assert gone and all((archive / f'u{u}.pt').exists() for u in gone)
    main(['--run', str(tmp_path / 'run'), '--track', str(track), '--apply'])
    assert not any((archive / f'u{u}.pt').exists() for u in gone)
    assert (archive / 'u6272.pt').exists()
