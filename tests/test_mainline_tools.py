"""Main-line tooling: periodic immutable snapshots, the lineage launcher and deepening surgery."""
import json
from pathlib import Path

import torch
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _config(tmp_path, **extra):
    cfg = json.loads((ROOT / 'configs' / 'smoke.json').read_text(encoding='utf-8'))
    cfg.update(curriculum=False, inspect_every=0, eval_every=0, print_every=0, **extra)
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(cfg), encoding='utf-8')
    return path


def _train(tmp_path, run, updates, **extra):
    from balatro_ai import train
    train.main(['--config', str(_config(tmp_path, **extra)), '--run', str(run), '--updates', str(updates)])
    return run / 'checkpoints' / 'latest.pt'


def test_archive_every_keeps_immutable_snapshots(tmp_path):
    run = tmp_path / 'run'
    _train(tmp_path, run, 4, archive_every=2)
    archive = run / 'checkpoints' / 'archive'
    assert sorted(p.name for p in archive.glob('*.pt')) == ['u2.pt', 'u4.pt']
    for update in (2, 4):
        state = torch.load(archive / f'u{update}.pt', map_location='cpu', weights_only=False)
        assert state['progress']['update'] == update


def test_mainline_records_each_segment_and_its_changes(tmp_path):
    from balatro_ai.experiments import mainline
    parent = _train(tmp_path, tmp_path / 'parent', 1)
    run = tmp_path / 'main'
    first = tmp_path / 'first.json'
    first.write_text(json.dumps(dict(archive_every=1, save_every=1)), encoding='utf-8')
    assert mainline.main(['--run', str(run), '--parent', str(parent), '--overrides', str(first), '--updates', '2']) == 0
    second = tmp_path / 'second.json'
    second.write_text(json.dumps(dict(lr=0.0001)), encoding='utf-8')
    assert mainline.main(['--run', str(run), '--overrides', str(second), '--updates', '1', '--note', 'lr']) == 0
    segments = json.loads((run / 'lineage.json').read_text(encoding='utf-8'))['segments']
    assert [(s['from_update'], s['to_update'], s['exit_code']) for s in segments] == [(1, 3, 0), (3, 4, 0)]
    assert segments[0]['changed']['archive_every'] == [None, 1]
    # A later segment records only what it changed against the checkpoint it resumed.
    assert segments[1]['changed'] == {'lr': [0.0003, 0.0001]}
    assert segments[1]['note'] == 'lr'
    assert sorted(p.name for p in (run / 'checkpoints' / 'archive').glob('*.pt')) == ['u2.pt', 'u3.pt', 'u4.pt']
    latest = torch.load(run / 'checkpoints' / 'latest.pt', map_location='cpu', weights_only=False)
    assert latest['config']['lr'] == 0.0001 and latest['progress']['update'] == 4


def test_mainline_stop_writes_a_fresh_control_command(tmp_path):
    from balatro_ai.experiments import mainline
    run = tmp_path / 'main'
    run.mkdir()
    assert mainline.main(['--run', str(run), '--stop']) == 0
    command = json.loads((run / 'control.json').read_text(encoding='utf-8'))
    assert command['command'] == 'stop' and command['requested_at'] > 0


def test_deepening_surgery_is_exactly_function_preserving_and_resumes(tmp_path):
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.env import NativeEnv
    from balatro_ai.experiments import surgery
    from balatro_ai.model import to_tensors
    source = _train(tmp_path, tmp_path / 'shallow', 2)
    target = tmp_path / 'deep.pt'
    state = surgery.widen(source, target, overrides={'layers': 3})
    record = state['progress']['surgery'][-1]
    assert record['layers'] == [1, 3] and record['function_preserving']
    old, old_state = load_model_checkpoint(source)
    new, new_state = load_model_checkpoint(target)
    assert len(new.blocks) == 3 and new_state['config']['layers'] == 3
    cfg = old_state['config']
    env = NativeEnv(num_envs=8, num_threads=2, seed=5, stakes=[1], decks=cfg['decks'],
                    candidates=cfg['candidates'], preview_budget=cfg['preview_budget'])
    packet = env.reset()
    with torch.no_grad():
        for _ in range(6):
            obs = to_tensors(packet)
            a, b = old(obs), new(obs)
            for x, y in zip(a, b):
                assert torch.equal(x, y)
            packet = env.step(torch.multinomial(a[0].softmax(-1), 1).squeeze(1).numpy())
    # Inherited Adam moments follow their parameters to the new positions.
    names = [name for name, _ in new.named_parameters()]
    old_names = [name for name, _ in old.named_parameters()]
    old_slots = old_state['optimizer']['state']
    for old_index, name in enumerate(old_names):
        if old_index in old_slots:
            moved = new_state['optimizer']['state'][names.index(name)]
            assert torch.equal(moved['exp_avg'], old_slots[old_index]['exp_avg'])
    assert not any(names.index(name) in new_state['optimizer']['state'] for name in names if name.startswith('blocks.1.'))
    # The deepened checkpoint trains: resume it for one update with its own stored config.
    from balatro_ai import train
    deep_config = tmp_path / 'deep.json'
    deep_config.write_text(json.dumps(dict(new_state['config'], print_every=0)), encoding='utf-8')
    run = tmp_path / 'deep-run'
    train.main(['--config', str(deep_config), '--run', str(run), '--resume', str(target), '--updates', '1'])
    resumed = torch.load(run / 'checkpoints' / 'latest.pt', map_location='cpu', weights_only=False)
    assert resumed['progress']['update'] == 3
    assert any(bool(resumed['model'][f'blocks.{i}.out.weight'].abs().sum() > 0) for i in (1, 2))


def test_spread_stake_keeps_the_trained_stake_and_resumes_on_more_stakes(tmp_path):
    from balatro_ai import train
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.env import NativeEnv
    from balatro_ai.experiments import surgery
    from balatro_ai.model import to_tensors
    source = _train(tmp_path, tmp_path / 'white', 2)
    target = tmp_path / 'stakes.pt'
    state = surgery.spread_stake(source, target)
    assert state['progress']['surgery'][-1]['kind'] == 'spread_stake'
    old, old_state = load_model_checkpoint(source)
    new, new_state = load_model_checkpoint(target)
    cfg = old_state['config']
    env = NativeEnv(num_envs=8, num_threads=2, seed=5, stakes=[1], decks=cfg['decks'],
                    candidates=cfg['candidates'], preview_budget=cfg['preview_budget'])
    obs = to_tensors(env.reset())
    with torch.no_grad():
        a, b = old(obs), new(obs)
        other = dict(obs, meta=obs['meta'].clone())
        other['meta'][:, 1] = 6
        other['global'] = obs['global'].clone()
        other['global'][:, surgery.STAKE_COLUMN] = 6 / 8
        c = new(other)
    legal = obs['mask']
    # Unchanged on the trained stake (up to folding one input column into the bias) ...
    assert torch.allclose(a[0][legal], b[0][legal], atol=1e-4) and torch.allclose(a[1], b[1], atol=1e-4)
    # ... and at launch every other stake is played exactly like it.
    assert torch.equal(b[0][legal], c[0][legal]) and torch.equal(b[1], c[1]) and torch.equal(b[2], c[2])
    config = tmp_path / 'stakes.json'
    config.write_text(json.dumps(dict(new_state['config'], resume_stakes=[3, 1, 2], print_every=0)), encoding='utf-8')
    run = tmp_path / 'stakes-run'
    train.main(['--config', str(config), '--run', str(run), '--resume', str(target), '--updates', '2'])
    resumed = torch.load(run / 'checkpoints' / 'latest.pt', map_location='cpu', weights_only=False)
    assert resumed['progress']['stakes'] == [1, 2, 3]
    assert set(resumed['progress']['sample_by_stake']) <= {'1', '2', '3'}


def test_stake_weights_repeat_a_stake_in_the_sampling_list():
    from balatro_ai.train import weighted_stakes
    assert weighted_stakes([1, 2, 3], None) == [1, 2, 3]
    assert weighted_stakes([1, 2, 3], {'1': 2, '3': 3}) == [1, 1, 2, 3, 3, 3]
    for bad in ({'4': 1}, {'1': 0}, {'1': 1.5}):
        with pytest.raises(ValueError):
            weighted_stakes([1, 2, 3], bad)


def test_thread_scan_can_be_driven_by_a_trained_policy(tmp_path):
    """With --checkpoint the lanes are stepped by that policy (sampled), with its own options
    plus the ones under test; the heuristic policy stays the default."""
    import json
    from pathlib import Path
    from balatro_ai import train
    from balatro_ai.experiments import thread_scan
    cfg = json.loads((Path(__file__).resolve().parents[1] / 'configs' / 'smoke.json').read_text(encoding='utf-8'))
    cfg.update(curriculum=False, inspect_every=0, eval_every=0, print_every=0, free_moves=False,
               exhaustive_preview=True, lookahead_samples=2)
    (tmp_path / 'config.json').write_text(json.dumps(cfg), encoding='utf-8')
    train.main(['--config', str(tmp_path / 'config.json'), '--run', str(tmp_path / 'run'), '--updates', '1'])
    out = tmp_path / 'scan.json'
    thread_scan.main(['--output', str(out), '--threads', '2', '--envs', '8', '--warmup', '2', '--steps', '3',
                      '--checkpoint', str(tmp_path / 'run' / 'checkpoints' / 'latest.pt'), '--device', 'cpu',
                      '--options', '{"lookahead_samples": 0}'])
    result = json.loads(out.read_text(encoding='utf-8'))
    assert result['policy'] == 'checkpoint'
    assert result['options'] == dict(free_moves=False, exhaustive_preview=True, lookahead_samples=0)
    assert result['rows'][0]['decisions'] == 24 and result['rows'][0]['env_dps'] > 0
    thread_scan.main(['--output', str(out), '--threads', '2', '--envs', '8', '--warmup', '2', '--steps', '3'])
    assert json.loads(out.read_text(encoding='utf-8'))['policy'] == 'heuristic'


def test_blanking_sale_consequences_touches_only_joker_sales_in_the_named_phases():
    import numpy as np
    from balatro_ai.experiments.sell_whatif_phases import blank_sales
    candidates = np.ones((3, 4, 48), np.float32)
    candidates[:, :, 0] = [9, 9, 8, 0]                     # two joker sales, a purchase, a play
    meta = np.zeros((3, 8), np.float32)
    meta[:, 0] = [0, 3, 4]                                 # blind select, shop, pack
    packet = dict(candidates=candidates, meta=meta, mask=np.ones((3, 4), np.uint8))
    out = blank_sales(packet, [0, 4])
    assert (out['candidates'][[0, 2], :2, 40:45] == 0).all()           # sales, named phases
    assert (out['candidates'][[0, 2], :2, :40] == candidates[[0, 2], :2, :40]).all()
    assert (out['candidates'][[0, 2], :2, 45:] == 1).all()
    assert (out['candidates'][1] == candidates[1]).all()               # the shop is untouched
    assert (out['candidates'][:, 2:] == candidates[:, 2:]).all()       # so is everything that is not a sale
    assert (candidates[:, :, 40:45] == 1).all() and out['mask'] is packet['mask']   # the input is not changed


def test_each_blanking_environment_blanks_only_its_own_phases():
    """Built one after another for different phase sets, the wrappers must not stack."""
    import numpy as np
    from balatro_ai.experiments import sell_whatif_phases

    class Lanes:
        def step(self, actions):
            candidates = np.ones((2, 1, 48), np.float32)
            candidates[:, :, 0] = 9
            meta = np.zeros((2, 8), np.float32)
            meta[:, 0] = [0, 2]
            return dict(candidates=candidates, meta=meta)

        reset_fixed = step
    first = sell_whatif_phases.blanking_env(Lanes, [0])
    second = sell_whatif_phases.blanking_env(Lanes, [2])
    assert first().step(None)['candidates'][:, 0, 40].tolist() == [0., 1.]
    assert second().step(None)['candidates'][:, 0, 40].tolist() == [1., 0.]
    assert second().reset_fixed(None)['candidates'][:, 0, 40].tolist() == [1., 0.]


def test_removing_sales_takes_joker_sales_off_the_offer_in_the_named_phases_only():
    import numpy as np
    from balatro_ai.experiments.sell_whatif_phases import remove_sales
    candidates = np.ones((3, 4, 48), np.float32)
    candidates[:, :, 0] = [9, 9, 8, 0]
    meta = np.zeros((3, 8), np.float32)
    meta[:, 0] = [0, 3, 4]
    mask = np.array([[1, 1, 1, 0], [1, 1, 1, 1], [1, 0, 0, 0]], np.uint8)
    out = remove_sales(dict(candidates=candidates, meta=meta, mask=mask), [0, 4])
    assert out['mask'].tolist() == [[0, 0, 1, 0],        # blind select: the two sales are gone
                                    [1, 1, 1, 1],        # shop: untouched
                                    [1, 0, 0, 0]]        # pack: a sale that is the only legal action stays
    assert out['candidates'] is candidates and mask[0].tolist() == [1, 1, 1, 0]


def test_averaging_checkpoints_means_the_weights_and_keeps_the_last_ones_settings(tmp_path):
    """Float weights are averaged; integer buffers, config and schema come from the last checkpoint."""
    import torch
    from balatro_ai.experiments.average_weights import average
    base = dict(format_version=1, schema=dict(v=7), progress=dict(update=1))
    a = dict(base, config=dict(lr=1.), model={'w': torch.tensor([1., 3.]), 'count': torch.tensor([5])})
    b = dict(base, config=dict(lr=2.), model={'w': torch.tensor([3., 7.]), 'count': torch.tensor([9])},
             progress=dict(update=2))
    torch.save(a, tmp_path / 'a.pt')
    torch.save(b, tmp_path / 'b.pt')
    out = average([tmp_path / 'a.pt', tmp_path / 'b.pt'], tmp_path / 'mean.pt')
    saved = torch.load(tmp_path / 'mean.pt', map_location='cpu', weights_only=False)
    assert saved['model']['w'].tolist() == [2., 5.] and saved['model']['count'].tolist() == [9]
    assert saved['config'] == dict(lr=2.) and saved['progress']['update'] == 2
    assert saved['averaged_from'] == ['a.pt', 'b.pt'] and out['model']['w'].dtype == torch.float32
    assert 'optimizer' not in saved                      # an average is for evaluation, not for resuming
    import pytest
    c = dict(base, config=dict(lr=2.), model={'w': torch.tensor([1., 2., 3.]), 'count': torch.tensor([1])})
    torch.save(c, tmp_path / 'c.pt')
    with pytest.raises(ValueError):
        average([tmp_path / 'a.pt', tmp_path / 'c.pt'], tmp_path / 'bad.pt')


def test_averaging_across_a_critic_split_averages_the_critic_over_the_snapshots_that_have_it(tmp_path):
    """A critic split off mid-window (surgery --separate-critic) exists only in the later snapshots."""
    from balatro_ai.experiments.average_weights import average
    base = dict(format_version=1, schema=dict(v=7), progress=dict(update=1), config=dict(separate_critic=True))
    before = dict(base, model={'w': torch.tensor([1.]), 'critic.w': None})
    del before['model']['critic.w']
    after1 = dict(base, model={'w': torch.tensor([3.]), 'critic.w': torch.tensor([10.])})
    after2 = dict(base, model={'w': torch.tensor([5.]), 'critic.w': torch.tensor([20.])})
    for name, state in (('u0', before), ('u1', after1), ('u2', after2)):
        torch.save(state, tmp_path / f'{name}.pt')
    out = average([tmp_path / f'u{i}.pt' for i in range(3)], tmp_path / 'mean.pt')
    assert out['model']['w'].tolist() == [3.] and out['model']['critic.w'].tolist() == [15.]
    # The privileged value head (surgery --privileged-value) is added mid-window the same way.
    for name, extra in (('p0', {}), ('p1', {'privileged_hand.2.weight': torch.tensor([2.])}),
                        ('p2', {'privileged_hand.2.weight': torch.tensor([4.])})):
        torch.save(dict(base, model={'w': torch.tensor([1.]), **extra}), tmp_path / f'{name}.pt')
    out = average([tmp_path / f'p{i}.pt' for i in range(3)], tmp_path / 'pmean.pt')
    assert out['model']['privileged_hand.2.weight'].tolist() == [3.]
    # Only those additions may be missing: a missing actor weight is still an error.
    odd = dict(base, model={'critic.w': torch.tensor([1.])})
    torch.save(odd, tmp_path / 'odd.pt')
    with pytest.raises(ValueError):
        average([tmp_path / 'odd.pt', tmp_path / 'u1.pt'], tmp_path / 'bad.pt')


def test_the_snapshot_tracker_can_score_on_another_stake(tmp_path, capsys):
    """--stake plays the fixed identities on that stake, records it, reports the change in blinds
    beaten against the previous snapshot, and refuses to mix stakes in one track."""
    import pytest
    from balatro_ai import train
    from balatro_ai.experiments import mainline_track
    cfg = json.loads((ROOT / 'configs' / 'smoke.json').read_text(encoding='utf-8'))
    cfg.update(curriculum=False, inspect_every=0, eval_every=0, print_every=0, archive_every=1)
    (tmp_path / 'config.json').write_text(json.dumps(cfg), encoding='utf-8')
    train.main(['--config', str(tmp_path / 'config.json'), '--run', str(tmp_path / 'run'), '--updates', '2'])
    archive = tmp_path / 'run' / 'checkpoints' / 'archive'
    arguments = ['--archive', str(archive), '--output', str(tmp_path / 'track'), '--episodes', '1', '--threads', '2',
                 '--device', 'cpu']
    track = mainline_track.main(arguments + ['--stake', '8'])
    assert track['stake'] == 8 and sorted(track['snapshots']) == ['1', '2']
    rows = [json.loads(line) for line in (tmp_path / 'track' / 'u2.episodes.jsonl').open(encoding='utf-8')]
    assert len(rows) == 15 and {row['stake'] for row in rows} == {8}
    assert 'stage vs previous' in capsys.readouterr().out
    with pytest.raises(SystemExit):
        mainline_track.main(arguments)                      # the same track on white: refused


def test_mainline_fresh_from_starts_a_new_random_network_with_the_teacher_config(tmp_path):
    from balatro_ai.experiments import mainline
    teacher = _train(tmp_path, tmp_path / "teacher", 1)
    run = tmp_path / "fresh"
    extra = tmp_path / "fresh.json"
    extra.write_text(json.dumps(dict(seed=1234, teacher_checkpoint=str(teacher))), encoding="utf-8")
    assert mainline.main(["--run", str(run), "--fresh-from", str(teacher), "--overrides", str(extra),
                          "--updates", "1", "--note", "distil"]) == 0
    old = torch.load(teacher, map_location="cpu", weights_only=False)
    new = torch.load(run / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False)
    assert new["progress"]["update"] == 1
    assert new["config"]["seed"] == 1234 and new["config"]["teacher_checkpoint"] == str(teacher)
    assert new["config"]["width"] == old["config"]["width"] and new["config"]["lr"] == old["config"]["lr"]
    assert any(not torch.equal(a, new["model"][k]) for k, a in old["model"].items())
    segment = json.loads((run / "lineage.json").read_text(encoding="utf-8"))["segments"][0]
    assert segment["fresh"] is True and segment["source"] == str(teacher) and segment["from_update"] == 0
    with pytest.raises(SystemExit):
        mainline.main(["--run", str(run), "--fresh-from", str(teacher)])


def test_the_snapshot_tracker_plays_the_same_games_in_groups(tmp_path):
    """--batch plays the identities a group at a time (author 12-04: the laptop's graphics card was full while
    scoring); every game ends as it does with all identities at once."""
    from balatro_ai import train
    from balatro_ai.experiments import mainline_track
    cfg = json.loads((ROOT / 'configs' / 'smoke.json').read_text(encoding='utf-8'))
    cfg.update(curriculum=False, inspect_every=0, eval_every=0, print_every=0, archive_every=1)
    (tmp_path / 'config.json').write_text(json.dumps(cfg), encoding='utf-8')
    train.main(['--config', str(tmp_path / 'config.json'), '--run', str(tmp_path / 'run'), '--updates', '1'])
    archive = tmp_path / 'run' / 'checkpoints' / 'archive'
    common = ['--archive', str(archive), '--episodes', '2', '--threads', '2', '--device', 'cpu', '--stake', '8']
    mainline_track.main(common + ['--output', str(tmp_path / 'whole')])
    mainline_track.main(common + ['--output', str(tmp_path / 'groups'), '--batch', '7'])
    keys = ('index_key', 'won', 'steps', 'ante', 'furthest_cleared', 'rounds', 'final_money', 'action_types')
    read = lambda name: [{k: row.get(k) for k in keys} for row in map(
        json.loads, (tmp_path / name / 'u1.episodes.jsonl').open(encoding='utf-8'))]
    whole, groups = read('whole'), read('groups')
    assert len(whole) == 30 and whole == groups
