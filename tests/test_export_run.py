import hashlib
from contextlib import contextmanager, nullcontext
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import zipfile

import pytest
import torch


PROJECT = Path(__file__).resolve().parents[1]


def exporter():
    script = PROJECT/'scripts/export_run.py'
    assert script.exists(), 'portable exporter is not implemented'
    spec = importlib.util.spec_from_file_location('portable_export_test', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checkpoint_bytes(update=7):
    stream = io.BytesIO()
    torch.save(dict(format_version=1, model={'weight':torch.tensor([update], dtype=torch.float32)},
                    optimizer={}, schema={'schema_version':3, 'candidates':64},
                    config={'width':128, 'layers':3, 'heads':4, 'device':'cuda', 'score_prior':4.,
                            'num_envs':512, 'horizon':32, 'precision':'fp32'},
                    progress={'update':update, 'steps':update*16384, 'stakes':[1], 'train':{'wins':0}},
                    source_revision='fixture-source', torch_version='2.11.0+cu128'), stream)
    return stream.getvalue()


@pytest.fixture
def repository(tmp_path):
    root = tmp_path/'repo'
    root.mkdir()
    for directory in ('balatro_ai', 'native', 'scripts', 'tests', 'docs'):
        shutil.copytree(PROJECT/directory, root/directory,
                        ignore=shutil.ignore_patterns('__pycache__', 'target', 'measurements', '*.pyc'))
    for name in ('README.md', 'pyproject.toml', 'THIRD_PARTY_NOTICES.md', 'START_DASHBOARD.cmd'):
        shutil.copyfile(PROJECT/name, root/name)
    # During RED these new files are intentionally absent; the tested module itself must fail first.
    for name in ('scripts/export_run.py', 'scripts/bootstrap_portable_windows.ps1', 'docs/MIGRATION.zh-CN.md'):
        if not (root/name).exists():
            (root/name).write_text('not yet implemented', encoding='utf-8')
    (root/'configs').mkdir()
    (root/'configs/universal.json').write_text('{"stale":true}', encoding='utf-8')
    run = root/'runs/universal'
    (run/'checkpoints').mkdir(parents=True)
    checkpoint = checkpoint_bytes()
    (run/'checkpoints/latest.pt').write_bytes(checkpoint)
    (run/'latest.json').write_text(json.dumps({'status':'running', 'pid':321, 'update':9, 'timestamp':1234}), encoding='utf-8')
    (run/'public_view.json').write_text('{"phase":"playing"}', encoding='utf-8')
    (run/'evaluation.json').write_text('{"checkpoint_update":6,"wins":0}', encoding='utf-8')
    (run/'metrics.jsonl').write_text(''.join(json.dumps({'update':i})+'\n' for i in range(20))+'{"partial":', encoding='utf-8')
    forbidden = ['.venv/secret.txt', '.git/config', 'vendor/engine/private.txt',
                 'runtime/target/cache.bin', 'native/target/cache.bin', 'credentials.json',
                 'configs/credentials.json', 'scripts/private_key.pem', 'docs/secrets.txt',
                 'runs/other/checkpoints/latest.pt', 'runs/universal/trainer.lock',
                 'runs/universal/control.json', 'runs/universal/huge-episodes.jsonl', 'dist/older.zip']
    for name in forbidden:
        path = root/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'not-for-export')
    wheel = root/'runtime/wheels/balatro_native-0.1.0-cp312-abi3-win_amd64.whl'
    wheel.parent.mkdir(parents=True)
    with zipfile.ZipFile(wheel, 'w') as archive:
        archive.writestr('balatro_native/balatro_native.pyd', b'fixture, not an executable wheel')
        archive.writestr('balatro_native-0.1.0.dist-info/WHEEL', 'Wheel-Version: 1.0\nTag: cp312-abi3-win_amd64\n')
        archive.writestr('balatro_native-0.1.0.dist-info/METADATA', 'Name: balatro-native\nVersion: 0.1.0\n')
    return root, wheel, checkpoint, forbidden


def test_exports_only_selected_run_and_marks_destination_as_not_running(repository):
    module = exporter()
    root, wheel, checkpoint, forbidden = repository
    report = module.export_run(root, output='dist/portable.zip', native_wheel=wheel, log_tail_bytes=64)
    with zipfile.ZipFile(root/'dist/portable.zip') as archive:
        names = set(archive.namelist())
        assert 'runs/universal/checkpoints/latest.pt' in names
        assert all(name not in names for name in forbidden)
        assert not any(name.startswith(('vendor/', '.git/', '.venv/', 'native/target/', 'dist/')) for name in names)
        assert not any(name.endswith(('trainer.lock', 'control.json')) for name in names)
        assert 'balatro_ai/experiments/fixtures/candidate_cases.json' in names
        assert 'THIRD_PARTY_NOTICES.md' in names
        assert 'scripts/bootstrap_portable_windows.ps1' in names
        assert archive.read('runs/universal/checkpoints/latest.pt') == checkpoint
        status = json.loads(archive.read('runs/universal/latest.json'))
        assert status['status'] == 'stopped' and status['pid'] is None and status['portable_snapshot'] is True
        assert status['update'] == 7  # Original latest.json was at update 9; checkpoint is authoritative.
        assert json.loads(archive.read('runs/universal/snapshot/latest.source.json'))['status'] == 'running'
        assert 'runs/universal/evaluation.json' not in names  # No pending evaluation is activated on resume.
        assert 'runs/universal/snapshot/evaluation.json' in names
        lines = archive.read('runs/universal/snapshot/metrics.tail.jsonl').splitlines()
        assert lines and all(json.loads(line)['update'] >= 16 for line in lines)
        cfg = json.loads(archive.read('configs/universal.json'))
        assert cfg == report['checkpoint']['config'] and 'stale' not in cfg
        assert b'configs/universal.json' in archive.read('START_TRAINING.cmd')
        assert b'runs/universal' in archive.read('START_TRAINING.cmd')
        assert report['checkpoint']['sha256'] == hashlib.sha256(checkpoint).hexdigest()
        assert report['checkpoint']['update'] == 7
        assert report['run'] == 'runs/universal'
        for name, item in report['files'].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == item['sha256']
    assert json.loads((root/'runs/universal/latest.json').read_text())['status'] == 'running'
    assert (root/'runs/universal/trainer.lock').read_bytes() == b'not-for-export'


def test_checkpoint_hash_and_archive_use_same_bytes_while_original_is_replaced(repository, monkeypatch):
    module = exporter()
    root, wheel, old, _ = repository
    checkpoint = root/'runs/universal/checkpoints/latest.pt'
    original = module._open_readonly
    opens = []

    @contextmanager
    def replace_while_open(path):
        with original(path) as stream:
            if Path(path) == checkpoint:
                opens.append(path)
                staged = checkpoint.with_suffix('.new')
                staged.write_bytes(checkpoint_bytes(99))
                os.replace(staged, checkpoint)
            yield stream

    monkeypatch.setattr(module, '_open_readonly', replace_while_open)
    report = module.export_run(root, output='dist/race.zip', native_wheel=wheel)
    assert len(opens) == 1 and report['checkpoint']['update'] == 7
    assert torch.load(checkpoint, weights_only=False)['progress']['update'] == 99
    with zipfile.ZipFile(root/'dist/race.zip') as archive:
        packed = archive.read(report['checkpoint']['path'])
        assert packed == old
        assert hashlib.sha256(packed).hexdigest() == report['checkpoint']['sha256']


@pytest.mark.parametrize('abort_read', [False, True])
def test_read_handle_does_not_block_atomic_checkpoint_replacement(tmp_path, abort_read):
    module = exporter()
    assert callable(getattr(module, '_open_readonly', None)), 'delete-sharing reader is not implemented'
    checkpoint = tmp_path/'latest.pt'
    checkpoint.write_bytes(b'old checkpoint')
    replacement = tmp_path/'replacement.pt'
    replacement.write_bytes(b'new checkpoint')
    expectation = pytest.raises(RuntimeError, match='consumer failed') if abort_read else nullcontext()
    with expectation:
        with module._open_readonly(checkpoint) as stream:
            os.replace(replacement, checkpoint)
            assert stream.read() == b'old checkpoint'
            with pytest.raises(io.UnsupportedOperation):
                stream.write(b'must stay read-only')
            if abort_read:
                raise RuntimeError('consumer failed')
    assert checkpoint.read_bytes() == b'new checkpoint'
    assert set(tmp_path.iterdir()) == {checkpoint}


@pytest.mark.skipif(os.name != 'nt', reason='Windows read-only attributes are independent of ACL permissions')
def test_readonly_source_attributes_survive_reader_cleanup(tmp_path):
    module = exporter()
    source = tmp_path/'readonly.py'
    source.write_bytes(b'unchanged source')
    source.chmod(stat.S_IREAD)
    attributes = source.stat().st_file_attributes
    try:
        with module._open_readonly(source) as stream:
            assert stream.read() == b'unchanged source'
        assert source.stat().st_file_attributes == attributes
        assert set(tmp_path.iterdir()) == {source}
    finally:
        source.chmod(stat.S_IWRITE)


def test_extracted_package_can_be_verified_and_reexported_without_git(repository, tmp_path):
    module = exporter()
    root, wheel, _, _ = repository
    first = module.export_run(root, output='dist/first.zip', native_wheel=wheel)
    extracted = tmp_path/'unpacked'
    with zipfile.ZipFile(root/'dist/first.zip') as archive:
        archive.extractall(extracted)
    assert not (extracted/'.git').exists()
    assert module.verify_extracted(extracted)['checkpoint']['sha256'] == first['checkpoint']['sha256']
    # Verification must work before installing torch into the new venv.
    verified = subprocess.run([sys.executable, '-S', str(extracted/'scripts/export_run.py'),
                               '--root', str(extracted), '--verify-only'], capture_output=True, text=True)
    assert verified.returncode == 0, verified.stderr
    again = subprocess.run([sys.executable, str(extracted/'scripts/export_run.py'), '--root', str(extracted),
                            '--output', 'dist/again.zip'], capture_output=True, text=True)
    assert again.returncode == 0, again.stderr
    with zipfile.ZipFile(extracted/'dist/again.zip') as archive:
        second = json.loads(archive.read('PORTABLE_MANIFEST.json'))
        assert second['checkpoint']['sha256'] == first['checkpoint']['sha256']
        assert 'dist/first.zip' not in archive.namelist()


@pytest.mark.parametrize(('run', 'output'), [
    ('runs/../outside', 'dist/a.zip'), ('runs/../../outside', 'dist/a.zip'),
    ('runs\\..\\outside', 'dist/a.zip'), ('/outside', 'dist/a.zip'),
    ('runs/universal', 'balatro_ai/self.zip'), ('runs/universal', 'dist/../scripts/self.zip'),
])
def test_untrusted_paths_and_output_inside_source_are_rejected(repository, run, output):
    module = exporter()
    root, wheel, _, _ = repository
    with pytest.raises(ValueError):
        module.export_run(root, run=run, output=output, native_wheel=wheel)


def test_export_rejects_source_symlinks(repository, tmp_path):
    module = exporter()
    root, wheel, _, _ = repository
    secret = tmp_path/'secret.py'
    secret.write_text('SECRET = 1', encoding='utf-8')
    link = root/'balatro_ai/leak.py'
    try:
        link.symlink_to(secret)
    except OSError as exc:
        if os.name == 'nt' and getattr(exc, 'winerror', None) == 1314:
            pytest.skip('Windows account has no symlink privilege; exporter never needs this privilege')
        raise
    with pytest.raises(ValueError, match='symlink|outside'):
        module.export_run(root, output='dist/link.zip', native_wheel=wheel)


def test_export_rejects_missing_required_fixture_without_leaving_an_archive(repository):
    module = exporter()
    root, wheel, _, _ = repository
    (root/'balatro_ai/experiments/fixtures/candidate_cases.json').unlink()
    with pytest.raises(ValueError, match='required|complete|fixture'):
        module.export_run(root, output='dist/missing.zip', native_wheel=wheel)
    assert not (root/'dist/missing.zip').exists()


def test_verifier_rejects_tampered_source_and_unsafe_manifest_path(repository, tmp_path):
    module = exporter()
    root, wheel, _, _ = repository
    module.export_run(root, output='dist/verify.zip', native_wheel=wheel)
    extracted = tmp_path/'verify'
    with zipfile.ZipFile(root/'dist/verify.zip') as archive:
        archive.extractall(extracted)
    source = extracted/'balatro_ai/train.py'
    saved = source.read_bytes()
    source.write_bytes(saved+b'\nchanged = True\n')
    with pytest.raises(ValueError, match='hash|integrity|size'):
        module.verify_extracted(extracted)
    source.write_bytes(saved)
    manifest = json.loads((extracted/'PORTABLE_MANIFEST.json').read_text())
    manifest['files']['../outside'] = dict(sha256='0'*64, bytes=0)
    (extracted/'PORTABLE_MANIFEST.json').write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='path|outside'):
        module.verify_extracted(extracted)


def test_wheel_is_required_and_must_be_the_declared_windows_native_wheel(repository):
    module = exporter()
    root, wheel, _, _ = repository
    bad = root/'runtime/wheels/balatro_native-0.1.0-cp312-abi3-linux_x86_64.whl'
    shutil.copyfile(wheel, bad)
    with pytest.raises(ValueError, match='Windows|wheel|win_amd64'):
        module.export_run(root, output='dist/wrong.zip', native_wheel=bad)
    wheel.unlink()
    with pytest.raises(ValueError, match='Windows|wheel|win_amd64'):
        module.export_run(root, output='dist/absent.zip')
