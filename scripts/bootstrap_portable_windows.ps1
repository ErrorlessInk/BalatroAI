param(
    [ValidateSet('cu128', 'cpu')][string]$TorchBuild = 'cu128',
    [string]$Python = ''
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$PortableRoot = Split-Path -Parent $PSScriptRoot
Set-Location $PortableRoot

function Check-PortableExit([string]$What) {
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit $LASTEXITCODE)" }
}
function Invoke-PortableCommand([string]$Executable, [string[]]$Arguments, [string]$What) {
    & $Executable @Arguments
    Check-PortableExit $What
}

if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT) {
    throw 'This bundle contains a Windows x86-64 native wheel.'
}
if (!(Test-Path -LiteralPath 'PORTABLE_MANIFEST.json')) {
    throw 'Extract a complete export_run.py portable ZIP into a new directory first.'
}
if ($Python) {
    $PortableBasePython = & $Python -c 'import sys; print(sys.executable)'
    Check-PortableExit 'Selected Python detection'
} else {
    if (!(Get-Command py -ErrorAction SilentlyContinue)) {
        throw 'Install Python 3.13 x64 or provide -Python with an existing Python >=3.12 executable.'
    }
    $PortableBasePython = & py -3.13 -c 'import sys; print(sys.executable)'
    Check-PortableExit 'Python 3.13 detection (use -Python to select another supported interpreter)'
}
$PortableBasePython = ([string]$PortableBasePython).Trim()
Invoke-PortableCommand $PortableBasePython @('-c', "import sys,struct; assert sys.platform == 'win32' and sys.version_info >= (3,12) and struct.calcsize('P') == 8, 'Windows x64 Python >=3.12 is required'") 'Python platform check'
Invoke-PortableCommand $PortableBasePython @('scripts/export_run.py', '--root', $PortableRoot, '--verify-only') 'Portable file integrity verification'
$PortableManifest = Get-Content -LiteralPath 'PORTABLE_MANIFEST.json' -Raw -Encoding UTF8 | ConvertFrom-Json
$PortableRun = Join-Path $PortableRoot $PortableManifest.run
foreach ($Name in @('trainer.lock', 'control.json')) {
    if (Test-Path -LiteralPath (Join-Path $PortableRun $Name)) {
        throw "The destination already has $Name. Use a fresh extraction directory; this script does not touch an existing trainer."
    }
}
$PortableVenv = Join-Path $PortableRoot '.venv'
if (Test-Path -LiteralPath $PortableVenv) {
    throw 'The destination .venv already exists. Extract into a new directory; an old or copied venv will not be reused or deleted.'
}
Invoke-PortableCommand $PortableBasePython @('-m', 'venv', $PortableVenv) 'New isolated virtual environment creation'
$PortablePython = Join-Path $PortableVenv 'Scripts/python.exe'
$TorchIndex = "https://download.pytorch.org/whl/$TorchBuild"
Invoke-PortableCommand $PortablePython @('-m', 'pip', 'install', '--disable-pip-version-check', '--no-cache-dir', 'torch==2.11.0', '--index-url', $TorchIndex) 'Pinned PyTorch 2.11.0 installation'
Invoke-PortableCommand $PortablePython @('-m', 'pip', 'install', '--disable-pip-version-check', '--no-cache-dir', 'numpy>=2,<3', 'pytest>=8,<10') 'Python runtime and test dependencies'
$JackdawWheel = 'https://github.com/TylerFlar/jackdaw-balatro/releases/download/v0.3.2/jackdaw-0.3.2-cp312-abi3-win_amd64.whl'
Invoke-PortableCommand $PortablePython @('-m', 'pip', 'install', '--disable-pip-version-check', '--no-cache-dir', $JackdawWheel) 'Pinned Jackdaw 0.3.2 installation'
$NativeWheel = Join-Path $PortableRoot $PortableManifest.native_wheel.path
Invoke-PortableCommand $PortablePython @('-m', 'pip', 'install', '--no-deps', $NativeWheel) 'Bundled native wheel installation'
Invoke-PortableCommand $PortablePython @('-m', 'pip', 'install', '--no-deps', '--no-cache-dir', '-e', $PortableRoot) 'BalatroAI source installation'

# Only CPU native initialization and hardware/driver availability probes follow.
# No optimization, gameplay, trainer, benchmark or dashboard process is launched.
$PortableProbe = @'
import importlib.metadata as metadata
import json, platform, shutil, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
import torch
from balatro_ai.checkpoint import SCHEMA_KEYS
from balatro_ai.env import NativeEnv

root, build = Path(sys.argv[1]), sys.argv[2]
manifest = json.loads((root/'PORTABLE_MANIFEST.json').read_text(encoding='utf-8'))
assert torch.__version__.split('+')[0] == '2.11.0', 'unexpected torch version'
assert metadata.version('jackdaw') == '0.3.2', 'unexpected Jackdaw version'
assert (torch.version.cuda == '12.8' if build == 'cu128' else torch.version.cuda is None), 'unexpected torch build'
config = dict(manifest['checkpoint']['config'])
nested = config.get('env', {})
env = NativeEnv(num_envs=1, num_threads=1,
                candidates=int(nested.get('candidates', config.get('candidates', 64))),
                preview_budget=int(nested.get('preview_budget', config.get('preview_budget', 16))))
schema = env.spec()
if any(schema.get(key) != manifest['checkpoint']['schema'].get(key) for key in SCHEMA_KEYS):
    raise RuntimeError('Bundled native wheel schema differs from checkpoint; do not start training')
resume_config = manifest['resume']['config']
if build == 'cpu':
    config.update(device='cpu', precision='fp32', rollout_device='cpu', fused_optimizer=False)
    resume_config = str(Path(resume_config).with_suffix('.cpu.json')).replace('\\', '/')
    (root/resume_config).write_text(json.dumps(config, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    launcher = ('@echo off\r\ncd /d "%~dp0"\r\n".venv\\Scripts\\python.exe" -m balatro_ai.train '
                f'--config "{resume_config}" --run "{manifest["run"]}" --resume auto\r\npause\r\n')
    (root/'START_TRAINING_CPU.cmd').write_bytes(launcher.encode('utf-8'))
available = torch.cuda.is_available()
driver = {'available':False}
if shutil.which('nvidia-smi'):
    try:
        query = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                                '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
        driver = {'available':query.returncode == 0, 'exitcode':query.returncode,
                  'query':'name,driver_version,memory.total MiB', 'output':query.stdout.strip()}
    except (OSError, subprocess.TimeoutExpired) as error:
        driver = {'available':False, 'error':str(error)}
report = dict(timestamp=datetime.now(timezone.utc).isoformat(), python=sys.version, platform=platform.platform(),
              torch=str(torch.__version__), jackdaw=metadata.version('jackdaw'),
              native=metadata.version('balatro-native'), native_schema=schema,
              cuda_runtime=torch.version.cuda, cuda_available=available,
              gpu_names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if available else [],
              driver_probe=driver, training_started=False, throughput_verified=False,
              scope='installation, native schema and availability probes only; no training or performance test',
              resume_config=resume_config, run=manifest['run'])
(root/'runtime').mkdir(exist_ok=True)
(root/'runtime/portable-setup.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
print(json.dumps(report, ensure_ascii=False))
'@
$PortableProbe | & $PortablePython - $PortableRoot $TorchBuild
Check-PortableExit 'Installed versions, native schema and availability probes'
$PortableSetup = Get-Content -LiteralPath 'runtime/portable-setup.json' -Raw -Encoding UTF8 | ConvertFrom-Json
Write-Host 'Installation finished. No trainer has been started; hardware availability is not a throughput or stability validation.'
if ($TorchBuild -eq 'cu128' -and !$PortableSetup.cuda_available) {
    Write-Warning 'The CUDA 12.8 torch build is installed, but no CUDA device is available. Check the reported driver/device, or prepare a fresh CPU environment with -TorchBuild cpu.'
}
Write-Host 'Run the project tests before a long target-machine training job:'
Write-Host '& ".\.venv\Scripts\python.exe" -m pytest -q'
Write-Host 'Start the dashboard when you are ready:'
Write-Host '& ".\.venv\Scripts\python.exe" -m balatro_ai.dashboard --runs runs --port 8765'
Write-Host 'Resume the selected checkpoint explicitly:'
Write-Host ('& ".\.venv\Scripts\python.exe" -m balatro_ai.train --config "{0}" --run "{1}" --resume auto' -f $PortableSetup.resume_config, $PortableManifest.run)
Write-Host 'The default universal run uses configs/universal.json and runs/universal. CPU mode prints its separate .cpu.json configuration above.'
