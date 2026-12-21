param([switch]$ShareExistingTorch)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
New-Item -ItemType Directory -Force runtime,vendor | Out-Null

function Check-Exit([string]$What) {
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit $LASTEXITCODE)" }
}

if (!(Test-Path '.venv\Scripts\python.exe')) {
    $BasePython = & py -3 -c "import sys; assert sys.version_info >= (3,12); print(sys.executable)"
    Check-Exit 'Python >= 3.12 detection'
    if ($ShareExistingTorch) { & $BasePython -m venv --system-site-packages .venv }
    else { & $BasePython -m venv .venv }
    Check-Exit 'virtual environment creation'
}
$Python = Join-Path $Root '.venv\Scripts\python.exe'
& $Python -m pip install --disable-pip-version-check --no-cache-dir maturin pytest numpy
Check-Exit 'Python build dependencies'
& $Python -c "import torch"
if ($LASTEXITCODE -ne 0) {
    & $Python -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128
    Check-Exit 'PyTorch installation'
}
& $Python -m pip install --no-cache-dir 'https://github.com/TylerFlar/jackdaw-balatro/releases/download/v0.3.2/jackdaw-0.3.2-cp312-abi3-win_amd64.whl'
Check-Exit 'Jackdaw wheel installation'

$Pin = '0d81301187756917ea4a140a9ccf2531b2974480'
if (!(Test-Path 'vendor\jackdaw\.git')) {
    git clone --depth 1 --branch v0.3.2 https://github.com/TylerFlar/jackdaw-balatro.git vendor/jackdaw
    Check-Exit 'engine clone'
}
$Actual = git -C vendor/jackdaw rev-parse HEAD
Check-Exit 'engine identity'
if ($Actual.Trim() -ne $Pin) { throw "Engine revision differs from tested pin: $Actual" }
# Our changes to the engine (vendor/ is not in git): each patch is applied once; one that is
# already in place is skipped, and one that fits neither way stops the setup.
foreach ($Patch in Get-ChildItem 'native\patches\*.patch' | Sort-Object Name) {
    git -C vendor/jackdaw apply --reverse --check $Patch.FullName 2>$null
    if ($LASTEXITCODE -eq 0) { continue }
    git -C vendor/jackdaw apply $Patch.FullName
    Check-Exit "engine patch $($Patch.Name)"
}

$env:RUSTUP_HOME = Join-Path $Root 'runtime\rustup'
$env:CARGO_HOME = Join-Path $Root 'runtime\cargo'
$env:CARGO_TARGET_DIR = Join-Path $Root 'runtime\target'
if (!(Test-Path 'runtime\cargo\bin\cargo.exe')) {
    Invoke-WebRequest 'https://win.rustup.rs/x86_64' -OutFile 'runtime\rustup-init.exe'
    & '.\runtime\rustup-init.exe' -y --no-modify-path --profile minimal --default-host x86_64-pc-windows-gnu --default-toolchain 1.98.1
    Check-Exit 'Rust installation'
}
$env:PATH = (Join-Path $Root 'runtime\cargo\bin') + ';' + $env:PATH
if (Test-Path 'C:\msys64\ucrt64\bin\gcc.exe') { $env:PATH = 'C:\msys64\ucrt64\bin;' + $env:PATH }
if (!(Get-Command gcc -ErrorAction SilentlyContinue)) {
    throw 'The Windows GNU build needs MinGW-w64 gcc (the current laptop uses C:\msys64\ucrt64\bin). Alternatively install the supplied Windows wheel: no Rust compiler is needed for that route.'
}
& '.\.venv\Scripts\maturin.exe' build --release --manifest-path native/Cargo.toml --out runtime/wheels
Check-Exit 'native release build'
& $Python -m pip install --no-deps --force-reinstall '.\runtime\wheels\balatro_native-0.1.0-cp312-abi3-win_amd64.whl'
Check-Exit 'native wheel installation'
& $Python -m pip install --no-deps --no-cache-dir -e .
Check-Exit 'BalatroAI editable install'
& $Python -m pytest -q
Check-Exit 'verification'
Write-Host 'Ready. Open START_DASHBOARD.cmd, then START_TRAINING.cmd.'
