#!/usr/bin/env bash
set -euo pipefail
balatro_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$balatro_root"
python3 -c 'import sys; assert sys.version_info >= (3,12), "Python >=3.12 required"'
if [ ! -f .venv/bin/python ]; then python3 -m venv .venv; fi
.venv/bin/python -m pip install --no-cache-dir maturin pytest numpy torch
.venv/bin/python -m pip install --no-cache-dir https://github.com/TylerFlar/jackdaw-balatro/releases/download/v0.3.2/jackdaw-0.3.2-cp312-abi3-manylinux_2_28_x86_64.whl
mkdir -p vendor runtime
if [ ! -d vendor/jackdaw/.git ]; then
  git clone --depth 1 --branch v0.3.2 https://github.com/TylerFlar/jackdaw-balatro.git vendor/jackdaw
fi
test "$(git -C vendor/jackdaw rev-parse HEAD)" = 0d81301187756917ea4a140a9ccf2531b2974480
# Our changes to the engine (vendor/ is not in git), as scripts/bootstrap_windows.ps1 applies them:
# each patch once, in name order; one already in place is skipped, one that fits neither way stops.
for patch in native/patches/*.patch; do
  if git -C vendor/jackdaw apply --reverse --check "$balatro_root/$patch" 2>/dev/null; then continue; fi
  git -C vendor/jackdaw apply "$balatro_root/$patch"
done
export RUSTUP_HOME="$balatro_root/runtime/rustup"
export CARGO_HOME="$balatro_root/runtime/cargo"
export CARGO_TARGET_DIR="$balatro_root/runtime/target"
export PATH="$CARGO_HOME/bin:$PATH"
if [ ! -f "$CARGO_HOME/bin/cargo" ]; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs -o runtime/rustup-init.sh
  sh runtime/rustup-init.sh -y --no-modify-path --profile minimal --default-toolchain 1.98.1
fi
.venv/bin/maturin build --release --manifest-path native/Cargo.toml --out runtime/wheels
.venv/bin/python -m pip install --no-deps --force-reinstall runtime/wheels/balatro_native*.whl
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python -m pytest -q
