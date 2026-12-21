#!/usr/bin/env bash
# Build the native module into a NEW folder runtime/native-<tag> (a loaded module is locked
# by running trainers, so every build gets its own folder).
#
#   scripts/build_native.sh <tag, e.g. v7z> [extra maturin flags, e.g. --features profile]
#
# Uses the project's own toolchain under runtime/ (nothing system-wide) with two build jobs,
# and refuses to start with less than 6 GB of free system memory commit: a release build
# takes several GB, and a training job may be sharing the laptop.
set -eu
cd "$(dirname "$0")/.."
tag="${1:?give the tag of the new module, e.g. v7z}"
shift
root="$(pwd -W 2>/dev/null || pwd)"
if [ -e "runtime/native-$tag" ]; then echo "runtime/native-$tag exists already: choose a new tag"; exit 2; fi
free=$(powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB)" | tr -d '\r')
if [ "${free:-0}" -lt 6 ]; then echo "only ${free:-?} GB of memory commit free: not building now"; exit 3; fi
export RUSTUP_HOME="$root/runtime/rustup" CARGO_HOME="$root/runtime/cargo" CARGO_TARGET_DIR="$root/runtime/target"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
export PATH="$(cygpath -u "$root/runtime/cargo/bin"):/c/msys64/ucrt64/bin:$PATH"
.venv/Scripts/maturin.exe build --release --manifest-path native/Cargo.toml --out "runtime/wheels-$tag" "$@"
wheel=$(ls "runtime/wheels-$tag"/*.whl | head -n 1)
.venv/Scripts/python.exe -m pip install --no-deps --quiet --target "runtime/native-$tag" "$wheel"
echo "built runtime/native-$tag from $wheel"
