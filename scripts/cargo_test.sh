#!/usr/bin/env bash
# Run the native crate's unit tests with the project's own Rust toolchain, gently.
#
#   scripts/cargo_test.sh [test name filter] [-- extra test-binary flags]
#
# Uses the toolchain under runtime/ (nothing system-wide), the test build folder
# runtime/target-test and two build jobs: a full-speed build takes several GB of memory, and
# on 2026-11-26 one that ran next to a training job pushed the laptop into its memory guard.
# It refuses to start with less than 6 GB of free system memory commit.
set -u
cd "$(dirname "$0")/.."
root="$(pwd -W 2>/dev/null || pwd)"
free=$(powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB)" | tr -d '\r')
if [ "${free:-0}" -lt 6 ]; then echo "only ${free:-?} GB of memory commit free: not building now"; exit 3; fi
export RUSTUP_HOME="$root/runtime/rustup" CARGO_HOME="$root/runtime/cargo" CARGO_TARGET_DIR="$root/runtime/target-test"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
export PATH="$(cygpath -u "$root/runtime/cargo/bin"):/c/msys64/ucrt64/bin:$PATH"
filter="${1:-}"
[ $# -gt 0 ] && shift
cargo test --release --manifest-path native/Cargo.toml --lib $filter "$@"
