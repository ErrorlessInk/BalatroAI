#!/usr/bin/env bash
# The ONE run of the search plug-in on the sealed test split (author, 2026-12-10: 「测一次」).
# The protocol is written in docs/TAKEOVER-2026-11-25.zh-CN.md (section of 12-10 on the test split)
# before any test game: greedy play and the full plug-in on the same 9,000 test identities
# (split "test", numbers 70000 to 70599, 15 decks x 600, gold stake), final model u3496,
# settings configs/search-plugin-u3496.json as frozen in commit 79fb95d. CPU only (the network in
# NumPy, one BLAS thread per process, BelowNormal priority), one process per deck.
#
#   bash scripts/search_test.sh        # start, or go on after a stop: finished chunks are kept
#
# It takes no arguments: identities, settings and the output folder are fixed. A game's result
# depends on its identity only, so a stop and a restart do not change it. Do not run it a second
# time into another folder, and do not delete finished chunks to play them again.
# PROCS (default 15): processes at a time. MIN_FREE_GB (default 3): free commit memory a process
# needs to start. Both change the speed only.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd -W 2>/dev/null || pwd)"
export PYTHONPATH="$ROOT/runtime/native-v8p6;$ROOT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PY="$ROOT/.venv/Scripts/python.exe"
export WEIGHTS="$ROOT/runs/search/weights/u3496.npz"
export SETTINGS="$ROOT/configs/search-plugin-u3496.json"
export OUT="$ROOT/runs/search/test"
export ROOT
WEIGHTS_SHA256=2c18ac5d19bf34cc1f13e55ee430c69decc5aea46b13dbc33cdf97d0af39eee7
if [ $# -ne 0 ]; then echo "search_test.sh takes no arguments"; exit 2; fi
if ! git -C "$ROOT" diff --quiet 79fb95d -- configs/search-plugin-u3496.json; then
  echo "configs/search-plugin-u3496.json differs from commit 79fb95d: not starting"; exit 1
fi
have="$("$PY" -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$WEIGHTS")"
if [ "$have" != "$WEIGHTS_SHA256" ]; then echo "the weights file is not the one the acceptance used: not starting"; exit 1; fi
mkdir -p "$OUT"
if [ -f "$OUT/settings.json" ] && ! cmp -s "$SETTINGS" "$OUT/settings.json"; then
  echo "$OUT was started with other settings: not going on"; exit 1
fi
cp "$SETTINGS" "$OUT/settings.json"
one() {
  deck="$1"
  "$PY" -m balatro_ai.experiments.planner_eval --weights "$WEIGHTS" --out "$OUT/$deck" --decks "$deck" \
      --split test --unseal-test-split --index-start 70000 --games-per-deck 600 --chunk 30 \
      --lanes 8 16 32 64 128 --threads 2 --forward-chunk 16 --min-free-gb "${MIN_FREE_GB:-3}" \
      --settings-file "$OUT/settings.json" >> "$OUT/$deck.log" 2>&1
  echo "$deck ended with $?"
}
export -f one
printf '%s\n' b_red b_blue b_yellow b_green b_black b_magic b_nebula b_ghost b_abandoned b_checkered b_zodiac \
    b_painted b_anaglyph b_plasma b_erratic | xargs -P "${PROCS:-15}" -I{} bash -c 'one {}'
echo "test split: all decks tried"
