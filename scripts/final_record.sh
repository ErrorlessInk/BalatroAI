#!/usr/bin/env bash
# The recorded run of the final model (u3496) over the 9,000 validation games (15 decks x 600,
# numbers 60000 to 60599, gold stake, greedy): jokers held at every blind, hands played, where each
# game ends, and the win head's number at every decision. For the paper's analysis section and the
# win-probability display. CPU only (the network in NumPy, one BLAS thread per process, BelowNormal
# priority), one process per deck. Validation games only: the program cannot play the test split.
#
#   bash scripts/final_record.sh       # start, or go on after a stop: finished chunks are kept
#
# then the tables:
#
#   python -m balatro_ai.experiments.final_record --report runs/final-record/u3496 \
#       --compare-rows runs/gold/deck-general-quarter-all-eval/u3496.episodes.jsonl --expect 9000 \
#       --save runs/final-record/u3496/summary.json
#
# PROCS (default 15): processes at a time. MIN_FREE_GB (default 3): free commit memory a process
# needs to start. Both change the speed only.
#
# With BAN set to joker keys, the same games are recorded with those jokers kept out of every pool
# (the model is not told), into a folder of their own; the engine build is then native-v8p6ban:
#
#   BAN="j_hologram j_supernova" bash scripts/final_record.sh     # -> runs/final-record/u3496-ban-hologram-supernova
#
# Its report is the same command on that folder; its games differ from the stored scoring by design.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd -W 2>/dev/null || pwd)"
export BAN="${BAN:-}"
NATIVE=v8p6 NAME=u3496
if [ -n "$BAN" ]; then NATIVE=v8p6ban NAME="u3496-ban-$(echo $BAN | sed 's/j_//g; s/  */-/g')"; fi
export PYTHONPATH="$ROOT/runtime/native-$NATIVE;$ROOT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PY="$ROOT/.venv/Scripts/python.exe"
export WEIGHTS="$ROOT/runs/search/weights/u3496.npz"
export OUT="$ROOT/runs/final-record/$NAME"
WEIGHTS_SHA256=2c18ac5d19bf34cc1f13e55ee430c69decc5aea46b13dbc33cdf97d0af39eee7
if [ $# -ne 0 ]; then echo "final_record.sh takes no arguments"; exit 2; fi
have="$("$PY" -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$WEIGHTS")"
if [ "$have" != "$WEIGHTS_SHA256" ]; then echo "the weights file is not the final model's: not starting"; exit 1; fi
mkdir -p "$OUT"
one() {
  deck="$1"
  "$PY" -m balatro_ai.experiments.final_record --weights "$WEIGHTS" --out "$OUT/$deck" --decks "$deck" \
      --index-start 60000 --games-per-deck 600 --chunk 100 --threads 2 --min-free-gb "${MIN_FREE_GB:-3}" \
      ${BAN:+--ban $BAN} \
      >> "$OUT/$deck.log" 2>&1
  echo "$deck ended with $?"
}
export -f one
printf '%s\n' b_red b_blue b_yellow b_green b_black b_magic b_nebula b_ghost b_abandoned b_checkered b_zodiac \
    b_painted b_anaglyph b_plasma b_erratic | xargs -P "${PROCS:-15}" -I{} bash -c 'one {}'
echo "final record: all decks tried; the record is in runs/final-record/$NAME"
