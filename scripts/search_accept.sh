#!/usr/bin/env bash
# One arm of the search plug-in's acceptance run for the final model u3496
# (docs/research/2026-12-search-plugin-design.zh-CN.md, section 6): one process per deck, CPU only
# (the network in NumPy, one BLAS thread per process, BelowNormal priority). The greedy arm is the
# stored scoring of the same identities; it is not played again.
#
#   bash scripts/search_accept.sh greedy-check - 10          # this program's greedy play against the stored games
#   bash scripts/search_accept.sh full   configs/search-plugin-u3496.json 600
#   bash scripts/search_accept.sh a-only configs/search-plugin-u3496-a-only.json 600
#
# Usage: scripts/search_accept.sh <arm> <settings file or -> <games per deck> [first index, default 60000]
# A finished chunk of games is kept, so the script can be run again after a stop.
# PROCS (default 15): processes at a time. CHUNK (default 30): identities played at once.
# The world pools' sizes and the forward batch change the speed only: a game comes out the same
# (checked on 12 games, 12-09).
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd -W 2>/dev/null || pwd)"
export PYTHONPATH="$ROOT/runtime/native-v8p6;$ROOT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export ARM="$1" SETTINGS="$2" PER="$3" FIRST="${4:-60000}"
export PY="$ROOT/.venv/Scripts/python.exe"
export STORED="$ROOT/runs/gold/deck-general-quarter-all-eval/u3496.episodes.jsonl"
export OUT="$ROOT/runs/search/accept/$ARM"
export ROOT
mkdir -p "$OUT"
if [ "$ARM" != greedy-check ]; then cp "$SETTINGS" "$OUT/settings.json"; fi
one() {
  deck="$1"
  if [ "$ARM" = greedy-check ]; then
    extra=(--greedy-only --compare-rows "$STORED")
  else
    extra=(--greedy-rows "$STORED" --settings-file "$OUT/settings.json")
  fi
  "$PY" -m balatro_ai.experiments.planner_eval --weights "$ROOT/runs/search/weights/u3496.npz" --out "$OUT/$deck" \
      --decks "$deck" --index-start "$FIRST" --games-per-deck "$PER" --chunk "${CHUNK:-30}" --lanes ${LANES:-8 16 32 64 128} \
      --threads 2 --forward-chunk 16 --min-free-gb 3 "${extra[@]}" >> "$OUT/$deck.log" 2>&1
  echo "$deck ended with $?"
}
export -f one
printf '%s\n' b_red b_blue b_yellow b_green b_black b_magic b_nebula b_ghost b_abandoned b_checkered b_zodiac \
    b_painted b_anaglyph b_plasma b_erratic | xargs -P "${PROCS:-15}" -I{} bash -c 'one {}'
echo "arm $ARM: all decks tried"
