#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Interleaved A/B bench of two llama.cpp builds with llama-bench.
# Each round runs both builds once. The order flips every round.
# Round 1 is a warm-up. Do not use it: harness/summarize.py drops it.
#
# Env vars:
#   BASE_BIN  (required) directory with llama-bench of the base build
#   TEST_BIN  (required) directory with llama-bench of the patched build
#   MODEL     (required) path to the GGUF model
#   OUT       (required) output directory (made if missing)
#   ROUNDS    number of rounds (default 7)
#   BENCH_ARGS  llama-bench args, without -m and -o
#             (default: -dev Vulkan0 -ngl 99 -fa 1 -ot per_layer_token_embd=CPU -p 0 -n 128 -r 5)
#   GGML_VK_SUBALLOCATION_BLOCK_SIZE  default 268435456 (see DEAD-ENDS.md)
#   GAME_STATE_FILE  optional. If set, wait before each run while the file
#             holds ON. The guard is off when this is not set.

usage() {
  echo "usage: BASE_BIN=<dir> TEST_BIN=<dir> MODEL=<gguf> OUT=<dir> [ROUNDS=7] [BENCH_ARGS=...] [GAME_STATE_FILE=<file>] bash harness/ab.sh" >&2
  echo "then:  python3 harness/summarize.py \$OUT" >&2
  exit 2
}

[ -n "$BASE_BIN" ] && [ -n "$TEST_BIN" ] && [ -n "$MODEL" ] && [ -n "$OUT" ] || usage

ROUNDS=${ROUNDS:-7}
BENCH_ARGS=${BENCH_ARGS:--dev Vulkan0 -ngl 99 -fa 1 -ot per_layer_token_embd=CPU -p 0 -n 128 -r 5}
export GGML_VK_SUBALLOCATION_BLOCK_SIZE=${GGML_VK_SUBALLOCATION_BLOCK_SIZE:-268435456}
unset GGML_VK_PERF_LOGGER

mkdir -p "$OUT" || exit 1
declare -A BIN=([base]=$BASE_BIN [test]=$TEST_BIN)

log() { echo "$(date +%H:%M:%S) $*" >> "$OUT/driver.log"; }

bench_exe() {
  if [ -x "$1/llama-bench.exe" ]; then echo "$1/llama-bench.exe"; else echo "$1/llama-bench"; fi
}

guard() {
  [ -n "$GAME_STATE_FILE" ] || return 0
  while [ "$(tr -d '\r ' < "$GAME_STATE_FILE" 2>/dev/null | tr a-z A-Z)" = "ON" ]; do
    log "busy (GAME_STATE_FILE is ON), waiting 120 s"
    sleep 120
  done
}

log "start"
for r in $(seq 1 "$ROUNDS"); do
  if [ $((r % 2)) -eq 1 ]; then order="base test"; else order="test base"; fi
  for b in $order; do
    guard
    # BENCH_ARGS is split on purpose.
    "$(bench_exe "${BIN[$b]}")" -m "$MODEL" $BENCH_ARGS -o json \
      > "$OUT/tg-$b-r$r.json" 2> "$OUT/tg-$b-r$r.err"
    log "r$r $b rc=$? $(grep -o '"avg_ts": [0-9.]*' "$OUT/tg-$b-r$r.json" | head -1)"
  done
done
log "end"
touch "$OUT/DONE"
