#!/bin/bash
# run_day.sh - Progress-review-2 experiments, run unattended on the Pi.
#
# Each step is ONE measured change against the baseline:
#   1  check     our 5 long tasks pass with the ground-truth answers (oracle)
#   2  imatrix   calibration text from the DEV tasks only -> importance matrix (F16 model)
#   3  quantize  BF16 -> Q8_0 and Q4_K_M (both with the imatrix)
#   4  bench     speed / power / energy sweep for Q8_0 and Q4_K_M (same tests as BF16/F16)
#   5  caching   BFCL task 122 on Q4_K_M: caching OFF, then caching ON
#   6  agent     our 5 long tasks on Q4_K_M + caching + tool outputs cut to 2048 tokens
# Every agent run logs power/temperature and the server's peak memory.
#
# Usage (on the Pi, from the repo root, inside tmux):
#   bash scripts/run_day.sh            # all steps
#   STEPS="5 6" bash scripts/run_day.sh   # only some steps (e.g. to re-run)
#   TASK=long_A_budget_recall STEPS=6 bash scripts/run_day.sh   # re-run one long task
# Everything goes to results/day2/ (log: results/day2/run_day.log).

set -u
cd "$(dirname "$0")/.."
REPO=$(pwd)
BIN="${BIN:-$HOME/llama.cpp/build/bin}"
MODELS="${MODELS:-$HOME/models}"
BF16="$MODELS/qwen3-1.7b-bf16.gguf"
F16="$MODELS/qwen3-1.7b-f16.gguf"
IMAT="$MODELS/imatrix-qwen3-1.7b-dev.gguf"
Q8="$MODELS/qwen3-1.7b-q8_0.gguf"
Q4="$MODELS/qwen3-1.7b-q4_k_m.gguf"
OUT="$REPO/results/day2"
SESS="$OUT/sessions"
STEPS="${STEPS:-1 2 3 4 5 6}"
mkdir -p "$OUT" "$SESS"
exec > >(tee -a "$OUT/run_day.log") 2>&1

[ -f "$HOME/venv/bin/activate" ] && source "$HOME/venv/bin/activate"

say() { echo; echo "=== $(date '+%H:%M:%S') $* ==="; }
want() { [[ " $STEPS " == *" $1 "* ]]; }

temp_c() { local t; t=$(vcgencmd measure_temp 2>/dev/null | sed 's/[^0-9.]//g'); echo "${t:-0}"; }
wait_cool() {
  local n=0 t
  while :; do
    t=$(temp_c); t=${t%.*}
    [ "${t:-0}" -le 50 ] || [ $n -ge 90 ] && break
    echo "  cooling: $(temp_c) C > 50 C, waiting..."; sleep 10; n=$((n + 1))
  done
}

SERVER_PID=""
start_server() {  # $1 model, $2 log name
  bash scripts/start_server.sh "$1" > "$OUT/server_$2.log" 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 120); do
    if curl -s http://127.0.0.1:8080/health | grep -q '"ok"'; then
      echo "  server ready after $((i * 5)) s (pid $SERVER_PID)"; return 0
    fi
    sleep 5
  done
  echo "  ! server did not become ready, see $OUT/server_$2.log"; return 1
}
stop_server() {
  if [ -n "$SERVER_PID" ]; then
    # start_server.sh uses exec, so SERVER_PID is llama-server itself
    grep -E "VmHWM|VmRSS" "/proc/$SERVER_PID/status" > "$OUT/mem_$1.txt" 2>/dev/null
    free -m >> "$OUT/mem_$1.txt"
    kill "$SERVER_PID" 2>/dev/null
    wait "$SERVER_PID" 2>/dev/null; SERVER_PID=""; sleep 3
  fi
}

agent_run() {  # $1 name, rest: run_session args
  local name=$1; shift
  wait_cool
  python3 scripts/power_logger.py --out "$OUT/power_$name.csv" --interval 0.5 > /dev/null &
  local plog=$!
  sleep 1
  python3 -m harness.run_session --outdir "$SESS" --tag "$name" "$@"
  # background jobs in a script ignore Ctrl+C (SIGINT), so stop the logger with TERM;
  # it writes every row to disk as it goes, so nothing is lost
  kill $plog 2>/dev/null; wait $plog 2>/dev/null
}

if want 1; then
  say "STEP 1: oracle check of our 5 long tasks"
  python3 tasks/make_long_tasks.py
  python3 -m harness.run_session --split custom --oracle --no-server --outdir "$SESS" --tag oracle5 \
    | tail -3
fi

if want 2; then
  say "STEP 2: calibration text (dev tasks only) + importance matrix"
  for b in llama-imatrix llama-quantize; do
    [ -x "$BIN/$b" ] || (cd "$HOME/llama.cpp" && cmake --build build --target "$b" -j4)
  done
  python3 scripts/make_calib.py --out "$OUT/calib.txt"
  wait_cool
  "$BIN/llama-imatrix" -m "$F16" -f "$OUT/calib.txt" -o "$IMAT" -c 512 --chunks 100 -t 4 \
    > "$OUT/imatrix.log" 2>&1 && echo "  imatrix -> $IMAT" || echo "  ! imatrix failed, see $OUT/imatrix.log"
fi

if want 3; then
  say "STEP 3: quantize BF16 -> Q8_0 and Q4_K_M (with imatrix)"
  IM_ARGS=(); [ -f "$IMAT" ] && IM_ARGS=(--imatrix "$IMAT")
  "$BIN/llama-quantize" "${IM_ARGS[@]}" "$BF16" "$Q8" Q8_0 4 > "$OUT/quantize_q8_0.log" 2>&1
  "$BIN/llama-quantize" "${IM_ARGS[@]}" "$BF16" "$Q4" Q4_K_M 4 > "$OUT/quantize_q4_k_m.log" 2>&1
  ls -l "$BF16" "$F16" "$Q8" "$Q4" | tee "$OUT/model_sizes.txt"
fi

if want 4; then
  say "STEP 4: speed / power / energy sweep (Q8_0, Q4_K_M)"
  for m in q8_0:$Q8 q4_k_m:$Q4; do
    python3 scripts/run_baseline_bench.py --model "${m#*:}" --name "${m%%:*}" \
      --prompts 512,2048,8192 --depths 0,2048,8192 --outdir "$OUT"
  done
fi

if want 5; then
  say "STEP 5: caching OFF vs ON (BFCL task 122, Q4_K_M)"
  start_server "$Q4" q4km_nocache && agent_run q4km_nocache --task multi_turn_long_context_122
  stop_server q4km_nocache
  start_server "$Q4" q4km_cache && agent_run q4km_cache --task multi_turn_long_context_122 --cache
  stop_server q4km_cache
fi

if want 6; then
  say "STEP 6: our 5 long tasks, Q4_K_M + caching + tool outputs cut to 2048 tokens"
  NAME=q4km_cache_cap2048; TARGS=(--split custom)
  if [ -n "${TASK:-}" ]; then NAME="${NAME}_${TASK}"; TARGS=(--task "$TASK"); fi
  start_server "$Q4" "$NAME" && agent_run "$NAME" "${TARGS[@]}" --cache --cap 2048
  stop_server "$NAME"
fi

say "DONE. Results in $OUT"
