#!/bin/bash
# run_final.sh - Final-review experiments (Dec 20), run unattended on the Pi.
#
# Each step is ONE measured change, on top of the Dec 6 setup
# (Q4_K_M + prompt caching + tool outputs cut to 2048 tokens):
#   1  oracle   ground-truth answers with context management: every task must
#               still pass, and we record how long each context gets (no model)
#   2  kvbench  chat memory (KV cache) f16 vs q8_0 vs q4_0, flash attention on:
#               speed / power at depths up to 15k (llama-bench)
#   3  threads  1, 2, 3, 4 threads: speed / power (llama-bench)
#   4  ctx      our 5 long tasks + context management (--ctx), KV f16
#   5  kv       the same + KV q8_0 (the final configuration)
#   6  quant    accuracy: 8 held-out BFCL test tasks, Q8_0 vs Q4_K_M, final config
#   7  single   single-step study: the same 8 tasks, each turn alone on a
#               ground-truth history (compare with the whole-session run of step 6)
#   8  lora     merge the LoRA adapter (trained on Colab on the 25 dev tasks),
#               quantize to Q4_K_M with the same imatrix, rerun steps 5 and 6
#               for the LoRA model
# Every agent run logs power/temperature and the server's peak memory.
#
# Usage (on the Pi, from the repo root, inside tmux):
#   bash scripts/run_final.sh                  # steps 1-7
#   STEPS="8" bash scripts/run_final.sh        # LoRA step, once the adapter is in ~/models
#   STEPS="4" TASK=long_A_budget_recall bash scripts/run_final.sh   # re-run one long task
# Everything goes to results/final/ (log: results/final/run_final.log).

set -u
cd "$(dirname "$0")/.."
REPO=$(pwd)
BIN="${BIN:-$HOME/llama.cpp/build/bin}"
MODELS="${MODELS:-$HOME/models}"
F16="$MODELS/qwen3-1.7b-f16.gguf"
IMAT="$MODELS/imatrix-qwen3-1.7b-dev.gguf"
Q8="$MODELS/qwen3-1.7b-q8_0.gguf"
Q4="$MODELS/qwen3-1.7b-q4_k_m.gguf"
LORA="${LORA:-$MODELS/qwen3-1.7b-lora-dev.gguf}"
LORA_F16="$MODELS/qwen3-1.7b-lora-merged-f16.gguf"
LORA_Q4="$MODELS/qwen3-1.7b-lora-q4_k_m.gguf"
OUT="$REPO/results/final"
SESS="$OUT/sessions"
STEPS="${STEPS:-1 2 3 4 5 6 7}"
BASE=(--cache --cap 2048 --ctx)      # Dec 6 setup + context management
KVQ8=(-fa on -ctk q8_0 -ctv q8_0)    # final chat-memory setting (server flags)
mkdir -p "$OUT" "$SESS"
exec > >(tee -a "$OUT/run_final.log") 2>&1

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
start_server() {  # $1 model, $2 log name, rest: extra llama-server flags
  local model=$1 name=$2; shift 2
  bash scripts/start_server.sh "$model" "$@" > "$OUT/server_$name.log" 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 120); do
    if curl -s http://127.0.0.1:8080/health | grep -q '"ok"'; then
      echo "  server ready after $((i * 5)) s (pid $SERVER_PID) flags: $*"; return 0
    fi
    sleep 5
  done
  echo "  ! server did not become ready, see $OUT/server_$name.log"; return 1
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
  # background jobs in a script ignore Ctrl+C (SIGINT), so stop the logger with TERM
  kill $plog 2>/dev/null; wait $plog 2>/dev/null
}

# one server + one agent run, with peak memory saved under the same name
served_run() {  # $1 model, $2 name, $3 "server flags" (string), rest: run_session args
  local model=$1 name=$2 flags=$3; shift 3
  # shellcheck disable=SC2086
  start_server "$model" "$name" $flags && agent_run "$name" "$@"
  stop_server "$name"
}

long_targets() {  # whole custom split, or one task with TASK=...
  if [ -n "${TASK:-}" ]; then echo "--task $TASK"; else echo "--split custom"; fi
}
sfx() { [ -n "${TASK:-}" ] && echo "_$TASK"; }

if want 1; then
  say "STEP 1: oracle with context management (server only counts tokens)"
  start_server "$Q4" oracle_ctx
  for s in custom test; do
    python3 -m harness.run_session --split $s --oracle --outdir "$SESS" --tag "oracle_ctx_$s" \
      --cap 2048 --ctx | tail -3
  done
  python3 -m harness.run_session --split test --oracle --cap 2048 --ctx \
    --single-step --outdir "$SESS" --tag oracle_ctx_single | tail -3
  stop_server oracle_ctx
fi

if want 2; then
  say "STEP 2: chat memory (KV cache) type: f16 / q8_0 / q4_0, flash attention on"
  for kv in f16 q8_0 q4_0; do
    python3 scripts/run_baseline_bench.py --model "$Q4" --name "q4km_kv_$kv" \
      --prompts 512,2048,8192 --depths 0,4096,8192,15360 \
      --extra "-fa on -ctk $kv -ctv $kv" --outdir "$OUT"
  done
fi

if want 3; then
  say "STEP 3: threads 1-4 (Q4_K_M)"
  for t in 1 2 3 4; do
    python3 scripts/run_baseline_bench.py --model "$Q4" --name "q4km_t$t" --threads $t \
      --prompts 512 --depths 0,4096 --outdir "$OUT"
  done
fi

if want 4; then
  say "STEP 4: our 5 long tasks + context management (KV f16)"
  # shellcheck disable=SC2046
  served_run "$Q4" "q4km_ctx$(sfx)" "" $(long_targets) "${BASE[@]}"
fi

if want 5; then
  say "STEP 5: our 5 long tasks + context management + KV q8_0 (final config)"
  # shellcheck disable=SC2046
  served_run "$Q4" "q4km_ctx_kvq8$(sfx)" "${KVQ8[*]}" $(long_targets) "${BASE[@]}"
fi

if want 6; then
  say "STEP 6: accuracy on the 8 test tasks, Q8_0 vs Q4_K_M (final config)"
  served_run "$Q8" q8_test "${KVQ8[*]}" --split test "${BASE[@]}"
  served_run "$Q4" q4km_test "${KVQ8[*]}" --split test "${BASE[@]}"
fi

if want 7; then
  say "STEP 7: single-step study, 8 test tasks (Q4_K_M, final config)"
  served_run "$Q4" q4km_test_single "${KVQ8[*]}" --split test --single-step "${BASE[@]}"
fi

if want 8; then
  say "STEP 8: LoRA - merge, quantize, rerun"
  if [ ! -f "$LORA" ]; then
    echo "  ! adapter not found: $LORA (copy the .gguf from Colab there first)"
  else
    [ -x "$BIN/llama-export-lora" ] || (cd "$HOME/llama.cpp" && cmake --build build --target llama-export-lora -j4)
    "$BIN/llama-export-lora" -m "$F16" --lora "$LORA" -o "$LORA_F16" > "$OUT/lora_merge.log" 2>&1 \
      && echo "  merged -> $LORA_F16" || echo "  ! merge failed, see $OUT/lora_merge.log"
    IM_ARGS=(); [ -f "$IMAT" ] && IM_ARGS=(--imatrix "$IMAT")
    "$BIN/llama-quantize" "${IM_ARGS[@]}" "$LORA_F16" "$LORA_Q4" Q4_K_M 4 > "$OUT/lora_quantize.log" 2>&1 \
      && echo "  quantized -> $LORA_Q4" || echo "  ! quantize failed, see $OUT/lora_quantize.log"
    ls -l "$Q4" "$LORA_Q4" | tee "$OUT/lora_sizes.txt"
    served_run "$LORA_Q4" lora_q4km_test "${KVQ8[*]}" --split test "${BASE[@]}"
    # shellcheck disable=SC2046
    served_run "$LORA_Q4" "lora_q4km_ctx_kvq8$(sfx)" "${KVQ8[*]}" $(long_targets) "${BASE[@]}"
  fi
fi

say "DONE. Results in $OUT"
