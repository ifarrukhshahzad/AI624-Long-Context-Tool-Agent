#!/bin/bash
# run_rerun.sh - Follow-up runs after the Dec 10-11 final run (scripts/run_final.sh).
#
# What the final run showed (results/final/summary.md):
#   - context management fixed the context problem (all 5 long tasks reach turn 7,
#     ~5.5k tokens, 1.9x faster than Dec 6), but B, D and E stop early at turn 7
#     and D, solved on Dec 6, now fails;
#   - KV cache q8_0 saves ~850 MiB but made the agent 2.2x slower, so the final
#     setup keeps f16 - and steps 6-7 of the final run used q8_0, so they are redone.
# Each step changes one thing and has its own names, so no earlier result is overwritten.
#
#   1  norule    5 long tasks, as run_final step 4 (f16, context management) but
#                WITHOUT the short-reply rule; the model's text is now logged
#   2  noshrink  tasks D and C, no short-reply rule and finished turns NOT shrunk
#                (only needed if D still fails in step 1)
#   3  final     run_final steps 6 + 7 again with the final setup: 8 test tasks with
#                Q8_0 and Q4_K_M, then the single-step study; KV f16
#   4  longfinal 5 long tasks with the final setup (only if it differs from step 1/2)
#
# The final setup is given with FINAL, e.g. FINAL="--ctx --no-short-rule".
# Usage (on the Pi, repo root, inside tmux, one line at a time):
#   STEPS="1" bash scripts/run_rerun.sh
#   STEPS="2" bash scripts/run_rerun.sh
#   STEPS="3" FINAL="--ctx --no-short-rule" bash scripts/run_rerun.sh
# Everything goes to results/final/ (log: results/final/run_rerun.log).
#
# Steps 3 and 4 name their files with NAME (default "final"), so a later setup
# does not overwrite an earlier one. FINAL with --ledger starts the server with
# two slots (-np 2 -kvu): slot 0 for the agent, slot 1 for the notebook checks.
# State-controller run (Dec 12), long tasks first, then test tasks + single-step:
#   STEPS="4 3" NAME="ledger" FINAL="--ctx --ledger --think-first --think-predict 1024" bash scripts/run_rerun.sh
#
#   5  lora      LoRA adapter from Colab (lora/AI624_G11_LoRA_Colab.ipynb, trained on the
#                25 dev tasks only): merged into the F16 model, quantized to Q4_K_M with
#                the same dev imatrix as the base Q4_K_M, then the 5 long tasks and the
#                8 test tasks with the final setup. Copy the adapter first to
#                ~/models/qwen3-1.7b-lora-dev.gguf. Files are named lora_q4km_*_$NAME.
#   STEPS="5" NAME="final3" FINAL="--ctx --ledger --think-first --think-predict 1024" bash scripts/run_rerun.sh

set -u
cd "$(dirname "$0")/.."
REPO=$(pwd)
MODELS="${MODELS:-$HOME/models}"
Q8="$MODELS/qwen3-1.7b-q8_0.gguf"
Q4="$MODELS/qwen3-1.7b-q4_k_m.gguf"
F16="$MODELS/qwen3-1.7b-f16.gguf"
IMAT="$MODELS/imatrix-qwen3-1.7b-dev.gguf"
LORA="$MODELS/qwen3-1.7b-lora-dev.gguf"
LORA_F16="$MODELS/qwen3-1.7b-lora-f16.gguf"
LORA_Q4="$MODELS/qwen3-1.7b-lora-q4_k_m.gguf"
BIN="$HOME/llama.cpp/build/bin"
OUT="$REPO/results/final"
SESS="$OUT/sessions"
STEPS="${STEPS:-}"
FINAL="${FINAL:-}"
NAME="${NAME:-final}"
SFLAGS=""
[[ " $FINAL " == *" --ledger "* ]] && SFLAGS="-np 2 -kvu"
BASE=(--cache --cap 2048)          # Dec 6 setup: Q4_K_M + prompt caching + tool outputs cut to 2048
mkdir -p "$OUT" "$SESS"
exec > >(tee -a "$OUT/run_rerun.log") 2>&1

[ -f "$HOME/venv/bin/activate" ] && source "$HOME/venv/bin/activate"

say() { echo; echo "=== $(date '+%H:%M:%S') $* ==="; }
want() { [[ " $STEPS " == *" $1 "* ]]; }

if [ -z "$STEPS" ]; then
  echo "Set STEPS, e.g.  STEPS=\"1\" bash scripts/run_rerun.sh   (see the top of this file)"
  exit 1
fi
if pgrep -f "llama-server|llama-bench|harness.run_session" > /dev/null; then
  echo "Another run is still active (llama-server / llama-bench / run_session) - not starting:"
  pgrep -af "llama-server|llama-bench|harness.run_session"
  exit 1
fi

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


if want 1; then
  say "RERUN 1: 5 long tasks, context management WITHOUT the short-reply rule (KV f16)"
  served_run "$Q4" q4km_ctx_norule "" --split custom "${BASE[@]}" --ctx --no-short-rule
fi

if want 2; then
  say "RERUN 2: tasks D and C, no short-reply rule, finished turns NOT shrunk (KV f16)"
  served_run "$Q4" q4km_ctx_norule_noshrink "" --task long_D_bonus_deposit,long_C_watchlist_update \
    "${BASE[@]}" --ctx --no-short-rule --no-shrink
fi

if want 3 || want 4 || want 5; then
  if [ -z "$FINAL" ]; then
    echo "  ! steps 3, 4 and 5 need the final setup, e.g. FINAL=\"--ctx --no-short-rule\""
    exit 1
  fi
  echo "  final setup ($NAME): ${BASE[*]} $FINAL (KV f16) server: $SFLAGS" | tee "$OUT/final_setup_$NAME.txt"
fi

if want 4; then
  say "RERUN 4: 5 long tasks with the final setup: $FINAL"
  # shellcheck disable=SC2086
  served_run "$Q4" "q4km_ctx_$NAME" "$SFLAGS" --split custom "${BASE[@]}" $FINAL
fi

if want 3; then
  say "RERUN 3: 8 test tasks, Q8_0 vs Q4_K_M, then single-step - final setup: $FINAL"
  # shellcheck disable=SC2086
  served_run "$Q8" "q8_test_$NAME" "$SFLAGS" --split test "${BASE[@]}" $FINAL
  # shellcheck disable=SC2086
  served_run "$Q4" "q4km_test_$NAME" "$SFLAGS" --split test "${BASE[@]}" $FINAL
  # shellcheck disable=SC2086
  served_run "$Q4" "q4km_test_single_$NAME" "$SFLAGS" --split test --single-step "${BASE[@]}" $FINAL
fi

if want 5; then
  say "RERUN 5: LoRA - merge, quantize (same imatrix), 5 long tasks + 8 test tasks: $FINAL"
  if [ ! -f "$LORA" ]; then
    echo "  ! adapter not found: $LORA (copy the .gguf from Colab there first)"
  else
    [ -x "$BIN/llama-export-lora" ] || (cd "$HOME/llama.cpp" && cmake --build build --target llama-export-lora -j4)
    "$BIN/llama-export-lora" -m "$F16" --lora "$LORA" -o "$LORA_F16" > "$OUT/lora_merge_$NAME.log" 2>&1 \
      && echo "  merged -> $LORA_F16" || echo "  ! merge failed, see $OUT/lora_merge_$NAME.log"
    IM_ARGS=(); [ -f "$IMAT" ] && IM_ARGS=(--imatrix "$IMAT")
    "$BIN/llama-quantize" "${IM_ARGS[@]}" "$LORA_F16" "$LORA_Q4" Q4_K_M 4 > "$OUT/lora_quantize_$NAME.log" 2>&1 \
      && echo "  quantized -> $LORA_Q4 (imatrix: ${IM_ARGS[*]:-none})" || echo "  ! quantize failed, see $OUT/lora_quantize_$NAME.log"
    ls -l "$Q4" "$LORA_Q4" | tee "$OUT/lora_sizes_$NAME.txt"
    # shellcheck disable=SC2086
    served_run "$LORA_Q4" "lora_q4km_ctx_$NAME" "$SFLAGS" --split custom "${BASE[@]}" $FINAL
    # shellcheck disable=SC2086
    served_run "$LORA_Q4" "lora_q4km_test_$NAME" "$SFLAGS" --split test "${BASE[@]}" $FINAL
  fi
fi

say "DONE. Results in $OUT"
