# AI624-Long-Context-Tool-Agent

Long-context tool-calling agent (Qwen3-1.7B + llama.cpp) on a Raspberry Pi 5, made faster,
lighter and more energy-efficient step by step, with every gain measured against a BF16 baseline.
AI624 - AI on Edge Devices, LUMS. Group 11, Track A, Project A1.

| Member | Roll no |
|---|---|
| Farrukh Shahzad | 25280034 |
| Shams Ul Arifeen Butt | 25280080 |
| Haider Nadeem | 25280003 |
| Taha Razzaq | 24030023 |

## What the project does

An agent talks to a user over many turns and calls tools (a stock-trading app and a messaging
app from the Berkeley Function Calling Leaderboard, BFCL). Every turn, the whole conversation is
sent to a small language model running on the Pi, which answers with tool calls. Long
conversations are slow and power-hungry on the Pi, so we measure where the time, memory and
energy go and fix it one change at a time.

## Setup

| Item | Value |
|---|---|
| Board | Raspberry Pi 5, 8 GB (Cortex-A76 x4: NEON + dotprod + FP16, no BF16 / i8mm / SVE) |
| Memory | LPDDR4X, 17.07 GB/s theoretical peak |
| OS | Raspberry Pi OS Lite 64-bit (Debian Trixie), kernel 6.18 |
| Inference | llama.cpp commit 80d2c0c2c (build 12189), GCC 14.2.0, CPU backend, 4 threads |
| Model | Qwen/Qwen3-1.7B converted to GGUF: BF16 (baseline), F16, Q8_0, Q4_K_M |
| Tools | BFCL v4 multi_turn_long_context: TradingBot (20 functions) + MessageAPI (10) = 30 tools |
| Tasks | 33 BFCL tasks (25 dev / 8 test, every 4th held out) + 5 own long tasks (tasks/) |
| Baseline | BF16, 16,384-token context, one slot, full history resent every turn, all 30 schemas in the system prompt, prompt caching off |

Measurement protocol: case lid off, fan at full speed, every test starts below 50 C, power read
from the PMIC (`vcgencmd pmic_read_adc`, all rails, every 0.5 s); runs with throttle flags are
marked suspect.

## Repository layout

```
configs/    tool_schemas.json (the 30 tools), bfcl_tasks.json (33 task ids, dev/test split)
harness/    the agent: prompt rendering, llama-server client, BFCL environments,
            call validity check, session runner (run_session.py)
tasks/      our 5 long tasks (make_long_tasks.py -> long_tasks.json) and their checks
lora/       LoRA: Colab notebook, training-data builders, the dev imatrix used on the Pi,
            v1 adapter + logs in results/, v2 adapter, training data + logs in results_v2/
scripts/    benchmarks, power logger, server start, analysis, quantization pipeline
results/    raw results: Nov 19 baseline in results/, Dec 2 work in results/day2/,
            final work in results/final/; charts in results/figures/{,day2/,final/}
```

| Script | What it does |
|---|---|
| scripts/power_logger.py | logs power, temperature and throttle flags to CSV |
| scripts/bw_read.c | pure-read memory bandwidth test |
| scripts/build_tool_subset.py | builds configs/ from BFCL |
| scripts/run_baseline_bench.py | llama-bench sweep (prefill and decode) with power logging and cooldown |
| scripts/analyze_baseline.py | charts and table for the baseline sweeps |
| scripts/start_server.sh | starts llama-server (16k context, 1 slot, 4 threads, no RAM prompt cache) |
| scripts/preview_output_cap.py | context size of every task with tool outputs cut to N tokens |
| scripts/make_calib.py | calibration text for the imatrix (dev tasks only, never test tasks) |
| scripts/run_day.sh | the Dec 2 pipeline: checks, imatrix, quantization, sweeps, agent runs |
| scripts/analyze_day.py | tables (results/day2/summary.md) and charts for the Dec 2 runs |
| harness/context.py | context management: short-reply rule, older turns shrunk, budget guard (run_session --ctx) |
| harness/ledger.py | state controller (run_session --ledger): notebook of facts and pending instructions, trigger and completion checks, login hints |
| scripts/run_final.sh | the final pipeline: KV-cache and thread sweeps, context management, Q8 vs Q4 accuracy, single-step study, LoRA |
| scripts/run_rerun.sh | follow-up runs after run_final.sh: state controller, final setup (final3), LoRA merge + runs |
| scripts/analyze_final.py | every number and chart of the final review: results/final/summary.md, results/figures/final/ |
| lora/make_lora_data.py | LoRA v1 data: BFCL ground-truth calls of the 25 dev tasks, no reasoning (kept for the record) |
| lora/make_trace_data.py | LoRA v2 data: the base model's own passed dev turns (run_session --trace), with its reasoning |
| lora/AI624_G11_LoRA_Colab.ipynb | LoRA v2 on a Colab GPU: collect dev traces, train, export GGUF, quantize like the Pi, check |

## How to reproduce (on the Pi)

```
# once: llama.cpp, Python venv, BFCL
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
cd ~/llama.cpp && git checkout 80d2c0c2c
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF && cmake --build build -j4
python3 -m venv ~/venv && source ~/venv/bin/activate
pip install -r ~/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt matplotlib tokenizers
# gorilla repo (BFCL) cloned to ~/gorilla
export BFCL_ROOT=~/gorilla/berkeley-function-call-leaderboard

# models: Qwen/Qwen3-1.7B downloaded to ~/models/Qwen3-1.7B, then
python3 ~/llama.cpp/convert_hf_to_gguf.py ~/models/Qwen3-1.7B --outtype bf16 --outfile ~/models/qwen3-1.7b-bf16.gguf
python3 ~/llama.cpp/convert_hf_to_gguf.py ~/models/Qwen3-1.7B --outtype f16 --outfile ~/models/qwen3-1.7b-f16.gguf

# baseline sweeps (Nov 19)
python3 scripts/run_baseline_bench.py --model ~/models/qwen3-1.7b-f16.gguf --name f16 \
    --prompts 512,2048,8192,16384 --depths 0,2048,8192,16384
python3 scripts/run_baseline_bench.py --model ~/models/qwen3-1.7b-bf16.gguf --name bf16 \
    --prompts 512,1024,2048 --depths 0,1024,2048

# one agent session (server in another window: bash scripts/start_server.sh <model.gguf>)
python3 -m harness.run_session --task multi_turn_long_context_122

# Dec 2 pipeline (run inside tmux, about 6 hours) and its analysis
bash scripts/run_day.sh
python3 scripts/analyze_day.py

# final pipeline (inside tmux): KV-cache and thread sweeps, context management, first accuracy runs
bash scripts/run_final.sh

# final setup (final3): 5 long tasks, then the 8 test tasks with Q8_0 and Q4_K_M and the
# single-step study (about 8 hours; server with two slots, -np 2 -kvu, started by the script)
STEPS="4 3" NAME="final3" FINAL="--ctx --ledger --think-first --think-predict 1024" bash scripts/run_rerun.sh

# LoRA v2: run lora/AI624_G11_LoRA_Colab.ipynb on Colab (L4 GPU), copy the adapter to
# ~/models/qwen3-1.7b-lora-dev.gguf, then merge, quantize with the dev imatrix and run (about 2.5 hours)
STEPS="5" NAME="final3_lora2" FINAL="--ctx --ledger --think-first --think-predict 1024" bash scripts/run_rerun.sh

# all tables and charts (runs anywhere, from the files in results/)
python3 scripts/analyze_final.py
```

`python3 -m harness.run_session --split custom --oracle --no-server` replays the correct answers
for our 5 tasks and needs no model; it checks the tasks and the harness (5/5 pass).

## Results

### Nov 19: baseline (BF16) and F16

| | BF16 | F16 |
|---|---|---|
| Reading speed (prefill), 512-token prompt | 1.46 tok/s | 37.6 tok/s |
| Writing speed (decode), empty context | 1.15 tok/s | 3.40 tok/s |
| Writing speed at 16k context | - | 0.70 tok/s |
| Energy per written token | 5.98 J | 1.75 J |

The Cortex-A76 has no BF16 hardware, so BF16 reads a prompt about 25x slower than F16.
Memory at 16k context (F16): weights 3,875 MiB + KV cache 1,792 MiB = 5,738 MiB of 8,062 MiB.
First real agent run (F16, BFCL task 122): solved 4/4, but the model re-read 35,891 tokens for a
5,454-token conversation (6.6x); 26.5 min, 13.5 kJ.

### Dec 2: smaller model, prompt caching, shorter tool outputs

Full tables: [results/day2/summary.md](results/day2/summary.md).

| Model | Size | Read 512 | Write, empty context | Write at 8k | J per written token |
|---|---|---|---|---|---|
| F16 | 4.07 GB | 37.6 tok/s | 3.40 tok/s | 1.18 tok/s | 1.75 |
| Q8_0 | 2.17 GB | 43.2 tok/s | 6.46 tok/s | 1.45 tok/s | 0.87 |
| Q4_K_M | 1.28 GB | 56.0 tok/s | 10.48 tok/s | 1.54 tok/s | 0.53 |

Both quantized models use an importance matrix built from the dev tasks only.

| BFCL task 122 | Result | Tokens re-read | Time | Energy | Server memory |
|---|---|---|---|---|---|
| F16, cache off (Nov 19) | 4/4 | 35,891 (6.6x) | 26.5 min | 13.5 kJ | 5,738 MiB |
| Q4_K_M, cache off | 4/4 | 35,973 (6.6x) | 19.7 min | 9.5 kJ | 3,941 MiB |
| Q4_K_M, cache on | 4/4 | 5,414 (1.0x) | 6.2 min | 2.7 kJ | 3,941 MiB |

Our 5 long tasks (Q4_K_M + caching + every tool output cut to 2048 tokens): every tool call was
valid. C (control) and D (remember a $2,750 bonus from turn 0) were solved 8/8. A, B and E grew
past the 16,384-token context (16,403 to 17,132 tokens) before their final question, so the
server refused the request. The model's own text replies (1,500 to 2,800 tokens per task) are
what pushed them over, and writing those replies takes most of the time. Next step: smarter
context management.

### Dec 10-15: context management, state controller, final setup, LoRA

Full tables: [results/final/summary.md](results/final/summary.md) (made by scripts/analyze_final.py).

**Final setup (final3):** Q4_K_M, KV cache f16, 4 threads, prompt caching, tool outputs cut to
2048 tokens, context management (`--ctx`), state controller (`--ledger`), thinking only on the
first model call of each turn (`--think-first --think-predict 1024`).

What each step showed:

- **Context management** keeps the long tasks far below the limit: with perfect answers the
  final context drops from 13,600-15,700 to 5,200-5,600 tokens, and no run overflowed again.
- **KV cache q8_0** saves about 840 MiB but made the agent 2.2x slower on the Pi, so f16 was kept.
  Four threads read fastest; writing speed is flat beyond 2-3 threads.
- **Full thinking on every step** used 4x the time and energy (538 min, 198 kJ) and passed
  fewer turns; thinking only on the first call of each turn keeps the benefit at a fraction of
  the cost.
- **The state controller** keeps facts and pending instructions outside the conversation, so
  shrinking old turns cannot remove them. It fixed the long tasks (1/5 -> 4/5) for about
  13% more time.

| Version (Pi, Qwen3-1.7B) | Long tasks: solved, turns | Long: time, energy | Test Q8_0 | Test Q4_K_M | Single-step Q4_K_M |
|---|---|---|---|---|---|
| Before the controller (Dec 10-11) | 1/5, 36/40 | 116 min, 47.7 kJ | 1/8, 13/31 | 0/8, 11/31 | 24/31 |
| State controller (ledger) | 4/5, 39/40 | 129 min, 55.7 kJ | 4/8, 21/31 | 3/8, 19/31 | 25/31 |
| **Final setup (final3)** | **4/5, 39/40** | 131 min, 56.4 kJ | **4/8, 22/31** | 2/8, 18/31 | **26/31** |
| final3 + LoRA v1 | 1/5, 36/40 | 56 min, 26.2 kJ | - | 1/8, 16/31 | - |
| final3 + LoRA v2 | 2/5, 37/40 | 78 min, 35.2 kJ | - | 3/8, 19/31 | - |

Long tasks and test runs: Q4_K_M peaks at about 3.9-4.0 GB of memory, Q8_0 at 5.4 GB; every tool
call in the final runs was valid; no run throttled (max 74 C). The Dec 10-11 test runs used
KV q8_0. Two final runs (final2, final3) produced the same 14,004 tokens on the long tasks: the
setup is deterministic on the Pi.

**Task B** (follow at turn 7 what a colleague asked at turn 0, then reply to her) fails in every
version at turn 7: the colleague's user id never appears in the conversation, and the model sends
the reply to the wrong person.

**LoRA** (rank 16, 2 epochs, 25 BFCL dev tasks only; merged and quantized with the same imatrix):

- v1 was trained on BFCL's ground-truth calls with a fixed "Done." reply and no reasoning. The
  model stopped thinking (empty reasoning on 37/37 first calls) and stopped after one call:
  2.2x faster, clearly less accurate.
- v2 was trained on the base model's own passed dev turns, with its reasoning. It is 29% faster
  with 27% less energy (long + test), equal to base on the test tasks (they differ on one turn
  of one task), but it still skips its reasoning more often than base (28/37 vs 10/37 first
  calls on the long tasks), which broke tasks A and E at turn 7.
- Conclusion: with 25 short dev tasks, LoRA trades accuracy for speed; the state controller
  gives the accuracy. The final setup uses no adapter.

## AI use

Claude (Anthropic) was used to help plan the work, write and debug code, troubleshoot the Pi and
draft slides and reports. All experiments were run by the group on our own Pi, and all numbers
come from the files in results/. The group reviewed everything and takes responsibility for it.
