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
lora/       LoRA: training data from the 25 dev tasks (make_lora_data.py -> train_dev.jsonl)
            and the Colab notebook that trains the adapter and converts it to GGUF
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
| scripts/run_final.sh | the final pipeline: KV-cache and thread sweeps, context management, Q8 vs Q4 accuracy, single-step study, LoRA |
| scripts/analyze_final.py | tables (results/final/summary.md) and charts for the final runs |
| lora/make_lora_data.py | LoRA training examples from the 25 dev tasks in the exact harness prompt format |
| lora/AI624_G11_LoRA_Colab.ipynb | trains the LoRA adapter on a Colab GPU and exports it as GGUF |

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

# final pipeline (inside tmux): steps 1-7, then step 8 once the LoRA adapter
# from Colab is in ~/models/qwen3-1.7b-lora-dev.gguf
bash scripts/run_final.sh
STEPS="8" bash scripts/run_final.sh
python3 scripts/analyze_final.py

# LoRA training data (already in the repo; rebuild with)
python3 lora/make_lora_data.py --tokenizer ~/models/Qwen3-1.7B/tokenizer.json
```

`python3 -m harness.run_session --split custom --oracle --no-server` replays the correct answers
for our 5 tasks and needs no model; it checks the tasks and the harness (5/5 pass).

## Results so far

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

## AI use

Claude (Anthropic) was used to help plan the work, write and debug code, troubleshoot the Pi and
draft slides and reports. All experiments were run by the group on our own Pi, and all numbers
come from the files in results/. The group reviewed everything and takes responsibility for it.
