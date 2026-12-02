#!/usr/bin/env python3
"""
make_calib.py - Builds the calibration text for llama-imatrix.

Why: an importance matrix (imatrix) records which weights matter most on real
inputs, so quantization can keep those more precise. We want it to reflect OUR
workload (Qwen3 chat format, tool schemas, tool calls, tool outputs), so we
build the text from the agent sessions themselves.

What it does: replays every DEV task (the 25 BFCL dev tasks + our long tasks)
with the ground-truth calls (oracle, no model), renders each conversation in
Qwen3's chat format, and writes them one after another to a text file. The
system prompt with the 30 tool schemas appears once at the start; tool outputs
are cut to about --cap-chars characters so all tasks fit in a small budget.
The 8 TEST tasks are never used, so the test results stay fair.

  python3 scripts/make_calib.py --out results/day2/calib.txt
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from harness.bfcl_env import Env, load_custom_tasks, load_task, parse_call_string  # noqa: E402
from harness.prompt import render  # noqa: E402


def oracle_messages(task_id, cap_chars):
    task, gt = load_task(task_id)
    env = Env(task)
    msgs = []
    for turn, user_msgs in enumerate(task["question"]):
        msgs += [{"role": m["role"], "content": m["content"]} for m in user_msgs]
        for call in gt[turn]:
            name, args = parse_call_string(call)
            msgs.append({"role": "assistant", "content": "<tool_call>\n"
                         + json.dumps({"name": name, "arguments": args}) + "\n</tool_call>"})
            out = env.execute(name, args)
            if len(out) > cap_chars:
                out = out[:cap_chars] + " ...[truncated]"
            msgs.append({"role": "tool", "content": out})
        msgs.append({"role": "assistant", "content": "Done."})
    return msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "day2", "calib.txt"))
    ap.add_argument("--cap-chars", type=int, default=900)
    args = ap.parse_args()

    with open(os.path.join(ROOT, "configs", "tool_schemas.json")) as f:
        schemas = json.load(f)
    with open(os.path.join(ROOT, "configs", "bfcl_tasks.json")) as f:
        dev = [t["id"] for t in json.load(f)["tasks"] if t["split"] == "dev"]
    ids = dev + [t["id"] for t in load_custom_tasks()]

    parts = []
    for i, tid in enumerate(ids):
        text = render(oracle_messages(tid, args.cap_chars), schemas)
        if i > 0:  # keep the long system prompt only once
            text = text.split("<|im_end|>\n", 1)[1]
        parts.append(text)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    n_chars = sum(len(p) for p in parts)
    print(f"{len(ids)} dev tasks ({len(dev)} BFCL + {len(ids) - len(dev)} ours, no test tasks) "
          f"-> {args.out}, {n_chars:,} chars (~{n_chars // 3:,} tokens)")


if __name__ == "__main__":
    main()
