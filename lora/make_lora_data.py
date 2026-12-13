#!/usr/bin/env python3
"""
make_lora_data.py - LoRA training data from the 25 BFCL DEV tasks only.

The 8 held-out test tasks and our 5 long tasks are never used here, so every
accuracy number after LoRA is on tasks the adapter has never seen.

Each example is one model call exactly as the agent makes it on the Pi:
  prompt = what the harness renders before that call (all 30 tool schemas,
           short-reply rule, tool outputs cut to 2048 tokens, older turns
           shrunk by context management)
  target = the correct next output: one <tool_call> block from BFCL's ground
           truth, or the short closing reply "Done." when the turn is finished
The model therefore learns (1) the right call with the right values and
(2) to stop with one short reply instead of a long summary.

Usage (from the repo root; tokenizer.json from Qwen/Qwen3-1.7B on Hugging Face):
  python3 lora/make_lora_data.py --tokenizer path/to/tokenizer.json
Writes lora/train_dev.jsonl ({"task","turn","step","prompt","target"} per line).
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from harness import context as ctxm                      # noqa: E402
from harness import ledger as ledgerm                    # noqa: E402
from harness import run_session as rs                    # noqa: E402
from harness.bfcl_env import Env, load_task, parse_call_string  # noqa: E402
from harness.prompt import SYSTEM_TEXT, render           # noqa: E402

FINAL_REPLY = "Done."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--cap", type=int, default=2048)
    ap.add_argument("--ctx-tool", type=int, default=256)
    ap.add_argument("--ctx-reply", type=int, default=64)
    ap.add_argument("--ctx-size", type=int, default=16384)
    ap.add_argument("--n-predict", type=int, default=512)
    ap.add_argument("--out", default=os.path.join(ROOT, "lora", "train_dev.jsonl"))
    args = ap.parse_args()

    from tokenizers import Tokenizer
    ops = ctxm.HFTokens(Tokenizer.from_file(args.tokenizer))
    rs.TOKENIZER = ops
    with open(os.path.join(ROOT, "configs", "tool_schemas.json")) as f:
        schemas = json.load(f)
    with open(os.path.join(ROOT, "configs", "bfcl_tasks.json")) as f:
        dev = [t["id"] for t in json.load(f)["tasks"] if t["split"] == "dev"]
    # same system prompt as the final setup on the Pi (--ctx --ledger): short-reply rule
    # plus the look-up rule
    sys_text = SYSTEM_TEXT + " " + ctxm.SHORT_REPLY_RULE + " " + ledgerm.LOOKUP_RULE
    render_fn = lambda msgs: render(msgs, schemas, sys_text)
    budget = args.ctx_size - args.n_predict
    run_args = argparse.Namespace(ctx=True, ctx_tool=args.ctx_tool, ctx_reply=args.ctx_reply)

    n = 0
    lengths = []
    with open(args.out, "w") as out:
        for tid in dev:
            task, gt = load_task(tid)
            env = Env(task)
            messages = []
            for turn, user_msgs in enumerate(task["question"]):
                rs.start_turn(messages, turn, user_msgs, run_args, ops)
                steps = [parse_call_string(c) for c in gt[turn]] + [None]
                for step, call in enumerate(steps):
                    prompt, n_tok, _ = ctxm.fit_budget(messages, turn, ops, render_fn, budget)
                    if call is None:
                        target = FINAL_REPLY
                    else:
                        name, a = call
                        target = ("<tool_call>\n" + json.dumps({"name": name, "arguments": a})
                                  + "\n</tool_call>")
                    out.write(json.dumps({"task": tid, "turn": turn, "step": step,
                                          "prompt": prompt, "target": target}) + "\n")
                    n += 1
                    lengths.append(n_tok)
                    messages.append({"role": "assistant", "content": target, "turn": turn})
                    if call is not None:
                        result = rs.cap_output(None, env.execute(name, a), args.cap)
                        messages.append({"role": "tool", "content": result, "turn": turn})
    lengths.sort()
    print(f"{len(dev)} dev tasks -> {n} examples -> {args.out}")
    print(f"prompt tokens: min {lengths[0]}, median {lengths[len(lengths) // 2]}, max {lengths[-1]}")


if __name__ == "__main__":
    main()
