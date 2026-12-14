#!/usr/bin/env python3
"""
make_trace_data.py - LoRA training data from the model's OWN successful runs on the
25 BFCL DEV tasks (self-distillation). Replaces make_lora_data.py.

Why: the first adapter (Dec 13) was trained on BFCL's ground-truth calls with a fixed
"Done." reply and no reasoning. It learned an empty <think></think>, one call, then
"Done.", and on the Pi it lost multi-step follow-through (long tasks 1/5, 36/40).

Here every example is one real model call from a run of the base Q4_K_M model with the
final setup (--ctx --ledger --think-first) and --trace:
  prompt = exactly what llama-server received (notebook, nudges, shrunk history ...)
  target = exactly what the model wrote (its reasoning when thinking was on, its tool
           call, its own short closing reply), or the answer of a notebook check
Only correct behaviour is kept:
  - dev tasks only (the 8 test tasks and our 5 long tasks are never used)
  - only turns that PASSED the state check
  - agent steps: no invalid call, no call that returned an error, no price rejection,
    no repeat stop, no truncated thinking, and not a reply that the controller had to
    correct (nudge, completion reminder, claim check, rejected-call follow-up)
  - notebook checks (full runs only): yes/no answers, and extractions that parse
Duplicates (same prompt and target in the full and the single-step run) are kept once.

Usage (from the repo root), after runs with --trace on the dev split:
  python3 lora/make_trace_data.py --sessions /content/trace_sessions --out /content/train_trace.jsonl
Writes {"task","turn","step","kind","prompt","target"} per line (same fields the
notebook reads).
"""

import argparse
import glob
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from harness import ledger as ledgerm   # noqa: E402

BAD_FLAGS = ("error", "think_truncated", "nudge", "reminder", "claim_nudge", "rejected_nudge",
             "price_rejected", "repeat_stop", "call_errors")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", required=True, help="folder with the --trace runs")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(os.path.join(ROOT, "configs", "bfcl_tasks.json")) as f:
        dev = {t["id"] for t in json.load(f)["tasks"] if t["split"] == "dev"}

    seen, rows = set(), []
    stats = {"agent_seen": 0, "agent_kept": 0, "ledger_seen": 0, "ledger_kept": 0,
             "failed_turn": 0, "bad_step": 0, "not_dev": 0}
    for tpath in sorted(glob.glob(os.path.join(args.sessions, "*_trace.jsonl"))):
        stem = tpath[: -len("_trace.jsonl")]
        if not os.path.exists(stem + "_summary.json"):
            print(f"{os.path.basename(tpath)}: no summary (run did not finish), skipped")
            continue
        summ = json.load(open(stem + "_summary.json"))
        single = any(s["mode"].endswith("_single") for s in summ)
        passed = {(s["task"], t): ok for s in summ for t, ok in enumerate(s["turn_results"])}
        steps = {}
        for line in open(stem + ".jsonl"):
            r = json.loads(line)
            if "step" in r and not r.get("ledger"):
                steps[(r["task"], r["turn"], r["step"])] = r
        n_file = 0
        for line in open(tpath):
            t = json.loads(line)
            kind = t["kind"]
            stats[kind + "_seen"] += 1
            if t["task"] not in dev:
                stats["not_dev"] += 1
                continue
            if not passed.get((t["task"], t["turn"])):
                stats["failed_turn"] += 1
                continue
            if kind == "agent":
                r = steps.get((t["task"], t["turn"], t["step"]))
                if (r is None or any(r.get(k) for k in BAD_FLAGS)
                        or not all(c["valid"] for c in r.get("calls", []))):
                    stats["bad_step"] += 1
                    continue
            else:
                if single:
                    # single-step runs replay earlier turns, so their notebook checks
                    # belong to turns the model did not play
                    continue
                ans = t["target"].strip().lower()
                if t["n_predict"] == 3:
                    if not (ans.startswith("yes") or ans.startswith("no")):
                        stats["bad_step"] += 1
                        continue
                elif not ledgerm.parse(t["target"])[2]:
                    stats["bad_step"] += 1
                    continue
            key = hashlib.md5((t["prompt"] + "\x00" + t["target"]).encode()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            stats[kind + "_kept"] += 1
            n_file += 1
            rows.append({"task": t["task"], "turn": t["turn"], "step": t.get("step", -1), "kind": kind,
                         "prompt": t["prompt"], "target": t["target"]})
        print(f"{os.path.basename(tpath)}: {n_file} examples kept")

    with open(args.out, "w") as out:
        for r in rows:
            out.write(json.dumps(r) + "\n")
    think = sum(1 for r in rows if r["kind"] == "agent" and r["target"].lstrip().startswith("<think>"))
    print(json.dumps(stats))
    print(f"{len(rows)} examples ({stats['agent_kept']} agent, of which {think} with reasoning; "
          f"{stats['ledger_kept']} notebook checks) from {len({r['task'] for r in rows})} dev tasks -> {args.out}")


if __name__ == "__main__":
    main()
