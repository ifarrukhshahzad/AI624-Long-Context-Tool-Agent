#!/usr/bin/env python3
"""
run_session.py - Runs one BFCL task turn by turn and logs everything.

For every model call it logs (project spec, Task 2 "client harness"):
  tokens sent and reprocessed, prefill time, decode time, tool time,
  and call validity of every tool call the model emits.
After every user turn it runs BFCL's ground-truth calls in a separate
environment and compares states -> turn pass/fail; session success means
every turn passed.

Modes:
  --oracle   replay BFCL's ground-truth calls instead of the model. Checks that
             the environment + checker work (oracle must score 100%) and
             measures how long the context grows, without spending Pi time.
  default    call llama-server (start it with scripts/start_server.sh).

Examples (from the repo root):
  python3 -m harness.run_session --task multi_turn_long_context_100 --oracle
  python3 -m harness.run_session --task multi_turn_long_context_100
  python3 -m harness.run_session --split dev --limit 3 --oracle
  python3 -m harness.run_session --split custom --oracle   (our long tasks)

Options added after the baseline (each one is a single measured change):
  --cache     prompt caching ON (cache_prompt=true): llama-server keeps the
              conversation it has already processed and only reads the new part
  --cap N     context management: every tool output is cut to its first N tokens
              (exact tokens via llama-server /tokenize + /detokenize)
  --tag NAME  label for this run's log/summary files (e.g. q4km_cache_cap2048)
  python3 -m harness.run_session --split custom --cache --cap 2048 --tag q4km

Final-phase options:
  --ctx         context management (harness/context.py): short-reply rule, older
                turns shrunk (tool outputs to --ctx-tool tokens, the model's text
                to --ctx-reply tokens), and a budget guard so the prompt always
                fits in --ctx-size minus --n-predict
  --single-step score every turn on its own: the history before turn t is the
                ground truth (BFCL's correct calls and their outputs), the model
                only plays turn t. Compare with the normal whole-session run.
  --tokenizer P oracle without a server: exact tokens from a Hugging Face
                tokenizer.json (e.g. the Qwen3-1.7B one)
  python3 -m harness.run_session --split custom --cache --cap 2048 --ctx --tag final
  python3 -m harness.run_session --split test --cache --cap 2048 --ctx --single-step --tag q4_single
"""

import argparse
import json
import re
import os
import time
import urllib.error
import urllib.request
from datetime import datetime

from harness import context as ctxm
from harness.bfcl_env import Env, load_custom_tasks, load_task, parse_call_string, states_match
from harness.llm_client import LlamaServerClient
from harness.prompt import SYSTEM_TEXT, parse_tool_calls, render

THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)


def strip_think(text):
    """Qwen3 thinking mode: keep only what follows the reasoning. An unfinished
    <think> block (reply limit reached) leaves nothing visible."""
    text = THINK_RE.sub("", text)
    return "" if "<think>" in text else text
from harness.validity import check_call
from tasks.checks import run_check

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


TOKENIZER = None   # set by --tokenizer (oracle runs without a server)


def count_tokens(server, text):
    """Exact token count from llama-server /tokenize; None if no server."""
    if TOKENIZER is not None and not server:
        return len(TOKENIZER.ids(text))
    if not server:
        return None
    try:
        req = urllib.request.Request(server.rstrip("/") + "/tokenize",
                                     data=json.dumps({"content": text}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return len(json.loads(r.read())["tokens"])
    except Exception:
        return None


def cap_output(server, text, cap):
    """Cut a tool output to its first `cap` tokens (same rule as
    scripts/preview_output_cap.py). Without a server (oracle --no-server) it
    falls back to about 3 characters per token."""
    if not cap:
        return text
    if server:
        try:
            def post(path, body):
                req = urllib.request.Request(server.rstrip("/") + path,
                                             data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    return json.loads(r.read())
            ids = post("/tokenize", {"content": text})["tokens"]
            if len(ids) <= cap:
                return text
            cut = post("/detokenize", {"tokens": ids[:cap]})["content"]
            return cut + f" ...[truncated, {len(ids)} tokens total]"
        except Exception:
            pass
    if TOKENIZER is not None:
        ids = TOKENIZER.ids(text)
        if len(ids) <= cap:
            return text
        return TOKENIZER.text(ids[:cap]) + f" ...[truncated, {len(ids)} tokens total]"
    limit = cap * 3
    if len(text) <= limit:
        return text
    return text[:limit] + f" ...[truncated, ~{len(text) // 3} tokens total]"


def new_totals():
    return {"calls": 0, "valid": 0, "prompt_tokens": 0, "prefill_ms": 0.0,
            "decode_ms": 0.0, "tool_ms": 0.0, "llm_calls": 0, "cached_tokens": 0,
            "wall_s": 0.0, "guard_used": 0}


def token_ops(args):
    if args.server:
        return ctxm.ServerTokens(args.server)
    if TOKENIZER is not None:
        return TOKENIZER
    return ctxm.CharTokens()


def play_turn(task_id, turn, messages, schemas, by_name, model_env, client, oracle_queue,
              args, ops, sys_text, totals, log, single=False):
    """One user turn: model (or oracle) calls, tools run, results appended.
    Returns (overflow, server_error)."""
    render_fn = lambda msgs: render(msgs, schemas, sys_text)
    budget = args.ctx_size - args.n_predict
    for step in range(args.max_steps):
        rec = {"task": task_id, "turn": turn, "step": step}
        if single:
            rec["single_step"] = True
        if args.ctx:
            prompt, n_tok, guard = ctxm.fit_budget(messages, turn, ops, render_fn, budget)
            rec["prompt_tokens_est"] = n_tok
            if guard:
                rec["guard"] = guard
                totals["guard_used"] += 1
        else:
            prompt = render_fn(messages)
        if args.think:
            # Qwen3 thinking mode: end the prompt before the empty <think></think>
            # block, so the model writes its own reasoning first
            prompt = prompt[: prompt.rindex("<think>")]
        rec["prompt_chars"] = len(prompt)
        if args.oracle:
            if oracle_queue:
                name, a = oracle_queue.pop(0)
                text = "<tool_call>\n" + json.dumps({"name": name, "arguments": a}) + "\n</tool_call>"
            else:
                text = "Done."
            rec["prompt_tokens"] = rec.get("prompt_tokens_est") or count_tokens(args.server, prompt)
        else:
            try:
                out = client.complete(prompt)
            except urllib.error.HTTPError as e:
                # llama-server refuses prompts longer than its context (-c 16384)
                rec["error"] = f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"
                log.write(json.dumps(rec) + "\n")
                log.flush()
                # only "exceeds the available context size" is a context overflow;
                # other errors (e.g. 503 while the model is still loading) are not
                overflow = "exceeds the available context" in rec["error"]
                print(f"  ! server error at turn {turn} step {step}: {rec['error'][:120]}")
                return overflow, True
            text = out.pop("text")
            rec.update(out)
            totals["llm_calls"] += 1
            totals["prompt_tokens"] += out["prompt_tokens"] or 0
            totals["prefill_ms"] += out["prefill_ms"] or 0
            totals["decode_ms"] += out["decode_ms"] or 0
            totals["cached_tokens"] += out["cached_tokens"] or 0
            totals["wall_s"] += out["wall_s"] or 0

        rec["text"] = text[:4000]
        if args.think:
            # the reasoning is used for this answer only; the history keeps the
            # visible part (as Qwen3's own chat template does)
            text = strip_think(text)
        calls = parse_tool_calls(text)
        messages.append({"role": "assistant", "content": text, "turn": turn})
        rec["n_calls"] = len(calls)
        rec["calls"] = []
        t0 = time.time()
        for raw, parsed in calls:
            ok, why = check_call(parsed, by_name)
            totals["calls"] += 1
            totals["valid"] += ok
            if ok:
                result = model_env.execute(parsed["name"], parsed.get("arguments", {}))
            else:
                result = json.dumps({"error": f"invalid call: {why}"})
            full_chars = len(result)
            result = cap_output(args.server, result, args.cap)
            messages.append({"role": "tool", "content": result, "turn": turn})
            rec["calls"].append({"call": raw[:300], "valid": ok, "reason": why,
                                 "result_chars": full_chars,
                                 "result_chars_kept": len(result)})
        rec["tool_ms"] = round((time.time() - t0) * 1000, 2)
        totals["tool_ms"] += rec["tool_ms"]
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if not calls:
            break
    return False, False


def start_turn(messages, turn, user_msgs, args, ops):
    """Shrink the previous turn (context management), then add the user message(s)."""
    if args.ctx and turn > 0 and not getattr(args, "no_shrink", False):
        ctxm.compact_turn(messages, turn - 1, ops, args.ctx_tool, args.ctx_reply)
    for m in user_msgs:
        messages.append({"role": m["role"], "content": m["content"], "turn": turn})


def replay_gt_turn(messages, turn, calls, schemas, by_name, env, args, ops, sys_text):
    """Ground-truth history for single-step mode: the correct calls of a turn,
    rendered the same way the oracle does, with their real (capped) outputs."""
    class Null:
        def write(self, *_):
            pass
        def flush(self):
            pass
    oracle_args = argparse.Namespace(**{**vars(args), "oracle": True})
    queue = [parse_call_string(c) for c in calls]
    play_turn("gt", turn, messages, schemas, by_name, env, None, queue, oracle_args,
              ops, sys_text, new_totals(), Null())


def summarize(task_id, task, args, turn_results, overflow, server_error, totals,
              final_prompt, check_msg, success):
    return {
        "task": task_id,
        "mode": ("oracle" if args.oracle else "model") + ("_single" if args.single_step else ""),
        "tag": args.tag,
        "cache_prompt": args.cache,
        "tool_output_cap": args.cap,
        "ctx": args.ctx,
        "ctx_tool": args.ctx_tool if args.ctx else None,
        "ctx_reply": args.ctx_reply if args.ctx else None,
        "short_rule": bool(args.ctx and not args.no_short_rule),
        "shrink": bool(args.ctx and not args.no_shrink),
        "think": args.think,
        "n_predict": args.n_predict,
        "turns": len(task["question"]),
        "turns_passed": sum(turn_results),
        "turn_results": turn_results,
        "session_success": success,
        "functional_check": check_msg,
        "context_overflow": overflow,
        "server_error": server_error,
        "call_validity": round(totals["valid"] / totals["calls"], 3) if totals["calls"] else None,
        "final_context_chars": len(final_prompt),
        "final_context_tokens": count_tokens(args.server, final_prompt),
        **totals,
    }


def run_task(task_id, schemas, args, log):
    task, gt_turns = load_task(task_id)
    by_name = {s["name"]: s for s in schemas}
    model_env, gt_env = Env(task), Env(task)
    client = None if args.oracle else LlamaServerClient(args.server, cache_prompt=args.cache,
                                                         n_predict=args.n_predict)
    ops = token_ops(args)
    sys_text = SYSTEM_TEXT + (" " + ctxm.SHORT_REPLY_RULE if args.ctx and not args.no_short_rule else "")
    messages = []
    turn_results = []
    overflow = server_error = False
    totals = new_totals()

    for turn, user_msgs in enumerate(task["question"]):
        start_turn(messages, turn, user_msgs, args, ops)
        oracle_queue = [parse_call_string(c) for c in gt_turns[turn]] if args.oracle else []
        overflow, server_error = play_turn(task_id, turn, messages, schemas, by_name, model_env,
                                           client, oracle_queue, args, ops, sys_text, totals, log)
        for c in gt_turns[turn]:
            name, a = parse_call_string(c)
            gt_env.execute(name, a)
        ok, diffs = states_match(model_env, gt_env)
        turn_results.append(ok)
        print(f"  turn {turn}: {'PASS' if ok else 'FAIL'}"
              + ("" if ok else f" (differs: {', '.join(diffs[:4])})"), flush=True)
        if overflow or server_error:
            break

    final_prompt = render(messages, schemas, sys_text)
    check_ok, check_msg = run_check(task_id, model_env)
    n_turns = len(task["question"])
    success = (len(turn_results) == n_turns and all(turn_results)
               and check_ok is not False)
    if check_ok is not None:
        print(f"  functional check: {'PASS' if check_ok else 'FAIL'} - {check_msg}")
    return summarize(task_id, task, args, turn_results, overflow, server_error, totals,
                     final_prompt, check_msg, success)


def run_task_single(task_id, schemas, args, log):
    """Single-step study: for each turn t, fresh environments, ground-truth
    history for turns 0..t-1, the model plays turn t only, then the state is
    compared. Turns are independent, so one bad turn does not sink the rest."""
    task, gt_turns = load_task(task_id)
    by_name = {s["name"]: s for s in schemas}
    client = None if args.oracle else LlamaServerClient(args.server, cache_prompt=args.cache,
                                                         n_predict=args.n_predict)
    ops = token_ops(args)
    sys_text = SYSTEM_TEXT + (" " + ctxm.SHORT_REPLY_RULE if args.ctx and not args.no_short_rule else "")
    turn_results = []
    overflow_any = error_any = False
    totals = new_totals()
    final_prompt = ""
    for t in range(len(task["question"])):
        model_env, gt_env = Env(task), Env(task)
        messages = []
        for prev in range(t):
            start_turn(messages, prev, task["question"][prev], args, ops)
            replay_gt_turn(messages, prev, gt_turns[prev], schemas, by_name, model_env,
                           args, ops, sys_text)
            for c in gt_turns[prev]:
                name, a = parse_call_string(c)
                gt_env.execute(name, a)
        start_turn(messages, t, task["question"][t], args, ops)
        queue = [parse_call_string(c) for c in gt_turns[t]] if args.oracle else []
        overflow, err = play_turn(task_id, t, messages, schemas, by_name, model_env, client,
                                  queue, args, ops, sys_text, totals, log, single=True)
        overflow_any |= overflow
        error_any |= err
        for c in gt_turns[t]:
            name, a = parse_call_string(c)
            gt_env.execute(name, a)
        ok, diffs = states_match(model_env, gt_env)
        ok = ok and not err
        turn_results.append(ok)
        print(f"  turn {t} (alone): {'PASS' if ok else 'FAIL'}"
              + ("" if ok else f" (differs: {', '.join(diffs[:4])})"), flush=True)
        final_prompt = render(messages, schemas, sys_text)
    success = all(turn_results)
    return summarize(task_id, task, args, turn_results, overflow_any, error_any, totals,
                     final_prompt, "single-step: functional check not used", success)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", help="task id, or several separated by commas")
    ap.add_argument("--split", choices=["dev", "test", "all", "custom"],
                    help="dev/test/all = BFCL tasks from configs/bfcl_tasks.json; "
                         "custom = our long tasks from tasks/long_tasks.json")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--server", default="http://127.0.0.1:8080")
    ap.add_argument("--no-server", action="store_true", help="oracle mode without token counting")
    ap.add_argument("--max-steps", type=int, default=6, help="model calls per user turn")
    ap.add_argument("--n-predict", type=int, default=512)
    ap.add_argument("--cache", action="store_true",
                    help="prompt caching ON (baseline: off)")
    ap.add_argument("--cap", type=int, default=0,
                    help="cut every tool output to N tokens (0 = no cut, baseline)")
    ap.add_argument("--ctx", action="store_true",
                    help="context management: short replies, shrink older turns, budget guard")
    ap.add_argument("--ctx-tool", type=int, default=256,
                    help="tokens kept of each tool output once its turn is over (--ctx)")
    ap.add_argument("--ctx-reply", type=int, default=64,
                    help="tokens kept of the model's text once its turn is over (--ctx)")
    ap.add_argument("--ctx-size", type=int, default=16384, help="server context (-c)")
    ap.add_argument("--no-short-rule", action="store_true",
                    help="with --ctx: leave out the short-reply rule")
    ap.add_argument("--no-shrink", action="store_true",
                    help="with --ctx: do not shrink finished turns (the budget guard stays on)")
    ap.add_argument("--think", action="store_true",
                    help="Qwen3 thinking mode: the model reasons before each answer "
                         "(reply limit raised to --think-predict)")
    ap.add_argument("--think-predict", type=int, default=2048,
                    help="reply limit in thinking mode (reasoning + answer)")
    ap.add_argument("--single-step", action="store_true",
                    help="ground-truth history, model plays one turn at a time")
    ap.add_argument("--tokenizer", help="tokenizer.json for exact tokens without a server")
    ap.add_argument("--tag", default="", help="label added to the output file names")
    ap.add_argument("--outdir", default=os.path.join(ROOT, "results", "sessions"))
    args = ap.parse_args()
    if args.no_server:
        args.server = None
    if args.think:
        args.n_predict = max(args.n_predict, args.think_predict)
    if args.tokenizer:
        global TOKENIZER
        from tokenizers import Tokenizer
        TOKENIZER = ctxm.HFTokens(Tokenizer.from_file(args.tokenizer))

    with open(os.path.join(ROOT, "configs", "tool_schemas.json")) as f:
        schemas = json.load(f)
    if args.task:
        ids = args.task.split(",")
    elif args.split == "custom":
        ids = [t["id"] for t in load_custom_tasks()]
    else:
        with open(os.path.join(ROOT, "configs", "bfcl_tasks.json")) as f:
            tasks = json.load(f)["tasks"]
        ids = [t["id"] for t in tasks if args.split in (None, "all") or t["split"] == args.split]
        if args.limit:
            ids = ids[:args.limit]

    os.makedirs(args.outdir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode = "oracle" if args.oracle else "model"
    if args.single_step:
        mode += "_single"
    if args.tag:
        mode += "_" + args.tag
    log_path = os.path.join(args.outdir, f"{mode}_{stamp}.jsonl")
    sum_path = os.path.join(args.outdir, f"{mode}_{stamp}_summary.json")
    summaries = []
    with open(log_path, "w") as log:
        for tid in ids:
            print(f"[{tid}]", flush=True)
            s = (run_task_single if args.single_step else run_task)(tid, schemas, args, log)
            summaries.append(s)
            print(f"  -> session {'SUCCESS' if s['session_success'] else 'FAIL'}, "
                  f"turns {s['turns_passed']}/{s['turns']}, validity {s['call_validity']}, "
                  f"context {s['final_context_tokens'] or s['final_context_chars']} "
                  f"{'tokens' if s['final_context_tokens'] else 'chars'}", flush=True)
    with open(sum_path, "w") as f:
        json.dump(summaries, f, indent=2)
    n = len(summaries)
    print(f"\n{n} tasks: session success {sum(s['session_success'] for s in summaries)}/{n}, "
          f"turns {sum(s['turns_passed'] for s in summaries)}/{sum(s['turns'] for s in summaries)}")
    print(f"log: {log_path}\nsummary: {sum_path}")


if __name__ == "__main__":
    main()
