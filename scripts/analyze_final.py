"""
analyze_final.py - Tables and charts for the final review (results of scripts/run_final.sh).

Reads   results/final/...   (and results/day2/... for the Dec 6 run it is compared with)
Writes  results/final/summary.md      every number used on the slides and in the report
        results/figures/final/*.png

Usage:  python3 scripts/analyze_final.py
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_day import fmt, load_sweep, power_stats, power_window  # noqa: E402

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
DAY = os.path.join(RES, "day2")
FIN = os.path.join(RES, "final")
FIG = os.path.join(RES, "figures", "final")

# Dec 6 oracle (perfect answers), tool outputs cut to 2048 tokens, no context management;
# exact Qwen3 tokens (run_session --oracle --cap 2048)
DEC6_ORACLE = {"A": 15194, "B": 15292, "C": 13610, "D": 15529, "E": 15705}
KV_MIB_16K = {"f16": 1792, "q8_0": 1792 * 8.5 / 16, "q4_0": 1792 * 4.5 / 16}   # 28 layers, 8 KV heads x 128
N_PREDICT = 512
C_DARK, C_MID, C_RED, C_GREY = "#1F5C99", "#4E8FCB", "#C51A4A", "#9AA5B1"


# ---------------------------------------------------------------- loaders
def load_run(folder, tag, mode="model"):
    """Latest summary whose tag is exactly `tag`. Returns (summaries, log path)."""
    files = sorted(glob.glob(os.path.join(folder, "sessions", f"{mode}_{tag}_*_summary.json")))
    for path in reversed(files):
        data = json.load(open(path))
        if data and data[0].get("tag") == tag:
            return data, path.replace("_summary.json", ".jsonl")
    return None, None


def peak_mem(folder, tag):
    path = os.path.join(folder, f"mem_{tag}.txt")
    if not os.path.exists(path):
        return None
    for line in open(path):
        if line.startswith("VmHWM"):
            return int(line.split()[1]) / 1024
    return None


def reply_stats(log):
    """Reply tokens per task from the call log: total, and calls that hit n_predict."""
    out = {}
    if not log or not os.path.exists(log):
        return out
    for line in open(log):
        r = json.loads(line)
        g = r.get("gen_tokens")
        if g is None:
            continue
        t = out.setdefault(r["task"], {"tokens": 0, "calls": 0, "full": 0})
        t["tokens"] += g
        t["calls"] += 1
        t["full"] += g >= N_PREDICT
    return out


def load_runs(folder, tag, mode="model"):
    """All tasks of a run with power, memory and reply stats. Tasks follow each other in
    one power log, so each task's window is its share of it (cumulative wall time). A
    single-task re-run (tag <tag>_<task>, own power log) replaces that task."""
    main, log = load_run(folder, tag, mode)
    if not main:
        return []
    replies = reply_stats(log)
    out, start = [], 0.0
    for s in main:
        end = start + (s.get("wall_s") or 0)
        it = {"tag": tag, "s": s, "power": power_window(os.path.join(folder, f"power_{tag}.csv"), start, end),
              "mem": peak_mem(folder, tag), "reply": replies.get(s["task"])}
        rtag = f"{tag}_{s['task']}"
        rerun, rlog = load_run(folder, rtag, mode)
        if rerun:
            it = {"tag": rtag, "s": rerun[0], "power": power_stats(os.path.join(folder, f"power_{rtag}.csv")),
                  "mem": peak_mem(folder, rtag), "reply": reply_stats(rlog).get(s["task"])}
        out.append(it)
        start = end
    return out


def letter(task):
    return task.split("_")[1] if task.startswith("long_") else task.rsplit("_", 1)[-1]


def totals(items):
    ps = [it["power"] for it in items if it["power"]]
    secs = sum(it["s"].get("wall_s") or 0 for it in items)
    kj = sum(p["joules"] for p in ps) / 1000 if ps else None
    mem = max((it["mem"] or 0) for it in items) or None
    rep = [it["reply"] for it in items if it["reply"]]
    return {"min": secs / 60, "kj": kj, "mem": mem,
            "solved": sum(it["s"]["session_success"] for it in items),
            "turns": sum(it["s"]["turns_passed"] for it in items),
            "turns_all": sum(it["s"]["turns"] for it in items),
            "calls": sum(it["s"]["calls"] for it in items),
            "valid": sum(it["s"]["valid"] for it in items),
            "overflow": sum(bool(it["s"].get("context_overflow")) for it in items),
            "reply_tokens": sum(r["tokens"] for r in rep) if rep else None,
            "reply_calls": sum(r["calls"] for r in rep) if rep else None,
            "reply_full": sum(r["full"] for r in rep) if rep else None,
            "cached": sum(it["s"].get("cached_tokens") or 0 for it in items),
            "read": sum(it["s"].get("prompt_tokens") or 0 for it in items),
            "decode_s": sum(it["s"].get("decode_ms") or 0 for it in items) / 1000,
            "prefill_s": sum(it["s"].get("prefill_ms") or 0 for it in items) / 1000}


def bar_labels(ax, xs, vals, nd=1):
    for x, v in zip(xs, vals):
        if v:
            ax.text(x, v, f"{v:.{nd}f}", ha="center", va="bottom", fontsize=8)


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


# ---------------------------------------------------------------- sections
def sec_oracle(md):
    md.append("## 1. Context management with perfect answers (oracle)\n")
    run, _ = load_run(FIN, "oracle_ctx_custom", "oracle")
    if not run:
        md.append("not run\n")
        return
    md.append("| Task | Dec 6 (cap 2048 only) | + context management | Turns passed |")
    md.append("|---|---|---|---|")
    for s in run:
        k = letter(s["task"])
        md.append(f"| {s['task']} | {DEC6_ORACLE.get(k, 0):,} | {fmt(s['final_context_tokens'], 0)} "
                  f"| {s['turns_passed']}/{s['turns']} |")
    test, _ = load_run(FIN, "oracle_ctx_test", "oracle")
    single, _ = load_run(FIN, "oracle_ctx_single", "oracle_single")
    for name, r in [("8 test tasks", test), ("8 test tasks, single-step", single)]:
        if r:
            md.append(f"\n{name}: {sum(s['session_success'] for s in r)}/{len(r)} pass, final context "
                      f"{min(s['final_context_tokens'] or 0 for s in r):,} to "
                      f"{max(s['final_context_tokens'] or 0 for s in r):,} tokens.")
    md.append("")


def sec_kv(md):
    md.append("## 2. Chat memory (KV cache) type, Q4_K_M, flash attention on\n")
    sw = {kv: load_sweep(f"q4km_kv_{kv}", FIN) for kv in KV_MIB_16K}
    if not any(sw.values()):
        md.append("not run\n")
        return
    md.append("| KV type | KV at 16k (MiB) | Read 512 | Read 2048 | Read 8192 | Write d0 | Write d4096 "
              "| Write d8192 | Write d15360 | J/token write d8192 |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for kv, s in sw.items():
        if not s:
            md.append(f"| {kv} | {KV_MIB_16K[kv]:.0f} | not run | | | | | | | |")
            continue
        md.append(f"| {kv} | {KV_MIB_16K[kv]:.0f} | {fmt(s['prefill'].get(512))} | {fmt(s['prefill'].get(2048))} "
                  f"| {fmt(s['prefill'].get(8192))} | {fmt(s['decode'].get(0), 2)} | {fmt(s['decode'].get(4096), 2)} "
                  f"| {fmt(s['decode'].get(8192), 2)} | {fmt(s['decode'].get(15360), 2)} "
                  f"| {fmt(s['j_tok'].get(('decode', 8192)), 2)} |")
    md.append("\nKV at 16k = memory for a full 16,384-token conversation (f16: 114,688 bytes per token; "
              "q8_0 keeps 8.5 bits and q4_0 4.5 bits per number).\n")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    cols = {"f16": C_DARK, "q8_0": C_RED, "q4_0": C_GREY}
    for kv, s in sw.items():
        if s:
            d = sorted(s["decode"].items())
            ax[0].plot([x for x, _ in d], [y for _, y in d], "o-", label=kv, color=cols[kv])
    ax[0].set_title("Writing speed vs conversation length")
    ax[0].set_xlabel("tokens already in memory")
    ax[0].set_ylabel("tok/s")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    ks = list(KV_MIB_16K)
    ax[1].bar(ks, [KV_MIB_16K[k] for k in ks], color=[cols[k] for k in ks])
    bar_labels(ax[1], range(len(ks)), [KV_MIB_16K[k] for k in ks], 0)
    ax[1].set_title("Chat memory for 16k tokens (MiB)")
    for a in ax:
        clean(a)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "kv_cache.png"), dpi=160)
    plt.close(fig)


def sec_threads(md):
    md.append("## 3. Threads (Q4_K_M)\n")
    sw = {t: load_sweep(f"q4km_t{t}", FIN) for t in (1, 2, 3, 4)}
    if not any(sw.values()):
        md.append("not run\n")
        return
    md.append("| Threads | Read 512 | Write d0 | Write d4096 | J/token read 512 | J/token write d0 |")
    md.append("|---|---|---|---|---|---|")
    for t, s in sw.items():
        if s:
            md.append(f"| {t} | {fmt(s['prefill'].get(512))} | {fmt(s['decode'].get(0), 2)} "
                      f"| {fmt(s['decode'].get(4096), 2)} | {fmt(s['j_tok'].get(('prefill', 512)), 2)} "
                      f"| {fmt(s['j_tok'].get(('decode', 0)), 2)} |")
    md.append("")
    ts = [t for t, s in sw.items() if s]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ts, [sw[t]["prefill"].get(512) for t in ts], "o-", color=C_DARK, label="read 512")
    ax2 = ax[0].twinx()
    ax2.plot(ts, [sw[t]["decode"].get(0) for t in ts], "s-", color=C_RED, label="write d0")
    ax[0].set_xlabel("threads")
    ax[0].set_ylabel("read tok/s", color=C_DARK)
    ax2.set_ylabel("write tok/s", color=C_RED)
    ax[0].set_title("Speed vs threads")
    ax[1].plot(ts, [sw[t]["j_tok"].get(("prefill", 512)) for t in ts], "o-", color=C_DARK, label="read 512")
    ax[1].plot(ts, [sw[t]["j_tok"].get(("decode", 0)) for t in ts], "s-", color=C_RED, label="write d0")
    ax[1].set_xlabel("threads")
    ax[1].set_ylabel("J/token")
    ax[1].set_title("Energy per token vs threads")
    ax[1].legend()
    for a in ax:
        a.set_xticks(ts)
        clean(a)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "threads.png"), dpi=160)
    plt.close(fig)


def run_table(md, items):
    md.append("| Task | Solved | Turns | Overflow | Calls valid | Final context | Reply tokens "
              "| Replies at 512 | Time (min) | Energy (kJ) | Peak mem (MiB) |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for it in items:
        s, p, r = it["s"], it["power"], it["reply"] or {}
        md.append(f"| {s['task']} | {'yes' if s['session_success'] else 'no'} "
                  f"| {s['turns_passed']}/{s['turns']} | {'yes' if s.get('context_overflow') else 'no'} "
                  f"| {s['valid']}/{s['calls']} | {fmt(s['final_context_tokens'], 0)} "
                  f"| {fmt(r.get('tokens'), 0)} | {r.get('full', '-')}/{r.get('calls', '-')} "
                  f"| {fmt((s.get('wall_s') or 0) / 60)} | {fmt(p['joules'] / 1000 if p else None)} "
                  f"| {fmt(it['mem'], 0)} |")


def total_row(label, t):
    hit = t["cached"] / (t["cached"] + t["read"]) * 100 if t["cached"] + t["read"] else None
    dec = t["decode_s"] / (t["decode_s"] + t["prefill_s"]) * 100 if t["decode_s"] + t["prefill_s"] else None
    return (f"| {label} | {t['solved']} | {t['turns']}/{t['turns_all']} | {t['overflow']} "
            f"| {t['valid']}/{t['calls']} | {fmt(t['reply_tokens'], 0)} | {fmt(t['min'])} | {fmt(t['kj'])} "
            f"| {fmt(t['mem'], 0)} | {fmt(hit)}% | {fmt(dec)}% |")


TOTAL_HEAD = ("| Run | Solved | Turns | Overflows | Calls valid | Reply tokens | Time (min) | Energy (kJ) "
              "| Peak mem (MiB) | Cache hit | Time writing |\n|---|---|---|---|---|---|---|---|---|---|---|")


def sec_long(md):
    md.append("## 4. Our 5 long tasks: step by step\n")
    md.append("Every row changes one thing. KV = chat memory (KV cache) type; f16 unless stated.\n")
    runs = [("Dec 6: Q4 + cache + cap 2048", load_runs(DAY, "q4km_cache_cap2048")),
            ("+ context management", load_runs(FIN, "q4km_ctx")),
            ("+ context management, KV q8_0", load_runs(FIN, "q4km_ctx_kvq8")),
            ("+ context management, no short-reply rule", load_runs(FIN, "q4km_ctx_norule")),
            ("D, C only: no short-reply rule, no shrinking", load_runs(FIN, "q4km_ctx_norule_noshrink")),
            ("final setup", load_runs(FIN, "q4km_ctx_final"))]
    md.append(TOTAL_HEAD)
    for label, items in runs:
        if items:
            md.append(total_row(label, totals(items)))
    for label, items in runs[1:]:
        if items:
            md.append(f"\n### {label}\n")
            run_table(md, items)
    md.append("")
    sec_turn7(md, runs[1:])
    done = [(l, i) for l, i in runs if i and len(i) == 5]
    if len(done) < 2:
        return
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    letters = ["A", "B", "C", "D", "E"]
    w = 0.8 / len(done)
    cols = [C_GREY, C_MID, C_DARK, C_RED, "#E8A33D", "#5B8C5A"]
    for j, (label, items) in enumerate(done):
        by = {letter(it["s"]["task"]): it for it in items}
        xs = [i + (j - (len(done) - 1) / 2) * w for i in range(5)]
        ax[0].bar(xs, [by[k]["s"]["turns_passed"] if k in by else 0 for k in letters], w,
                  color=cols[j % 6], label=label)
        ax[1].bar(xs, [(by[k]["s"].get("wall_s") or 0) / 60 if k in by else 0 for k in letters], w, color=cols[j % 6])
        ax[2].bar(xs, [by[k]["power"]["joules"] / 1000 if k in by and by[k]["power"] else 0 for k in letters], w,
                  color=cols[j % 6])
    for a, t in zip(ax, ["Turns passed (of 8)", "Time (min)", "Energy (kJ)"]):
        a.set_xticks(range(5))
        a.set_xticklabels(letters)
        a.set_title(t)
        clean(a)
    ax[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "long_tasks.png"), dpi=160)
    plt.close(fig)


def sec_turn7(md, runs):
    """What the model did in the last turn (the one that needs the early detail)."""
    md.append("### Turn 7 of the long tasks: what the model did\n")
    md.append("Calls in order; the model's text is logged from the reruns on (run_session saves it).\n")
    md.append("| Run | Task | Passed | Calls | Model text (start) |")
    md.append("|---|---|---|---|---|")
    for label, items in runs:
        if not items:
            continue
        _, log = load_run(FIN, items[0]["tag"])
        steps = {}
        if log and os.path.exists(log):
            for line in open(log):
                r = json.loads(line)
                if r.get("turn") == 7:
                    steps.setdefault(r["task"], []).append(r)
        for it in items:
            s = it["s"]
            if len(s["turn_results"]) < 8:
                continue
            recs = steps.get(s["task"], [])
            calls = []
            for r in recs:
                for c in r.get("calls", []):
                    try:
                        c2 = json.loads(c["call"])
                        calls.append(f"{c2['name']}({', '.join(f'{k}={v}' for k, v in c2.get('arguments', {}).items())})")
                    except Exception:
                        calls.append(c["call"][:60])
            text = " / ".join((r.get("text") or "").replace("\n", " ").replace("|", "/")[:90]
                              for r in recs if r.get("text") and not r.get("n_calls"))
            md.append(f"| {label} | {letter(s['task'])} | {'yes' if s['turn_results'][7] else 'no'} "
                      f"| {'; '.join(calls) or 'none'} | {text or '-'} |")
    md.append("")


def accuracy_block(md, title, runs, fig_name):
    md.append(title + "\n")
    md.append(TOTAL_HEAD)
    for label, items in runs:
        md.append(total_row(label, totals(items)) if items else f"| {label} | not run |||||||||| |")
    for label, items in runs:
        if items:
            md.append(f"\n### {label}\n")
            run_table(md, items)
    md.append("")
    done = [(l, totals(i)) for l, i in runs if i]
    if not done or not fig_name:
        return
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    labels = [l for l, _ in done]
    cols = [C_DARK, C_MID, C_RED][:len(done)]
    vals = [t["turns"] / t["turns_all"] * 100 for _, t in done]
    ax[0].bar(labels, vals, color=cols)
    bar_labels(ax[0], range(len(vals)), vals, 0)
    ax[0].set_title("Turns passed (%)")
    vals = [t["min"] for _, t in done]
    ax[1].bar(labels, vals, color=cols)
    bar_labels(ax[1], range(len(vals)), vals)
    ax[1].set_title("Time, 8 tasks (min)")
    vals = [t["kj"] or 0 for _, t in done]
    ax[2].bar(labels, vals, color=cols)
    bar_labels(ax[2], range(len(vals)), vals)
    ax[2].set_title("Energy, 8 tasks (kJ)")
    for a in ax:
        clean(a)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fig_name), dpi=160)
    plt.close(fig)


def final_setup():
    path = os.path.join(FIN, "final_setup.txt")
    return open(path).read().strip().replace("final setup: ", "") if os.path.exists(path) else None


def sec_accuracy(md):
    final = [("Q8_0", load_runs(FIN, "q8_test_final")), ("Q4_K_M", load_runs(FIN, "q4km_test_final"))]
    old = [("Q8_0", load_runs(FIN, "q8_test")), ("Q4_K_M", load_runs(FIN, "q4km_test"))]
    has_final = any(i for _, i in final)
    if has_final:
        accuracy_block(md, f"## 5. Accuracy on the 8 held-out BFCL test tasks - final setup "
                           f"({final_setup() or 'see final_setup.txt'})", final, "accuracy_test.png")
    accuracy_block(md, "## 5" + ("b" if has_final else "") + ". Accuracy on the 8 held-out test tasks - "
                       "Dec 11 run with KV q8_0 (superseded: KV q8_0 was not kept)",
                   old, None if has_final else "accuracy_test.png")


def sec_single(md):
    final_w, final_s = load_runs(FIN, "q4km_test_final"), load_runs(FIN, "q4km_test_single_final", "model_single")
    if final_w and final_s:
        single_block(md, "## 6. Single-step vs whole session (8 test tasks, Q4_K_M, final setup)",
                     final_w, final_s, "single_vs_whole.png")
        single_block(md, "## 6b. Single-step vs whole session - Dec 11 run with KV q8_0 (superseded)",
                     load_runs(FIN, "q4km_test"), load_runs(FIN, "q4km_test_single", "model_single"), None)
    else:
        single_block(md, "## 6. Single-step vs whole session (8 test tasks, Q4_K_M, Dec 11 run with KV q8_0)",
                     load_runs(FIN, "q4km_test"), load_runs(FIN, "q4km_test_single", "model_single"),
                     "single_vs_whole.png")


def single_block(md, title, whole, single, fig_name):
    md.append(title + "\n")
    if not whole or not single:
        md.append("not run\n")
        return
    w = {it["s"]["task"]: it["s"]["turn_results"] for it in whole}
    s = {it["s"]["task"]: it["s"]["turn_results"] for it in single}
    md.append("| Task | Whole session (turns passed) | Each turn alone (turns passed) |")
    md.append("|---|---|---|")
    for t in s:
        n = len(s[t])
        md.append(f"| {t} | {sum(w.get(t, []))}/{n} | {sum(s[t])}/{n} |")
    tw = sum(sum(v) for v in w.values())
    ts = sum(sum(v) for v in s.values())
    n_all = sum(len(v) for v in s.values())
    md.append(f"\nWhole session: {tw}/{n_all} turns ({tw / n_all * 100:.0f}%); each turn alone on the "
              f"correct history: {ts}/{n_all} ({ts / n_all * 100:.0f}%).")
    md.append("\nHow to read this: BFCL compares the full state after every turn, so in a whole session a "
              "wrong turn leaves the state wrong and every later turn fails as well (one early mistake sinks "
              "the rest). The single-step run rebuilds the correct history before each turn, so it measures "
              "each turn on its own.")
    # pass rate by turn position
    maxn = max(len(v) for v in s.values())
    pos_w, pos_s = [], []
    for i in range(maxn):
        a = [v[i] for v in w.values() if len(v) > i]
        b = [v[i] for v in s.values() if len(v) > i]
        pos_w.append(sum(a) / len(a) * 100 if a else 0)
        pos_s.append(sum(b) / len(b) * 100 if b else 0)
    md.append("\n| Turn | " + " | ".join(str(i) for i in range(maxn)) + " |")
    md.append("|---|" + "---|" * maxn)
    md.append("| Whole session % | " + " | ".join(f"{x:.0f}" for x in pos_w) + " |")
    md.append("| Each turn alone % | " + " | ".join(f"{x:.0f}" for x in pos_s) + " |\n")
    if not fig_name:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(maxn), pos_s, "o-", color=C_DARK, label="each turn alone (correct history)")
    ax.plot(range(maxn), pos_w, "s-", color=C_RED, label="whole session (own history)")
    ax.set_xlabel("turn")
    ax.set_ylabel("turns passed (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Single-step vs whole session")
    ax.legend()
    ax.grid(alpha=0.3)
    clean(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fig_name), dpi=160)
    plt.close(fig)


def sec_lora(md):
    md.append("## 7. LoRA\n")
    path = os.path.join(FIN, "lora_train_log.json")
    if os.path.exists(path):
        lg = json.load(open(path))
        st = lg["settings"]
        h = lg["history"]
        md.append(f"Trained on {st['train_examples']} model calls from BFCL dev tasks "
                  f"({st['val_examples']} calls from {len(st['val_tasks'])} dev tasks kept aside); "
                  f"rank {st['rank']}, alpha {st['alpha']}, {st['epochs']} epochs, lr {st['lr']}, "
                  f"{lg.get('train_seconds', 0) / 60:.0f} min. Held-aside loss "
                  f"{h['val'][0]:.3f} -> {h['val'][-1]:.3f}; exact match on held-aside calls "
                  f"{lg['val_exact_match'][0]}/{lg['val_exact_match'][1]}.")
    else:
        md.append("lora_train_log.json from Colab not copied to results/final yet.")
    sizes = os.path.join(FIN, "lora_sizes.txt")
    if os.path.exists(sizes):
        md.append("\nModel files:\n\n```\n" + open(sizes).read().strip() + "\n```")
    md.append("")


def main():
    os.makedirs(FIG, exist_ok=True)
    md = ["# Final review - results\n"]
    for sec in (sec_oracle, sec_kv, sec_threads, sec_long, sec_accuracy, sec_single):
        sec(md)
    out = os.path.join(FIN, "summary.md")
    os.makedirs(FIN, exist_ok=True)
    with open(out, "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwrote {out} and charts in {FIG}")


if __name__ == "__main__":
    main()
