"""
analyze_day.py - Tables and charts for progress review 2 (results of scripts/run_day.sh).

Reads
  results/bf16_summary.csv, results/f16_summary.csv (+ _meta.json)    old baseline sweeps
  results/day2/q8_0_summary.csv, results/day2/q4_k_m_summary.csv      new sweeps
  results/sessions/model_20261119_225221_summary.json                 old F16 run of task 122
  results/day2/sessions/model_<tag>_*_summary.json                   new agent runs
  results/day2/power_<tag>.csv, results/day2/mem_<tag>.txt            their power / memory

Writes
  results/figures/day2/*.png
  results/day2/summary.md      (all numbers used on the slides)

Usage:  python3 scripts/analyze_day.py
"""
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
DAY = os.path.join(RES, "day2")
FIG = os.path.join(RES, "figures", "day2")

MODELS = [("bf16", "BF16", RES), ("f16", "F16", RES),
          ("q8_0", "Q8_0", DAY), ("q4_k_m", "Q4_K_M", DAY)]
COLORS = {"bf16": "#9AA5B1", "f16": "#1F5C99", "q8_0": "#4E8FCB", "q4_k_m": "#C51A4A"}
OLD_F16_RUN = os.path.join(RES, "sessions", "model_20261119_225221_summary.json")
# measured on Nov 19 (the summary file predates wall_s; the power log also covers idle time)
OLD_F16_WALL_S = 1589.0
OLD_F16_POWER_STATS = {"avg_w": 8.51, "secs": 1589.0, "joules": 13500.0, "max_temp": None}


# ---------------------------------------------------------------- loaders
def load_sweep(name, folder):
    path = os.path.join(folder, f"{name}_summary.csv")
    if not os.path.exists(path):
        return None
    rows = list(csv.DictReader(open(path)))
    meta_path = os.path.join(folder, f"{name}_meta.json")
    size = json.load(open(meta_path)).get("model_bytes") if os.path.exists(meta_path) else None
    out = {"prefill": {}, "decode": {}, "size": size, "j_tok": {}}
    for r in rows:
        key = int(r["tokens"]) if r["test"] == "prefill" else int(r["depth"])
        out[r["test"]][key] = float(r["tok_per_s"])
        out["j_tok"][(r["test"], key)] = float(r["joule_per_token"])
    return out


def load_run(tag):
    """Latest run whose tag is exactly `tag` (q4km_cache must not pick q4km_cache_cap2048)."""
    files = sorted(glob.glob(os.path.join(DAY, "sessions", f"model_{tag}_*_summary.json")))
    for path in reversed(files):
        data = json.load(open(path))
        if data and data[0].get("tag") == tag:
            return data
    return None


def power_stats(path):
    """(avg W, seconds, joules, max temp C) from a power_logger CSV."""
    if not path or not os.path.exists(path):
        return None
    rows = list(csv.DictReader(open(path)))
    if len(rows) < 2:
        return None
    w = [float(r["power_w"]) for r in rows]
    secs = float(rows[-1]["t_s"]) - float(rows[0]["t_s"])
    avg = sum(w) / len(w)
    return {"avg_w": avg, "secs": secs, "joules": avg * secs,
            "max_temp": max(float(r["temp_c"]) for r in rows)}


def power_window(path, start_s, end_s):
    """Average W, joules and max temp between start_s and end_s (seconds from log start)."""
    if not path or not os.path.exists(path):
        return None
    rows = [r for r in csv.DictReader(open(path)) if start_s <= float(r["t_s"]) <= end_s]
    if len(rows) < 2:
        return None
    pts = [(float(r["t_s"]), float(r["power_w"])) for r in rows]
    joules = sum((t2 - t1) * (p1 + p2) / 2 for (t1, p1), (t2, p2) in zip(pts, pts[1:]))
    secs = pts[-1][0] - pts[0][0]
    return {"avg_w": joules / secs, "secs": secs, "joules": joules,
            "max_temp": max(float(r["temp_c"]) for r in rows)}


def load_long_runs(tag):
    """Our long tasks: the main run (all 5 tasks, one power log) plus any single-task
    re-run (tag <tag>_<task id>, own power log), which replaces that task's result.
    Tasks in the main run follow each other, so each task's power window is its
    share of the log: the sum of the earlier tasks' wall times to that plus its own."""
    main = load_run(tag)
    if not main:
        return []
    out, start = [], 0.0
    for s in main:
        end = start + (s.get("wall_s") or 0)
        item = {"s": s, "power": power_window(os.path.join(DAY, f"power_{tag}.csv"), start, end),
                "mem": peak_mem_mib(tag), "rerun": False}
        rerun_tag = f"{tag}_{s['task']}"
        rerun = load_run(rerun_tag)
        if rerun:
            item = {"s": rerun[0], "power": power_stats(os.path.join(DAY, f"power_{rerun_tag}.csv")),
                    "mem": peak_mem_mib(rerun_tag), "rerun": True}
        out.append(item)
        start = end
    return out


def what_happened(s):
    if s.get("context_overflow"):
        stop = len(s.get("turn_results", [])) - 1
        return (f"stopped at turn {stop}: context full "
                f"({s['final_context_tokens']:,} > 16,384 tokens), final question not reached")
    return s["functional_check"]


def peak_mem_mib(tag):
    path = os.path.join(DAY, f"mem_{tag}.txt")
    if not os.path.exists(path):
        return None
    for line in open(path):
        if line.startswith("VmHWM"):
            return int(line.split()[1]) / 1024
    return None


def fmt(x, nd=1):
    return "-" if x is None else f"{x:,.{nd}f}"


# ---------------------------------------------------------------- figures
def fig_size_speed(sw):
    names = [m for m in MODELS if sw.get(m[0])]
    labels = [m[1] for m in names]
    cols = [COLORS[m[0]] for m in names]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    vals = [(sw[m[0]]["size"] or 0) / 1e9 for m in names]
    ax[0].bar(labels, vals, color=cols)
    ax[0].set_title("Model file size (GB)")
    for i, v in enumerate(vals):
        ax[0].text(i, v, f"{v:.2f}", ha="center", va="bottom")
    vals = [sw[m[0]]["prefill"].get(512, 0) for m in names]
    ax[1].bar(labels, vals, color=cols)
    ax[1].set_title("Reading speed, 512-token prompt (tok/s)")
    for i, v in enumerate(vals):
        ax[1].text(i, v, f"{v:.1f}", ha="center", va="bottom")
    vals = [sw[m[0]]["decode"].get(0, 0) for m in names]
    ax[2].bar(labels, vals, color=cols)
    ax[2].set_title("Writing speed, empty context (tok/s)")
    for i, v in enumerate(vals):
        ax[2].text(i, v, f"{v:.2f}", ha="center", va="bottom")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "size_speed.png"), dpi=160)
    plt.close(fig)


def fig_curves(sw):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for key, label, _ in MODELS:
        s = sw.get(key)
        if not s:
            continue
        p = sorted(s["prefill"].items())
        d = sorted(s["decode"].items())
        ax[0].plot([x for x, _ in p], [y for _, y in p], "o-", label=label, color=COLORS[key])
        ax[1].plot([x for x, _ in d], [y for _, y in d], "o-", label=label, color=COLORS[key])
    ax[0].set_title("Reading speed vs prompt length")
    ax[0].set_xlabel("prompt tokens")
    ax[0].set_ylabel("tok/s")
    ax[1].set_title("Writing speed vs context already in memory")
    ax[1].set_xlabel("context depth (tokens)")
    ax[1].set_ylabel("tok/s")
    for a in ax:
        a.legend()
        a.grid(alpha=0.3)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "speed_curves.png"), dpi=160)
    plt.close(fig)


def fig_caching(rows):
    rows = [r for r in rows if r["run"]]
    if not rows:
        return
    labels = [r["label"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    read = [r["read"] for r in rows]
    final = [r["final"] for r in rows]
    x = range(len(rows))
    ax[0].bar([i - 0.2 for i in x], read, 0.4, label="tokens actually read", color="#C51A4A")
    ax[0].bar([i + 0.2 for i in x], final, 0.4, label="final context", color="#1F5C99")
    ax[0].set_xticks(list(x))
    ax[0].set_xticklabels(labels)
    ax[0].set_title("Task 122: tokens read")
    ax[0].legend()
    vals = [r["wall"] / 60 if r["wall"] else 0 for r in rows]
    ax[1].bar(labels, vals, color="#4E8FCB")
    ax[1].set_title("Task 122: time (min)")
    for i, v in enumerate(vals):
        ax[1].text(i, v, f"{v:.1f}", ha="center", va="bottom")
    vals = [r["kj"] or 0 for r in rows]
    ax[2].bar(labels, vals, color="#9AA5B1")
    ax[2].set_title("Task 122: energy (kJ)")
    for i, v in enumerate(vals):
        ax[2].text(i, v, f"{v:.1f}", ha="center", va="bottom")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "caching_task122.png"), dpi=160)
    plt.close(fig)


def fig_own_tasks(run):
    if not run:
        return
    names = [s["task"].replace("long_", "") for s in run]
    passed = [s["turns_passed"] for s in run]
    total = [s["turns"] for s in run]
    cols = ["#1F5C99" if s["session_success"] else "#C51A4A" for s in run]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(names, total, color="#E3E8EE", label="turns in task")
    ax.bar(names, passed, color=cols, label="turns passed")
    for i, s in enumerate(run):
        label = ("solved" if s["session_success"]
                 else "context full" if s.get("context_overflow") else "failed")
        ax.text(i, total[i] + 0.1, label, ha="center", va="bottom")
    ax.set_ylim(0, max(total) + 1.5)
    ax.set_title("Our 5 long tasks on Q4_K_M + caching + 2048-token tool outputs")
    ax.legend(loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    plt.setp(ax.get_xticklabels(), rotation=15)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "own_tasks.png"), dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    os.makedirs(FIG, exist_ok=True)
    md = ["# Progress review 2 - results\n"]

    # 1. size / speed / energy
    sw = {k: load_sweep(k, folder) for k, _, folder in MODELS}
    md.append("## 1. Model formats: size, speed, energy\n")
    md.append("| Model | Size (GB) | Read 512 | Read 2048 | Read 8192 | Write d0 | Write d2048 "
              "| Write d8192 | J/token write d0 |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for k, label, _ in MODELS:
        s = sw.get(k)
        if not s:
            md.append(f"| {label} | not run | | | | | | | |")
            continue
        md.append(f"| {label} | {fmt((s['size'] or 0) / 1e9, 2)} "
                  f"| {fmt(s['prefill'].get(512))} | {fmt(s['prefill'].get(2048))} "
                  f"| {fmt(s['prefill'].get(8192))} | {fmt(s['decode'].get(0), 2)} "
                  f"| {fmt(s['decode'].get(2048), 2)} | {fmt(s['decode'].get(8192), 2)} "
                  f"| {fmt(s['j_tok'].get(('decode', 0)), 2)} |")
    md.append("\nRead = prefill tok/s at that prompt length; Write = decode tok/s at that "
              "context depth.\n")
    fig_size_speed(sw)
    fig_curves(sw)

    # 2. caching off vs on, task 122
    old = json.load(open(OLD_F16_RUN))[0] if os.path.exists(OLD_F16_RUN) else None
    old_p = OLD_F16_POWER_STATS
    runs = [("F16\ncache off\n(Nov 19)", old, old_p, None, OLD_F16_WALL_S)]
    for tag, label in [("q4km_nocache", "Q4_K_M\ncache off"), ("q4km_cache", "Q4_K_M\ncache on")]:
        r = load_run(tag)
        runs.append((label, r[0] if r else None, power_stats(os.path.join(DAY, f"power_{tag}.csv")),
                     peak_mem_mib(tag), r[0].get("wall_s") if r else None))
    rows = []
    md.append("## 2. Caching off vs on (BFCL task 122)\n")
    md.append("| Run | Result | Tokens read | Cached | Final context | Read / final "
              "| Time (min) | Avg W | Energy (kJ) | Peak server mem (MiB) |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for label, r, p, mem, wall in runs:
        label_md = label.replace("\n", " ")
        if not r:
            md.append(f"| {label_md} | not run | | | | | | | | |")
            rows.append({"label": label, "run": False})
            continue
        # llama-server's prompt_n (= prompt_tokens) already excludes the cached part:
        # it is the number of tokens the model actually had to read
        cached = r.get("cached_tokens", 0) or 0
        read = r["prompt_tokens"]
        final = r["final_context_tokens"] or 0
        kj = p["joules"] / 1000 if p else None
        rows.append({"label": label, "run": True, "read": read, "final": final,
                     "wall": wall, "kj": kj})
        md.append(f"| {label_md} | {r['turns_passed']}/{r['turns']} | {read:,} | {cached:,} "
                  f"| {final:,} | {fmt(read / final if final else None)}x "
                  f"| {fmt(wall / 60 if wall else None)} | {fmt(p['avg_w'] if p else None, 2)} "
                  f"| {fmt(kj)} | {fmt(mem, 0)} |")
    md.append("\nTokens read = prompt tokens the model actually processed (cached ones excluded). "
              "Read / final = how many times the conversation was re-read.\n")
    fig_caching(rows)

    # 3. our 5 long tasks
    tag = "q4km_cache_cap2048"
    items = load_long_runs(tag)
    md.append("## 3. Our 5 long tasks (Q4_K_M + caching + tool outputs cut to 2048 tokens)\n")
    if items:
        md.append("| Task | Solved | Turns passed | What happened | Calls valid | Final context "
                  "| Time (min) | Avg W | Energy (kJ) | Peak server mem (MiB) |")
        md.append("|---|---|---|---|---|---|---|---|---|---|")
        for it in items:
            s, p = it["s"], it["power"]
            name = s["task"]
            md.append(f"| {name} | {'yes' if s['session_success'] else 'no'} "
                      f"| {s['turns_passed']}/{s['turns']} | {what_happened(s)} "
                      f"| {fmt(s['call_validity'], 2)} | {fmt(s['final_context_tokens'], 0)} "
                      f"| {fmt((s.get('wall_s') or 0) / 60)} | {fmt(p['avg_w'] if p else None, 2)} "
                      f"| {fmt(p['joules'] / 1000 if p else None)} | {fmt(it['mem'], 0)} |")
        run = [it["s"] for it in items]
        early = [x for x in run if x["task"].split("_")[1] in ("A", "B", "D", "E")]
        reached = [x for x in early if not x.get("context_overflow")]
        ctrl = [x for x in run if x["task"].split("_")[1] == "C"]
        md.append(f"\nRemember tasks (A, B, D, E): final question reached in {len(reached)}"
                  f"/{len(early)}; solved {sum(x['session_success'] for x in reached)}"
                  f"/{len(reached)} of those. Control task C: "
                  f"{sum(x['session_success'] for x in ctrl)}/{len(ctrl)} solved.")
        md.append(f"Turns passed overall: {sum(x['turns_passed'] for x in run)}"
                  f"/{sum(x['turns'] for x in run)}. Calls valid: "
                  f"{sum(x['valid'] for x in run)}/{sum(x['calls'] for x in run)}.")
        ps = [it["power"] for it in items if it["power"]]
        if ps:
            secs = sum(x["secs"] for x in ps)
            joules = sum(x["joules"] for x in ps)
            md.append(f"All 5 tasks: {fmt(secs / 60)} min, avg {fmt(joules / secs, 2)} W, "
                      f"{fmt(joules / 1000)} kJ, max temp {fmt(max(x['max_temp'] for x in ps))} C, "
                      f"peak server memory {fmt(max((it['mem'] or 0) for it in items), 0)} MiB.")
        fig_own_tasks(run)
    else:
        md.append("not run")

    out = os.path.join(DAY, "summary.md")
    os.makedirs(DAY, exist_ok=True)
    with open(out, "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwrote {out} and charts in {FIG}")


if __name__ == "__main__":
    main()
