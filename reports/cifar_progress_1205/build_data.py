"""Data files of the CIFAR LLM-BO progress page (Data-type artifact "CIFAR LLM-BO Progress", user 2026-12-05: "总结进展成一个
网页 作为我汇报用 记得也加上每个类型一个轨迹的预算估计"). Everything is read from the saved trajectories and measurement files
under /home/jli199/boptim_scratch; nothing is typed in by hand except the setting and arm labels.

  /home/jli199/boptim-agent/.venv/bin/python reports/cifar_progress_1205/build_data.py

Writes reports/cifar_progress_1205/data/{runs,curve,wallclock,tokens,prices,pilot}.csv
"""
import csv
import glob
import json
import os
from datetime import datetime
from statistics import mean, median

S = "/home/jli199/boptim_scratch"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(OUT, exist_ok=True)

ARM_LABEL = {"gp10": "GP-hedge (n_initial 10, grid)", "gp5": "GP-hedge (n_initial 5)", "gp_warm": "GP-hedge",
             "llm_blackbox": "gpt-6-luna, black-box", "llm_informed": "gpt-6-luna, informed", "random": "Random search",
             "llm_deepseek": "DeepSeek V4.1 Flash, informed", "llm_qwen9b": "Qwen3.5-9B, informed"}
# gp_warm (starts from the ResNet-18 recipe) is the report's one GP-hedge baseline (user, 2026-12-06: "Merge GP-hedge
# baselines，一个就够"); gp10 and gp5 stay in the data for the one sentence that compares them
# setting id, label, result folder, {folder arm name: arm id}. 11-knob folders are the *_fix reruns (rounding bug fixed).
SETTINGS = [
    ("s3", "CIFAR-10 · 3 knobs · 10 epochs", "cifar_bo_1122",
     {"gp_hedge": "gp10", "luna6_default": "llm_blackbox", "luna6_informed": "llm_informed"}),
    ("s8", "CIFAR-10 · 8 knobs · 10 epochs", "cifar_hd_1123",
     {"gp10": "gp10", "luna_default": "llm_blackbox", "luna_informed": "llm_informed"}),
    ("s11", "CIFAR-10 · 11 knobs · 10 epochs", "cifar_arch_1125_fix",
     {"gp10": "gp10", "luna_default": "llm_blackbox", "luna_informed": "llm_informed"}),
    ("s11e8", "CIFAR-10 · 11 knobs · 8 epochs", "cifar_arch_8ep_1130_fix",
     {"gp10": "gp10", "luna_default": "llm_blackbox", "luna_informed": "llm_informed"}),
    ("c100", "CIFAR-100 · 11 knobs · seeds 42–45", "cifar100_arch_1126_fix",
     {"gp10": "gp10", "luna_default": "llm_blackbox", "luna_informed": "llm_informed"}),
    ("c100L", "CIFAR-100 · 11 knobs · locked, new seeds 46–53", "cifar100_arch_locked_1202",
     {"gp10": "gp10", "gp5": "gp5", "gp_warm": "gp_warm", "luna_informed": "llm_informed",
      "deepseek_informed": "llm_deepseek", "qwen9b_informed": "llm_qwen9b"}),  # the last two: OpenRouter, reasoning on
]


def trajectories(folder, arm):
    for p in sorted(glob.glob(f"{S}/{folder}/trajectories/{arm}/*/*.json")):
        d = json.load(open(p))
        vals = [float(o["value"]) for o in d.get("observations", [])]
        if len(vals) >= 10:
            yield d.get("objective_seed", d.get("seed")), vals


runs, curve = [], []
for sid, slabel, folder, arms in SETTINGS:
    for arm, aid in arms.items():
        per_k = [[] for _ in range(10)]
        for seed, vals in trajectories(folder, arm):
            # best_k: the evaluation (1..10) that first reached the best accuracy, as main.py's strict best-so-far records it
            runs.append({"key": f"{sid}|{aid}|{seed}", "setting_id": sid, "setting": slabel, "arm_id": aid,
                         "arm": ARM_LABEL[aid], "seed": seed, "best_pct": round(100 * max(vals), 2),
                         "best_k": 1 + vals.index(max(vals))})
            for k in range(10):
                per_k[k].append(max(vals[: k + 1]))
        if sid == "c100L" and per_k[0]:  # an arm with no finished trajectory yet gets no curve
            for k in range(10):
                curve.append({"key": f"{aid}|{k + 1}", "arm_id": aid, "arm": ARM_LABEL[aid], "k": k + 1,
                              "mean_best_pct": round(100 * mean(per_k[k]), 2), "n": len(per_k[k])})

# wall-clock per trajectory (cifar_budget_wallclock.json, measured from each trajectory's start time and its file's last write)
ARM_FROM_FOLDER = {"gp_hedge": "gp10", "gp10": "gp10", "gp5": "gp5", "gp_warm": "gp_warm", "random": "random",
                   "luna6_default": "llm_blackbox", "luna_default": "llm_blackbox", "luna6_informed": "llm_informed",
                   "luna_informed": "llm_informed", "sol62_default": "llm_sol62"}
wall = []
for setting, arm, jobs, n, med, lo, hi in json.load(open(f"{S}/cifar_budget_wallclock.json")):
    aid = ARM_FROM_FOLDER[arm]
    label = "gpt-6.2-sol, black-box" if aid == "llm_sol62" else ARM_LABEL[aid]
    sid = "s3" if "3 knobs" in setting else ("c100" if "CIFAR-100" in setting else "s11")
    wall.append({"key": f"{sid}|{aid}", "setting_id": sid, "setting": {"s3": "CIFAR-10 · 3 knobs", "s11": "CIFAR-10 · 11 knobs",
                 "c100": "CIFAR-100 · 11 knobs"}[sid], "arm_id": aid, "arm": label, "jobs_per_gpu": jobs,
                 "jobs_num": {"2": 2, "3": 3, "2-3": 2.5}[jobs], "n_trajectories": n, "wall_min_median": med,
                 "wall_min_low": lo, "wall_min_high": hi})

# The OpenRouter arms of the locked run (run_hd.py OpenRouterOptimizer) logged every call's usage, so their budget uses the
# measured tokens of their own trajectories, and their wall-clock comes from those trajectories (start -> last write)
LOCKED = f"{S}/cifar100_arch_locked_1202"
OPENROUTER_ARMS = {"qwen9b_informed": "llm_qwen9b", "deepseek_informed": "llm_deepseek"}
# our jobs per GPU while the arm ran: Qwen one process per card (run_c100_llms.sh); DeepSeek through the wait-for-a-free-card
# queue, 1.9 on average (time-weighted from cifar_queue/dispatcher.log, 2026-12-08: 2 per card most of the time)
JOBS_PER_GPU = {"llm_qwen9b": ("1", 1), "llm_deepseek": ("1-2", 1.9)}
usage = []
for folder_arm, aid in OPENROUTER_ARMS.items():
    done = {}
    for p in glob.glob(f"{LOCKED}/trajectories/{folder_arm}/*/*.json"):
        d = json.load(open(p))
        if len(d.get("observations", [])) >= 10:
            done[d["objective_seed"]] = (p, d)
    walls = []
    for seed, (p, d) in sorted(done.items()):
        walls.append((os.path.getmtime(p) - datetime.fromisoformat(d["timestamp"]).timestamp()) / 60)
        recs = [json.loads(line) for line in open(f"{LOCKED}/reasoning/{folder_arm}/seed{seed}.jsonl")]
        calls, events = [r for r in recs if "content" in r], [r["event"] for r in recs if "event" in r]
        usage.append({"key": f"{aid}|{seed}", "arm_id": aid, "arm": ARM_LABEL[aid], "seed": seed, "calls": len(calls),
                      "prompt_tokens": sum(r["prompt_tokens"] for r in calls),
                      "completion_tokens": sum(r["completion_tokens"] for r in calls),
                      "reasoning_tokens": sum(r["reasoning_tokens"] or 0 for r in calls),
                      "llm_seconds": round(sum(r["seconds"] for r in calls), 1),
                      "repairs": events.count("json_escape_repair"), "reasks": events.count("reask")})
    if walls:
        walls.sort()
        wall.append({"key": f"c100|{aid}", "setting_id": "c100", "setting": "CIFAR-100 · 11 knobs", "arm_id": aid,
                     "arm": ARM_LABEL[aid], "jobs_per_gpu": JOBS_PER_GPU[aid][0], "jobs_num": JOBS_PER_GPU[aid][1],
                     "n_trajectories": len(walls),
                     "wall_min_median": round(median(walls), 1), "wall_min_low": round(walls[0], 1),
                     "wall_min_high": round(walls[-1], 1)})

tokens = []
for i, line in enumerate(open(f"{S}/cifar_budget_tokens.jsonl")):
    r = json.loads(line)
    tokens.append({"key": f"t{i + 1}", "sample": r["sample"], "iteration": r["iteration"] + 1,
                   "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
                   "reasoning_tokens": r["reasoning_tokens"], "seconds": r["seconds"]})

models = {m["id"]: m for m in json.load(open(f"{S}/openrouter_models_1205.json"))["data"]}
prices = [{"model": mid.split("/")[1], "usd_per_m_input": round(float(models[mid]["pricing"]["prompt"]) * 1e6, 4),
           "usd_per_m_output": round(float(models[mid]["pricing"]["completion"]) * 1e6, 4)}
          for mid in ("openai/gpt-6-luna", "openai/gpt-6.2-sol", "qwen/qwen3.5-9b", "deepseek/deepseek-v4.1-flash")]

ARCH = {"llm_w96": (96, 3, 3, 64), "llm_w64": (64, 3, 3, 64), "gp_s44": (56, 2, 5, 108), "gp_s42": (56, 2, 3, 181)}
pilot = []
for p in sorted(glob.glob(f"{S}/cifar_epochs_pilot/*.jsonl")):
    for line in open(p):
        r = json.loads(line)
        name = r["config"]
        if name.startswith("cap_"):  # cap_w64b1k3
            w, rest = name[5:].split("b")
            b, k = rest.split("k")
            arch = (int(w), int(b), int(k), 64)
        elif name in ARCH:
            arch = ARCH[name]
        else:  # the ceiling probe: the informed LLM's w96/b3/k3, batch 64
            arch = (96, 3, 3, 64)
        pilot.append({"key": f"{name}|{r['epochs']}", "config": name, "epochs": r["epochs"], "width": arch[0],
                      "blocks": arch[1], "kernel": arch[2], "batch": arch[3], "minutes": r["minutes"]})


def write(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{name}: {len(rows)} rows")


write("runs.csv", runs)
write("curve.csv", curve)
write("wallclock.csv", wall)
write("tokens.csv", tokens)
write("prices.csv", prices)
write("pilot.csv", pilot)
if usage:
    write("usage.csv", usage)
