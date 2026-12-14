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
import re
import sys
from datetime import datetime
from statistics import mean, median

S = "/home/jli199/boptim_scratch"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(OUT, exist_ok=True)

ARM_LABEL = {"gp10": "GP-hedge (n_initial 10, grid)", "gp5": "GP-hedge (n_initial 5)", "gp_warm": "GP-hedge",
             "llm_blackbox": "gpt-6-luna, black-box", "llm_informed": "gpt-6-luna, informed", "random": "Random search",
             "llm_deepseek": "DeepSeek V4.1 Flash, informed", "llm_qwen9b": "Qwen3.5-9B, informed",
             "llm_glm": "GLM-5.4, informed", "llm_minimax": "MiniMax M3.1-Flash, informed", "llm_kimi": "Kimi K3.1-Pro, informed"}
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
      "deepseek_informed": "llm_deepseek", "qwen9b_informed": "llm_qwen9b", "glm_informed": "llm_glm",
      "minimax_informed": "llm_minimax", "kimi_informed": "llm_kimi"}),  # from deepseek on: OpenRouter, reasoning on
]


def trajectories(folder, arm):
    for p in sorted(glob.glob(f"{S}/{folder}/trajectories/{arm}/*/*.json")):
        d = json.load(open(p))
        vals = [float(o["value"]) for o in d.get("observations", [])]
        if len(vals) >= 10:
            yield d.get("objective_seed", d.get("seed")), vals


C10 = ("s3", "s8", "s11", "s11e8")  # the CIFAR-10 settings drawn as small multiples (user, 2026-12-09: "add figure of cifar10")
runs, curve, curves_c10 = [], [], []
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
                              "mean_best_pct": round(100 * mean(per_k[k]), 6), "n": len(per_k[k])})
        if sid in C10 and per_k[0]:
            for k in range(10):
                curves_c10.append({"key": f"{sid}|{aid}|{k + 1}", "setting_id": sid, "setting": slabel, "arm_id": aid,
                                   "arm": ARM_LABEL[aid], "k": k + 1, "mean_best_pct": round(100 * mean(per_k[k]), 6),
                                   "n": len(per_k[k])})

# Example trajectories of the three LLMs on the locked CIFAR-100 seeds (user, 2026-12-09: "include examples of trajectories
# for gpt, qwen and deepseek"): every evaluation decoded into the network and training settings that were run, its accuracy,
# and what the model wrote when it chose the point (the "plan" and "analysis" of its JSON reply)
sys.path.insert(0, "/home/jli199/boptim-agent/.claude/worktrees/cifar-save-trajectory")  # boptim-agent, for cifar_arch's imports
sys.path.insert(0, "/home/jli199/torchtitan/.claude/worktrees/ouro-terminal-sft/cifar_bo/hd")
from cifar_arch import decode  # noqa: E402


def _num(x, sig=3):
    return f"{x:.{sig}g}"


def _wd(x):
    if x == 0:
        return "0"
    m, e = f"{x:.1e}".split("e")
    return f"{m.rstrip('0').rstrip('.')}e{int(e)}"


def _clip(text, n):
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def _reply(o):
    r = o.get("response") or ""
    i = r.find("{")
    try:
        j = json.JSONDecoder().raw_decode(r, i)[0] if i >= 0 else {}
    except json.JSONDecodeError:
        j = {}
    if not j:  # fall back on the framework's "Analysis: ... Plan: ..." summary
        e = o.get("explanation") or ""
        a, _, p = e.partition("Plan:")
        j = {"analysis": a.replace("Analysis:", "", 1), "plan": p}
    return j.get("plan", ""), j.get("analysis", "")


LOCKED_ROOT = f"{S}/cifar100_arch_locked_1202"
ITER_ARMS = {"luna_informed": "llm_informed", "deepseek_informed": "llm_deepseek", "qwen9b_informed": "llm_qwen9b"}
EXAMPLE_ARMS = {**ITER_ARMS, "glm_informed": "llm_glm", "minimax_informed": "llm_minimax", "kimi_informed": "llm_kimi"}
examples = []
for folder_arm, aid in EXAMPLE_ARMS.items():
    for p in sorted(glob.glob(f"{LOCKED_ROOT}/trajectories/{folder_arm}/*/*.json")):
        d = json.load(open(p))
        if len(d.get("observations", [])) < 10:
            continue
        seed, best = d["objective_seed"], 0.0
        for k, o in enumerate(d["observations"][:10], 1):
            x = decode(o["point"])
            best = max(best, float(o["value"]))
            plan, analysis = _reply(o)
            training = [f"lr {_num(x['lr'])}", f"momentum {_num(x['momentum'], 2)}", f"wd {_wd(x['weight_decay'])}",
                        f"batch {x['batch_size']}",
                        f"smoothing {_num(x['label_smoothing'], 2)}" if x["label_smoothing"] > 0 else "no smoothing",
                        f"warm-up {_num(x['warmup_epochs'], 2)} ep" if x["warmup_epochs"] > 0 else "no warm-up",
                        "Nesterov" if x["nesterov"] else "plain momentum",
                        f"mixup {_num(x['mixup_alpha'], 2)}" if x["mixup_alpha"] > 0 else "no mixup"]
            examples.append({"key": f"{aid}|{seed}|{k}", "traj": f"{aid}|{seed}", "arm_id": aid, "arm": ARM_LABEL[aid],
                             "seed": seed, "k": k,
                             "network": f"width {x['base_width']} · {x['blocks_per_stage']} block{'s' if x['blocks_per_stage'] > 1 else ''} · {x['kernel_size']}×{x['kernel_size']}",
                             "training": " · ".join(training), "acc_pct": round(100 * float(o["value"]), 2),
                             "best_pct": round(100 * best, 2), "plan": _clip(plan, 420), "analysis": _clip(analysis, 1000)})

# One iteration in full (user, 2026-12-11: "add a section for trajectories of one iter"): for seed 46, every evaluation of the
# three LLMs with the prompt it was sent, its reasoning (OpenRouter returns it for DeepSeek and Qwen, OpenAI does not for
# gpt-6-luna; long ones keep their beginning and end), its reply, and what the chosen network scored
ITER_SEED = 46
SYSTEM_MESSAGE = "You are an expert optimization assistant."


def _both_ends(text, head=6000, tail=6000):
    if len(text) <= head + tail + 200:
        return text
    return f"{text[:head]}\n\n[… {len(text) - head - tail:,} characters in between not shown …]\n\n{text[-tail:]}"


iterations = []
for folder_arm, aid in ITER_ARMS.items():
    p = sorted(glob.glob(f"{LOCKED_ROOT}/trajectories/{folder_arm}/*/*seed{ITER_SEED}_*.json"))[0]
    log = f"{LOCKED_ROOT}/reasoning/{folder_arm}/seed{ITER_SEED}.jsonl"
    calls = [r for r in map(json.loads, open(log)) if "content" in r] if os.path.exists(log) else []
    best_before = None
    for k, o in enumerate(json.load(open(p))["observations"][:10], 1):
        call = next((r for r in calls if r["content"] == o["response"]), None)
        plan, analysis = _reply(o)
        ex = next(e for e in examples if e["traj"] == f"{aid}|{ITER_SEED}" and e["k"] == k)
        r = o.get("response") or ""
        try:
            reply = json.dumps(json.JSONDecoder().raw_decode(r, r.find("{"))[0], indent=2, ensure_ascii=False)
        except (json.JSONDecodeError, ValueError):
            reply = r
        reasoning = (call or {}).get("reasoning") or ""
        acc = round(100 * float(o["value"]), 2)
        iterations.append({"key": f"{aid}|{ITER_SEED}|{k}", "arm_id": aid, "arm": ARM_LABEL[aid], "seed": ITER_SEED, "k": k,
                           "network": ex["network"], "training": ex["training"], "acc_pct": acc,
                           "best_before_pct": best_before if best_before is not None else "",
                           "new_best": "yes" if best_before is None or acc > best_before else "no",
                           "analysis": " ".join(analysis.split()), "plan": " ".join(plan.split()),
                           "system": SYSTEM_MESSAGE, "prompt": o.get("prompt") or "", "prompt_chars": len(o.get("prompt") or ""),
                           "reasoning": _both_ends(reasoning), "reasoning_chars": len(reasoning),
                           "reasoning_tokens": (call or {}).get("reasoning_tokens") or "",
                           "reasoning_trimmed": "yes" if len(reasoning) > 12200 else "no", "reply": reply})
        best_before = acc if best_before is None else max(best_before, acc)

# How each optimizer searches (user, 2026-12-09: "add a summary why llm are better ... decide how many iters"): for every
# evaluation after the first, how many of the 11 knobs, as run (decoded), differ from the best point found before it; and the
# size of each seed's best network
KNOB_NAMES = ["lr", "momentum", "weight_decay", "batch_size", "label_smoothing", "warmup_epochs", "nesterov", "mixup_alpha",
              "base_width", "blocks_per_stage", "kernel_size"]
SEARCH_ARMS = {"gp_warm": "gp_warm", "luna_informed": "llm_informed", "deepseek_informed": "llm_deepseek",
               "qwen9b_informed": "llm_qwen9b", "glm_informed": "llm_glm", "minimax_informed": "llm_minimax",
               "kimi_informed": "llm_kimi"}
search = []
for folder_arm, aid in SEARCH_ARMS.items():
    changed, widths, blocks = [], [], []
    for p in sorted(glob.glob(f"{LOCKED_ROOT}/trajectories/{folder_arm}/*/*.json")):
        obs = json.load(open(p)).get("observations", [])
        if len(obs) < 10:
            continue
        xs, vals = [decode(o["point"]) for o in obs[:10]], [float(o["value"]) for o in obs[:10]]
        for k in range(1, 10):
            inc = xs[max(range(k), key=lambda i: vals[i])]
            changed.append(sum(1 for n in KNOB_NAMES if round(float(xs[k][n]), 6) != round(float(inc[n]), 6)))
        b = xs[max(range(10), key=lambda i: vals[i])]
        widths.append(b["base_width"])
        blocks.append(b["blocks_per_stage"])
    if changed:
        search.append({"arm_id": aid, "arm": ARM_LABEL[aid], "n": len(widths), "steps": len(changed),
                       "knobs_changed_mean": round(mean(changed), 2),
                       "share_le3_pct": round(100 * sum(c <= 3 for c in changed) / len(changed), 1),
                       "best_width_mean": round(mean(widths), 1), "best_blocks_mean": round(mean(blocks), 2)})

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
OPENROUTER_ARMS = {"deepseek_informed": "llm_deepseek", "glm_informed": "llm_glm", "minimax_informed": "llm_minimax",
                   "kimi_informed": "llm_kimi", "qwen9b_informed": "llm_qwen9b"}
def queue_jobs_per_card(arm):
    """Time-weighted mean number of our queue jobs on a card while this arm's jobs ran (cifar_queue/dispatcher.log)."""
    ev = {}
    for line in open(f"{S}/cifar_queue/dispatcher.log"):
        m = re.match(r"(\d\d-\d\d \d\d:\d\d:\d\d) (start|done) (\S+).*card (\d+)", line)
        if m:
            ev.setdefault((m.group(3), m.group(4)), {})[m.group(2)] = datetime.strptime("2026-" + m.group(1), "%Y-%m-%d %H:%M:%S")
    jobs = {k: v for k, v in ev.items() if "start" in v and "done" in v}
    num = den = 0.0
    for (job, card), v in jobs.items():
        if arm not in job:
            continue
        span = (v["done"] - v["start"]).total_seconds()
        shared = sum(max(0.0, (min(v["done"], o["done"]) - max(v["start"], o["start"])).total_seconds())
                     for (j, c), o in jobs.items() if c == card and j != job)
        num, den = num + span + shared, den + span
    return num / den if den else 1.0


# our jobs per GPU while an arm ran: Qwen one process per card (run_c100_llms.sh); the others through the free-card queue
JOBS_PER_GPU = {"llm_qwen9b": 1.0}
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
        jobs = JOBS_PER_GPU.get(aid) or queue_jobs_per_card(folder_arm)
        walls.sort()
        wall.append({"key": f"c100|{aid}", "setting_id": "c100", "setting": "CIFAR-100 · 11 knobs", "arm_id": aid,
                     "arm": ARM_LABEL[aid], "jobs_per_gpu": "1" if jobs < 1.05 else ("2" if jobs > 1.95 else "1-2"), "jobs_num": round(jobs, 1),
                     "n_trajectories": len(walls),
                     "wall_min_median": round(median(walls), 1), "wall_min_low": round(walls[0], 1),
                     "wall_min_high": round(walls[-1], 1)})

tokens = []
for i, line in enumerate(open(f"{S}/cifar_budget_tokens.jsonl")):
    r = json.loads(line)
    tokens.append({"key": f"t{i + 1}", "sample": r["sample"], "iteration": r["iteration"] + 1,
                   "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
                   "reasoning_tokens": r["reasoning_tokens"], "seconds": r["seconds"]})

models = {m["id"]: m for m in json.load(open(f"{S}/openrouter_models_1213.json"))["data"]}  # list prices of 2026-12-13
prices = [{"model": mid.split("/")[1], "usd_per_m_input": round(float(models[mid]["pricing"]["prompt"]) * 1e6, 4),
           "usd_per_m_output": round(float(models[mid]["pricing"]["completion"]) * 1e6, 4)}
          for mid in ("openai/gpt-6-luna", "openai/gpt-6.2-sol", "qwen/qwen3.5-9b", "deepseek/deepseek-v4.1-flash", "z-ai/glm-5.4",
                      "minimax/minimax-m3.1-flash", "moonshotai/kimi-k3.1-pro")]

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
write("curves_c10.csv", curves_c10)
write("examples.csv", examples)
write("search_stats.csv", search)
write("iterations.csv", iterations)
