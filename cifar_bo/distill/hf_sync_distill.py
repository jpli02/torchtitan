"""Keep a private Hugging Face dataset in step with the diverse runs (user, 2026-12-20: one trajectory per BO model x backbone x
task, GP-hedge on every cell, final results and intermediate trajectories recorded, filtered afterwards). Same loop as
cifar_bo/hd/hf_sync_datagen.py (whose token reader it uses). The staging folder:
  data/trajectories.jsonl   one row per run, GP-hedge included, with the fields to filter on (score against GP-hedge on the same
                            cell, improvement over the first evaluation, rank in the cell, diverged evaluations, test metric)
  data/steps.jsonl          one row per LLM call, as chat messages ready for fine-tuning
  data/cells.jsonl          one row per cell: task, backbone, search space, default configuration, best score of every optimizer
  raw/                      the runs' own JSON files, OpenRouter's per-call logs, the 33 prompt templates
Settings and metrics differ between the cells, so they are stored as JSON strings (the dataset loader needs one schema).

  python cifar_bo/distill/hf_sync_distill.py --root /home/jli199/boptim_scratch/distill_1220 --repo jaslee/diverse-bo-trajectories --loop
  ... --dry-run      builds the staging folder only
"""
import argparse
import datetime
import glob
import hashlib
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cells import ARMS, CELLS, PROMPTS, SEEDS  # noqa: E402

MODEL = {"luna_informed": ("gpt-6-luna", "OpenAI"), "deepseek_informed": ("deepseek/deepseek-v4.1-flash", "OpenRouter"),
         "glm_informed": ("z-ai/glm-5.4", "OpenRouter"), "minimax_informed": ("minimax/minimax-m3.1-flash", "OpenRouter"),
         "kimi_informed": ("moonshotai/kimi-k3.1-pro", "OpenRouter"), "qwen9b_informed": ("qwen/qwen3.5-9b", "OpenRouter"), "gp_warm": ("GP-hedge", "scikit-optimize")}


def log(msg):
    print(datetime.datetime.now().strftime("%m-%d %H:%M:%S"), msg, flush=True)


def hf_token():
    for line in open(os.path.expanduser("~/.boptim_keys.env")):
        line = line.strip()
        line = line[7:] if line.startswith("export ") else line
        if line.startswith("HF_TOKEN="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("HF_TOKEN missing in ~/.boptim_keys.env")


def finished(root):
    """{(cell, arm): (file, trajectory)} of the runs with all their evaluations; the newest if one ran twice."""
    best = {}
    for f in glob.glob(f"{root}/trajectories/*/*/*.json"):
        arm, cell = f.split("/trajectories/")[1].split("/")[:2]
        if arm not in ARMS or cell not in CELLS:
            continue
        try:
            d = json.load(open(f))
        except (OSError, ValueError):
            continue  # being written
        if d.get("status") != "complete" or len(d.get("observations") or []) < int(d.get("max_iterations") or 10):
            continue
        if (cell, arm) not in best or os.path.getmtime(f) > os.path.getmtime(best[cell, arm][0]):
            best[cell, arm] = (f, d)
    return best


def calls_of(path):
    out = []
    for line in open(path) if os.path.exists(path) else ():
        try:
            c = json.loads(line)
        except ValueError:
            continue
        if "event" not in c and (c.get("content") or "").strip():
            out.append(c)
    return out


def main_metric(rec):
    """The test metric that corresponds to the optimized one (GLUE has no public test labels: None)."""
    t = (rec or {}).get("test") or {}
    return t.get("accuracy", t.get("score"))


def build(root, stage):
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(f"{stage}/data")
    shutil.copytree(PROMPTS, f"{stage}/raw/prompt_templates")
    runs, rows, steps = finished(root), [], []
    for (cell, arm), (f, d) in sorted(runs.items()):
        c, (model, api) = CELLS[cell], MODEL[arm]
        os.makedirs(f"{stage}/raw/trajectories/{arm}", exist_ok=True)
        shutil.copy(f, f"{stage}/raw/trajectories/{arm}/{os.path.basename(f)}")
        logp = f"{root}/reasoning/{arm}/{cell}.jsonl"
        calls = calls_of(logp)
        if calls:
            os.makedirs(f"{stage}/raw/reasoning/{arm}", exist_ok=True)
            shutil.copy(logp, f"{stage}/raw/reasoning/{arm}/{cell}.jsonl")
        system, used, traj = d["optimizer_config"].get("system_message") or "", set(), []
        for o in d["observations"]:
            resp, rec = (o.get("response") or "").strip(), o.get("metrics") or {}
            hit = next((i for i, k in enumerate(calls) if resp and i not in used and (k.get("content") or "").strip() == resp), None)
            call = calls[hit] if hit is not None else {}
            if hit is not None:
                used.add(hit)
            traj.append({"iteration": int(o["iteration"]), "point": [float(v) for v in o["point"]], "settings": json.dumps(rec.get("settings") or {}), "value": float(o["value"]),
                         "best_so_far": float(o["best_value_so_far"]), "is_best": bool(o.get("is_best")), "diverged": bool(rec.get("failed")), "test_value": main_metric(rec),
                         "metrics": json.dumps({k: v for k, v in rec.items() if k != "settings"}), "prompt": o.get("prompt") or "", "reasoning": call.get("reasoning") or "", "response": o.get("response") or "",
                         "explanation": str(o.get("explanation") or "") if arm != "gp_warm" else "", "prompt_tokens": call.get("prompt_tokens"), "completion_tokens": call.get("completion_tokens"),
                         "reasoning_tokens": call.get("reasoning_tokens"), "provider": call.get("provider") or api})
        b = int(d["final_result"]["best_iteration"])  # counts from 0
        sign = 1.0 if c.maximize else -1.0
        rows.append({"trajectory_id": f"{cell}__{arm}", "cell": cell, "family": c.family, "dataset": c.dataset, "backbone": c.backbone, "arm": arm, "optimizer": model, "api": api, "seed": SEEDS[cell],
                     "metric": c.metric, "direction": "maximize" if c.maximize else "minimize", "system": system, "param_names": d["objective"]["param_names"],
                     "bounds": [[float(x) for x in v] for v in d["objective"]["bounds"]], "n_evaluations": len(traj), "values": [s["value"] for s in traj], "best_value": float(d["final_result"]["best_value"]),
                     "best_iteration": b, "best_settings": traj[b]["settings"], "best_test_value": traj[b]["test_value"], "n_diverged": sum(s["diverged"] for s in traj),
                     "gain_over_first": round(sign * (float(d["final_result"]["best_value"]) - traj[0]["value"]), 6), "steps": traj, "timestamp": d.get("timestamp"),
                     "source_file": f"raw/trajectories/{arm}/{os.path.basename(f)}"})
        for s in traj if arm != "gp_warm" else ():
            steps.append({"trajectory_id": f"{cell}__{arm}", "cell": cell, "family": c.family, "dataset": c.dataset, "backbone": c.backbone, "arm": arm, "optimizer": model,
                          "messages": [{"role": "system", "content": system}, {"role": "user", "content": s["prompt"]}, {"role": "assistant", "content": s["response"]}],
                          **s, "trajectory_best_value": rows[-1]["best_value"]})
    by_cell = {}
    for r in rows:
        by_cell.setdefault(r["cell"], []).append(r)
    cells = []
    for name, c in CELLS.items():
        rs = by_cell.get(name, [])
        sign = 1.0 if c.maximize else -1.0
        gp = next((r["best_value"] for r in rs if r["arm"] == "gp_warm"), None)
        for r in rs:
            r["gain_over_gp_hedge"] = None if gp is None or r["arm"] == "gp_warm" else round(sign * (r["best_value"] - gp), 6)
            r["rank_in_cell"] = 1 + sum(sign * q["best_value"] > sign * r["best_value"] for q in rs)
            r["runs_in_cell"] = len(rs)
        if rs:
            cells.append({"cell": name, "family": c.family, "dataset": c.dataset, "backbone": c.backbone, "metric": c.metric, "direction": "maximize" if c.maximize else "minimize", "seed": SEEDS[name],
                          "budget": c.budget_text, "param_names": [k for k, _ in c.knobs], "bounds": [[float(lo), float(hi)] for _, (lo, hi) in c.knobs], "default_configuration": [float(v) for v in c.default],
                          "best_by_optimizer": json.dumps({MODEL[r["arm"]][0]: r["best_value"] for r in rs})})
    for name, data in (("trajectories", rows), ("steps", steps), ("cells", cells)):
        with open(f"{stage}/data/{name}.jsonl", "w") as fh:
            for r in data:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


def card(rows, expected, root):
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = []
    for arm in ARMS:
        rs = [r for r in rows if r["arm"] == arm]
        g = [r["gain_over_gp_hedge"] for r in rs if r["gain_over_gp_hedge"] is not None]
        lines.append(f"| {MODEL[arm][0]} | {len(rs)} | " + (f"{sum(x > 0 for x in g)} of {len(g)}" if arm != "gp_warm" else "-") + " |")
    fam = "\n".join(f"- {f}: " + ", ".join(sorted({f"{c.dataset} with {c.backbone}" for c in CELLS.values() if c.family == f})) for f in ("vision", "lm", "glue", "superglue"))
    return f"""---
pretty_name: Diverse LLM-as-optimizer trajectories
license: other
tags:
- hyperparameter-optimization
- bayesian-optimization
- llm-agents
configs:
- config_name: steps
  data_files: data/steps.jsonl
  default: true
- config_name: trajectories
  data_files: data/trajectories.jsonl
- config_name: cells
  data_files: data/cells.jsonl
---

# Diverse LLM-as-optimizer trajectories

Hyperparameter searches by six LLMs and by GP-hedge on {len(CELLS)} cells. A cell is one task with one network; every optimizer searches
every cell once, with 10 evaluations, and all optimizers of a cell share the random seed. At each step an LLM reads the results so far
and proposes the next point. GP-hedge (scikit-optimize) starts at the cell's textbook configuration, then 4 grid points, then 5 model steps.

Status at {now}: **{len(rows)} of {expected} runs** uploaded.

| Optimizer | Runs | Better best score than GP-hedge on the same cell |
|---|---|---|
{chr(10).join(lines)}

One run per optimizer and cell, so a single comparison is noisy; the table counts cells.

## Cells

{fam}

## Files

- `data/trajectories.jsonl`: one row per run, GP-hedge included. To filter: `gain_over_gp_hedge` (positive = the LLM's best score is
  better than GP-hedge's on that cell), `gain_over_first`, `rank_in_cell` (1 = best of `runs_in_cell`), `n_diverged`, `best_test_value`.
  Gains are in the cell's own metric (accuracy, correlation, nats per word, bits per character), so compare them within a metric only.
- `data/steps.jsonl` (default config): one row per LLM call; `messages` is the prompt and the reply in chat format, `reasoning` the reasoning
  text the provider returned (empty for gpt-6-luna, whose reasoning OpenAI does not return).
- `data/cells.jsonl`: the search space, the default configuration and every optimizer's best score per cell.
- `settings` and `metrics` are JSON strings: the decoded configuration, and validation and test metrics, the training-loss curve,
  parameter count and seconds of each evaluation.
- `raw/`: the files as the runs saved them, OpenRouter's per-call logs, and the prompt template of every cell.

The optimizers see the validation score only (GLUE and SuperGLUE: the official development set, so there is no separate test score).
A training that diverges is scored as random guessing. Code: `cifar_bo/distill/` (cells in `cells.py`). Generated in `{root}`.

GLM-5.4 runs were regenerated on 2026-12-28/29, after GLM-5.4's weights were published (2026-12-23), with OpenRouter restricted to the hosts Modal, PrimeIntellect, Friendli and Parasail; the earlier GLM-5.4 runs were withdrawn. Each step's `provider` field names the host that served it.

The replies and reasoning are outputs of third-party models; check each provider's terms before reusing them.
"""


def fingerprint(stage):
    h = hashlib.sha256()
    for p in sorted(glob.glob(f"{stage}/raw/**/*", recursive=True) + glob.glob(f"{stage}/data/*")):  # not the card: it holds the time
        if os.path.isfile(p):
            h.update(p[len(stage):].encode())
            with open(p, "rb") as fh:
                h.update(hashlib.sha256(fh.read()).digest())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo", default="jaslee/diverse-bo-trajectories")
    ap.add_argument("--expected", type=int, default=len(CELLS) * len(ARMS))
    ap.add_argument("--interval", type=int, default=1200)
    ap.add_argument("--max-hours", type=float, default=120)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    stage, state_p, api = f"{a.root}/hf_staging", f"{a.root}/hf_sync_state.json", None
    if not a.dry_run:
        from huggingface_hub import HfApi
        api = HfApi(token=hf_token())
        api.create_repo(a.repo, repo_type="dataset", private=True, exist_ok=True)
    t0 = time.time()
    while True:
        rows = build(a.root, stage)
        with open(f"{stage}/README.md", "w") as fh:
            fh.write(card(rows, a.expected, a.root))
        fp = fingerprint(stage)
        if a.dry_run:
            log(f"dry run: {len(rows)} finished runs staged in {stage}")
            return
        state = json.load(open(state_p)) if os.path.exists(state_p) else {}
        if rows and state.get("fingerprint") != fp:
            for attempt in range(5):
                try:
                    api.upload_folder(folder_path=stage, repo_id=a.repo, repo_type="dataset", commit_message=f"{len(rows)} of {a.expected} runs")
                    json.dump({"fingerprint": fp, "uploaded": len(rows), "at": time.time()}, open(state_p, "w"))
                    log(f"uploaded {len(rows)} runs to {a.repo}")
                    break
                except Exception as e:  # noqa: BLE001
                    log(f"upload failed ({type(e).__name__}: {str(e)[:200]}), retry {attempt + 1}/5")
                    time.sleep(60 * (attempt + 1))
        else:
            log(f"no change ({len(rows)} runs)")
        if not a.loop or len(rows) >= a.expected or time.time() - t0 > a.max_hours * 3600:
            log(f"stop: {len(rows)} of {a.expected} runs on {a.repo}")
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
