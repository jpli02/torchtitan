"""Keep a private Hugging Face dataset in step with the CIFAR-100 LLM-optimizer data generation (user, 2026-12-17: "start data
generation make sure to save it on huggingface"; about 100 trajectories, about 17 per model).

Every cycle it collects the finished trajectories under ROOT (status complete, all evaluations done), writes a staging folder
  raw/trajectories/<arm>/<file>.json   the files run_hd.py saved: every evaluation's prompt, reply, point and accuracy
  raw/reasoning/<arm>/seed<s>.jsonl    the per-call log of the models run through OpenRouter (reasoning text, tokens, provider)
  raw/prompt_template.txt              the informed prompt every model got
  data/trajectories.jsonl              one row per trajectory: model, seed, the ten steps, best accuracy
  data/steps.jsonl                     one row per LLM call, with chat messages ready for fine-tuning
  README.md                            the dataset card
and uploads it when anything changed. With --loop it repeats every --interval seconds and stops once --expected trajectories
are uploaded, or after --max-hours. The token comes from ~/.boptim_keys.env (HF_TOKEN) and is never printed.

  python cifar_bo/hd/hf_sync_datagen.py --root /home/jli199/boptim_scratch/cifar100_datagen_1217 \
      --repo jaslee/cifar100-llm-bo-trajectories --expected 102 --loop
  python cifar_bo/hd/hf_sync_datagen.py --root <dir> --dry-run      builds the staging folder only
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
from collections import defaultdict

sys.path.insert(0, "/home/jli199/boptim-agent/.claude/worktrees/cifar-save-trajectory")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cifar_arch import decode  # noqa: E402

# arm -> (model as called, API it was called through)
ARMS = {"luna_informed": ("gpt-6-luna", "OpenAI"), "deepseek_informed": ("deepseek/deepseek-v4.1-flash", "OpenRouter"),
        "glm_informed": ("z-ai/glm-5.4", "OpenRouter"), "minimax_informed": ("minimax/minimax-m3.1-flash", "OpenRouter"),
        "kimi_informed": ("moonshotai/kimi-k3.1-pro", "OpenRouter"), "qwen9b_informed": ("qwen/qwen3.5-9b", "OpenRouter")}
PROMPT = "/home/jli199/torchtitan/.claude/worktrees/ouro-terminal-sft/cifar_bo/prompts/cifar100_arch_informed.txt"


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
    """The finished trajectory of every (arm, seed): status complete and all evaluations there; the newest if a seed ran twice."""
    best = {}
    for f in glob.glob(f"{root}/trajectories/*/*/*.json"):
        arm = f.split("/trajectories/")[1].split("/")[0]
        if arm not in ARMS:
            continue
        try:
            d = json.load(open(f))
        except (OSError, ValueError):
            continue  # being written
        obs = d.get("observations") or []
        if d.get("status") != "complete" or len(obs) < int(d.get("max_iterations") or 10):
            continue
        key = (arm, int(d["objective_seed"]))
        if key not in best or os.path.getmtime(f) > os.path.getmtime(best[key][0]):
            best[key] = (f, d)
    return best


def calls_of(root, arm, seed):
    p = f"{root}/reasoning/{arm}/seed{seed}.jsonl"
    if not os.path.exists(p):
        return p, []
    out = []
    for line in open(p):
        try:
            c = json.loads(line)
        except ValueError:
            continue
        if "event" not in c and (c.get("content") or "").strip():
            out.append(c)
    return p, out


def build(root, stage):
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(f"{stage}/data")
    os.makedirs(f"{stage}/raw")
    shutil.copy(PROMPT, f"{stage}/raw/prompt_template.txt")
    rows, steps, per_model = [], [], defaultdict(list)
    for (arm, seed), (f, d) in sorted(finished(root).items(), key=lambda kv: (kv[0][1], kv[0][0])):
        model, api = ARMS[arm]
        os.makedirs(f"{stage}/raw/trajectories/{arm}", exist_ok=True)
        shutil.copy(f, f"{stage}/raw/trajectories/{arm}/{os.path.basename(f)}")
        logp, calls = calls_of(root, arm, seed)
        if os.path.exists(logp):
            os.makedirs(f"{stage}/raw/reasoning/{arm}", exist_ok=True)
            shutil.copy(logp, f"{stage}/raw/reasoning/{arm}/seed{seed}.jsonl")
        system = d["optimizer_config"].get("system_message") or ""
        used, traj_steps = set(), []
        for o in d["observations"]:
            resp = (o.get("response") or "").strip()
            hit = next((i for i, c in enumerate(calls) if i not in used and (c.get("content") or "").strip() == resp), None)
            c = calls[hit] if hit is not None else {}
            if hit is not None:
                used.add(hit)
            settings = {k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v) for k, v in decode(o["point"]).items()}
            step = {"iteration": int(o["iteration"]), "prompt": o.get("prompt") or "", "reasoning": c.get("reasoning") or "",
                    "response": o.get("response") or "", "explanation": str(o.get("explanation") or ""),
                    "point": [float(v) for v in o["point"]], "settings": settings, "accuracy": float(o["value"]),
                    "best_so_far": float(o["best_value_so_far"]), "is_best": bool(o.get("is_best")),
                    "prompt_tokens": c.get("prompt_tokens"), "completion_tokens": c.get("completion_tokens"),
                    "reasoning_tokens": c.get("reasoning_tokens"), "provider": c.get("provider") or api}
            traj_steps.append(step)
        fr = d["final_result"]
        row = {"trajectory_id": d["trajectory_id"], "arm": arm, "model": model, "api": api, "seed": seed,
               "system": system, "param_names": d["objective"]["param_names"], "bounds": d["objective"]["bounds"],
               "n_evaluations": len(traj_steps), "best_accuracy": float(fr["best_value"]), "best_iteration": int(fr["best_iteration"]),
               "best_settings": traj_steps[int(fr["best_iteration"])]["settings"] if traj_steps else {},  # best_iteration counts from 0
               "accuracies": [s["accuracy"] for s in traj_steps], "steps": traj_steps, "timestamp": d.get("timestamp"),
               "source_file": f"raw/trajectories/{arm}/{os.path.basename(f)}"}
        rows.append(row)
        per_model[model].append(row["best_accuracy"])
        for s in traj_steps:
            steps.append({"trajectory_id": row["trajectory_id"], "arm": arm, "model": model, "seed": seed, "iteration": s["iteration"],
                          "messages": [{"role": "system", "content": system}, {"role": "user", "content": s["prompt"]},
                                       {"role": "assistant", "content": s["response"]}],
                          **{k: v for k, v in s.items() if k != "iteration"},
                          "trajectory_best_accuracy": row["best_accuracy"]})
    with open(f"{stage}/data/trajectories.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(f"{stage}/data/steps.jsonl", "w") as fh:
        for s in steps:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    return rows, per_model


def card(rows, per_model, expected, root):
    seeds = sorted({r["seed"] for r in rows})
    table = "\n".join(f"| {m} | {len(v)} | {100 * sum(v) / len(v):.2f}% |" for m, v in sorted(per_model.items()))
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""---
pretty_name: CIFAR-100 LLM-as-optimizer trajectories
license: other
tags:
- hyperparameter-optimization
- bayesian-optimization
- llm-agents
- cifar-100
configs:
- config_name: steps
  data_files: data/steps.jsonl
  default: true
- config_name: trajectories
  data_files: data/trajectories.jsonl
---

# CIFAR-100 LLM-as-optimizer trajectories

Six LLMs each act as the optimizer in a 10-evaluation hyperparameter search: at every step the model reads the results so
far and proposes the next point. Each evaluation trains a CIFAR ResNet from scratch for 10 epochs on CIFAR-100 and scores
its accuracy on the CIFAR-100 test split (10,000 images). The search space has 11 knobs: learning rate, momentum, weight
decay, batch size (log2), label smoothing, warm-up epochs, Nesterov, mixup alpha, base width, blocks per stage and kernel
size. Every model gets the same informed prompt (`raw/prompt_template.txt`: what each knob means, no recommended values).

Status at {now}: **{len(rows)} of {expected} trajectories** uploaded (the generation is still running while this is
below {expected}). Seeds so far: {", ".join(map(str, seeds)) or "none"}. Seeds 46-53 are held out for evaluation and are
not part of this dataset.

| Model | Trajectories | Mean best accuracy |
|---|---|---|
{table}

## Files

- `data/steps.jsonl` (default config): one row per LLM call. `messages` holds the system message, the prompt and the
  model's reply in chat format; `reasoning` is the reasoning text the provider returned (empty for gpt-6-luna, whose
  reasoning OpenAI does not return); `settings` are the network and training settings the proposed point stands for;
  `accuracy` is what it scored, `best_so_far` the best accuracy up to this step, `trajectory_best_accuracy` the run's best.
- `data/trajectories.jsonl`: one row per run, with all ten steps, the accuracies in order and the best settings.
- `raw/`: the files as the runs saved them (trajectory JSON per run, OpenRouter's per-call log per seed).

## Generation

boptim-agent's optimizer loop (`cifar_bo/hd/run_hd.py`, objective `cifar100_arch`, 10 evaluations, 10 epochs per
evaluation, optimizer seed = objective seed). gpt-6-luna is called through OpenAI's API; the other five models through
OpenRouter with reasoning switched on, at most 16,000 completion tokens per call. A reply that cannot be parsed has its
invalid JSON escapes repaired or is asked again (at most twice); an empty reply is asked again with a larger budget.
Output folder on the generating machine: `{root}`.

GLM-5.4 runs were regenerated on 2026-12-28/29, after GLM-5.4's weights were published (2026-12-23), with OpenRouter restricted to the hosts Modal, PrimeIntellect, Friendli and Parasail; the earlier GLM-5.4 runs were withdrawn. Each step's `provider` field names the host that served it.

The replies and reasoning are outputs of third-party models; check each provider's terms before reusing them.
"""


def fingerprint(stage):
    h = hashlib.sha256()
    for p in sorted(glob.glob(f"{stage}/raw/**/*", recursive=True) + glob.glob(f"{stage}/data/*")):  # not the card: it holds the time
        if os.path.isfile(p):
            h.update(p[len(stage):].encode())
            h.update(str(os.path.getsize(p)).encode())
            with open(p, "rb") as fh:
                h.update(hashlib.sha256(fh.read()).digest())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo", default="jaslee/cifar100-llm-bo-trajectories")
    ap.add_argument("--expected", type=int, default=102)
    ap.add_argument("--interval", type=int, default=1200)
    ap.add_argument("--max-hours", type=float, default=72)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    stage = f"{a.root}/hf_staging"
    state_p = f"{a.root}/hf_sync_state.json"
    api = None
    if not a.dry_run:
        from huggingface_hub import HfApi
        api = HfApi(token=hf_token())
        api.create_repo(a.repo, repo_type="dataset", private=True, exist_ok=True)
    t0 = time.time()
    while True:
        rows, per_model = build(a.root, stage)
        with open(f"{stage}/README.md", "w") as fh:
            fh.write(card(rows, per_model, a.expected, a.root))
        fp = fingerprint(stage)
        state = json.load(open(state_p)) if os.path.exists(state_p) else {}
        if a.dry_run:
            log(f"dry run: {len(rows)} finished trajectories staged in {stage}")
            return
        if state.get("fingerprint") != fp or "uploaded" not in state:
            for attempt in range(5):
                try:
                    api.upload_folder(folder_path=stage, repo_id=a.repo, repo_type="dataset",
                                      commit_message=f"{len(rows)} of {a.expected} trajectories")
                    break
                except Exception as e:  # noqa: BLE001
                    log(f"upload failed ({type(e).__name__}: {str(e)[:200]}), retry {attempt + 1}/5")
                    time.sleep(60 * (attempt + 1))
            else:
                log("upload failed 5 times; trying again next cycle")
                fp = None
            if fp:
                json.dump({"fingerprint": fp, "uploaded": len(rows), "at": time.time()}, open(state_p, "w"))
                log(f"uploaded {len(rows)} trajectories to {a.repo}")
        else:
            log(f"no change ({len(rows)} trajectories)")
        if not a.loop or len(rows) >= a.expected or time.time() - t0 > a.max_hours * 3600:
            log(f"stop: {len(rows)} of {a.expected} trajectories on {a.repo}")
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
