"""Measure the LLM optimizer's token use per call by replaying prompts saved in real trajectories (user, 2026-12-05: budget
estimate per trajectory for the progress page). The trajectories keep each step's prompt but not the API usage, and the
model's hidden reasoning tokens can only be read from a live call. Same model, system message and token cap as the runs
(gpt-6-luna, OPENAI_BASE_URL=https://api.openai.com/v1, GPT_MAX_TOKENS 16000). Key from ~/.boptim_keys.env, never printed.
One JSON line per call on stdout.

  /home/jli199/boptim-agent/.venv/bin/python -I cifar_bo/measure_llm_tokens.py > <out>.jsonl
"""
import glob
import json
import os
import re
import time

import openai

S = "/home/jli199/boptim_scratch"
SAMPLES = [  # (label, trajectory glob, iterations to replay)
    ("CIFAR-100 11 knobs, informed", f"{S}/cifar100_arch_locked_1202/trajectories/luna_informed/*/*seed46_*.json", (0, 4, 9)),
    ("CIFAR-100 11 knobs, informed", f"{S}/cifar100_arch_locked_1202/trajectories/luna_informed/*/*seed50_*.json", (9,)),
    ("CIFAR-100 11 knobs, shipped prompt", f"{S}/cifar100_arch_1126_fix/trajectories/luna_default/*/*seed42_*.json", (0, 9)),
    ("CIFAR-10 3 knobs, shipped prompt", f"{S}/cifar_bo_1122/trajectories/luna6_default/*/*seed42_*.json", (0, 9)),
]

env = open(os.path.expanduser("~/.boptim_keys.env")).read()
key = re.search(r"^export OPENAI_API_KEY=(.*)$", env, flags=re.M).group(1).strip().strip('"').strip("'")
client = openai.OpenAI(api_key=key, base_url="https://api.openai.com/v1")
for label, pattern, iterations in SAMPLES:
    path = sorted(glob.glob(pattern))[0]
    d = json.load(open(path))
    system = d["optimizer_config"].get("system_message")
    for it in iterations:
        prompt = d["observations"][it]["prompt"]
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        t = time.time()
        r = client.chat.completions.create(model="gpt-6-luna", messages=messages, max_completion_tokens=16000)
        u = r.usage
        details = getattr(u, "completion_tokens_details", None)
        print(json.dumps({"sample": label, "iteration": it, "prompt_tokens": u.prompt_tokens,
                          "completion_tokens": u.completion_tokens,
                          "reasoning_tokens": getattr(details, "reasoning_tokens", None),
                          "seconds": round(time.time() - t, 1), "trajectory": os.path.basename(path)}), flush=True)
