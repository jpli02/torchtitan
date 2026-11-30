"""Pilot for a setting where the LLM optimizer reaches ~90 % and GP-hedge does not (user, 2026-11-30: "找一个llm能到90，但是BO
比较难到90的setting"): train fixed 11-knob CIFAR-10 configs for fewer epochs and see where good and grid-style configs land.

Configs = the best points of the 11-knob CIFAR-10 run (boptim_scratch/cifar_arch_1125): two from gpt-6-luna informed, two
from GP-hedge. One line of JSON per evaluation on stdout.

  CUDA_VISIBLE_DEVICES=1 python cifar_bo/hd/pilot_epochs.py --epochs 5 --names llm_w96 gp_s44
"""
import argparse
import json
import sys
import time

sys.path.insert(0, "/home/jli199/boptim-agent/.claude/worktrees/cifar-save-trajectory")
from cifar_arch import CifarArchObjective  # noqa: E402

CONFIGS = {  # point (11 knobs), its accuracy at 10 epochs, seed 42-45 run it came from
    "llm_w96": ([0.12, 0.9, 0.0005, 6.0, 0.05, 1.0, 1.0, 0.0, 96.0, 3.0, 3.0], 0.9142),
    "llm_w64": ([0.14, 0.9, 0.0005, 6.0, 0.03, 1.0, 1.0, 0.0, 64.0, 3.0, 3.0], 0.9137),
    "gp_s44": ([0.1258, 0.2475, 0.005, 6.75, 0.075, 2.25, 0.25, 0.25, 56.0, 2.0, 4.0], 0.9059),
    "gp_s42": ([0.1258, 0.495, 0.0075, 7.5, 0.15, 1.5, 0.25, 0.25, 56.0, 2.0, 3.5], 0.9038),
}

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, required=True)
ap.add_argument("--names", nargs="+", default=list(CONFIGS))
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
for name in a.names:
    point, acc10 = CONFIGS[name]
    obj = CifarArchObjective(n_epochs=a.epochs, seed=a.seed)
    t = time.time()
    acc = -obj.evaluate(point)
    print(json.dumps({"config": name, "epochs": a.epochs, "seed": a.seed, "accuracy": round(acc, 4), "acc_10_epochs": acc10,
                      "minutes": round((time.time() - t) / 60, 1)}), flush=True)
