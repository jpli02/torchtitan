"""Data of the page's section on the diverse runs (user, 2026-12-20: one 10-evaluation run per BO model x backbone x task, GP-hedge
on every cell; 2026-12-21: "更新到网页上说明 图片"). Reads the staged dataset of cifar_bo/distill/hf_sync_distill.py and writes
  data/diverse_runs.csv    one row per run (33 cells x 7 optimizers): best value, first value, GP-hedge's first (the textbook
                           configuration), evaluation that found the best, training minutes
  data/diverse_steps.csv   one row per run and evaluation k: the best value so far
  data/diverse_cells.csv   one row per cell: family, task, network, metric, unit, direction, budget, knobs
  data/diverse_meta.csv    the generation's totals: runs, evaluations, diverged, LLM calls, GPU hours, span, cards, OpenRouter bill
Values are in the cell's own metric (accuracy as a fraction, correlation, nats per word, bits per character).

  /home/jli199/boptim-agent/.venv/bin/python reports/cifar_progress_1205/build_diverse.py
"""
import csv
import glob
import json
import os
import re
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/home/jli199/boptim_scratch/distill_1220"
QUEUE = "/home/jli199/boptim_scratch/distill_queue"
ARM_ID = {"luna_informed": "llm_informed", "deepseek_informed": "llm_deepseek", "glm_informed": "llm_glm", "minimax_informed": "llm_minimax",
          "kimi_informed": "llm_kimi", "qwen9b_informed": "llm_qwen9b", "gp_warm": "gp_warm"}
ARM = {"llm_informed": "gpt-6-luna", "llm_deepseek": "DeepSeek V4.1 Flash", "llm_glm": "GLM-5.4", "llm_minimax": "MiniMax M3.1-Flash",
       "llm_kimi": "Kimi K3.1-Pro", "llm_qwen9b": "Qwen3.5-9B", "gp_warm": "GP-hedge"}
FAMILY = {"vision": "Image classification", "lm": "Language modelling", "glue": "GLUE", "superglue": "SuperGLUE"}
TASK = {"cifar10": "CIFAR-10", "mnist": "MNIST", "ptb": "Penn Treebank, words", "ptbchar": "Penn Treebank, characters", "wt2": "WikiText-2",
        "wt103": "WikiText-103", "cola": "CoLA", "sst2": "SST-2", "mrpc": "MRPC", "qqp": "QQP", "stsb": "STS-B", "mnli": "MNLI", "qnli": "QNLI",
        "rte": "RTE", "boolq": "BoolQ", "cb": "CB", "wic": "WiC", "multirc": "MultiRC"}
NET = {"resnet18": "ResNet-18", "vgg16_bn": "VGG-16", "googlenet": "GoogLeNet", "mobilenet_v2": "MobileNetV2", "densenet121": "DenseNet-121",
       "shufflenet_v2_x1_0": "ShuffleNetV2", "efficientnet_b0": "EfficientNet-B0", "regnet_x_400mf": "RegNetX-400MF", "lstm": "LSTM",
       "transformer": "Transformer", "bilstm": "BiLSTM", "bert_uncased_L-2_H-128_A-2": "BERT L2/H128", "bert_uncased_L-4_H-128_A-2": "BERT L4/H128",
       "bert_uncased_L-2_H-256_A-4": "BERT L2/H256"}
# what the number is, its unit as the page prints it
METRIC = {"validation accuracy": ("validation accuracy", "pct"), "development-set accuracy": ("dev-set accuracy", "pct"),
          "development-set Matthews correlation": ("dev-set Matthews correlation", "corr"), "development-set Pearson correlation": ("dev-set Pearson correlation", "corr"),
          "validation cross-entropy, nats per word": ("validation nats per word", "nats"), "validation cross-entropy, bits per character": ("validation bits per character", "bpc")}


def write(name, rows):
    with open(os.path.join(HERE, "data", name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(name, len(rows), "rows")


def main():
    runs = [json.loads(l) for l in open(f"{ROOT}/hf_staging/data/trajectories.jsonl")]
    cells = {json.loads(l)["cell"]: json.loads(l) for l in open(f"{ROOT}/hf_staging/data/cells.jsonl")}
    assert len(runs) == 231 and len(cells) == 33, (len(runs), len(cells))
    gp_first = {r["cell"]: r["values"][0] for r in runs if r["arm"] == "gp_warm"}
    out_runs, out_steps = [], []
    for r in sorted(runs, key=lambda r: (r["cell"], r["arm"])):
        a = ARM_ID[r["arm"]]
        train_s = sum(json.loads(s["metrics"]).get("seconds", 0) for s in r["steps"])
        out_runs.append({"key": f"{r['cell']}|{a}", "cell": r["cell"], "arm_id": a, "arm": ARM[a], "best": r["best_value"], "first": r["values"][0],
                         "gp_first": gp_first[r["cell"]], "best_k": r["best_iteration"] + 1, "train_min": round(train_s / 60, 2),
                         "diverged": r["n_diverged"]})
        for k, s in enumerate(r["steps"], 1):
            out_steps.append({"key": f"{r['cell']}|{a}|{k}", "cell": r["cell"], "arm_id": a, "k": k, "value": s["value"], "best_so_far": s["best_so_far"]})
    order = {n: i for i, n in enumerate(cells)}
    out_cells = []
    for name, c in sorted(cells.items(), key=lambda kv: (list(FAMILY).index(kv[1]["family"]), order[kv[0]])):
        metric, unit = METRIC[c["metric"]]
        out_cells.append({"cell": name, "family_id": c["family"], "family": FAMILY[c["family"]], "task": TASK[c["dataset"]], "network": NET[c["backbone"]],
                          "metric": metric, "unit": unit, "higher_is_better": 1 if c["direction"] == "maximize" else 0, "budget": c["budget"],
                          "n_knobs": len(c["param_names"]), "seed": c["seed"]})
    # totals: LLM calls and re-asks from the OpenRouter logs, the span and cards from the queue log
    calls = reasks = 0
    for f in glob.glob(f"{ROOT}/reasoning/*/*.jsonl"):
        for line in open(f):
            c = json.loads(line)
            if c.get("event") == "reask":
                reasks += 1
            elif "event" not in c:
                calls += 1
    starts, ends, cards = [], [], set()
    for line in open(f"{QUEUE}/dispatcher.log"):
        m = re.match(r"(\d\d-\d\d \d\d:\d\d:\d\d) (start|done|failed) (\d+_\S+)", line)
        if not m or "pilot" in m.group(3):
            continue
        t = datetime.strptime("2026-" + m.group(1), "%Y-%m-%d %H:%M:%S")
        if m.group(2) == "start":
            starts.append(t)
            cards.add(re.search(r"on card (\d+)", line).group(1))
        else:
            ends.append(t)
    steps_all = [s for r in runs for s in r["steps"]]
    write("diverse_runs.csv", out_runs)
    write("diverse_steps.csv", out_steps)
    write("diverse_cells.csv", out_cells)
    write("diverse_meta.csv", [{"key": "all", "runs": len(runs), "cells": len(cells), "evaluations": len(steps_all),
                                "diverged": sum(r["n_diverged"] for r in runs), "llm_steps": sum(1 for r in runs if r["arm"] != "gp_warm") * 10,
                                "openrouter_calls": calls, "reasks": reasks,
                                "gpu_hours": round(sum(json.loads(s["metrics"]).get("seconds", 0) for s in steps_all) / 3600, 1),
                                "span_hours": round((max(ends) - min(starts)).total_seconds() / 3600, 1), "cards": len(cards),
                                # the key's usage counter: 20.22 before the first run (2026-12-20 14:00), 47.105 after the last (12-21 06:40)
                                "openrouter_usd": round(47.105 - 20.22, 2), "start": min(starts).strftime("%Y-%m-%d %H:%M"), "end": max(ends).strftime("%Y-%m-%d %H:%M")}])


if __name__ == "__main__":
    main()
