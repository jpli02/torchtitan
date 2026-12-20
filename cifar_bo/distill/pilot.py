"""Time and memory of the cells on a GPU, to set their training budgets: the default configuration at the full budget, then
the slowest and the largest corner at an eighth of it (extrapolated). One JSON line per evaluation goes to --out.
  python cifar_bo/distill/pilot.py --out FILE cell [cell ...]"""
import argparse
import copy
import json
import os
import sys

sys.path.insert(0, os.environ.get("BOPTIM_REPO", "/home/jli199/boptim-agent/.claude/worktrees/cifar-save-trajectory"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

from cells import CELLS, SEEDS  # noqa: E402
from make_objectives import OBJECTIVES  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("cells", nargs="+")
a = ap.parse_args()
SLOW = {"log2_batch_size": 0, "log2_seq_len": 0, "epochs": 1, "log2_max_len": 1, "n_layers": 1, "hidden": 1, "emb_dim": 1, "d_model": 1, "mlp_ratio": 1}  # 0 = low end
LARGE = {**SLOW, "log2_batch_size": 1, "log2_seq_len": 1}
for name in a.cells:
    c = CELLS[name]
    names = [k for k, _ in c.knobs]
    for label in ("default", "slow", "large"):
        point = list(c.default)
        cell, scale = c, 1
        if label != "default":
            for i, k in enumerate(names):
                side = (SLOW if label == "slow" else LARGE).get(k)
                if side is not None:
                    point[i] = c.knobs[i][1][side]
            cell = copy.copy(c)
            if c.family == "vision":
                cell.epochs, scale = 1, c.epochs
            else:
                scale = 8
                full = c.train_units
                if c.family != "lm":  # the examples this configuration would read
                    full = min(full, c.decode(point)["epochs"] * len(OBJECTIVES[name](seed=0).split("train")["labels"]))
                cell.train_units = int(full // 8)
        obj = type("Pilot", (OBJECTIVES[name],), {"cell": cell})(seed=SEEDS[name])
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        obj.evaluate(point)
        r = obj._eval_records[-1]
        out = {"cell": name, "config": label, "seconds": r["seconds"], "full_budget_seconds_at_most": round(r["seconds"] * scale, 1), "score": r["score"],
               "peak_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2), "steps": r.get("steps"), "n_params": r.get("n_params"), "test": r.get("test"), "failed": r.get("failed"),
               "settings": r["settings"]}
        with open(a.out, "a") as fh:
            fh.write(json.dumps(out) + "\n")
        print(json.dumps(out), flush=True)
