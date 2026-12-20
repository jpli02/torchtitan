"""Every cell once with a tiny budget (default configuration, then a corner of the box), to catch errors before any GPU job:
  CUDA_VISIBLE_DEVICES= python cifar_bo/distill/smoke.py [cell ...]      (CPU is enough)
"""
import os
import sys
import time

sys.path.insert(0, os.environ.get("BOPTIM_REPO", "/home/jli199/boptim-agent/.claude/worktrees/cifar-save-trajectory"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

import vision  # noqa: E402
from cells import CELLS  # noqa: E402
from make_objectives import OBJECTIVES  # noqa: E402

torch.set_num_threads(int(os.environ.get("THREADS", "16")))
full = vision.load_images


def small(name):
    d = full(name)
    return {k: v[:{"xtr": 600, "ytr": 600}.get(k, 200)] for k, v in d.items()}


vision.load_images = small
bad = 0
for name in sys.argv[1:] or list(CELLS):
    c = CELLS[name]
    if c.family == "vision":
        c.epochs = 1
    elif c.family == "lm":
        c.train_units = 30_000
    else:
        c.train_units = 600
    obj = OBJECTIVES[name](seed=0)
    corner = [hi if i % 2 else lo for i, (_, (lo, hi)) in enumerate(c.knobs)]
    for label, point in (("default", c.default), ("corner", corner)):
        t = time.time()
        try:
            if c.family == "lm":  # the whole validation text on a CPU takes minutes: score the beginning only
                D, meta = obj.corpus()
                for s in ("valid", "test"):
                    D[s] = D[s][:20_000]
            v = obj.evaluate(point)
            r = obj._eval_records[-1]
            extra = {k: r.get(k) for k in ("val", "test", "steps", "n_params", "failed") if r.get(k) is not None}
            if c.family != "vision" and r.get("n_params", 0) > 10_000_000:
                extra["TOO MANY PARAMETERS"] = r["n_params"]
                bad += 1
            print(f"ok  {name} {label} returned {v:.4f} {extra} curve {len(r.get('train_loss_curve', []))} points, {time.time() - t:.0f} s", flush=True)
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(f"ERR {name} {label}: {type(e).__name__}: {str(e)[:400]}", flush=True)
print("problems:", bad)
