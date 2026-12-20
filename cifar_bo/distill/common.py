"""Shared base of the diverse objectives (user, 2026-12-20: "Distilled data: Diversity优先，每个轨迹只有一条，通过BO x backbone x task
实现diversity，记录最终结果和中间轨迹"): one cell = one task with one backbone; every optimizer (six LLMs and GP-hedge) gets one
10-evaluation run on it, with the cell's seed.

The optimizer sees the validation metric; test metrics are only recorded. Each evaluation's record (score, validation and test
metrics, training curve, parameter count, decoded settings, seconds) goes into the trajectory through BaseObjective's
_eval_records, which main.py's recorder stores as the observation's "metrics"."""
import gc
import math
import random
import time

import numpy as np
import torch

from objective.base import BaseObjective
from objective.param import ObjectiveParam

DATA = "/home/jli199/boptim_scratch/data/distill"
OOM_RETRIES, OOM_WAIT = 10, 60


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 32))
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def warm_then(step, total, warm, shape):
    """Learning-rate factor: linear warm-up over `warm` steps, then cosine or linear decay to 0 at `total`."""
    if step < warm:
        return (step + 1) / max(1, warm)
    t = (step - warm) / max(1, total - warm)
    return 0.5 * (1.0 + math.cos(math.pi * t)) if shape == "cosine" else max(0.0, 1.0 - t)


def autocast(dev, on=True):
    return torch.autocast(dev.type, dtype=torch.bfloat16, enabled=on and dev.type == "cuda")


def n_params(net):
    return int(sum(p.numel() for p in net.parameters()))


def curve_points(total, n=20):
    """Step numbers (1-based) at which the training curve is sampled."""
    return {max(1, round(total * (i + 1) / n)) for i in range(n)}


class DistillObjective(BaseObjective):
    """One cell. Subclasses implement run(settings) -> record with "val" (dict) and "score" (the optimizer's metric)."""
    cell = None
    returns_internal_minimize = True  # evaluate() returns -score for maximised metrics, the loss itself otherwise

    def __init__(self, n_epochs: int = 10, seed: int = None, metric: str = None):  # boptim's factory arguments; the cell has its own budget
        self.seed = 0 if seed is None else int(seed)
        self.params = [ObjectiveParam(name, (float(lo), float(hi))) for name, (lo, hi) in self.cell.knobs]
        self.direction = "maximize" if self.cell.maximize else "minimize"
        self._eval_records = []

    @property
    def description(self):
        return self.cell.title

    @property
    def setup_info(self):
        c = self.cell
        return {"cell": c.name, "family": c.family, "dataset": c.dataset, "backbone": c.backbone, "metric": c.metric,
                "direction": self.direction, "budget": c.budget_text, "knobs": [k for k, _ in c.knobs], "seed": self.seed,
                "default_configuration": list(c.default), "diverged_scores_as": c.worst}

    def format_for_display(self, value):
        return -value if self.cell.maximize else value

    def evaluate(self, params):
        c = self.cell
        s = c.decode([float(v) for v in params])
        seed_all(self.seed)
        t0 = time.time()
        rec = {"settings": s}
        for attempt in range(OOM_RETRIES + 1):
            try:
                rec.update(self.run(s))
                score = float(rec["score"])
                if not math.isfinite(score):
                    raise FloatingPointError("the score is not finite")
                # a loss has no upper bound: one worse than a uniform guess is recorded as that guess, or a single extreme
                # value would dominate the Gaussian process's fit (accuracies and correlations are bounded and kept as they are)
                if not c.maximize and score > c.worst:
                    rec["raw_score"], score = round(score, 5), float(c.worst)
                break
            except FloatingPointError as e:  # diverged: scored as chance, as the prompt says
                score = float(c.worst)
                rec["failed"] = f"diverged: {str(e)[:160]}"
                break
            except torch.cuda.OutOfMemoryError:  # the card is full, which says nothing about the configuration
                if attempt == OOM_RETRIES:
                    raise
            gc.collect()
            torch.cuda.empty_cache()
            print(f"  [eval] out of memory, waiting {OOM_WAIT} s ({attempt + 1}/{OOM_RETRIES})", flush=True)
            time.sleep(OOM_WAIT)
            seed_all(self.seed)
            rec, t0 = {"settings": s}, time.time()
        rec["score"] = round(score, 5)
        rec["seconds"] = round(time.time() - t0, 1)
        self._eval_records.append(rec)
        print(f"  [eval] {c.name} score {score:.4f} in {rec['seconds']:.0f} s", flush=True)
        return -score if c.maximize else score
