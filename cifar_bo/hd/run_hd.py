"""Run boptim-agent's own main.py on the 8-knob CIFAR objective, without changing any boptim-agent file: put the trajectory
checkout first on sys.path, register objective "cifar_hd" and optimizer "random" in its registries, wrap the two factories,
then hand over to main.main() with the command line unchanged.

  cd <cifar-save-trajectory checkout> && python <worktree>/cifar_bo/hd/run_hd.py --objective cifar_hd --optim chatgpt \
      --model gpt-6-luna --max_iter 10 --optimizer-seed 42 --objective-seed 42 --n_epochs 10 --metrics validation_accuracy \
      --trajectory-dir <dir>
"""
import os
import sys

BOPTIM = os.environ.get("BOPTIM_REPO", "/home/jli199/boptim-agent/.claude/worktrees/cifar-save-trajectory")
sys.path.insert(0, BOPTIM)

import objective  # noqa: E402
import optim  # noqa: E402
from cifar_hd import CifarHDObjective, GPWarmStart, RandomSearch  # noqa: E402
from cifar_arch import (CifarArch100Objective, CifarArchCap5MObjective, CifarArchCap8MObjective,  # noqa: E402
                        CifarArchObjective)

OBJECTIVES = {"cifar_hd": CifarHDObjective, "cifar_arch": CifarArchObjective, "cifar100_arch": CifarArch100Objective,
              "cifar_arch_cap5m": CifarArchCap5MObjective, "cifar_arch_cap8m": CifarArchCap8MObjective}
objective.OBJECTIVE_REGISTRY.update(OBJECTIVES)
optim.OPTIMIZER_REGISTRY["random"] = RandomSearch
optim.OPTIMIZER_REGISTRY["gp_warm"] = GPWarmStart
# The default configuration a warm-started GP evaluates first: the textbook ResNet-18 CIFAR recipe (SGD lr 0.1, momentum 0.9,
# weight decay 5e-4, batch 128, no label smoothing / warm-up / Nesterov / mixup; width 64, 2 blocks, kernel 3 = ResNet-18).
_RECIPE_8 = [0.1, 0.9, 5e-4, 7.0, 0.0, 0.0, 0.0, 0.0]
DEFAULT_POINT = {"cifar_hd": _RECIPE_8}
for _name in ("cifar_arch", "cifar100_arch", "cifar_arch_cap5m", "cifar_arch_cap8m"):
    DEFAULT_POINT[_name] = _RECIPE_8 + [64.0, 2.0, 3.0]
_build_objective, _build_optimizer = objective.build_objective, optim.build_optimizer


def build_objective(args, **kwargs):
    if args.objective in OBJECTIVES:
        metric = getattr(args, "metrics", None) or getattr(args, "cifar_metric", "accuracy")
        return OBJECTIVES[args.objective](n_epochs=getattr(args, "n_epochs", 10), seed=args.objective_seed, metric=str(metric))
    return _build_objective(args, **kwargs)


def build_optimizer(args, bounds, seed=None):
    if args.optim == "random":
        return RandomSearch(bounds, seed=seed)
    if args.optim == "gp_warm":
        return GPWarmStart(bounds, DEFAULT_POINT[args.objective], n_initial=args.n_initial, seed=seed, acq_func=args.acq)
    return _build_optimizer(args, bounds, seed=seed)


objective.build_objective, optim.build_optimizer = build_objective, build_optimizer

import main as boptim_main  # noqa: E402  (binds the wrapped factories)

assert boptim_main.build_objective is build_objective and boptim_main.build_optimizer is build_optimizer
boptim_main.main()
