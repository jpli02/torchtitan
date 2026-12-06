"""Run boptim-agent's own main.py on the 8-knob CIFAR objective, without changing any boptim-agent file: put the trajectory
checkout first on sys.path, register objective "cifar_hd" and optimizer "random" in its registries, wrap the two factories,
then hand over to main.main() with the command line unchanged.

  cd <cifar-save-trajectory checkout> && python <worktree>/cifar_bo/hd/run_hd.py --objective cifar_hd --optim chatgpt \
      --model gpt-6-luna --max_iter 10 --optimizer-seed 42 --objective-seed 42 --n_epochs 10 --metrics validation_accuracy \
      --trajectory-dir <dir>
"""
import json
import os
import sys
import time

BOPTIM =os.environ.get("BOPTIM_REPO", "/home/jli199/boptim-agent/.claude/worktrees/cifar-save-trajectory")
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

from optim.chatgpt import ChatGPTOptimizer  # noqa: E402

OPENROUTER_URL = "https://openrouter.ai/api/v1"


class _ReasoningCompletions:
    """chat.completions of an OpenAI client pointed at OpenRouter: switches reasoning on in every request and, when
    OPENROUTER_REASONING_LOG names a file, appends each call's reasoning text, answer and token usage to it as one JSON line
    (the trajectory keeps only the answer; the reasoning is kept for post-training)."""

    def __init__(self, client, model):
        self._client, self._model = client, model

    def create(self, **kw):
        kw["extra_body"] = {**kw.get("extra_body", {}), "reasoning": {"enabled": True}}
        t = time.time()
        r = self._client.chat.completions.create(**kw)
        path = os.environ.get("OPENROUTER_REASONING_LOG")
        if path:
            try:
                ch, u = r.choices[0], r.usage
                rt = getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", None)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "a") as f:
                    f.write(json.dumps({"model": self._model, "served_model": r.model, "provider": (r.model_extra or {}).get("provider"),
                                        "seconds": round(time.time() - t, 1), "finish_reason": ch.finish_reason,
                                        "prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens,
                                        "reasoning_tokens": rt, "reasoning": (ch.message.model_extra or {}).get("reasoning"),
                                        "content": ch.message.content}) + "\n")
            except Exception as e:  # noqa: BLE001  (logging must never stop a run)
                print(f"[openrouter] reasoning log failed: {e}")
        return r


class OpenRouterOptimizer(ChatGPTOptimizer):
    """The luna_informed optimizer (boptim-agent's ChatGPTOptimizer: same system prompt, prompt template, parser, token budget
    GPT_MAX_TOKENS with its doubling retries, provider-default sampling) for any OpenRouter model, with reasoning switched on
    so every LLM arm reasons as gpt-6-luna does (user, 2026-12-06: Qwen3.5-9B and DeepSeek baselines on CIFAR-100).
    Key: OPENROUTER_API_KEY, never printed."""

    def __init__(self, bounds, model, explanation_enabled=True):
        super().__init__(bounds, model, explanation_enabled)
        import openai
        from types import SimpleNamespace
        client = openai.OpenAI(api_key=os.environ["OPENROUTER_API_KEY"], base_url=OPENROUTER_URL)
        self.client = SimpleNamespace(chat=SimpleNamespace(completions=_ReasoningCompletions(client, model)))

    @property
    def description(self) -> str:
        return f"OpenRouter ({self.model}, reasoning on)"

    @property
    def setup_info(self) -> dict:
        return {**super().setup_info, "endpoint": OPENROUTER_URL, "reasoning": "enabled"}


optim.OPTIMIZER_REGISTRY["openrouter"] = OpenRouterOptimizer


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
    if args.optim == "openrouter":
        return OpenRouterOptimizer(bounds, model=args.model, explanation_enabled=not getattr(args, "no_explanation", False))
    return _build_optimizer(args, bounds, seed=seed)


objective.build_objective, optim.build_optimizer = build_objective, build_optimizer

import main as boptim_main  # noqa: E402  (binds the wrapped factories)

assert boptim_main.build_objective is build_objective and boptim_main.build_optimizer is build_optimizer
boptim_main.main()
