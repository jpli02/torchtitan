"""Run boptim-agent's own main.py on the 8-knob CIFAR objective, without changing any boptim-agent file: put the trajectory
checkout first on sys.path, register objective "cifar_hd" and optimizer "random" in its registries, wrap the two factories,
then hand over to main.main() with the command line unchanged.

  cd <cifar-save-trajectory checkout> && python <worktree>/cifar_bo/hd/run_hd.py --objective cifar_hd --optim chatgpt \
      --model gpt-6-luna --max_iter 10 --optimizer-seed 42 --objective-seed 42 --n_epochs 10 --metrics validation_accuracy \
      --trajectory-dir <dir>
"""
import json
import os
import re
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


def reasoning_on():
    return os.environ.get("OPENROUTER_REASONING", "on").strip().lower() != "off"


def provider_routing():
    """OpenRouter provider routing from the environment (2026-12-28: after the terms review, generation is pinned to hosts whose
    terms were read): OPENROUTER_PROVIDER_ONLY=a,b,c allows only these providers, with no fallback to others;
    OPENROUTER_PROVIDER_IGNORE=x,y excludes providers. None when neither is set (OpenRouter's default routing)."""
    only = [p.strip() for p in os.environ.get("OPENROUTER_PROVIDER_ONLY", "").split(",") if p.strip()]
    ignore = [p.strip() for p in os.environ.get("OPENROUTER_PROVIDER_IGNORE", "").split(",") if p.strip()]
    out = {}
    if only:
        out.update({"only": only, "allow_fallbacks": False})
    if ignore:
        out["ignore"] = ignore
    return out or None


# gpt-6-luna's runs record their reasoning effort: GPT_REASONING_EFFORT, set through cifar_bo/pyhooks, or the API default
_chatgpt_setup_info = ChatGPTOptimizer.setup_info
ChatGPTOptimizer.setup_info = property(lambda self: {**_chatgpt_setup_info.fget(self),
                                                     "reasoning_effort": os.environ.get("GPT_REASONING_EFFORT") or "API default"})


class _ReasoningCompletions:
    """chat.completions of an OpenAI client pointed at OpenRouter: switches reasoning on in every request and, when
    OPENROUTER_REASONING_LOG names a file, appends each call's reasoning text, answer and token usage to it as one JSON line
    (the trajectory keeps only the answer; the reasoning is kept for post-training)."""

    def __init__(self, client, model):
        self._client, self._model = client, model

    def create(self, **kw):
        # OPENROUTER_REASONING=off switches the model's reasoning off (the ablation of 2026-12-27); on by default
        kw["extra_body"] = {**kw.get("extra_body", {}), "reasoning": {"enabled": reasoning_on()}}
        if provider_routing():
            kw["extra_body"]["provider"] = provider_routing()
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

    # Unparsable replies (2026-12-06: Qwen3.5-9B, seed 51, evaluation 8, wrote LaTeX "\(x_0 = 0.15\)" inside a JSON string, an
    # invalid JSON escape, and the run crashed). 1) a reply that fails only on invalid escapes gets them escaped and is parsed
    # again: the model's own answer, no new sample; 2) a reply that still cannot be parsed is asked again with the same
    # prompt, up to REASKS more times. Both are written to the reasoning log as events, so they can be counted.
    # A point with the wrong number of coordinates counts as unparsable too (2026-12-18: Qwen3.5-9B, data generation seed 69,
    # evaluation 3, replied with 10 of the 11 values and the run stopped).
    REASKS = 2

    @staticmethod
    def _escape_invalid_escapes(text):
        return re.sub(r"\\(.)", lambda m: m.group(0) if m.group(1) in '"\\/bfnrtu' else "\\\\" + m.group(1), text, flags=re.S)

    def _event(self, name, detail):
        print(f"[openrouter] {name}: {detail}")
        path = os.environ.get("OPENROUTER_REASONING_LOG")
        if path:
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "a") as f:
                    f.write(json.dumps({"event": name, "detail": detail, "n_evaluations": len(self.history)}) + "\n")
            except Exception:  # noqa: BLE001
                pass

    def _parse_response(self, response, n_points=1):
        try:
            return super()._parse_response(response, n_points)
        except ValueError:
            fixed = self._escape_invalid_escapes(response)
            if fixed == response:
                raise
            out = super()._parse_response(fixed, n_points)  # raises again if escaping was not the problem
            self._event("json_escape_repair", "invalid JSON escapes in the reply were escaped; the reply then parsed")
            return out

    def ask(self, n_points: int = 1) -> tuple:
        for attempt in range(self.REASKS + 1):
            try:
                return super().ask(n_points)
            except RuntimeError as e:
                unparsable = "No valid JSON" in str(e) or "empty response" in str(e) or "format invalid" in str(e)
                if not unparsable or attempt == self.REASKS:
                    raise
                self._event("reask", f"unparsable reply, asking again ({attempt + 1}/{self.REASKS}): {str(e)[:160]}")

    @property
    def description(self) -> str:
        return f"OpenRouter ({self.model}, reasoning {'on' if reasoning_on() else 'off'})"

    @property
    def setup_info(self) -> dict:
        info = {k: v for k, v in super().setup_info.items() if k != "reasoning_effort"}
        return {**info, "endpoint": OPENROUTER_URL, "reasoning": "enabled" if reasoning_on() else "disabled", "provider_routing": provider_routing() or "OpenRouter default",
                "unparsable_reply": f"escape invalid JSON escapes, else (also for a point of the wrong length) ask again up to {self.REASKS} times"}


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
if __name__ == "__main__":  # cifar_bo/distill/run_distill.py imports this module, adds its own objectives and calls main itself
    boptim_main.main()
