"""Adds reasoning_effort to every OpenAI chat-completions call when GPT_REASONING_EFFORT is set, and with GPT_USAGE_LOG
appends each call's token usage (reasoning tokens included) to that file as one JSON line.

The boptim-agent checkout that saves trajectories (worktree cifar-save-trajectory) has an optim/chatgpt.py from before the
GPT_REASONING_EFFORT option; this hook gives its runs that option without touching that checkout. It is loaded only when
cifar_bo/pyhooks is on PYTHONPATH (cifar_bo/launch.sh and, for the gpt-6-luna ablation arms, cifar_bo/hd/launch_hd.sh).
The usage log shows that a run with reasoning_effort none really used no reasoning tokens (ablation of 2026-12-27).
"""
import json
import os
import time

_effort = os.environ.get("GPT_REASONING_EFFORT")
_usage_log = os.environ.get("GPT_USAGE_LOG")
if _effort or _usage_log:
    try:
        from openai.resources.chat import completions as _completions

        _original_create = _completions.Completions.create

        def _create_with_effort(self, *args, **kwargs):
            if _effort:
                kwargs.setdefault("reasoning_effort", _effort)
            t = time.time()
            r = _original_create(self, *args, **kwargs)
            if _usage_log:
                try:
                    u = r.usage
                    details = getattr(u, "completion_tokens_details", None)
                    os.makedirs(os.path.dirname(_usage_log), exist_ok=True)
                    with open(_usage_log, "a") as f:
                        f.write(json.dumps({"model": r.model, "reasoning_effort": _effort or "API default", "seconds": round(time.time() - t, 1),
                                            "finish_reason": r.choices[0].finish_reason, "prompt_tokens": u.prompt_tokens,
                                            "completion_tokens": u.completion_tokens,
                                            "reasoning_tokens": getattr(details, "reasoning_tokens", None)}) + "\n")
                except Exception:  # noqa: BLE001  (logging must never stop a run)
                    pass
            return r

        _completions.Completions.create = _create_with_effort
    except Exception as e:  # never take a run down
        print(f"[sitecustomize] reasoning_effort hook not installed: {type(e).__name__}: {e}")
