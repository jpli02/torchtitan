#!/bin/bash
# After OpenRouter credit is added: put the held jobs of the five OpenRouter models back in the queue, and queue again every
# run that failed or stopped part-way (2026-12-20 16:04: the OpenRouter ACCOUNT ran out, $48.94 of $49 used, although the
# key's own limit still showed $28; runs failed with 402 "in_flight_budget_exhaust").
#   bash cifar_bo/distill/resume_openrouter.sh
set -eu
WT=/home/jli199/torchtitan/.claude/worktrees/ouro-terminal-sft
PY=/home/jli199/boptim-agent/.venv/bin/python
Q=/home/jli199/boptim_scratch/distill_queue
"$PY" - <<'EOF'
import json, os, urllib.request
key = next(l.split("=", 1)[1].strip().strip('"').strip("'") for l in map(str.strip, open(os.path.expanduser("~/.boptim_keys.env")))
           if l.removeprefix("export ").startswith("OPENROUTER_API_KEY="))
c = json.load(urllib.request.urlopen(urllib.request.Request("https://openrouter.ai/api/v1/credits", headers={"Authorization": "Bearer " + key}), timeout=30))["data"]
left = c["total_credits"] - c["total_usage"]
print(f"OpenRouter account: ${left:.2f} left")
if left < 5:
    raise SystemExit("not enough credit on the account yet: nothing queued")
EOF
n=$(ls "$Q/hold_openrouter" | wc -l)
mv "$Q"/hold_openrouter/*.job "$Q/pending/" 2>/dev/null || true
echo "moved $n held jobs back to pending"
NAME_TAG=_rerun bash "$WT/cifar_bo/distill/queue_distill.sh" all | tail -n 5
