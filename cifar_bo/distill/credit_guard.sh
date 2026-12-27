#!/bin/bash
# Every 5 minutes: if the OpenRouter ACCOUNT (not the key) has less than $3, move the pending OpenRouter jobs to
# hold_openrouter so no run starts that would fail half-way; running jobs are left alone. resume_openrouter.sh brings
# them back after a top-up. Stops when no OpenRouter job is pending or running any more.
#   setsid nohup bash cifar_bo/distill/credit_guard.sh >> /home/jli199/boptim_scratch/distill_1220/credit_guard.log 2>&1 &
PY=/home/jli199/boptim-agent/.venv/bin/python
# QUEUE and OR_REGEX select another queue and its OpenRouter job names (the CIFAR-100 ablation of 2026-12-27 uses them)
Q=${QUEUE:-/home/jli199/boptim_scratch/distill_queue}
OR=${OR_REGEX:-'__(deepseek|glm|minimax|kimi|qwen9b)_informed(_[a-z0-9]+)?\.job$'}
while ls "$Q/pending" "$Q/running" | grep -q -E "$OR"; do
  left=$("$PY" - <<'EOF'
import json, os, urllib.request
key = next(l.split("=", 1)[1].strip().strip('"').strip("'") for l in map(str.strip, open(os.path.expanduser("~/.boptim_keys.env")))
           if l.removeprefix("export ").startswith("OPENROUTER_API_KEY="))
try:
    c = json.load(urllib.request.urlopen(urllib.request.Request("https://openrouter.ai/api/v1/credits", headers={"Authorization": "Bearer " + key}), timeout=30))["data"]
    print(f"{c['total_credits'] - c['total_usage']:.2f}")
except Exception:
    print("unknown")
EOF
)
  echo "$(date '+%m-%d %H:%M') account \$$left, pending OpenRouter jobs $(ls "$Q/pending" | grep -c -E "$OR")"
  if [ "$left" != unknown ] && "$PY" -c "import sys; sys.exit(0 if float('$left') < 3 else 1)"; then
    mkdir -p "$Q/hold_openrouter"
    n=0
    for f in $(ls "$Q/pending" | grep -E "$OR"); do mv "$Q/pending/$f" "$Q/hold_openrouter/"; n=$((n + 1)); done
    echo "$(date '+%m-%d %H:%M') LOW CREDIT: moved $n pending OpenRouter jobs to hold_openrouter"
  fi
  sleep 300
done
echo "$(date '+%m-%d %H:%M') no OpenRouter job pending or running: guard stops"
