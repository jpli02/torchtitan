#!/bin/bash
# Data generation (user, 2026-12-17: "start data generation make sure to save it on huggingface"; about 100 trajectories in
# total, about 17 per model): the six informed LLM arms of the locked CIFAR-100 setting (same prompt, 10 evaluations,
# 10 epochs) on 17 new seeds, 54-70; seeds 46-53 stay held out for evaluation. Jobs go on the wait-for-a-free-card queue
# seed by seed, all six models per seed, so the models fill up evenly; runs are written to their own root, away from the
# report's locked run. Then a detached sync keeps the private Hugging Face dataset current (cifar_bo/hd/hf_sync_datagen.py).
#   bash cifar_bo/hd/datagen_c100.sh
# Progress: QUEUE=/home/jli199/boptim_scratch/cifar_queue <py> <gpuq.py> status; sync log in $ROOT/hf_sync.log
set -eu
WT=/home/jli199/torchtitan/.claude/worktrees/ouro-terminal-sft
PY=/home/jli199/boptim-agent/.venv/bin/python
export ROOT=${ROOT:-/home/jli199/boptim_scratch/cifar100_datagen_1217}
export NAME_TAG=_gen
REPO=${REPO:-jaslee/cifar100-llm-bo-trajectories}
SEED_LIST=${SEED_LIST:-$(seq 54 70)}
ARMS_ALL="luna_informed deepseek_informed glm_informed minimax_informed kimi_informed qwen9b_informed"
mkdir -p "$ROOT/logs"
for s in $SEED_LIST; do
  ARMS="$ARMS_ALL" SEEDS=$s bash "$WT/cifar_bo/hd/queue_c100_llm.sh" > "$ROOT/logs/queue_s$s.out"
done
n=$(( $(echo $SEED_LIST | wc -w) * $(echo $ARMS_ALL | wc -w) ))
PIDF=$ROOT/hf_sync.pid
if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
  echo "hf sync already running, pid $(cat "$PIDF")"
else
  setsid nohup "$PY" "$WT/cifar_bo/hd/hf_sync_datagen.py" --root "$ROOT" --repo "$REPO" --expected "$n" --loop \
    >> "$ROOT/hf_sync.log" 2>&1 < /dev/null &
  echo $! > "$PIDF"
  echo "hf sync started, pid $!, expecting $n trajectories on $REPO"
fi
QUEUE=/home/jli199/boptim_scratch/cifar_queue "$PY" /home/jli199/loop-hybrid-latent/.claude/worktrees/pilot/loopqwen/gpuq.py status | tail -n 12
