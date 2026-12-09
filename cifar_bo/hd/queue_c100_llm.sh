#!/bin/bash
# Queue one LLM arm of the locked CIFAR-100 run, one job per seed, on the duo-loop wait-for-a-free-card queue
# (loopqwen/gpuq.py, its default strict rule: a job starts only on a card with no recent job of another user; user rule
# 2026-12-07: never start next to another user's job, wait for a free card), in a queue directory of its own, and start
# that queue's dispatcher if it is not running. First use: DeepSeek V4.1 Flash (user, 2026-12-08: "run deepseek v4.1 flash").
#   ARM=deepseek_informed bash cifar_bo/hd/queue_c100_llm.sh
# Progress:  QUEUE=/home/jli199/boptim_scratch/cifar_queue python <gpuq.py> status;  logs in cifar100_arch_locked_1202/logs
# Stop the dispatcher (running jobs go on):  touch /home/jli199/boptim_scratch/cifar_queue/STOP
set -eu
ARM=${ARM:-deepseek_informed}
SEEDS=${SEEDS:-"46 47 48 49 50 51 52 53"}
GPUQ=/home/jli199/loop-hybrid-latent/.claude/worktrees/pilot/loopqwen/gpuq.py
PY=/home/jli199/boptim-agent/.venv/bin/python
WT=/home/jli199/torchtitan/.claude/worktrees/ouro-terminal-sft
R=/home/jli199/boptim_scratch/cifar100_arch_locked_1202
export QUEUE=/home/jli199/boptim_scratch/cifar_queue
mkdir -p "$QUEUE"
for s in $SEEDS; do
  "$PY" "$GPUQ" add "${ARM}_s$s" --need 12000 --sh \
    "cd $WT && FOREGROUND=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OBJ=cifar100_arch EPOCHS=10 ROOT=$R ARM=$ARM SEEDS=$s bash cifar_bo/hd/launch_hd.sh"
done
PIDF=$QUEUE/dispatcher.pid
if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
  echo "dispatcher already running, pid $(cat "$PIDF")"
else
  rm -f "$QUEUE/STOP"
  setsid nohup "$PY" "$GPUQ" run --cards 0,1,2,3,4,5,6,7,8,9 --max_cards 4 --per_card 2 >> "$QUEUE/dispatcher.out" 2>&1 < /dev/null &
  echo $! > "$PIDF"
  echo "dispatcher started, pid $!"
fi
"$PY" "$GPUQ" status | tail -n 12
