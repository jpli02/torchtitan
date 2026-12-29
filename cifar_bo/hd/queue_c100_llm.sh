#!/bin/bash
# Queue LLM arms on the duo-loop wait-for-a-free-card queue (loopqwen/gpuq.py, its default strict rule: a job starts only on a
# card with no recent job of another user; user rule 2026-12-07: never start next to another user's job, wait for a free card),
# one job per seed, in a queue directory of its own, and start that queue's dispatcher if it is not running.
#   ARM=deepseek_informed bash cifar_bo/hd/queue_c100_llm.sh                          locked CIFAR-100, seeds 46-53 (default)
#   ARMS="glm_informed minimax_informed kimi_informed" bash cifar_bo/hd/queue_c100_llm.sh
#   SETTING=cifar10 ARMS="deepseek_informed glm_informed" bash cifar_bo/hd/queue_c100_llm.sh   CIFAR-10, 11 knobs, seeds 42-45
# ROOT=<dir> writes the runs elsewhere (the data generation of 2026-12-17 keeps the report's locked run untouched) and
# EXTRA_ENV="VAR=value ..." is put in front of every job's command (e.g. OPENROUTER_PROVIDER_ONLY=modal,friendli).
# NAME_TAG=<suffix> marks their job names, e.g. ROOT=/home/jli199/boptim_scratch/cifar100_datagen_1217 NAME_TAG=_gen
# Progress:  QUEUE=/home/jli199/boptim_scratch/cifar_queue python <gpuq.py> status;  logs in <root>/logs
# Stop the dispatcher (running jobs go on):  touch /home/jli199/boptim_scratch/cifar_queue/STOP
set -eu
case "${SETTING:-cifar100}" in
  cifar100) OBJ=cifar100_arch; R=/home/jli199/boptim_scratch/cifar100_arch_locked_1202; DEF="46 47 48 49 50 51 52 53"; TAG= ;;
  cifar10) OBJ=cifar_arch; R=/home/jli199/boptim_scratch/cifar_arch_1125_fix; DEF="42 43 44 45"; TAG=_c10 ;;
  *) echo "SETTING must be cifar100 or cifar10"; exit 1 ;;
esac
R=${ROOT:-$R}
TAG=$TAG${NAME_TAG:-}
ARMS=${ARMS:-${ARM:-deepseek_informed}}
SEEDS=${SEEDS:-$DEF}
GPUQ=/home/jli199/loop-hybrid-latent/.claude/worktrees/pilot/loopqwen/gpuq.py
PY=/home/jli199/boptim-agent/.venv/bin/python
WT=/home/jli199/torchtitan/.claude/worktrees/ouro-terminal-sft
export QUEUE=/home/jli199/boptim_scratch/cifar_queue
mkdir -p "$QUEUE"
for arm in $ARMS; do
  for s in $SEEDS; do
    if ls "$R/trajectories/$arm"/*/*seed"${s}"_*.json >/dev/null 2>&1; then
      echo "skip $arm seed $s: a trajectory is already there"; continue
    fi
    "$PY" "$GPUQ" add "${arm}${TAG}_s$s" --need 12000 --sh \
      "cd $WT && ${EXTRA_ENV:+$EXTRA_ENV }FOREGROUND=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OBJ=$OBJ EPOCHS=10 ROOT=$R ARM=$arm SEEDS=$s bash cifar_bo/hd/launch_hd.sh"
  done
done
PIDF=$QUEUE/dispatcher.pid
if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null && [ ! -f "$QUEUE/STOP" ]; then
  echo "dispatcher already running, pid $(cat "$PIDF")"
else
  rm -f "$QUEUE/STOP"
  # --hold_mb 0: never next to another user's process, even an idle one (user, 2026-12-07: "继续等空档"; the default 12000 allowed it)
  setsid nohup "$PY" "$GPUQ" run --cards 0,1,2,3,4,5,6,7,8,9 --max_cards 4 --per_card 2 --hold_mb 0 >> "$QUEUE/dispatcher.out" 2>&1 < /dev/null &
  echo $! > "$PIDF"
  echo "dispatcher started, pid $!"
fi
"$PY" "$GPUQ" status | tail -n 40
