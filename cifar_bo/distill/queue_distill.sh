#!/bin/bash
# Queue the diverse runs (cells.py x 7 optimizers, one run each) on a wait-for-a-free-card queue of their own.
#   bash cifar_bo/distill/queue_distill.sh pilot            the timing pilot, three jobs
#   bash cifar_bo/distill/queue_distill.sh all              every run that has no trajectory yet, families interleaved
#   CELLS="ptb_lstm cb_bert_L2_H256_A4" ARMS="gp_warm" bash cifar_bo/distill/queue_distill.sh some
# EXTRA_ENV="VAR=value ..." is put in front of every job's command (e.g. OPENROUTER_PROVIDER_ONLY=modal,friendli).
# --hold_mb 0: a card with any process of another user, idle or not, is never used (user, 2026-12-07: "继续等空档").
# Progress:  QUEUE=/home/jli199/boptim_scratch/distill_queue python <gpuq.py> status
# Stop the dispatcher (running jobs go on):  touch /home/jli199/boptim_scratch/distill_queue/STOP
set -eu
WT=/home/jli199/torchtitan/.claude/worktrees/ouro-terminal-sft
PY=/home/jli199/boptim-agent/.venv/bin/python
GPUQ=/home/jli199/loop-hybrid-latent/.claude/worktrees/pilot/loopqwen/gpuq.py
export ROOT=${ROOT:-/home/jli199/boptim_scratch/distill_1220}
export QUEUE=${QUEUE:-/home/jli199/boptim_scratch/distill_queue}
mkdir -p "$ROOT/logs" "$QUEUE"
NAMES() { "$PY" "$WT/cifar_bo/distill/cells.py" list | awk "$1 {print \$1}" | tr '\n' ' '; }
case "$1" in
  pilot)
    for f in vision lm glue; do
      case $f in glue) sel='$2 ~ /glue/' ;; *) sel="\$2 == \"$f\"" ;; esac
      "$PY" "$GPUQ" add "pilot_$f" --need 22000 --sh \
        "cd $WT && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 $PY -u cifar_bo/distill/pilot.py --out $ROOT/pilot_$f.jsonl $(NAMES "$sel")"
    done ;;
  all|some)
    "$PY" "$WT/cifar_bo/distill/cells.py" order > "$ROOT/order.txt"
    while read -r cell need; do
      case " ${CELLS:-$cell} " in *" $cell "*) ;; *) continue ;; esac
      for arm in ${ARMS:-luna_informed deepseek_informed glm_informed minimax_informed kimi_informed qwen9b_informed gp_warm}; do
        if grep -l '"status": "complete"' "$ROOT/trajectories/$arm/$cell"/*.json >/dev/null 2>&1; then continue; fi
        # already waiting, held or running under any tag
        if ls "$QUEUE/pending" "$QUEUE/running" "$QUEUE/hold_openrouter" 2>/dev/null | grep -q -E "^[0-9]+_${cell}__${arm}(_[a-z0-9]+)?\.job$"; then continue; fi
        "$PY" "$GPUQ" add "${cell}__$arm${NAME_TAG:-}" --need "$need" --sh \
          "cd $WT && ${EXTRA_ENV:+$EXTRA_ENV }ROOT=$ROOT CELL=$cell ARM=$arm bash cifar_bo/distill/launch_distill.sh" >/dev/null
      done
    done < "$ROOT/order.txt" ;;
  *) echo "pilot, all or some"; exit 1 ;;
esac
PIDF=$QUEUE/dispatcher.pid
if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null && [ ! -f "$QUEUE/STOP" ]; then
  echo "dispatcher already running, pid $(cat "$PIDF")"
else
  rm -f "$QUEUE/STOP"
  setsid nohup "$PY" "$GPUQ" run --cards 0,1,2,3,4,5,6,7,8,9 --max_cards "${MAX_CARDS:-4}" --per_card "${PER_CARD:-2}" --hold_mb 0 --settle "${SETTLE:-120}" >> "$QUEUE/dispatcher.out" 2>&1 < /dev/null &
  echo $! > "$PIDF"
  echo "dispatcher started, pid $!"
fi
"$PY" "$GPUQ" status | tail -n 15
