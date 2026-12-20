#!/bin/bash
# One optimizer on one cell, in the foreground (a queue job): 10 evaluations, the cell's own seed, trajectory saved.
#   CELL=ptb_lstm ARM=glm_informed GPU=4 bash cifar_bo/distill/launch_distill.sh
# Arms: luna_informed deepseek_informed glm_informed minimax_informed kimi_informed qwen9b_informed gp_warm
# ("每条同时跑gpHedge": GP-hedge starts at the cell's textbook configuration, then 4 grid points, then 5 GP steps).
# Writes $ROOT/trajectories/<arm>/<cell>/*.json, $ROOT/reasoning/<arm>/<cell>.jsonl, $ROOT/logs/<cell>__<arm>.log
set -eu
WT=/home/jli199/torchtitan/.claude/worktrees/ouro-terminal-sft
PY=/home/jli199/boptim-agent/.venv/bin/python
ROOT=${ROOT:-/home/jli199/boptim_scratch/distill_1220}
SEED=$("$PY" "$WT/cifar_bo/distill/cells.py" seed "$CELL")
mkdir -p "$ROOT/logs" "$ROOT/work/${CELL}__$ARM"
LOG=$ROOT/logs/${CELL}__$ARM.log

set -a
. "$HOME/.boptim_keys.env"
set +a
export OPENAI_BASE_URL=https://api.openai.com/v1 GPT_MAX_TOKENS=16000 CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
unset BOPTIM_PROMPT_TEMPLATE GPT_REASONING_EFFORT
case "$ARM" in
  gp_warm) OPT=(--optim gp_warm --n_initial 5) ;;
  luna_informed) OPT=(--optim chatgpt --model gpt-6-luna) ;;
  qwen9b_informed) OPT=(--optim openrouter --model qwen/qwen3.5-9b) ;;
  deepseek_informed) OPT=(--optim openrouter --model deepseek/deepseek-v4.1-flash) ;;
  glm_informed) OPT=(--optim openrouter --model z-ai/glm-5.4) ;;
  minimax_informed) OPT=(--optim openrouter --model minimax/minimax-m3.1-flash) ;;
  kimi_informed) OPT=(--optim openrouter --model moonshotai/kimi-k3.1-pro) ;;
  *) echo "unknown arm $ARM"; exit 1 ;;
esac
if [ "$ARM" != gp_warm ]; then
  export BOPTIM_PROMPT_TEMPLATE=$WT/cifar_bo/prompts/distill/$CELL.txt OPENROUTER_REASONING_LOG=$ROOT/reasoning/$ARM/$CELL.jsonl
fi
cd "$ROOT/work/${CELL}__$ARM"  # the optimizer's own text logs go here
echo "start $CELL $ARM seed $SEED gpu $GPU $(date '+%m-%d %H:%M:%S')" >> "$LOG"
rc=0
"$PY" -u "$WT/cifar_bo/distill/run_distill.py" --objective "$CELL" "${OPT[@]}" --max_iter 10 --optimizer-seed "$SEED" --objective-seed "$SEED" \
  --trajectory-dir "$ROOT/trajectories/$ARM" >> "$LOG" 2>&1 < /dev/null || rc=$?
echo "=== exit $rc $(date '+%m-%d %H:%M:%S')" >> "$LOG"
exit $rc
