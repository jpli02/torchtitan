#!/bin/bash
# One arm of the 8-knob CIFAR comparison on a list of seeds, run one after the other, detached so a daemon restart does not
# kill it:
#   ARM=luna_default SEEDS="42 43" GPU=2 bash cifar_bo/hd/launch_hd.sh
# Arms: gp10 (GP-hedge, n_initial 10 = the budget, the user's protocol: all 10 points are skopt grid points), gp5 (GP-hedge,
# n_initial 5, then 5 GP steps), random (uniform), luna_default (gpt-6-luna, the shipped prompt: anonymous x0..x7),
# luna_informed (gpt-6-luna, prompts/cifar_hd_informed.txt: what each knob is, no suggested values).
# Every run: 10 evaluations, 10 epochs, optimizer seed = objective seed. boptim-agent's own main.py runs through
# cifar_bo/hd/run_hd.py from the trajectory checkout (trajectories saved); LLM arms call OpenAI's API with the key from
# ~/.boptim_keys.env (never printed). Log: $ROOT/logs/<arm>_s<first seed>.log
set -eu
WT=/home/jli199/torchtitan/.claude/worktrees/ouro-terminal-sft
BOPTIM=/home/jli199/boptim-agent/.claude/worktrees/cifar-save-trajectory
PY=/home/jli199/boptim-agent/.venv/bin/python
# OBJ=cifar_hd (8 training knobs, default) or cifar_arch (the same 8 + base width, blocks per stage, kernel size)
OBJ=${OBJ:-cifar_hd}
case "$OBJ" in
  cifar_hd) ROOT=${ROOT:-/home/jli199/boptim_scratch/cifar_hd_1123}; INFORMED=cifar_hd_informed.txt ;;
  cifar_arch) ROOT=${ROOT:-/home/jli199/boptim_scratch/cifar_arch_1125}; INFORMED=cifar_arch_informed.txt ;;
  cifar100_arch) ROOT=${ROOT:-/home/jli199/boptim_scratch/cifar100_arch_1126}; INFORMED=cifar100_arch_informed.txt ;;
  # cifar_arch under a parameter cap: over-budget networks are not trained and score 0.10
  cifar_arch_cap8m) ROOT=${ROOT:-/home/jli199/boptim_scratch/cifar_arch_cap8m_1130}; INFORMED=cifar_arch_cap8m_informed.txt ;;
  *) echo "unknown objective $OBJ"; exit 1 ;;
esac
# EPOCHS (default 10): training epochs per evaluation; any other value needs its own informed prompt
# prompts/<informed>_<EPOCHS>ep.txt that states it, and a ROOT of its own
EPOCHS=${EPOCHS:-10}
if [ "$EPOCHS" != 10 ]; then
  INFORMED=${INFORMED%.txt}_${EPOCHS}ep.txt
  [ -f "$WT/cifar_bo/prompts/$INFORMED" ] || { echo "no prompt $INFORMED for $EPOCHS epochs"; exit 1; }
  case "$ROOT" in *_${EPOCHS}ep*) ;; *) echo "ROOT $ROOT must name the epoch count (_${EPOCHS}ep)"; exit 1 ;; esac
fi
mkdir -p "$ROOT/logs"
set -- $SEEDS
LOG=$ROOT/logs/${ARM}_s$1.log

set -a
. "$HOME/.boptim_keys.env"
set +a
export OPENAI_BASE_URL=https://api.openai.com/v1 GPT_MAX_TOKENS=16000 CUDA_VISIBLE_DEVICES=$GPU
unset BOPTIM_PROMPT_TEMPLATE GPT_REASONING_EFFORT OPENROUTER_REASONING GPT_USAGE_LOG
case "$ARM" in
  gp10) OPT=(--optim gp_hedge --n_initial 10) ;;
  gp5) OPT=(--optim gp_hedge --n_initial 5) ;;
  # GP-hedge warm-started at the textbook ResNet-18 recipe (run_hd.py DEFAULT_POINT): the default, 4 grid points, 5 GP steps
  gp_warm) OPT=(--optim gp_warm --n_initial 5) ;;
  random) OPT=(--optim random) ;;
  luna_default) OPT=(--optim chatgpt --model gpt-6-luna) ;;
  luna_informed) OPT=(--optim chatgpt --model gpt-6-luna); export BOPTIM_PROMPT_TEMPLATE=$WT/cifar_bo/prompts/$INFORMED ;;
  # other LLMs through OpenRouter (run_hd.py OpenRouterOptimizer): luna_informed's prompt and call, reasoning switched on;
  # each call's reasoning text goes to $ROOT/reasoning/<arm>/seed<s>.jsonl (user, 2026-12-06)
  qwen9b_informed) OPT=(--optim openrouter --model qwen/qwen3.5-9b); export BOPTIM_PROMPT_TEMPLATE=$WT/cifar_bo/prompts/$INFORMED ;;
  deepseek_informed) OPT=(--optim openrouter --model deepseek/deepseek-v4.1-flash); export BOPTIM_PROMPT_TEMPLATE=$WT/cifar_bo/prompts/$INFORMED ;;
  # newest models with public weights of three more families (user, 2026-12-13: "更多开源模型: GLM, Minimax, Kimi"), same call
  glm_informed) OPT=(--optim openrouter --model z-ai/glm-5.4); export BOPTIM_PROMPT_TEMPLATE=$WT/cifar_bo/prompts/$INFORMED ;;
  minimax_informed) OPT=(--optim openrouter --model minimax/minimax-m3.1-flash); export BOPTIM_PROMPT_TEMPLATE=$WT/cifar_bo/prompts/$INFORMED ;;
  kimi_informed) OPT=(--optim openrouter --model moonshotai/kimi-k3.1-pro); export BOPTIM_PROMPT_TEMPLATE=$WT/cifar_bo/prompts/$INFORMED ;;
  # Ablation (user, 2026-12-26/27): reasoning on/off x prior knowledge on/off on the locked CIFAR-100 setting, for gpt-6-luna,
  # DeepSeek, Kimi and Qwen (GLM-5.4 and MiniMax cannot switch reasoning off and are left out). <model>_informed is the
  # existing arm (both on). Knowledge off = prompts/<objective>_blackbox.txt: the informed prompt without the task description,
  # the knob meanings and the "use what you know" line, everything else word for word. Reasoning off = OpenRouter reasoning
  # disabled, gpt-6-luna reasoning_effort none; the JSON reply keeps its analysis and plan fields.
  luna_informed_noreason|luna_blackbox|luna_blackbox_noreason) OPT=(--optim chatgpt --model gpt-6-luna) ;;
  deepseek_informed_noreason|deepseek_blackbox|deepseek_blackbox_noreason) OPT=(--optim openrouter --model deepseek/deepseek-v4.1-flash) ;;
  kimi_informed_noreason|kimi_blackbox|kimi_blackbox_noreason) OPT=(--optim openrouter --model moonshotai/kimi-k3.1-pro) ;;
  qwen9b_informed_noreason|qwen9b_blackbox|qwen9b_blackbox_noreason) OPT=(--optim openrouter --model qwen/qwen3.5-9b) ;;
  *) echo "unknown arm $ARM"; exit 1 ;;
esac
case "$ARM" in
  *_blackbox|*_blackbox_noreason)
    BLACKBOX=${INFORMED/_informed/_blackbox}
    [ -f "$WT/cifar_bo/prompts/$BLACKBOX" ] || { echo "no black-box prompt $BLACKBOX"; exit 1; }
    export BOPTIM_PROMPT_TEMPLATE=$WT/cifar_bo/prompts/$BLACKBOX ;;
  *_informed_noreason) export BOPTIM_PROMPT_TEMPLATE=$WT/cifar_bo/prompts/$INFORMED ;;
esac
case "$ARM" in *_noreason) export OPENROUTER_REASONING=off ;; esac
case "$ARM" in
  # gpt-6-luna ablation arms load cifar_bo/pyhooks: reasoning_effort none for the no-reasoning arms, token usage per call for all
  luna_*_noreason) export GPT_REASONING_EFFORT=none PYTHONPATH=$WT/cifar_bo/pyhooks${PYTHONPATH:+:$PYTHONPATH} ;;
  luna_blackbox) export PYTHONPATH=$WT/cifar_bo/pyhooks${PYTHONPATH:+:$PYTHONPATH} ;;
esac

cd "$BOPTIM"
echo "start $ARM objective $OBJ epochs $EPOCHS seeds $SEEDS gpu $GPU $(date '+%m-%d %H:%M:%S') prompt=${BOPTIM_PROMPT_TEMPLATE:-shipped} openrouter_reasoning=${OPENROUTER_REASONING:-on} gpt_reasoning_effort=${GPT_REASONING_EFFORT:-default}" > "$LOG"
# the seeds one after another; the status is non-zero if any seed failed
RUNNER='
  fail=0
  for s in '"$SEEDS"'; do
    echo "=== seed $s $(date "+%m-%d %H:%M:%S")"
    OPENROUTER_REASONING_LOG="$2/reasoning/'"$ARM"'/seed$s.jsonl" GPT_USAGE_LOG="$2/usage/'"$ARM"'/seed$s.jsonl" \
    "$0" -u "$1"/cifar_bo/hd/run_hd.py --objective '"$OBJ"' "${@:3}" --max_iter 10 --optimizer-seed $s --objective-seed $s \
      --n_epochs '"$EPOCHS"' --metrics validation_accuracy --trajectory-dir "$2/trajectories/'"$ARM"'" || { echo "=== seed $s FAILED rc=$?"; fail=1; }
  done
  echo "=== done $(date "+%m-%d %H:%M:%S")"
  exit $fail
'
# FOREGROUND=1: run here and return that status, for the wait-for-a-free-card queue (duo-loop loopqwen/gpuq.py), which
# sets GPU and tracks the process (user rule 2026-12-07: never start next to another user's job; wait for a free card)
if [ "${FOREGROUND:-0}" = 1 ]; then
  bash -c "$RUNNER" "$PY" "$WT" "$ROOT" "${OPT[@]}" >> "$LOG" 2>&1 < /dev/null
  exit $?
fi
setsid nohup bash -c "$RUNNER" "$PY" "$WT" "$ROOT" "${OPT[@]}" >> "$LOG" 2>&1 < /dev/null &
echo "launched $ARM seeds $SEEDS gpu $GPU pid $!"
