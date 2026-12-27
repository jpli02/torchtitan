#!/bin/bash
# Ablation on the locked CIFAR-100 setting (user, 2026-12-26/27): reasoning on/off x prior knowledge on/off, 11 knobs, seeds 46-53,
# 10 evaluations of 10 epochs, the same as the main result. gpt-6-luna, DeepSeek V4.1 Flash, Kimi K3.1-Pro and Qwen3.5-9B; GLM-5.4
# and MiniMax M3.1-Flash are left out (their reasoning cannot be switched off). Reasoning on + knowledge on = the existing
# <model>_informed runs in /home/jli199/boptim_scratch/cifar100_arch_locked_1202; this queues the other three cells:
#   <model>_informed_noreason   informed prompt, reasoning off
#   <model>_blackbox            prompts/cifar100_arch_blackbox.txt (no task, no knob meanings), reasoning on
#   <model>_blackbox_noreason   black-box prompt, reasoning off
# 4 models x 3 cells x 8 seeds = 96 runs, seed by seed so that a partial result stays balanced, on the wait-for-a-free-card queue
# (--hold_mb 0), plus a guard that holds the pending OpenRouter jobs if the account falls below $3.
#   bash cifar_bo/hd/ablation_c100.sh
set -eu
WT=/home/jli199/torchtitan/.claude/worktrees/ouro-terminal-sft
export ROOT=${ROOT:-/home/jli199/boptim_scratch/cifar100_ablation_1227}
export NAME_TAG=_abl
ARMS_ALL=""
for m in luna deepseek qwen9b kimi; do ARMS_ALL="$ARMS_ALL ${m}_informed_noreason ${m}_blackbox_noreason ${m}_blackbox"; done
mkdir -p "$ROOT/logs"
for s in ${SEED_LIST:-46 47 48 49 50 51 52 53}; do
  ARMS="$ARMS_ALL" SEEDS=$s bash "$WT/cifar_bo/hd/queue_c100_llm.sh" > "$ROOT/logs/queue_s$s.out"
done
Q=/home/jli199/boptim_scratch/cifar_queue
if ! pgrep -f "credit_guar[d].sh" > /dev/null || ! grep -q cifar_queue /proc/$(pgrep -f "credit_guar[d].sh" | head -1)/environ 2>/dev/null; then
  QUEUE=$Q OR_REGEX='^[0-9]+_(deepseek|glm|minimax|kimi|qwen9b)_[a-z_]+_abl_s[0-9]+\.job$' \
    setsid nohup bash "$WT/cifar_bo/distill/credit_guard.sh" >> "$ROOT/credit_guard.log" 2>&1 < /dev/null &
  echo "credit guard started"
fi
QUEUE=$Q /home/jli199/boptim-agent/.venv/bin/python /home/jli199/loop-hybrid-latent/.claude/worktrees/pilot/loopqwen/gpuq.py status | tail -n 6
