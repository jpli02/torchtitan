#!/bin/bash
# Two more LLM optimizers on the locked CIFAR-100 setting (user, 2026-12-06: "Qwen3.5-9B baseline", "Deepseek"):
#   qwen9b_informed    qwen/qwen3.5-9b               through OpenRouter, reasoning on
#   deepseek_informed  deepseek/deepseek-v4.1-flash  through OpenRouter, reasoning on
# Both with luna_informed's prompt (prompts/cifar100_arch_informed.txt) and call; 11 knobs, 10 epochs, 10 evaluations,
# the locked run's new seeds 46-53, results next to the other arms in cifar100_arch_locked_1202.
# 2 seeds per process, one process of each arm per GPU on GPUs 0-3 (2 jobs per GPU, as in the locked run).
# ARMS picks the arms to launch (default both); the Qwen arm alone was launched on 2026-12-06 (user: "run qwen experiment"):
#   ARMS=qwen9b_informed bash cifar_bo/hd/run_c100_llms.sh
set -eu
cd /home/jli199/torchtitan/.claude/worktrees/ouro-terminal-sft
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OBJ=cifar100_arch EPOCHS=10
export ROOT=/home/jli199/boptim_scratch/cifar100_arch_locked_1202
ARMS=${ARMS:-"qwen9b_informed deepseek_informed"}
while read -r arm seeds gpu; do
  case " $ARMS " in *" $arm "*) ;; *) continue ;; esac
  ARM=$arm SEEDS="${seeds//_/ }" GPU=$gpu bash cifar_bo/hd/launch_hd.sh
  sleep 2
done <<'EOF'
qwen9b_informed 46_47 0
deepseek_informed 46_47 0
qwen9b_informed 48_49 1
deepseek_informed 48_49 1
qwen9b_informed 50_51 2
deepseek_informed 50_51 2
qwen9b_informed 52_53 3
deepseek_informed 52_53 3
EOF
